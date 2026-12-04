import copy
from pathlib import Path
import sqlite3
import torch
import pytest
from nl2sql.config import EngineConfig,TrainingConfig
from nl2sql.datasets.prepare import ExampleRecord
from nl2sql.v2.training import V2Trainer
from test_v2_neural import tiny_model


def test_mid_epoch_resume_matches_uninterrupted_optimizer_state(tmp_path):
    torch.set_num_threads(1);torch.manual_seed(4)
    model,tok,bundle,*_=tiny_model(tmp_path)
    path=tmp_path/'db.sqlite'
    with sqlite3.connect(path) as c:
        c.executescript("CREATE TABLE people(id INTEGER,name TEXT); INSERT INTO people VALUES(2,'Ben');")
    records=[ExampleRecord(id=str(i),source='synthetic',db_id='tiny',db_path=path,
                           question='show names 2',sql='SELECT name FROM people WHERE id=2') for i in range(12)]
    def runner(name):
        cfg=EngineConfig(training=TrainingConfig(output_dir=tmp_path/name,epochs=1,batch_size=1,
            grad_accum_steps=1,learning_rate=.002,mixed_precision='no',save_every_steps=10,log_every_steps=10))
        return V2Trainer(cfg,{'tiny':(bundle,None)},tok,copy.deepcopy(model))
    full=runner('full');full.train(records,[])
    interrupted=runner('resume')
    def fail():raise OSError('interrupted after durable optimizer checkpoint')
    interrupted.sync=fail
    with pytest.raises(OSError,match='durable optimizer'):
        interrupted.train(records,[])
    resumed=runner('resume');resumed.train(records,[])
    assert resumed.model.trained_updates.item()==12
    for name,value in full.model.state_dict().items():
        torch.testing.assert_close(value,resumed.model.state_dict()[name],msg=lambda msg:name+': '+msg)


def test_database_disjoint_training_enforced(tmp_path):
    model,tok,bundle,*_=tiny_model(tmp_path)
    r=ExampleRecord(id='x',source='synthetic',db_id='tiny',db_path=tmp_path/'none',question='show names 2',sql='SELECT name FROM people')
    trainer=V2Trainer(EngineConfig(training=TrainingConfig(output_dir=tmp_path/'run')),{'tiny':(bundle,None)},tok,model)
    with pytest.raises(ValueError,match='databases overlap'):
        trainer.train([r],[r])
