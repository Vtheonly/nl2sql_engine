"""Regression for V2-only entry points, preserved caches and larger schemas."""
import copy
import json
from pathlib import Path
import sqlite3
import torch
import pytest
from fastapi.testclient import TestClient
from nl2sql.config import EngineConfig,ModelConfig,TrainingConfig,load_config
from nl2sql.engine import NL2SQLEngine,create_app
from nl2sql.pipeline import NL2SQLPipeline
from nl2sql.db.registration import schema_from_ddl
from nl2sql.db.introspect import SchemaBundle,TableInfo,ColumnInfo
from nl2sql.v2.graph import build_graph
from nl2sql.v2.grammar import dynamic_candidates,targets,GrammarState,ACTION_ID
from nl2sql.v2.ir import QueryIR
from nl2sql.v2.attention import block_attention
from test_v2_neural import tiny_model


def test_public_engine_and_cli_have_no_architecture_switch(tmp_path):
    model,tok,bundle,*_=tiny_model(tmp_path)
    model.save_pretrained(tmp_path/'model',tok)
    cfg=EngineConfig(models=ModelConfig(encoder_model_id='unused-local-weights'))
    engine=NL2SQLEngine(cfg,artifacts_dir=tmp_path/'model')
    engine.register_schema(bundle)
    assert engine.answer('tiny','show names')['reason']=='v2_parser_untrained'
    assert set(engine.models_loaded)=={'parser','verifier','calibration'}
    assert not hasattr(engine,'_template_cache')
    from nl2sql.colab import create_pipeline
    with pytest.raises(ValueError,match='only supported'):
        create_pipeline({'architecture':'v1','hub_enabled':False})


def test_ddl_registration_handles_composite_fk_and_no_database_execution(tmp_path):
    ddl='''CREATE TABLE orders(id INTEGER,part INTEGER,PRIMARY KEY(id,part));
           CREATE TABLE lines(order_id INTEGER,part INTEGER,amount DECIMAL(10,2) NOT NULL,
             FOREIGN KEY(order_id,part) REFERENCES orders(id,part));'''
    schema=schema_from_ddl(ddl,'inventory')
    assert len(schema.tables)==2 and len(schema.join_edges)==2
    assert schema.tables[1].get_column('amount').nullable is False
    assert all(column.is_pk for column in schema.tables[0].columns)
    with pytest.raises(ValueError,match='CREATE TABLE/VIEW'):
        schema_from_ddl('DROP TABLE orders','bad')
    assert not list(tmp_path.iterdir())


def test_authenticated_api_accepts_ddl(tmp_path):
    model,tok,*_=tiny_model(tmp_path)
    engine=NL2SQLEngine(model,tok)
    client=TestClient(create_app(engine,'testing'))
    response=client.post('/register',headers={'Authorization':'Bearer testing'},
        json={'db_id':'new','ddl':'CREATE TABLE new_people(id INTEGER PRIMARY KEY,name TEXT)'})
    assert response.status_code==200,response.text
    assert 'new' in engine.registry


def test_block_attention_matches_full_attention_and_gradients():
    torch.manual_seed(3);torch.set_num_threads(1)
    full=torch.nn.MultiheadAttention(16,4,dropout=0,batch_first=True)
    block=copy.deepcopy(full)
    q=torch.randn(1,31,16,requires_grad=True);k=torch.randn(1,43,16,requires_grad=True)
    qb=q.detach().clone().requires_grad_();kb=k.detach().clone().requires_grad_()
    expected=full(q,k,k,need_weights=False)[0]
    actual=block_attention(block,qb,kb,kb,chunk_size=7)
    torch.testing.assert_close(expected,actual,atol=1e-6,rtol=1e-5)
    expected.square().sum().backward();actual.square().sum().backward()
    torch.testing.assert_close(q.grad,qb.grad,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(k.grad,kb.grad,atol=1e-6,rtol=1e-5)
    for a,b in zip(full.parameters(),block.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=1e-5,rtol=1e-5)


def test_neural_representation_keeps_all_nodes_beyond_previous_512_limit(tmp_path):
    model,tok,*_=tiny_model(tmp_path);model.eval();torch.set_num_threads(1)
    bundle=SchemaBundle(db_id='large',dialect='sqlite',ddl_hash='large',tables=[
        TableInfo(name=f'table_{i}',columns=[ColumnInfo(name='id',data_type='INTEGER'),ColumnInfo(name=f'value_{i}',data_type='TEXT')]) for i in range(180)])
    graph=build_graph(bundle);candidates=dynamic_candidates('show names 2',bundle)
    assert len(graph.texts)==540
    with torch.no_grad():memory=model.encode('show names 2',bundle,candidates,graph,tok)
    assert memory['s'].shape[1]==540
    assert memory['retrieval'].numel()==540
    assert torch.isfinite(memory['s']).all()


def test_partial_grammar_prevents_non_expression_projection():
    grammar=GrammarState()
    for name in ['NODE:Select','FIELD:expressions','LIST']:
        grammar.advance(ACTION_ID[name])
    assert ACTION_ID['NODE:Literal'] in grammar.legal()
    assert ACTION_ID['NODE:Join'] not in grammar.legal()
    assert ACTION_ID['END_LIST'] not in grammar.legal()


def test_scoped_pointer_masks_preserve_duplicate_column_identity(tmp_path):
    model,tok,bundle,*_=tiny_model(tmp_path)
    bundle.tables.append(TableInfo(name='other',columns=[ColumnInfo(name='id',data_type='INTEGER'),ColumnInfo(name='secret',data_type='TEXT')]))
    candidates=dynamic_candidates('show names 2',bundle)
    ir=QueryIR.from_sql('SELECT name FROM people WHERE id=2',bundle)
    actions,pointers=targets(ir,candidates,bundle)
    grammar=GrammarState(bundle=bundle)
    for action,pointer in zip(actions,pointers):
        legal=grammar.terminal_indices(action,candidates)
        if pointer>=0 and candidates[pointer].value=='id':
            assert pointer in legal
            assert all(grammar.column_nodes.get(candidates[i].node,('people',))[0]=='people' for i in legal)
        grammar.advance(action,pointer,candidates)
    assert grammar.ir()==ir


def test_legacy_model_config_migrates_to_one_encoder():
    cfg=ModelConfig(linker_model_id='local-encoder',embedder_model_id='retired',verifier_model_id='retired')
    assert cfg.encoder_model_id=='local-encoder'
    assert 'linker_model_id' not in cfg.model_dump()
    assert 'embedder_model_id' not in cfg.model_dump()


def test_denied_schema_and_values_never_reach_neural_encoder(tmp_path,monkeypatch):
    from types import SimpleNamespace
    model,tok,bundle,*_=tiny_model(tmp_path)
    bundle.tables.append(TableInfo(name='private',columns=[ColumnInfo(name='password',data_type='TEXT')]))
    model.trained_updates+=1;model.verifier_updates+=1;model.calibrated.fill_(True);model.threshold.fill_(.5)
    engine=NL2SQLEngine(model,tok)
    index=SimpleNamespace(probe=lambda *a,**k:[SimpleNamespace(table_name='private',column_name='password',value='hidden-secret')])
    engine.register_schema(bundle,value_index=index,allowed_tables=['people'],allowed_columns={'people':['name']})
    seen=[]
    def encode(question,schema,candidates,*a,**k):
        seen.append((schema,candidates));return {}
    monkeypatch.setattr(model,'encode',encode)
    monkeypatch.setattr(model,'decode',lambda *a,**k:[])
    engine.answer('tiny','show names')
    schema,candidates=seen[0]
    assert [t.name for t in schema.tables]==['people']
    assert [c.name for c in schema.tables[0].columns]==['name']
    assert not any(c.value=='hidden-secret' for c in candidates)


def test_cache_keys_preserve_reviewed_legacy_preprocessing():
    from nl2sql.datasets.cache_compat import cache_versions,LEGACY_PREPARE_SHA256
    assert cache_versions('schema','datasets/prepare.py','db/introspect.py')['datasets/prepare.py']==LEGACY_PREPARE_SHA256
    assert cache_versions('records','datasets/prepare.py')['datasets/prepare.py']==LEGACY_PREPARE_SHA256


def test_old_v2_weights_warm_start_new_grammar_without_old_calibration(tmp_path):
    from nl2sql.v2.model import NeuralParser
    model,tok,*_=tiny_model(tmp_path)
    model.trained_updates+=1;model.verifier_updates+=1;model.calibrated.fill_(True)
    path=tmp_path/'older';model.save_pretrained(path,tok)
    metadata=json.loads((path/'v2.json').read_text());metadata['grammar']=1
    (path/'v2.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='Incompatible'):
        NeuralParser.from_pretrained(path)
    migrated=NeuralParser.from_pretrained(path,allow_grammar_migration=True)
    torch.testing.assert_close(model.encoder.embeddings.word_embeddings.weight,migrated.encoder.embeddings.word_embeddings.weight)
    assert migrated.trained_updates.item()==1 and not migrated.calibrated.item()
    assert not migrated.migration_info['optimizer_compatible']


def test_gradient_accumulation_weights_partial_microbatches_by_examples(tmp_path,monkeypatch):
    from torch.utils.data import DataLoader,TensorDataset
    from nl2sql.training.loop import TrainingLoop
    cfg=EngineConfig(training=TrainingConfig(output_dir=tmp_path/'run',epochs=1,batch_size=3,
        grad_accum_steps=4,mixed_precision='no',max_grad_norm=100.,weight_decay=0.,resume_from=None))
    model=torch.nn.Linear(1,1,bias=False)
    with torch.no_grad():model.weight.fill_(1.)
    data=TensorDataset(torch.tensor([[1.],[2.],[3.],[4.],[10.]]))
    loader=DataLoader(data,batch_size=3)
    norms=[];original=torch.nn.utils.clip_grad_norm_
    def capture(parameters,max_norm):
        norms.append(float(model.weight.grad));return original(parameters,max_norm)
    monkeypatch.setattr(torch.nn.utils,'clip_grad_norm_',capture)
    TrainingLoop(cfg)._run_generic_loop('v2_parser',model,loader,None,
        lambda m,b,d:m(b[0]).square().mean(),lambda m,p:None)
    assert norms==pytest.approx([52.])


def test_pretrained_source_without_weights_is_rejected(tmp_path):
    from transformers import BertConfig
    from nl2sql.models.encoder import load_backbone
    BertConfig(vocab_size=10,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32).save_pretrained(tmp_path/'encoder')
    with pytest.raises(OSError):load_backbone(str(tmp_path/'encoder'))


def test_compatible_legacy_encoder_is_transferred_without_legacy_heads(tmp_path):
    from nl2sql.v2.training import V2Trainer
    model,tok,*_=tiny_model(tmp_path)
    run=tmp_path/'run';legacy=run/'artifacts/linker';legacy.mkdir(parents=True)
    model.encoder.config.save_pretrained(legacy);tok.save_pretrained(legacy)
    torch.save({'encoder.'+name:tensor for name,tensor in model.encoder.state_dict().items()},legacy/'linker_weights.pt')
    cfg=EngineConfig(models=ModelConfig(encoder_model_id='must-not-download'),training=TrainingConfig(output_dir=run))
    trainer=V2Trainer(cfg,{})
    trainer.initialize()
    torch.testing.assert_close(model.encoder.embeddings.word_embeddings.weight,trainer.model.encoder.embeddings.word_embeddings.weight)
    assert (legacy/'linker_weights.pt').exists()
    assert not hasattr(trainer.model,'table_head')
    assert trainer.encoder_origin['sha256']


def test_source_resolution_downloads_bin_when_no_safetensors_exist(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from nl2sql import colab
    calls=[]
    class Api:
        def __init__(self,**kwargs):pass
        def dataset_info(self,*a,**k):return SimpleNamespace(sha='data-revision')
        def model_info(self,*a,**k):return SimpleNamespace(sha='weights-revision',siblings=[SimpleNamespace(rfilename='pytorch_model.bin')])
    monkeypatch.setattr(colab,'HfApi',Api)
    def snapshot(*a,**kwargs):calls.append(kwargs);return str(tmp_path/'downloaded')
    monkeypatch.setattr(colab,'snapshot_download',snapshot)
    pipeline=colab.create_pipeline({'mode':'cpu_debug','hub_enabled':False,'work_dir':str(tmp_path/'work')})
    assert calls and 'pytorch_model*.bin' in calls[0]['allow_patterns']
    assert pipeline.cfg.models.encoder_model_id==str(tmp_path/'downloaded')


def test_compositional_corpus_has_independent_oracles_and_disjoint_schemas(tmp_path):
    from nl2sql.datasets.compositional import load_compositional_corpus
    from nl2sql.v2.data import prepare_targets
    splits,caches=load_compositional_corpus(tmp_path)
    sets=[{r.db_id for r in split} for split in splits.values()]
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    assert len(splits['train'])==6 and len(splits['val'])==2 and len(splits['test'])==4
    for records in splits.values():
        samples,report=prepare_targets(records,caches)
        assert report['coverage']==1.,report


def test_input_resource_bounds_apply_before_candidate_allocation(tmp_path):
    model,tok,bundle,*_=tiny_model(tmp_path)
    engine=NL2SQLEngine(model,tok,max_question_tokens=8)
    engine.register_schema(bundle)
    assert engine.answer('tiny','x'*513)['reason']=='question_resource_bound'
    with pytest.raises(ValueError,match='candidate_resource_bound'):
        dynamic_candidates('small question',bundle,max_candidates=2)


def test_graph_policy_is_not_copied_per_beam(tmp_path):
    model,tok,bundle,*_=tiny_model(tmp_path)
    state=GrammarState(bundle=bundle)
    state.advance(ACTION_ID['NODE:Select'])
    other=copy.deepcopy(state)
    assert other.bundle is bundle and other.table_nodes is state.table_nodes
    other.advance(ACTION_ID['FIELD:expressions'])
    assert 'field' not in state.stack[-1]


def test_pretrained_legacy_bert_metadata_loads_actual_weights_without_mutating_source(tmp_path):
    from nl2sql.models.encoder import load_backbone
    from nl2sql.utils.hf_compat import load_tokenizer
    model,tok,*_=tiny_model(tmp_path)
    source=tmp_path/'models--prajjwal1--bert-tiny/snapshots/revision'
    model.encoder.save_pretrained(source);tok.save_pretrained(source)
    config_path=source/'config.json'
    raw=json.loads(config_path.read_text());raw.pop('model_type');raw.pop('architectures',None)
    original=json.dumps(raw);config_path.write_text(original)
    encoder=load_backbone(str(source))
    tokenizer=load_tokenizer(str(source),config=encoder.config)
    assert len(tokenizer)==model.encoder.config.vocab_size
    assert tokenizer.convert_tokens_to_ids('show')==5
    for name,weight in model.encoder.state_dict().items():
        torch.testing.assert_close(weight,encoder.state_dict()[name])
    assert config_path.read_text()==original
    unknown=tmp_path/'unknown';unknown.mkdir();(unknown/'config.json').write_text(original)
    with pytest.raises(ValueError,match='explicit architecture'):
        load_backbone(str(unknown))


def test_sqlite_legacy_labels_keep_identifiers_and_check_execution(tmp_path):
    from nl2sql.v2.data import supervision_ir,prepare_targets
    from nl2sql.datasets.prepare import ExampleRecord
    from nl2sql.v2.training import V2Trainer
    model,tok,bundle,*_=tiny_model(tmp_path)
    path=tmp_path/'labels.sqlite'
    with sqlite3.connect(path) as connection:
        connection.executescript("CREATE TABLE people(id INTEGER,name TEXT); INSERT INTO people VALUES(1,'Ada'),(2,'Ben');")
    sql='SELECT "name", "dessert" FROM people WHERE "name" = "Ada"'
    record=ExampleRecord(id='legacy',source='spider',db_id='tiny',db_path=path,
                         question='show name Ada dessert',sql=sql)
    with pytest.raises(ValueError,match='scope_or_type'):QueryIR.from_sql(sql,bundle)
    ir=supervision_ir(record,bundle)
    compiled=ir.compile(bundle)
    with sqlite3.connect(path) as connection:
        assert connection.execute(sql).fetchall()==connection.execute(compiled).fetchall()==[('Ada','dessert')]
    assert "'dessert'" in compiled and "'Ada'" in compiled
    assert record.sql==sql
    samples,coverage=prepare_targets([record],{'tiny':(bundle,None)})
    assert coverage['grounded_targets']==1,coverage
    trainer=V2Trainer(EngineConfig(training=TrainingConfig(output_dir=tmp_path/'run')),{},tok,model)
    assert any(item['label']==1 for item in trainer.verifier_samples(samples))


def test_sqlite_label_normalization_keeps_unknown_identifiers_strict(tmp_path):
    from nl2sql.v2.data import supervision_ir
    from types import SimpleNamespace
    bundle=schema_from_ddl('CREATE TABLE people(id INTEGER,name TEXT)','labels')
    path=tmp_path/'db.sqlite'
    with sqlite3.connect(path) as connection:
        connection.execute('CREATE TABLE people(id INTEGER,name TEXT)')
    for sql in ['SELECT missing FROM people', 'SELECT p."missing" FROM people p WHERE name="Ada"']:
        with pytest.raises(ValueError):supervision_ir(SimpleNamespace(sql=sql,db_path=path),bundle)
    # Known quoted columns remain identifiers, including ambiguous joins.
    with pytest.raises(ValueError):
        supervision_ir(SimpleNamespace(sql='SELECT "id" FROM people a JOIN people b ON a.id=b.id',db_path=path),bundle)
