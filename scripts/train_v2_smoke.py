"""Actual offline CPU neural optimization and greedy structural decoding.

This establishes learnability/save-load behavior, not benchmark generalization.
"""
import argparse
import json
import sqlite3
import tempfile
import time
from pathlib import Path
import torch
from transformers import BertConfig,BertModel,BertTokenizerFast
from nl2sql.db.introspect import SchemaBundle,TableInfo,ColumnInfo
from nl2sql.v2.model import NeuralParser
from nl2sql.v2.ir import QueryIR
from nl2sql.v2.grammar import dynamic_candidates,targets
from nl2sql.v2.graph import build_graph
from nl2sql.artifacts.store import atomic_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=120)
    parser.add_argument('--output',default='workspace/v2-smoke');args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    vocab=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','show','names','2','people','name','id','table','column','integer','text','value','question','scope','symbol','number']
    (root/'vocab.txt').write_text('\n'.join(vocab))
    tok=BertTokenizerFast(str(root/'vocab.txt'),do_lower_case=True)
    assert len(tok)==len(vocab) and tok.convert_tokens_to_ids('show')==5, 'Tokenizer vocabulary was not loaded'
    model=NeuralParser(BertModel(BertConfig(vocab_size=len(vocab),hidden_size=32,num_hidden_layers=1,num_attention_heads=4,intermediate_size=64,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)),hidden=32,dropout=0.)
    bundle=SchemaBundle(db_id='tiny',dialect='sqlite',ddl_hash='x',tables=[TableInfo(name='people',columns=[ColumnInfo(name='name',data_type='TEXT'),ColumnInfo(name='id',data_type='INTEGER',is_pk=True)])])
    question='show names 2';gold='SELECT name FROM people WHERE id=2'
    candidates=dynamic_candidates(question,bundle);graph=build_graph(bundle)
    actions,pointers=targets(QueryIR.from_sql(gold,bundle),candidates)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=0.)
    start=time.perf_counter();losses=[]
    for step in range(args.steps):
        model.train();opt.zero_grad()
        memory=model.encode(question,bundle,candidates,graph,tok)
        output=model.teacher(memory,actions,pointers,candidates,[1.,1.,1.])
        output['loss'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();model.trained_updates+=1
        losses.append(float(output['loss']))
        if step%20==0 or step==args.steps-1:
            print(json.dumps({'step':step+1,'loss':losses[-1], 'losses':{k:float(v.detach()) for k,v in output['losses'].items()},'action_accuracy':output['action_accuracy']}),flush=True)
    model.eval()
    with torch.no_grad():
        memory=model.encode(question,bundle,candidates,graph,tok)
        decoded=model.decode(memory,candidates,bundle,beam_size=1,max_actions=128,timeout_sec=5.)
    model.save_pretrained(root/'model',tok)
    restored=NeuralParser.from_pretrained(root/'model').eval()
    with torch.no_grad():
        restored_memory=restored.encode(question,bundle,candidates,graph,tok)
        redecoded=restored.decode(restored_memory,candidates,bundle,beam_size=1,max_actions=128,timeout_sec=5.)
    path=root/'data.sqlite'
    with sqlite3.connect(path) as conn:
        conn.executescript('DROP TABLE IF EXISTS people; CREATE TABLE people(id INTEGER,name TEXT); INSERT INTO people VALUES(1,\'Ada\'),(2,\'Ben\');')
        rows=conn.execute(decoded[0]['sql']).fetchall() if decoded else None
    report={'parameters':model.parameter_report(),'steps':args.steps,'initial_loss':losses[0],'final_loss':losses[-1],
            'seconds':time.perf_counter()-start,'decoded_sql':decoded[0]['sql'] if decoded else None,
            'execution_correct':rows==[('Ben',)],'save_load_equivalent':bool(decoded and redecoded and decoded[0]['sql']==redecoded[0]['sql']),
            'training_examples':1,'held_out_accuracy':None,'scope':'single-example optimization proof; no generalization claim'}
    atomic_json(root/'report.json',report);print(json.dumps(report,indent=2),flush=True)
    if not report['execution_correct'] or not report['save_load_equivalent']:
        raise SystemExit('Neural overfit acceptance failed')


if __name__=='__main__':main()
