"""V2-only supervision/cache namespaces; existing acquisition and caches stay intact."""
from __future__ import annotations
from collections import Counter
import json
import random
from pathlib import Path
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from nl2sql.artifacts.store import fingerprint,code_versions,atomic_json
from nl2sql.datasets.prepare import ExampleRecord
from nl2sql.v2.ir import QueryIR
from nl2sql.v2.grammar import dynamic_candidates,targets,GrammarState
from nl2sql.v2.graph import build_graph
from nl2sql.v2 import IR_VERSION,GRAMMAR_VERSION


def recover_records(pipeline):
    """Recover raw records omitted by V1 without re-introspecting any database."""
    acq=pipeline.acq
    if acq is None:
        pipeline.prepare_data(); acq=pipeline.acq
    groups={'train':[],'test':[]}
    for name,root,group in [('bird_train_jsonl','bird_train_db_root','train'),
                            ('spider_train_jsonl','spider_db_root','train'),
                            ('bird_dev_jsonl','bird_dev_db_root','test'),
                            ('spider_dev_jsonl','spider_db_root','test')]:
        path=getattr(acq,name); dbroot=getattr(acq,root)
        if not path or not dbroot: continue
        for line in Path(path).read_text().splitlines():
            if not line.strip(): continue
            row=json.loads(line)
            groups[group].append(ExampleRecord(**row,db_path=Path(dbroot)/row['db_id']/f"{row['db_id']}.sqlite"))
    known={r.id:r for group in (pipeline.train_records,pipeline.val_records,pipeline.test_records) for r in group}
    # Recover already computed value matches from the existing compatible cache.
    for path in pipeline.cache.root.glob('datasets/processed/*/records.jsonl'):
        for line in path.read_text().splitlines():
            record=ExampleRecord.model_validate_json(line)
            known.setdefault(record.id,record)
    for records in groups.values():
        for i,r in enumerate(records):
            if r.id in known and known[r.id].sql==r.sql and known[r.id].question==r.question:
                records[i]=known[r.id].model_copy(update={'db_path':r.db_path})
    dbs=sorted({r.db_id for r in groups['train']}); random.Random(pipeline.cfg.seed).shuffle(dbs)
    n=max(1,round(len(dbs)*pipeline.cfg.data.val_ratio_by_db)) if len(dbs)>1 else 0
    val=set(dbs[:n])
    result={'train':[r for r in groups['train'] if r.db_id not in val],
            'val':[r for r in groups['train'] if r.db_id in val],'test':groups['test']}
    cap=pipeline.cfg.data.max_samples_per_split
    if cap:
        result={k:v[:cap] for k,v in result.items()}
    return result


def link_labels(ir,bundle):
    tree=sqlglot.parse_one(ir.compile(bundle),read=bundle.dialect)
    tables,columns=set(),set()
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            if isinstance(source,exp.Table): tables.add(source.name)
        for column in scope.columns:
            owner=scope
            source=owner.sources.get(column.table)
            while source is None and owner.parent is not None:
                owner=owner.parent;source=owner.sources.get(column.table)
            if isinstance(source,exp.Table): columns.add((source.name,column.name))
    labels=[]
    for table in bundle.tables:
        labels.append(float(table.name in tables))
        labels.extend(float((table.name,col.name) in columns) for col in table.columns)
    return labels


def prepare_targets(records,caches,cache=None,max_actions=2048):
    samples=[];failures=[];ir_count=0
    for record in records:
        try:
            bundle=caches[record.db_id][0]
            question=record.question + ('\n'+record.evidence if record.evidence else '')
            values=[m.value for m in record.value_matches]
            candidates=dynamic_candidates(question,bundle,values)
            key=fingerprint(IR_VERSION,GRAMMAR_VERSION,record.sql,question,values,
                            bundle.model_dump(mode='json'),
                            code_versions('v2/ir.py','v2/grammar.py','v2/data.py'))
            def build(folder):
                ir=QueryIR.from_sql(record.sql,bundle)
                actions,pointers=targets(ir,candidates)
                if len(actions)>max_actions: raise ValueError('action_resource_bound')
                state=GrammarState(max_actions=max_actions)
                for action,pointer in zip(actions,pointers):state.advance(action,pointer,candidates)
                if state.ir()!=ir:raise ValueError('structural_reconstruction_mismatch')
                atomic_json(folder/'target.json',{'ir':ir.to_dict(),'actions':actions,'pointers':pointers,
                            'link_labels':link_labels(ir,bundle)})
                graph=build_graph(bundle)
                atomic_json(folder/'graph.json',{'texts':graph.texts,'edges':graph.edges.tolist(),
                            'relations':graph.types.tolist(),'confidence':graph.confidence.tolist()})
            # Measure representability separately from grounding coverage.
            QueryIR.from_sql(record.sql,bundle)
            ir_count+=1
            if cache:
                folder=cache.get('preprocessing/v2/structural',key,build)
                target=json.loads((folder/'target.json').read_text())
            else:
                ir=QueryIR.from_sql(record.sql,bundle);actions,pointers=targets(ir,candidates)
                if len(actions)>max_actions: raise ValueError('action_resource_bound')
                state=GrammarState(max_actions=max_actions)
                for action,pointer in zip(actions,pointers):state.advance(action,pointer,candidates)
                target={'ir':ir.to_dict(),'actions':actions,'pointers':pointers,'link_labels':link_labels(ir,bundle)}
            samples.append({'record':record,'question':question,'bundle':bundle,
                            'candidates':candidates,'graph':build_graph(bundle),**target})
        except Exception as exc:
            failures.append({'id':record.id,'db_id':record.db_id,'reason':str(exc)})
    report={'total':len(records),'ir_representable':ir_count,'grounded_targets':len(samples),
            'coverage':len(samples)/max(1,len(records)),
            'unsupported_by_reason':dict(Counter(f['reason'].split(':')[0] for f in failures)),
            'failures':failures}
    return samples,report
