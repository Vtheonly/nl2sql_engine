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


def prepare_targets(records,caches,cache=None,max_actions=2048,max_candidates=65536,max_schema_nodes=16384):
    samples=[];failures=[];ir_count=0
    for record in records:
        try:
            bundle=caches[record.db_id][0]
            question=record.question + ('\n'+record.evidence if record.evidence else '')
            values=[m.value for m in record.value_matches]
            if len(bundle.tables)+sum(len(t.columns) for t in bundle.tables)>max_schema_nodes:raise ValueError("schema_resource_bound")
            candidates=dynamic_candidates(question,bundle,values,max_candidates=max_candidates)
            key=fingerprint(IR_VERSION,GRAMMAR_VERSION,record.sql,question,values,
                            bundle.model_dump(mode='json'),
                            code_versions('v2/ir.py','v2/grammar.py','v2/data.py'))
            def build(folder):
                ir=QueryIR.from_sql(record.sql,bundle)
                actions,pointers=targets(ir,candidates,bundle)
                if len(actions)>max_actions: raise ValueError('action_resource_bound')
                state=GrammarState(max_actions=max_actions,bundle=bundle)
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
                ir=QueryIR.from_sql(record.sql,bundle);actions,pointers=targets(ir,candidates,bundle)
                if len(actions)>max_actions: raise ValueError('action_resource_bound')
                state=GrammarState(max_actions=max_actions,bundle=bundle)
                for action,pointer in zip(actions,pointers):state.advance(action,pointer,candidates)
                target={'ir':ir.to_dict(),'actions':actions,'pointers':pointers,'link_labels':link_labels(ir,bundle)}
            if len(target['actions'])>max_actions:raise ValueError('action_resource_bound')
            samples.append({'record':record,'question':question,'bundle':bundle,
                            'candidates':candidates,'graph':build_graph(bundle),**target})
        except Exception as exc:
            failures.append({'id':record.id,'db_id':record.db_id,'reason':str(exc)})
    report={'total':len(records),'ir_representable':ir_count,'grounded_targets':len(samples),
            'coverage':len(samples)/max(1,len(records)),
            'unsupported_by_reason':dict(Counter(f['reason'].split(':')[0] for f in failures)),
            'failures':failures}
    return samples,report
