"""Strict opt-in V2 inference, schema-only registration and authenticated API."""
from dataclasses import dataclass
from pathlib import Path
import hmac
import math
import os
import time
import json
import torch
from transformers import AutoTokenizer
from fastapi import FastAPI,Depends,HTTPException
from fastapi.security import HTTPBearer,HTTPAuthorizationCredentials
from pydantic import BaseModel
from nl2sql.db.introspect import SchemaBundle
from nl2sql.evaluation.evaluator import execute_sqlite_readonly
from nl2sql.v2.model import NeuralParser
from nl2sql.v2.grammar import dynamic_candidates
from nl2sql.v2.graph import build_graph
from nl2sql.artifacts.store import fingerprint,digest,code_versions


def bounded_execute(path,sql,timeout=3.,max_rows=50000):
    ok,rows,latency,reason=execute_sqlite_readonly(Path(path),sql,timeout_sec=timeout,max_rows=max_rows+1)
    if ok and len(rows)>max_rows:
        return False,None,latency,'result_resource_bound'
    return ok,rows,latency,reason


class V2Engine:
    def __init__(self,model,tokenizer,beam_size=4,max_actions=512,timeout_sec=10.,artifact_cache=None,model_revision=None):
        self.model=model.eval();self.tokenizer=tokenizer
        self.beam_size,self.max_actions,self.timeout_sec=beam_size,max_actions,timeout_sec
        self.registry={}
        self.schema_memories={}
        self.artifact_cache=artifact_cache
        self.model_revision=model_revision

    @classmethod
    def from_pretrained(cls,path,device='cpu',**kwargs):
        path=Path(path)
        return cls(NeuralParser.from_pretrained(path).to(device),AutoTokenizer.from_pretrained(path/'tokenizer'),
                   model_revision=digest(path/'weights.pt'),**kwargs)

    def register_schema(self,bundle,sqlite_path=None,values=(),allowed_tables=None,allowed_columns=None):
        bundle=SchemaBundle.model_validate(bundle) if isinstance(bundle,dict) else bundle
        self.registry[bundle.db_id]=(bundle,sqlite_path,tuple(values),allowed_tables,allowed_columns)
        return {'db_id':bundle.db_id,'tables':len(bundle.tables),'execution_available':sqlite_path is not None}

    @torch.no_grad()
    def answer(self,db_id,question,evidence='',execute=False):
        start=time.perf_counter()
        result={'db_id':db_id,'sql':None,'abstained':True,'confidence':None,'confidence_calibrated':False}
        def finish(reason):
            result.update(reason=reason,latency_ms=(time.perf_counter()-start)*1000)
            return result
        if db_id not in self.registry: return finish('database_not_registered')
        if not self.model.trained_updates.item(): return finish('v2_parser_untrained')
        if not self.model.verifier_updates.item(): return finish('v2_verifier_untrained')
        if not self.model.calibrated.item(): return finish('v2_confidence_uncalibrated')
        if float(self.model.threshold) >= 1.:
            result['confidence_calibrated']=True
            return finish('calibrated_policy_no_answers')
        bundle,path,values,allowed_tables,allowed_columns=self.registry[db_id]
        text=question+('\n'+evidence if evidence else '')
        try:
            candidates=dynamic_candidates(text,bundle,values)
            graph=build_graph(bundle)
            if len(graph.texts)>512:
                return finish('schema_resource_bound_requires_expansion')
            key=fingerprint(bundle.model_dump(mode='json'),self.model_revision,
                            code_versions('v2/model.py','v2/graph.py'))
            if key not in self.schema_memories:
                if self.artifact_cache and self.model_revision:
                    def build(folder):
                        tensors={k:v.cpu() for k,v in self.model.encode_schema(graph,self.tokenizer).items()}
                        torch.save(tensors,folder/'schema.pt')
                    folder=self.artifact_cache.get('preprocessing/v2/embeddings',key,build)
                    self.schema_memories[key]={k:v.to(self.model.device) for k,v in torch.load(folder/'schema.pt',weights_only=True).items()}
                else:
                    self.schema_memories[key]=self.model.encode_schema(graph,self.tokenizer)
                # Bound memory for services registering many independent schemas.
                while len(self.schema_memories)>8:
                    del self.schema_memories[next(iter(self.schema_memories))]
            memory=self.model.encode(text,bundle,candidates,graph,self.tokenizer,schema_memory=self.schema_memories[key])
            results=self.model.decode(memory,candidates,bundle,self.beam_size,self.max_actions,self.timeout_sec,
                                      allowed_tables,allowed_columns)
        except (ValueError,RuntimeError) as exc:
            return finish(f'v2_construction_failed:{type(exc).__name__}')
        ranked=[]
        for candidate in results:
            ok,rows,_,reason=bounded_execute(path,candidate['sql']) if path else (False,None,0.,'schema_only')
            if path and not ok: continue
            evidence_features=[float(ok),math.log1p(len(rows)) if rows is not None else 0.,float(reason=='schema_only')]
            _,confidence=self.model.verification_logit(memory,candidate['state'],evidence_features,candidate['score'])
            probability=float(torch.sigmoid(confidence/self.model.temperature.clamp_min(.05)))
            ranked.append((probability,candidate['sql'],rows))
        if not ranked: return finish('no_valid_v2_candidate')
        ranked.sort(reverse=True,key=lambda x:x[0]);probability,sql,rows=ranked[0]
        result.update(confidence=probability,confidence_calibrated=True)
        if probability<float(self.model.threshold): return finish('calibrated_abstention')
        result.update(sql=sql,abstained=False)
        if execute:
            if path is None: return finish('execution_unavailable_schema_only')
            result['rows']=rows
        return finish('ok')


def create_v2_app(engine,api_token=None):
    token=api_token or os.environ.get('NL2SQL_API_TOKEN')
    if not token: raise ValueError('NL2SQL_API_TOKEN is required for the V2 API')
    app=FastAPI(title='Neural compositional NL2SQL V2')
    bearer=HTTPBearer()
    def authenticate(credentials:HTTPAuthorizationCredentials=Depends(bearer)):
        if not hmac.compare_digest(credentials.credentials,token):
            raise HTTPException(401,'Invalid API credential')
    class Question(BaseModel):
        db_id:str
        question:str
        evidence:str=''
        execute:bool=False
    @app.get('/health')
    def health():
        return {'parser_trained':bool(engine.model.trained_updates.item()),
                'verifier_trained':bool(engine.model.verifier_updates.item()),
                'calibrated':bool(engine.model.calibrated.item())}
    @app.post('/register',dependencies=[Depends(authenticate)])
    def register(bundle:SchemaBundle):
        # Server policies on an existing registration cannot be replaced by this
        # schema-only endpoint. Live connections are registered server-side.
        if bundle.db_id in engine.registry: raise HTTPException(409,'Database already registered')
        return engine.register_schema(bundle)
    @app.post('/query',dependencies=[Depends(authenticate)])
    def query(request:Question):
        return engine.answer(**request.model_dump())
    return app
