"""Public engine entry point. All semantic inference is the canonical V2 implementation."""
from pathlib import Path
from pydantic import BaseModel,Field
from nl2sql.config import EngineConfig
from nl2sql.v2.runtime import V2Engine,create_v2_app


class QueryRequest(BaseModel):
    db_id:str
    question:str
    evidence:str=''
    execute:bool=False


class QueryResponse(BaseModel):
    db_id:str
    sql:str|None=None
    abstained:bool=True
    reason:str='ok'
    confidence:float|None=None
    confidence_calibrated:bool=False
    latency_ms:float=0.
    rows:list|None=None


class NL2SQLEngine(V2Engine):
    def __init__(self,cfg,artifacts_dir=None,device=None,**kwargs):
        if isinstance(cfg,EngineConfig):
            path=Path(artifacts_dir) if artifacts_dir else Path(cfg.training.output_dir)/'neural_v2/model'
            if not (path/'v2.json').is_file():
                candidate=path/'neural_v2/model'
                if (candidate/'v2.json').is_file():path=candidate
                else:raise FileNotFoundError(f'Trained V2 model not found: {path}. Run parser/verifier/calibration training first.')
            loaded=V2Engine.from_pretrained(path,device=device or cfg.training.device or 'cpu',
                beam_size=cfg.models.num_return_candidates,max_actions=cfg.models.max_actions,
                timeout_sec=cfg.models.decode_timeout_sec,max_schema_nodes=cfg.models.max_schema_nodes,
                max_candidates=cfg.models.max_candidates,max_question_tokens=cfg.models.max_question_tokens,**kwargs)
            super().__init__(loaded.model,loaded.tokenizer,beam_size=loaded.beam_size,max_actions=loaded.max_actions,
                timeout_sec=loaded.timeout_sec,artifact_cache=loaded.artifact_cache,model_revision=loaded.model_revision,
                max_schema_nodes=loaded.max_schema_nodes,max_candidates=loaded.max_candidates,max_question_tokens=loaded.max_question_tokens)
            self.cfg=cfg
        else:
            # from_pretrained also constructs this one implementation directly.
            super().__init__(cfg,artifacts_dir,**kwargs)
            self.cfg=None


def create_app(engine,api_token=None):
    return create_v2_app(engine,api_token)

__all__=['NL2SQLEngine','QueryRequest','QueryResponse','create_app']
