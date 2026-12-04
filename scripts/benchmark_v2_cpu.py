"""Train V1 with the same small encoder and evaluate identical retained records.

This is a pipeline smoke comparison; a tiny one-epoch run is not a quality study.
Existing V1/Colab run artifacts remain unchanged.
"""
import argparse
import json
from pathlib import Path
from nl2sql.config import load_config
from nl2sql.pipeline import NL2SQLPipeline
from nl2sql.v2.data import recover_records
from nl2sql.engine import NL2SQLEngine
from nl2sql.v2.evaluation import evaluate_records
from nl2sql.artifacts.store import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    args=p.parse_args();cfg=load_config(args.config)
    cfg.training.output_dir=Path(cfg.work_dir)/'runs/v1_cpu_equal_sample'
    cfg.models.embedder_model_id=cfg.models.linker_model_id
    cfg.models.verifier_model_id=cfg.models.linker_model_id
    cfg.training.stage='all';cfg.hub.enabled=False
    pipeline=NL2SQLPipeline(cfg);pipeline.prepare_data()
    print(json.dumps(pipeline.train(),indent=2),flush=True)
    records=recover_records(pipeline)
    engine=NL2SQLEngine(cfg,Path(cfg.training.output_dir)/'artifacts',device='cpu')
    results={}
    for split in ('val','test'):
        sample=records[split]
        for db in {r.db_id for r in sample}:
            bundle,values=pipeline.caches[db]
            engine.db_registry[db]=(bundle,values,next(r.db_path for r in sample if r.db_id==db))
        def predict(record):return engine.answer(record.db_id,record.question,default_limit=None).model_dump()
        metric,predictions=evaluate_records(sample,predict,f'v1_{split}')
        atomic_json(Path(cfg.training.output_dir)/f'{split}-predictions.json',predictions)
        results[split]=metric.model_dump()
    atomic_json(Path(cfg.training.output_dir)/'comparison-baseline.json',results)
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
