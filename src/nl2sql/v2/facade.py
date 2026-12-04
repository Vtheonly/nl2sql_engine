"""Notebook/CLI adapter reusing existing acquisition and compatible V1 caches."""
import json
from pathlib import Path
from nl2sql.v2.data import recover_records
from nl2sql.v2.training import V2Trainer
from nl2sql.v2.runtime import V2Engine
from nl2sql.v2.evaluation import evaluate_records
from nl2sql.artifacts.store import atomic_json,fingerprint,inventory,code_versions


class V2Pipeline:
    def __init__(self,pipeline,settings=None):
        self.base=pipeline;self.cfg=pipeline.cfg;self.settings=settings or {}
        self.records={};self.trainer=None

    def status(self):
        return self.base.status()+[{'stage':'neural_v2','status':'Opt-in',
            'detail':'Separate structural parser, verifier and calibration artifacts; no V1 fallback'}]

    def prepare_data(self):
        summary=self.base.prepare_data()
        self.records=recover_records(self.base)
        self.records['minidev']=self.base.minidev_records
        summary.update({f'v2_{k}_examples':len(v) for k,v in self.records.items()})
        self.trainer=V2Trainer(self.cfg,self.base.caches,cache=self.base.cache,store=self.base.store)
        return summary

    def train(self,stage=None):
        if not self.records:self.prepare_data()
        return self.trainer.train(self.records['train'],self.records['val'],stage or self.settings.get('components','parser'))

    def evaluate(self,split='test',use_oracle_evidence=False,max_samples=None):
        if not self.records:self.prepare_data()
        path=Path(self.cfg.training.output_dir)/'neural_v2/model'
        engine=V2Engine.from_pretrained(path,device=self.cfg.training.device or 'cpu',artifact_cache=self.base.cache)
        records=self.records[split][:max_samples]
        for db in {r.db_id for r in records}:
            bundle=self.base.caches[db][0]
            engine.register_schema(bundle,next(r.db_path for r in records if r.db_id==db))
        label=f'{split}_{"with_evidence" if use_oracle_evidence else "no_evidence"}'
        folder=Path(self.cfg.training.output_dir)/'neural_v2/evaluation'/label
        key=fingerprint(label,inventory(path),[r.model_dump(mode='json',exclude={'db_path'}) for r in records],
                        code_versions('v2/runtime.py','v2/evaluation.py'))
        # Distinct evaluation keys prevent stale predictions after model changes.
        folder=folder/key
        if self.base.store and not (folder/'progress.json').exists():
            self.base.store.restore('evaluation/neural-v2',key,folder)
        progress=json.loads((folder/'progress.json').read_text()) if (folder/'progress.json').exists() else {}
        def predict(record):
            if record.id not in progress:
                progress[record.id]=engine.answer(record.db_id,record.question,record.evidence if use_oracle_evidence else '')
                atomic_json(folder/'progress.json',progress)
            return progress[record.id]
        metrics,predictions=evaluate_records(records,predict,label)
        atomic_json(folder/'metrics.json',metrics.model_dump())
        atomic_json(folder/'predictions.json',predictions)
        if self.base.store:self.base.store.publish('evaluation/neural-v2',key,folder)
        return metrics

    def infer(self,schema_path,question):
        from nl2sql.db.introspect import SchemaBundle
        engine=V2Engine.from_pretrained(Path(self.cfg.training.output_dir)/'neural_v2/model',device=self.cfg.training.device or 'cpu')
        bundle=SchemaBundle.load(schema_path);engine.register_schema(bundle)
        return engine.answer(bundle.db_id,question)

    def push_artifacts(self):
        self.base.cache.flush()
        if self.trainer and self.trainer.key:self.trainer.sync()
        return self.base.push_artifacts()
