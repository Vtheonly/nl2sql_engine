"""Canonical V2 orchestration: acquisition, structural training, evaluation and HF sync."""
from __future__ import annotations
import json
from pathlib import Path
from nl2sql.config import EngineConfig,load_config,save_config
from nl2sql.artifacts.cache import ArtifactCache
from nl2sql.artifacts.store import HubStore,atomic_json,fingerprint,inventory,code_versions,digest
from nl2sql.datasets.acquire import acquire_all_datasets
from nl2sql.datasets.prepare import prepare_records,load_minidev_records
from nl2sql.v2.training import V2Trainer
from nl2sql.v2.runtime import V2Engine
from nl2sql.v2.evaluation import evaluate_records


class NL2SQLPipeline:
    """Single supported pipeline. It never selects the retired V1 classifier."""
    def __init__(self,cfg:EngineConfig,store=None):
        self.cfg=cfg;self.acq=None;self.caches={};self.records={};self.trainer=None
        self.train_records=[];self.val_records=[];self.test_records=[];self.minidev_records=[];self.compositional_records=[]
        cfg.hub.sync_state_dir=cfg.hub.sync_state_dir or Path(cfg.work_dir)/'hub-sync'
        self.store=store or (HubStore(cfg.hub).initialize() if cfg.hub.enabled else None)
        self.cache=ArtifactCache(Path(cfg.work_dir)/'cache',self.store,batch_size=16)
        self.run_dir=Path(cfg.training.output_dir);self.run_dir.mkdir(parents=True,exist_ok=True)
        save_config(cfg,self.run_dir/'config_snapshot.yaml')

    @classmethod
    def from_config_file(cls,path,overrides=None):
        return cls(load_config(path,overrides))

    def prepare_data(self):
        self.acq=acquire_all_datasets(self.cfg.data,artifact_cache=self.cache) if self.store and self.cfg.hub.persist_raw else acquire_all_datasets(self.cfg.data)
        self.train_records,self.val_records,self.test_records,self.caches=prepare_records(
            self.acq,Path(self.cfg.data.data_dir)/'schema_caches',
            val_ratio_by_db=self.cfg.data.val_ratio_by_db,seed=self.cfg.seed,
            max_distinct_per_col=self.cfg.data.max_distinct_values_per_col,
            artifact_cache=self.cache if self.cfg.hub.cache_enabled else None,
            shard_size=self.cfg.data.preprocessing_shard_size,
            max_samples_per_split=self.cfg.data.max_samples_per_split)
        self.minidev_records=load_minidev_records(self.acq,self.caches)
        cap=self.cfg.data.max_samples_per_split
        if cap:self.minidev_records=self.minidev_records[:cap]
        self.compositional_records=[]
        if self.cfg.data.use_compositional_data:
            from nl2sql.datasets.compositional import load_compositional_corpus
            supplemental,extra_caches=load_compositional_corpus(self.cfg.work_dir,self.cache)
            if set(self.caches)&set(extra_caches):raise ValueError('Supplemental database ID collision')
            self.caches.update(extra_caches)
            self.train_records.extend(supplemental['train']);self.val_records.extend(supplemental['val'])
            self.compositional_records=supplemental['test']
        self.records={name:getattr(self,name+'_records') for name in ('train','val','test','minidev','compositional')}
        self.trainer=V2Trainer(self.cfg,self.caches,cache=self.cache if self.cfg.hub.cache_enabled else None,store=self.store)
        folder=Path(self.cfg.work_dir)/'split_manifest'
        atomic_json(folder/'splits.json',{name:[r.id for r in records] for name,records in self.records.items()})
        if self.store:
            self.store.publish('datasets/splits',fingerprint({name:[r.id for r in records] for name,records in self.records.items()}),folder)
        self.cache.flush()
        return {**{name+'_examples':len(records) for name,records in self.records.items()},'cached_databases':len(self.caches),'architecture':'v2'}

    def status(self):
        rows=[{'stage':'architecture','status':'V2','detail':'Only the shared-encoder compositional implementation is supported'},
              {'stage':'storage','status':'Connected' if self.store else 'Local only','detail':self.store.repo_id if self.store else str(self.cfg.work_dir)}]
        for component in ('parser','verifier','calibration'):
            marker=self.run_dir/'neural_v2'/f'completed-{component}.json'
            rows.append({'stage':component,'status':'Completed' if marker.exists() else 'Pending','detail':'Compatibility checked before resume'})
        rows.append({'stage':'uploads','status':'Pending' if self.cache.pending else 'Synchronized','detail':str(len(self.cache.pending))})
        return rows

    def train(self,stage=None):
        if not self.records:self.prepare_data()
        return self.trainer.train(self.train_records,self.val_records,stage or self.cfg.training.stage)

    def evaluate(self,split='test',use_oracle_evidence=False,max_samples=None):
        if not self.records:self.prepare_data()
        if split not in self.records:raise ValueError('Unknown evaluation split')
        path=self.run_dir/'neural_v2/model'
        engine=V2Engine.from_pretrained(path,device=self.cfg.training.device or 'cpu',artifact_cache=self.cache,
            beam_size=self.cfg.models.num_return_candidates,max_actions=self.cfg.models.max_actions,timeout_sec=self.cfg.models.decode_timeout_sec,
            max_schema_nodes=self.cfg.models.max_schema_nodes,max_candidates=self.cfg.models.max_candidates,max_question_tokens=self.cfg.models.max_question_tokens)
        records=self.records[split][:max_samples]
        for db in {r.db_id for r in records}:
            bundle=self.caches[db][0]
            values=self.caches[db][1]
            engine.register_schema(bundle,next(r.db_path for r in records if r.db_id==db),value_index=values)
        label=f'{split}_{"with_evidence" if use_oracle_evidence else "no_evidence"}'
        db_contents={r.db_id:digest(r.db_path) for r in records}
        key=fingerprint(label,inventory(path),[r.model_dump(mode='json',exclude={'db_path'}) for r in records],
                        db_contents,code_versions('v2/runtime.py','v2/evaluation.py'))
        folder=self.run_dir/'neural_v2/evaluation'/label/key
        if self.store and not (folder/'progress.json').exists():self.store.restore('evaluation/neural-v2',key,folder)
        progress=json.loads((folder/'progress.json').read_text()) if (folder/'progress.json').exists() else {}
        def predict(record):
            if record.id not in progress:
                progress[record.id]=engine.answer(record.db_id,record.question,record.evidence if use_oracle_evidence else '')
                atomic_json(folder/'progress.json',progress)
            return progress[record.id]
        metrics,predictions=evaluate_records(records,predict,label)
        atomic_json(folder/'metrics.json',metrics.model_dump());atomic_json(folder/'predictions.json',predictions)
        if self.store:self.store.publish('evaluation/neural-v2',key,folder)
        return metrics

    def infer(self,schema_path,question):
        from nl2sql.db.introspect import SchemaBundle
        engine=V2Engine.from_pretrained(self.run_dir/'neural_v2/model',device=self.cfg.training.device or 'cpu')
        bundle=SchemaBundle.load(schema_path);engine.register_schema(bundle)
        return engine.answer(bundle.db_id,question)

    def push_artifacts(self):
        self.cache.flush()
        if not self.store:return None
        if self.trainer and self.trainer.key:self.trainer.sync()
        else:
            folder=self.run_dir/'neural_v2';identity=folder/'compatibility.json'
            if identity.exists():self.store.publish('training/neural-v2',json.loads(identity.read_text())['key'],folder)
        logs=self.run_dir/'logs'
        if logs.exists():self.store.publish('logs',fingerprint(self.cfg.hub.run_name),logs)
        prefix='datasets/' if self.store.repo_type=='dataset' else ''
        return f'https://huggingface.co/{prefix}{self.store.repo_id}'
