"""V2 training uses the existing resumable optimizer loop in a separate run.

No V1 optimizer is loaded into the new decoder. Only compatible encoder tensors
may be transferred explicitly. Each checkpoint includes V2 compatibility identity.
"""
from __future__ import annotations
import json
import math
import shutil
import tempfile
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
import sqlglot
from sqlglot import exp
from nl2sql.utils.hf_compat import load_tokenizer
from nl2sql.artifacts.store import atomic_json,fingerprint,inventory,code_versions,dependency_versions
from nl2sql.models.encoder import load_backbone,load_legacy_encoder
from nl2sql.training.loop import TrainingLoop
from nl2sql.v2.model import NeuralParser
from nl2sql.v2.data import prepare_targets
from nl2sql.v2.ir import QueryIR
from nl2sql.v2.grammar import targets
from nl2sql.v2.calibration import calibrate
from nl2sql.v2.runtime import bounded_execute
from nl2sql.evaluation.evaluator import results_equivalent
from nl2sql.utils.logging import get_logger
from nl2sql.utils.repro import set_seed

logger=get_logger(__name__)


def _batch(batch): return batch


def candidate_mutations(sql,bundle):
    tree=sqlglot.parse_one(sql,read=bundle.dialect)
    # Mutations only create verifier counterexamples. Execution equivalence,
    # rather than the mutation itself, decides each supervised label.
    for node in tree.walk():
        if isinstance(node,exp.Column) and not node.is_star:
            for table in bundle.tables:
                for column in table.columns:
                    if column.name.casefold()==node.name.casefold():continue
                    copy_tree=tree.copy()
                    index=next(i for i,n in enumerate(tree.walk()) if n is node)
                    list(copy_tree.walk())[index].set('this',exp.to_identifier(column.name,quoted=True))
                    yield copy_tree.sql(dialect=bundle.dialect)
        if isinstance(node,exp.Select):
            filtered=tree.copy()
            index=next(i for i,n in enumerate(tree.walk()) if n is node)
            select=list(filtered.walk())[index]
            predicate=exp.EQ(this=exp.Literal.number(0),expression=exp.Literal.number(1))
            where=select.args.get('where')
            select.set('where',exp.Where(this=exp.And(this=where.this.copy(),expression=predicate) if where else predicate))
            yield filtered.sql(dialect=bundle.dialect)
    for node in tree.walk():
        replacements=[]
        if isinstance(node,exp.GT): replacements=[exp.LT(this=node.this.copy(),expression=node.expression.copy())]
        elif isinstance(node,exp.LT): replacements=[exp.GT(this=node.this.copy(),expression=node.expression.copy())]
        elif isinstance(node,exp.Sum): replacements=[exp.Avg(this=node.this.copy())]
        elif isinstance(node,exp.Max): replacements=[exp.Min(this=node.this.copy())]
        elif isinstance(node,exp.Count):replacements=[exp.Max(this=exp.Literal.number(1))]
        elif isinstance(node,exp.Ordered):
            changed=node.copy();changed.set('desc',not bool(node.args.get('desc')));replacements=[changed]
        elif isinstance(node,exp.Literal) and not node.is_string:
            replacements=[exp.Literal.number('0' if node.this!='0' else '1')]
        for replacement in replacements:
            copy_tree=tree.copy()
            original_nodes=list(tree.walk());index=next(i for i,n in enumerate(original_nodes) if n is node)
            list(copy_tree.walk())[index].replace(replacement)
            yield copy_tree.sql(dialect=bundle.dialect)


class V2Trainer:
    def __init__(self,cfg,caches,tokenizer=None,model=None,cache=None,store=None):
        self.cfg=cfg.model_copy(deep=True)
        # The caller must supply a distinct V2 output directory, not V1 run files.
        self.cfg.training.output_dir=Path(cfg.training.output_dir)/'neural_v2'
        self.root=self.cfg.training.output_dir;self.root.mkdir(parents=True,exist_ok=True)
        self.caches,self.cache,self.store=caches,cache,store
        self.model=model
        self.tokenizer=tokenizer
        self.last_losses={}
        self.key=None

    def initialize(self):
        if not self.cfg.training.resume_from and (self.root/'model/v2.json').exists():
            raise ValueError('Resume is disabled but this run contains V2 weights; choose a new run name to preserve them')
        if self.model is None:
            set_seed(self.cfg.seed)
            if (self.root/'model/v2.json').exists():
                self.model=NeuralParser.from_pretrained(self.root/'model',allow_grammar_migration=True)
                self.loaded_existing_model=True
                self.tokenizer=load_tokenizer(str(self.root/'model/tokenizer'))
            else:
                v1_linker=Path(self.cfg.training.output_dir).parent/'artifacts/linker'
                if (v1_linker/'linker_weights.pt').exists():
                    encoder,tokenizer=load_legacy_encoder(v1_linker)
                    self.model=NeuralParser(encoder,hidden=self.cfg.models.hidden_size,heads=self.cfg.models.attention_heads,dropout=self.cfg.models.dropout,attention_chunk_size=self.cfg.models.attention_chunk_size)
                    self.tokenizer=tokenizer
                    atomic_json(self.root/'encoder-transfer.json',{'source':'compatible_v1_linker','parameters':sum(p.numel() for p in encoder.parameters()),'optimizer_transferred':False})
                else:
                    source=self.cfg.models.encoder_model_id
                    self.model=NeuralParser(load_backbone(source),hidden=self.cfg.models.hidden_size,heads=self.cfg.models.attention_heads,dropout=self.cfg.models.dropout,attention_chunk_size=self.cfg.models.attention_chunk_size)
                    self.tokenizer=load_tokenizer(source,use_fast=True,config=self.model.encoder.config)
        origin=self.root/'encoder-origin.json'
        if origin.exists():
            self.encoder_origin=json.loads(origin.read_text())
        else:
            checksum=hashlib.sha256()
            for name,tensor in self.model.encoder.state_dict().items():
                checksum.update(name.encode());checksum.update(str((tensor.dtype,tuple(tensor.shape))).encode())
                checksum.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            self.encoder_origin={'sha256':checksum.hexdigest(),
                'source':'existing V2 weights' if getattr(self,'loaded_existing_model',False) else 'verified loaded encoder tensors'}
            atomic_json(origin,self.encoder_origin)
        if not self.tokenizer.is_fast:
            raise ValueError('V2 value-span alignment requires a fast tokenizer')
        device=self.cfg.training.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        if self.cfg.training.gradient_checkpointing:
            self.model.encoder.gradient_checkpointing_enable()
        report=self.model.parameter_report()
        if report['unique']>=1_000_000_000: raise ValueError('V2 parameter budget exceeded')
        atomic_json(self.root/'parameters.json',report)
        return report

    def _memory(self,sample):
        return self.model.encode(sample['question'],sample['bundle'],sample['candidates'],sample['graph'],self.tokenizer,max_nodes=self.cfg.models.max_schema_nodes,max_candidates=self.cfg.models.max_candidates,max_question_tokens=self.cfg.models.max_question_tokens)

    def _compatibility(self,train_records,val_records):
        encoder_config=self.model.encoder.config.to_dict()
        encoder_config.pop('_name_or_path',None)
        training=self.cfg.training.model_dump(mode='json',exclude={
            'epochs','output_dir','stage','resume_from','log_every_steps','num_workers',
            'keep_last_k_checkpoints','save_every_steps','device'})
        key=fingerprint([r.model_dump(mode='json',exclude={'db_path'}) for r in train_records+val_records],
                        {db:b.model_dump(mode='json') for db,(b,_) in self.caches.items()},
                        encoder_config,self.encoder_origin,self.model.hidden,self.model.heads,self.model.dropout,training,self.cfg.seed,
                        self.tokenizer.backend_tokenizer.to_str(),
                        code_versions('v2/model.py','v2/grammar.py','v2/ir.py','v2/graph.py','v2/attention.py',
                                      'v2/data.py','v2/training.py','training/loop.py','models/encoder.py'),
                        {'optimizer_format':2,'parser_objective':1},dependency_versions())
        identity=self.root/'compatibility.json'
        if identity.exists() and json.loads(identity.read_text())['key']!=key:
            if not getattr(self.model,'migration_info',None):
                if not getattr(self,'loaded_existing_model',False):
                    raise ValueError('Incompatible V2 run; choose a new run name. Existing checkpoints are preserved.')
                self.model.migration_info={'reason':'compatible V2 weights with changed training/data/component fingerprint',
                    'weights_copied':'all validated tensors','optimizer_compatible':False}
                self.model.verifier_updates.zero_();self.model.calibrated.fill_(False);self.model.threshold.fill_(1.)
            old=json.loads(identity.read_text())['key']
            archive=self.root/'superseded'/f'grammar-{old}'
            archive.mkdir(parents=True,exist_ok=False)
            shutil.copytree(self.root/'model',archive/'model')
            for path in list(self.root.glob('completed-*.json'))+[identity,self.root/'checkpoints',self.root/'calibration.json']:
                if path.exists():shutil.move(str(path),str(archive/path.name))
            atomic_json(self.root/'migration.json',{**self.model.migration_info,'previous_key':old,'new_key':key,'archive':archive.name})
            logger.info('Transferred compatible V2 weights; old optimizer states archived for grammar migration')
        atomic_json(identity,{'key':key,'v1_optimizer_compatible':False})
        self.key=key
        return key

    def sync(self):
        if self.store and self.key:
            self.store.publish('training/neural-v2',self.key,self.root)

    def restore(self):
        if not self.store or not self.cfg.training.resume_from:return
        def progress(root):
            result=[]
            for stage in ('v2_parser','v2_verifier'):
                metas=[]
                for path in (root/'checkpoints'/stage).glob('step_*/meta.json'):
                    try:metas.append(json.loads(path.read_text()).get('global_step',0))
                    except (ValueError,OSError):pass
                result.append(max(metas,default=0))
            result.append(int((root/'calibration.json').is_file()))
            return result
        with tempfile.TemporaryDirectory() as tmp:
            remote=Path(tmp)/'state'
            if not self.store.restore('training/neural-v2',self.key,remote):return
            local_rank,remote_rank=progress(self.root),progress(remote)
            if any(a>b for a,b in zip(local_rank,remote_rank)):
                logger.info('Preserved newer local V2 state: local=%s remote=%s',local_rank,remote_rank)
                return
            if remote_rank!=local_rank or not (self.root/'model/v2.json').exists():
                if json.loads((remote/'compatibility.json').read_text())['key']!=self.key:
                    raise ValueError('Remote V2 compatibility mismatch')
                shutil.copytree(remote,self.root,dirs_exist_ok=True)
                if (self.root/'model/v2.json').exists():
                    self.model=NeuralParser.from_pretrained(self.root/'model').to(self.model.device)
                    self.tokenizer=load_tokenizer(str(self.root/'model/tokenizer'))

    def train(self,train_records,val_records,stage='parser'):
        if set(r.db_id for r in train_records)&set(r.db_id for r in val_records):
            raise ValueError('V2 train and validation databases overlap')
        if stage=='prepare':
            train,train_report=prepare_targets(train_records,self.caches,self.cache,max_actions=self.cfg.models.max_actions,max_candidates=self.cfg.models.max_candidates,max_schema_nodes=self.cfg.models.max_schema_nodes)
            val,val_report=prepare_targets(val_records,self.caches,self.cache,max_actions=self.cfg.models.max_actions,max_candidates=self.cfg.models.max_candidates,max_schema_nodes=self.cfg.models.max_schema_nodes)
            atomic_json(self.root/'coverage.json',{'train':train_report,'val':val_report})
            if self.cache:self.cache.flush()
            return {'coverage':{'train':train_report,'val':val_report}}
        self.initialize();self._compatibility(train_records,val_records);self.restore()
        train,train_report=prepare_targets(train_records,self.caches,self.cache,max_actions=self.cfg.models.max_actions,max_candidates=self.cfg.models.max_candidates,max_schema_nodes=self.cfg.models.max_schema_nodes)
        val,val_report=prepare_targets(val_records,self.caches,self.cache,max_actions=self.cfg.models.max_actions,max_candidates=self.cfg.models.max_candidates,max_schema_nodes=self.cfg.models.max_schema_nodes)
        atomic_json(self.root/'coverage.json',{'train':train_report,'val':val_report})
        if self.cache:self.cache.flush()
        if stage=='prepare':self.sync();return {'coverage':{'train':train_report,'val':val_report}}
        trainer=TrainingLoop(self.cfg)
        trainer.ckpt_mgr.on_save=lambda stage,path:self.sync()
        stages=['parser','verifier','calibration'] if stage=='all' else [stage]
        result={}
        for component in stages:
            marker=self.root/f'completed-{component}.json'
            if marker.exists() and self.cfg.training.resume_from:
                saved=json.loads(marker.read_text())
                if saved.get('key')==self.key and saved.get('epochs')==self.cfg.training.epochs:
                    result[component]=saved['result']
                    logger.info('Reused completed V2 component: %s',component)
                    continue
            if component=='parser':
                for p in self.model.parameters():p.requires_grad_(True)
                # These heads have their own stages and must not receive optimizer
                # decay pretending they were trained by structural supervision.
                for module in (self.model.verifier,self.model.confidence):
                    for p in module.parameters():p.requires_grad_(False)
                def forward(model,batch,device):
                    samples=batch if isinstance(batch,list) else [batch]
                    losses=[]
                    for sample in samples:
                        out=model.teacher(self._memory(sample),sample['actions'],sample['pointers'],sample['candidates'],sample['link_labels'])
                        self.last_losses={k:float(v.detach()) for k,v in out['losses'].items()}
                        logger.info('V2 losses id=%s %s action_accuracy=%.4f',sample['record'].id,self.last_losses,out['action_accuracy'])
                        losses.append(out['loss'])
                    if model.training:model.trained_updates.add_(len(samples))
                    return torch.stack(losses).mean()
                generator=torch.Generator().manual_seed(self.cfg.seed)
                result['parser']=trainer._run_generic_loop('v2_parser',self.model,
                    DataLoader(train,batch_size=self.cfg.training.batch_size,shuffle=True,generator=generator,collate_fn=_batch),
                    DataLoader(val,batch_size=self.cfg.training.batch_size,collate_fn=_batch) if val else None,
                    forward,lambda m,p:m.save_pretrained(p,self.tokenizer))
                self.model.verifier_updates.zero_();self.model.calibrated.fill_(False)
                (self.root/'completed-verifier.json').unlink(missing_ok=True)
                (self.root/'completed-calibration.json').unlink(missing_ok=True)
                (self.root/'calibration.json').unlink(missing_ok=True)
                # Verifier optimizer checkpoints include the shared encoder. A
                # parser extension must not restore an older encoder through them.
                old=self.root/'checkpoints/v2_verifier'
                if old.exists():
                    archive=self.root/'superseded'/f'verifier-after-parser-{int(self.model.trained_updates)}'
                    archive.parent.mkdir(parents=True,exist_ok=True)
                    if archive.exists():
                        raise ValueError('Verifier checkpoint archive already exists; preserve both runs separately')
                    shutil.move(str(old),str(archive))
            elif component=='verifier':
                samples=self.verifier_samples(train)
                validation=self.verifier_samples(val)
                atomic_json(self.root/'verifier-data.json',{'train':len(samples),'val':len(validation),'train_positive':sum(x['label'] for x in samples)})
                for p in self.model.parameters():p.requires_grad_(False)
                for module in (self.model.verifier,self.model.confidence):
                    for p in module.parameters():p.requires_grad_(True)
                def forward(model,batch,device):
                    items=batch if isinstance(batch,list) else [batch]
                    losses=[];model.eval()
                    for item in items:
                        with torch.no_grad():
                            memory=self._memory(item['sample'])
                            out=model.teacher(memory,item['actions'],item['pointers'],item['sample']['candidates'])
                        logit,confidence=model.verification_logit(memory,out['state'],item['evidence'],item['parser_score'])
                        label=logit.new_tensor(item['label'])
                        losses.append(nn.functional.binary_cross_entropy_with_logits(logit,label)+nn.functional.binary_cross_entropy_with_logits(confidence,label))
                    if torch.is_grad_enabled():model.verifier_updates.add_(len(items))
                    return torch.stack(losses).mean()
                result['verifier']=trainer._run_generic_loop('v2_verifier',self.model,
                    DataLoader(samples,batch_size=self.cfg.training.batch_size,shuffle=True,generator=torch.Generator().manual_seed(self.cfg.seed),collate_fn=_batch),
                    DataLoader(validation,batch_size=self.cfg.training.batch_size,collate_fn=_batch) if validation else None,
                    forward,lambda m,p:m.save_pretrained(p,self.tokenizer))
            elif component=='calibration':
                samples=self.verifier_samples(val)
                logits,labels=[],[]
                self.model.eval()
                with torch.no_grad():
                    for item in samples:
                        memory=self._memory(item['sample'])
                        out=self.model.teacher(memory,item['actions'],item['pointers'],item['sample']['candidates'])
                        _,confidence=self.model.verification_logit(memory,out['state'],item['evidence'],item['parser_score'])
                        logits.append(float(confidence));labels.append(item['label'])
                result['calibration']=calibrate(self.model,logits,labels,target_accuracy=self.cfg.models.calibration_target_accuracy,min_answers=self.cfg.models.calibration_min_answers)
                atomic_json(self.root/'calibration.json',result['calibration'])
            else:raise ValueError('Unknown V2 component')
            self.model.save_pretrained(self.root/'model',self.tokenizer)
            atomic_json(marker,{'key':self.key,'epochs':self.cfg.training.epochs,'result':result[component]})
            self.sync()
        return result

    def verifier_samples(self,samples):
        result=[]
        self.model.eval()
        for sample in samples:
            record=sample['record'];bundle=sample['bundle']
            ok,gold,_,_=bounded_execute(record.db_path,record.sql)
            if not ok:continue
            with torch.no_grad():
                memory=self._memory(sample)
                # Train against the decoder's actual executable mistakes as well as
                # controlled semantic mutations. Never use execution success as label.
                generated=self.model.decode(memory,sample['candidates'],bundle,beam_size=2,max_actions=min(self.cfg.models.max_actions,2*len(sample["actions"])+32),timeout_sec=2.) if self.model.trained_updates.item() else []
            canonical_gold=QueryIR.from_dict(sample['ir']).compile(bundle)
            candidates=[canonical_gold]+[c['sql'] for c in generated]+list(candidate_mutations(canonical_gold,bundle))
            for sql in dict.fromkeys(candidates):
                try:
                    ir=QueryIR.from_sql(sql,bundle);actions,pointers=targets(ir,sample['candidates'],bundle)
                    ok,rows,_,reason=bounded_execute(record.db_path,sql)
                    label=float(ok and results_equivalent(record.sql,gold,rows))
                    if not ok:continue
                    with torch.no_grad():
                        out=self.model.teacher(memory,actions,pointers,sample['candidates'])
                        parser_score=float(out['parser_score'])
                    result.append({'sample':sample,'actions':actions,'pointers':pointers,'label':label,
                                   'evidence':[1.,math.log1p(len(rows)),0.],'parser_score':parser_score})
                except (ValueError,RuntimeError):continue
        return result
