"""Shared-encoder graph/cross-attention parser with a structural action decoder.

There is no SQL text tokenizer, language model head, or whole-query catalog.
"""
from __future__ import annotations
import copy
import json
import math
import time
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel
from nl2sql.v2.grammar import ACTION_NAMES, ACTION_ID, GrammarState
from nl2sql.v2.graph import RelationGraph, RELATIONS
from nl2sql.v2.attention import block_attention
from nl2sql.v2.ir import IRValidationError
from nl2sql.v2.grammar import dynamic_candidates
from nl2sql.db.introspect import SchemaBundle
from nl2sql.v2 import IR_VERSION, GRAMMAR_VERSION


class NeuralParser(nn.Module):
    def __init__(self, encoder, hidden=128, heads=4, dropout=0.1,attention_chunk_size=64):
        super().__init__()
        if hidden % heads:
            raise ValueError('Hidden dimension must be divisible by attention heads')
        self.encoder=encoder
        self.hidden,self.heads,self.dropout=hidden,heads,dropout
        self.attention_chunk_size=attention_chunk_size
        self.projection=nn.Linear(encoder.config.hidden_size,hidden)
        self.graph=RelationGraph(hidden)
        self.relation_bias=nn.Embedding(len(RELATIONS),heads)
        self.schema_attention=nn.MultiheadAttention(hidden,heads,dropout=dropout,batch_first=True)
        self.q_to_s=nn.MultiheadAttention(hidden,heads,dropout=dropout,batch_first=True)
        self.s_to_q=nn.MultiheadAttention(hidden,heads,dropout=dropout,batch_first=True)
        self.fusion=nn.Linear(hidden*3,hidden)
        self.fusion_norm=nn.LayerNorm(hidden)
        self.retrieval=nn.Sequential(nn.Linear(hidden*3+2,hidden),nn.GELU(),nn.Linear(hidden,1))
        self.actions=nn.Embedding(len(ACTION_NAMES),hidden)
        # Grammar attributes and alpha-renamed scope symbols are finite SQL
        # symbols. Physical table/column names never enter this vocabulary.
        constants=dynamic_candidates('',SchemaBundle(db_id='symbols',dialect='sqlite',ddl_hash='',tables=[]))
        self.terminal_keys=[(c.kind,str(c.value)) for c in constants]
        self.terminal_symbols=nn.Embedding(len(constants),hidden)
        self.decoder=nn.GRUCell(hidden*4,hidden)
        self.decoder_q=nn.MultiheadAttention(hidden,heads,batch_first=True)
        self.decoder_s=nn.MultiheadAttention(hidden,heads,batch_first=True)
        self.decoder_tree=nn.MultiheadAttention(hidden,heads,batch_first=True)
        self.production=nn.Linear(hidden,len(ACTION_NAMES))
        self.pointer=nn.Linear(hidden,hidden,bias=False)
        self.span_start=nn.Linear(hidden,1)
        self.span_end=nn.Linear(hidden,1)
        self.verifier=nn.Sequential(nn.Linear(hidden*2+4,hidden),nn.GELU(),nn.Linear(hidden,1))
        self.confidence=nn.Linear(3,1)
        self.register_buffer('trained_updates',torch.zeros((),dtype=torch.long))
        self.register_buffer('verifier_updates',torch.zeros((),dtype=torch.long))
        self.register_buffer('temperature',torch.ones(()))
        self.register_buffer('calibrated',torch.tensor(False))
        self.register_buffer('threshold',torch.tensor(1.))

    @property
    def device(self):
        return next(self.parameters()).device

    def encode_ids(self,inputs):
        inputs={k:v.to(self.device) for k,v in inputs.items() if k in ('input_ids','attention_mask','token_type_ids')}
        if getattr(self.encoder.config,'model_type','') == 'modernbert':
            inputs.pop('token_type_ids',None)
        output=self.encoder(**inputs).last_hidden_state
        return self.projection(output)

    def _texts(self,texts,tokenizer,chunk_size=32,max_length=96):
        pooled=[]
        for i in range(0,len(texts),chunk_size):
            data=tokenizer(texts[i:i+chunk_size],padding=True,truncation=True,
                           max_length=max_length,return_tensors='pt')
            h=self.encode_ids(data)
            mask=data['attention_mask'].to(self.device)
            pooled.append((h*mask[:,:,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None])
        return torch.cat(pooled)

    def encode_schema(self,graph,tokenizer):
        raw=self._texts(graph.texts,tokenizer)
        g=self.graph(raw,graph)
        relations=self.relation_bias(graph.types.to(self.device))*graph.confidence.to(self.device)[:,None]
        s=block_attention(self.schema_attention,g[None],g[None],g[None],
                          self.attention_chunk_size,(graph.edges,relations))
        return {'raw':raw,'g':g,'s':s}

    def encode(self,question,bundle,candidates,graph,tokenizer,max_nodes=16384,max_candidates=65536,max_question_tokens=512,schema_memory=None):
        if not graph.texts or len(graph.texts)>max_nodes or len(candidates)>max_candidates:
            raise IRValidationError('Explicit schema/candidate resource bound exceeded')
        data=tokenizer(question,return_tensors='pt',return_offsets_mapping=True,truncation=False)
        offsets=data.pop('offset_mapping')[0].tolist()
        if data['input_ids'].size(1)>max_question_tokens:
            raise IRValidationError('Question token resource bound exceeded')
        q=self.encode_ids(data)
        encoded=schema_memory if schema_memory is not None else self.encode_schema(graph,tokenizer)
        raw,g,s=encoded['raw'],encoded['g'],encoded['s']
        qc=block_attention(self.q_to_s,q,s,s,self.attention_chunk_size)
        sc=block_attention(self.s_to_q,s,q,q,self.attention_chunk_size)
        gate=torch.sigmoid(self.fusion(torch.cat([raw[None],s,sc],-1)))
        fused=self.fusion_norm(gate*sc+(1-gate)*g[None])
        q=q+qc
        qmean=q.mean(1)
        dense=F.cosine_similarity(qmean,raw,dim=-1)
        # Lexical overlap is only a feature; the final ranking is trainable.
        tokens=set(question.casefold().split())
        lexical=raw.new_tensor([len(tokens & set(t.casefold().split()))/max(1,len(tokens)) for t in graph.texts])
        scores=self.retrieval(torch.cat([qmean.expand_as(raw),fused[0],raw,dense[:,None],lexical[:,None]],-1)).squeeze(-1)
        # Learned retrieval influences decoder memory without discarding nodes.
        fused=fused*(1+torch.sigmoid(scores)[None,:,None])
        start=self.span_start(q).squeeze(-1)
        end=self.span_end(q).squeeze(-1)
        symbol_map={key:i for i,key in enumerate(self.terminal_keys)}
        other=[i for i,c in enumerate(candidates) if c.node<0 and c.span is None
               and (c.kind,str(c.value)) not in symbol_map]
        extra=self._texts([candidates[i].text for i in other],tokenizer) if other else None
        extra_map={i:extra[j] for j,i in enumerate(other)}
        embeddings=[]; span_tokens={}
        for i,c in enumerate(candidates):
            if c.node>=0:
                embeddings.append(fused[0,c.node])
            elif c.span is not None:
                selected=[j for j,(a,b) in enumerate(offsets) if b>a and b>c.span[0] and a<c.span[1]]
                if not selected:
                    raise IRValidationError('Ungrounded token span')
                span_tokens[i]=(selected[0],selected[-1])
                embeddings.append(q[0,selected].mean(0))
            elif (c.kind,str(c.value)) in symbol_map:
                embeddings.append(self.terminal_symbols.weight[symbol_map[(c.kind,str(c.value))]])
            else:
                embeddings.append(extra_map[i])
        return {'q':q,'s':fused,'c':torch.stack(embeddings), 'retrieval':scores,
                'dense':dense,'start':start,'end':end,'span_tokens':span_tokens,'bundle':bundle}

    def step(self,memory,previous,previous_pointer,state,history):
        prev=self.actions(torch.tensor(previous,device=self.device))[None]
        if previous_pointer>=0:
            prev=prev+memory['c'][previous_pointer][None]
        query=state[:,None]
        q=self.decoder_q(query,memory['q'],memory['q'],need_weights=False)[0][:,0]
        s=self.decoder_s(query,memory['s'],memory['s'],need_weights=False)[0][:,0]
        tree=self.decoder_tree(query,history,history,need_weights=False)[0][:,0]
        state=self.decoder(torch.cat([prev,q,s,tree],-1),state)
        return self.production(state)[0], (self.pointer(state)@memory['c'].T)[0]/math.sqrt(self.hidden),state

    def teacher(self,memory,actions,pointers,candidates,link_labels=None):
        state=memory['q'].mean(1)
        history=state[:,None]
        grammar=GrammarState(max_actions=max(2048,len(actions)+1),bundle=memory.get('bundle'))
        previous=ACTION_ID['BOS']; previous_pointer=-100
        action_losses=[]; pointer_losses=[]; span_losses=[]
        correct=0
        for action,pointer in zip(actions,pointers):
            logits,ptr,state=self.step(memory,previous,previous_pointer,state,history)
            mask=torch.ones_like(logits,dtype=torch.bool)
            mask[grammar.legal()]=False
            logits=logits.masked_fill(mask,float('-inf'))
            action_losses.append(F.cross_entropy(logits[None],torch.tensor([action],device=self.device)))
            correct+=int(logits.argmax().item()==action)
            if pointer>=0:
                valid=torch.zeros(len(candidates),dtype=torch.bool,device=self.device)
                valid[grammar.terminal_indices(action,candidates)]=True
                pointer_losses.append(F.cross_entropy(ptr.masked_fill(~valid,float('-inf'))[None],torch.tensor([pointer],device=self.device)))
                if pointer in memory['span_tokens']:
                    a,b=memory['span_tokens'][pointer]
                    span_losses.extend([F.cross_entropy(memory['start'],torch.tensor([a],device=self.device)),
                                        F.cross_entropy(memory['end'],torch.tensor([b],device=self.device))])
            grammar.advance(action,pointer,candidates)
            history=torch.cat([history,state[:,None]],1)
            previous,previous_pointer=action,pointer
        if not grammar.complete:
            raise IRValidationError('Incomplete supervision')
        zero=state.sum()*0
        losses={'action':torch.stack(action_losses).mean(),
                'pointer':torch.stack(pointer_losses).mean() if pointer_losses else zero,
                'value_span':torch.stack(span_losses).mean() if span_losses else zero}
        if link_labels is not None:
            labels=memory['retrieval'].new_tensor(link_labels)
            losses['linking']=F.binary_cross_entropy_with_logits(memory['retrieval'],labels)
            if labels.sum()>0:
                losses['retrieval']=-(F.log_softmax(memory['dense']/0.1,0)*labels/labels.sum()).sum()
        return {'loss':sum(losses.values()),'losses':losses,'state':state,
                'parser_score':-(torch.stack(action_losses).sum()+
                    (torch.stack(pointer_losses).sum() if pointer_losses else zero))/len(actions),
                'action_accuracy':correct/max(1,len(actions))}

    def verification_logit(self,memory,state,evidence,parser_score):
        features=state.new_tensor([*evidence,parser_score])[None]
        logit=self.verifier(torch.cat([memory['q'].mean(1),state,features],-1)).squeeze()
        confidence=self.confidence(torch.stack([logit,logit.new_tensor(parser_score),logit.new_tensor(evidence[0])])).squeeze()
        return logit,confidence

    @torch.no_grad()
    def decode(self,memory,candidates,bundle,beam_size=4,max_actions=512,timeout_sec=10.,allowed_tables=None,allowed_columns=None):
        self.eval()
        if not self.trained_updates.item():
            raise IRValidationError('V2 parser has no trained updates')
        initial=memory['q'].mean(1)
        beams=[(0.,GrammarState(max_actions=max_actions,bundle=bundle,allowed_tables=allowed_tables,allowed_columns=allowed_columns),initial,initial[:,None],ACTION_ID['BOS'],-100)]
        finished=[]; deadline=time.monotonic()+timeout_sec
        for _ in range(max_actions):
            expanded=[]
            for score,grammar,state,history,prev,prev_ptr in beams:
                if time.monotonic()>deadline: break
                logits,ptr,new_state=self.step(memory,prev,prev_ptr,state,history)
                legal=grammar.legal()
                if not legal: continue
                mask=torch.ones_like(logits,dtype=torch.bool);mask[legal]=False
                probs=logits.masked_fill(mask,float('-inf')).log_softmax(0)
                for action in probs.topk(min(beam_size,len(legal))).indices.tolist():
                    name=ACTION_NAMES[action]
                    choices=[(-100,0.)]
                    if name.startswith('LEAF:'):
                        indices=grammar.terminal_indices(action,candidates)
                        if not indices: continue
                        pointer_logp=ptr[indices].log_softmax(0)
                        choices=[(indices[i],float(pointer_logp[i])) for i in pointer_logp.topk(min(beam_size,len(indices))).indices.tolist()]
                    for pointer,pointer_score in choices:
                        next_grammar=copy.deepcopy(grammar)
                        next_grammar.advance(action,pointer,candidates)
                        next_score=score+float(probs[action])+pointer_score
                        if next_grammar.complete:
                            try:
                                sql=next_grammar.ir().compile(bundle,allowed_tables=allowed_tables,allowed_columns=allowed_columns)
                                finished.append({'sql':sql,'ir':next_grammar.ir(),'score':next_score/next_grammar.steps,'state':new_state})
                            except (ValueError,TypeError,KeyError):
                                pass
                        else:
                            expanded.append((next_score,next_grammar,new_state,torch.cat([history,new_state[:,None]],1),action,pointer))
            beams=sorted(expanded,key=lambda x:x[0]/max(1,x[1].steps),reverse=True)[:beam_size]
            if not beams or time.monotonic()>deadline: break
        unique={}
        for result in sorted(finished,key=lambda x:x['score'],reverse=True):
            unique.setdefault(result['sql'],result)
        return list(unique.values())[:beam_size]

    def parameter_report(self):
        groups={}
        for name,module in self.named_children():
            groups[name]=sum(p.numel() for p in module.parameters())
        return {'unique':sum(p.numel() for p in self.parameters()),
                'trainable':sum(p.numel() for p in self.parameters() if p.requires_grad),
                'components':groups,'shared_encoder':True}

    def save_pretrained(self,path,tokenizer=None):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        self.encoder.config.save_pretrained(path/'encoder')
        if tokenizer: tokenizer.save_pretrained(path/'tokenizer')
        torch.save(self.state_dict(),path/'weights.pt.tmp')
        os.replace(path/'weights.pt.tmp',path/'weights.pt')
        (path/'v2.json').write_text(json.dumps({'ir':IR_VERSION,'grammar':GRAMMAR_VERSION,
             'attention_chunk_size':self.attention_chunk_size,'actions':ACTION_NAMES,'terminal_keys':self.terminal_keys,'hidden':self.hidden,'heads':self.heads,'dropout':self.dropout,
             'parameters':self.parameter_report()}))

    @classmethod
    def from_pretrained(cls,path,allow_grammar_migration=False):
        path=Path(path);meta=json.loads((path/'v2.json').read_text())
        migration=meta['grammar']!=GRAMMAR_VERSION
        if meta['ir']!=IR_VERSION or (migration and not (allow_grammar_migration and meta['grammar']==1)) or meta['actions']!=ACTION_NAMES:
            raise ValueError('Incompatible V2 grammar; optimizer/weights cannot be resumed')
        model=cls(AutoModel.from_config(AutoConfig.from_pretrained(path/'encoder')),
                  meta['hidden'],meta['heads'],meta['dropout'],meta.get('attention_chunk_size',64))
        if meta.get('terminal_keys') != [list(x) for x in model.terminal_keys]:
            raise ValueError('Incompatible SQL terminal symbol vocabulary')
        model.load_state_dict(torch.load(path/'weights.pt',map_location='cpu',weights_only=True))
        if migration:
            model.verifier_updates.zero_();model.calibrated.fill_(False);model.threshold.fill_(1.)
            model.migration_info={'source_grammar':meta['grammar'],'target_grammar':GRAMMAR_VERSION,'weights_copied':'all compatible tensors','optimizer_compatible':False}
        return model

    def transfer_encoder(self,encoder):
        source=encoder.state_dict(); current=self.encoder.state_dict()
        compatible={k:v for k,v in source.items() if k in current and current[k].shape==v.shape}
        if not compatible:
            raise ValueError('No compatible encoder parameters; refusing silent warm start')
        self.encoder.load_state_dict(compatible,strict=False)
        return {'copied_tensors':len(compatible),'total_tensors':len(current),
                'copied_parameters':sum(v.numel() for v in compatible.values()),
                'optimizer_transferred':False}
