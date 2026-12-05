"""Exact block attention without allocating an N x N schema attention matrix.

Queries are processed in bounded blocks against the entire key memory. No schema
node is pruned. During training non-reentrant checkpointing recomputes attention
blocks in backward, keeping the large activation matrices out of saved state.
"""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def block_attention(module,query,key,value,chunk_size=64,relations=None):
    if module.in_proj_weight is None or module.bias_k is not None or module.add_zero_attn:
        raise ValueError('Block attention requires shared-dimensional standard projections')
    hidden=module.embed_dim;heads=module.num_heads;width=hidden//heads
    wq,wk,wv=module.in_proj_weight.split(hidden)
    if module.in_proj_bias is None:bq=bk=bv=None
    else:bq,bk,bv=module.in_proj_bias.split(hidden)
    def project(x,w,b):
        return F.linear(x,w,b).view(x.size(0),x.size(1),heads,width).transpose(1,2)
    q,k,v=project(query,wq,bq),project(key,wk,bk),project(value,wv,bv)
    pieces=[]
    for start in range(0,q.size(2),chunk_size):
        stop=min(start+chunk_size,q.size(2))
        if relations is None:
            rel_values=q.new_empty(heads,0);indices=torch.empty(0,dtype=torch.long,device=q.device)
        else:
            edges,values=relations;src,dst=edges.to(q.device)
            selected=(dst>=start)&(dst<stop)
            indices=(dst[selected]-start)*k.size(2)+src[selected]
            rel_values=values[selected].T.to(q.dtype)
        def attend(qblock,keys,values,bias_values,bias_indices):
            mask=None
            if bias_indices.numel():
                mask=qblock.new_zeros(heads,qblock.size(2)*keys.size(2))
                # Multiple declared relations between a node pair all contribute.
                mask=mask.index_add(1,bias_indices,bias_values).view(heads,qblock.size(2),keys.size(2))
            return F.scaled_dot_product_attention(qblock,keys,values,attn_mask=mask,
                dropout_p=module.dropout if module.training else 0.)
        args=(q[:,:,start:stop],k,v,rel_values,indices)
        if torch.is_grad_enabled() and any(x.requires_grad for x in args):
            out=checkpoint(attend,*args,use_reentrant=False)
        else:out=attend(*args)
        pieces.append(out.transpose(1,2).contiguous().view(query.size(0),stop-start,hidden))
    return module.out_proj(torch.cat(pieces,dim=1))
