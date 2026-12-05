"""Sparse heterogeneous schema graph. Declared and inferred edges stay distinct."""
from dataclasses import dataclass
import torch
from torch import nn

RELATIONS = ('self', 'contains', 'belongs', 'pk', 'fk', 'fk_reverse',
             'inferred', 'inferred_reverse', 'unique')


@dataclass
class SchemaGraph:
    texts: list[str]
    edges: torch.Tensor
    types: torch.Tensor
    confidence: torch.Tensor


def build_graph(bundle):
    texts, edges, types, confidence=[],[],[],[]
    tables,columns={},{}
    def edge(a,b,kind,weight=1.):
        edges.append((a,b)); types.append(RELATIONS.index(kind)); confidence.append(weight)
    for table in bundle.tables:
        t=len(texts); tables[table.name]=t
        texts.append(f'table {table.name} {table.comment or ""}')
        for col in table.columns:
            c=len(texts); columns[(table.name,col.name)]=c
            texts.append(f'column {table.name}.{col.name} {col.data_type} nullable={col.nullable} pk={col.is_pk} unique={col.is_unique} {col.business_description or col.comment or ""}')
            edge(t,c,'contains'); edge(c,t,'belongs')
            if col.is_pk: edge(t,c,'pk')
            if col.is_unique: edge(t,c,'unique')
    for e in bundle.join_edges:
        a=columns.get((e.left_table,e.left_column)); b=columns.get((e.right_table,e.right_column))
        if a is None or b is None: continue
        declared=e.source=='declared_fk'
        edge(a,b,'fk' if declared else 'inferred',e.confidence)
        edge(b,a,'fk_reverse' if declared else 'inferred_reverse',e.confidence)
    for i in range(len(texts)): edge(i,i,'self')
    return SchemaGraph(texts,torch.tensor(edges,dtype=torch.long).reshape(-1,2).T,
                       torch.tensor(types,dtype=torch.long),torch.tensor(confidence))


class RelationGraph(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        # Relation-specific gates/biases share a compact message transform.
        self.message=nn.Linear(hidden,hidden,bias=False)
        self.relation=nn.Embedding(len(RELATIONS),hidden)
        self.gate=nn.Linear(hidden*3,1)
        self.norm=nn.LayerNorm(hidden)

    def forward(self,nodes,graph):
        src,dst=graph.edges.to(nodes.device)
        rel=self.relation(graph.types.to(nodes.device)).to(nodes.dtype)
        gate=torch.sigmoid(self.gate(torch.cat([nodes[src],nodes[dst],rel],dim=-1))).squeeze(-1)
        weight=gate*graph.confidence.to(device=nodes.device,dtype=nodes.dtype)
        msg=self.message(nodes[src])+rel
        aggregate=torch.zeros_like(nodes).index_add(0,dst,msg*weight[:,None])
        denominator=nodes.new_zeros(nodes.size(0)).index_add(0,dst,weight).clamp_min(1.)
        return self.norm(nodes+aggregate/denominator[:,None])
