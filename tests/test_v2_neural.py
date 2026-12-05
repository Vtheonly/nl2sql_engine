from pathlib import Path
import torch
import pytest
from transformers import BertConfig, BertModel, BertTokenizerFast
from nl2sql.db.introspect import SchemaBundle,TableInfo,ColumnInfo
from nl2sql.v2.graph import build_graph
from nl2sql.v2.grammar import dynamic_candidates,targets
from nl2sql.v2.ir import QueryIR
from nl2sql.v2.model import NeuralParser


def tiny_model(tmp_path):
    vocab=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','show','names','2','people','name','id','table','column','integer','text','value','question','scope','symbol','number']
    path=tmp_path/'vocab.txt';path.write_text('\n'.join(vocab))
    tokenizer=BertTokenizerFast(str(path),do_lower_case=True)
    assert len(tokenizer)==len(vocab)
    assert tokenizer.convert_tokens_to_ids('show')==5
    encoder=BertModel(BertConfig(vocab_size=len(vocab),hidden_size=32,num_hidden_layers=1,num_attention_heads=4,intermediate_size=64,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.))
    model=NeuralParser(encoder,hidden=32,dropout=0.)
    bundle=SchemaBundle(db_id='tiny',dialect='sqlite',ddl_hash='x',tables=[TableInfo(name='people',columns=[ColumnInfo(name='name',data_type='TEXT'),ColumnInfo(name='id',data_type='INTEGER',is_pk=True)])])
    candidates=dynamic_candidates('show names 2',bundle)
    actions,pointers=targets(QueryIR.from_sql('SELECT name FROM people WHERE id=2',bundle),candidates)
    return model,tokenizer,bundle,candidates,actions,pointers


def test_every_parser_module_has_finite_gradient_and_save_load(tmp_path):
    torch.manual_seed(7);torch.set_num_threads(1)
    model,tok,bundle,candidates,actions,pointers=tiny_model(tmp_path)
    memory=model.encode('show names 2',bundle,candidates,build_graph(bundle),tok)
    out=model.teacher(memory,actions,pointers,candidates,[1.,1.,1.])
    assert torch.isfinite(out['loss'])
    logit,confidence=model.verification_logit(memory,out['state'],[1.,0.,0.],-0.2)
    loss=out['loss']+torch.nn.functional.binary_cross_entropy_with_logits(logit,logit.new_tensor(1.))+torch.nn.functional.binary_cross_entropy_with_logits(confidence,logit.new_tensor(1.))
    loss.backward()
    unused=[]
    for name,module in model.named_children():
        if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in module.parameters()): unused.append(name)
    assert unused==[]
    before=model.graph.message.weight.detach().clone()
    torch.optim.AdamW(model.parameters(),lr=0.001).step()
    assert not torch.equal(before,model.graph.message.weight)
    model.eval(); model.trained_updates+=1
    with torch.no_grad():
        first=model.encode('show names 2',bundle,candidates,build_graph(bundle),tok)['c']
    model.save_pretrained(tmp_path/'model',tok)
    restored=NeuralParser.from_pretrained(tmp_path/'model').eval()
    with torch.no_grad():
        second=restored.encode('show names 2',bundle,candidates,build_graph(bundle),tok)['c']
    torch.testing.assert_close(first,second)
    assert model.parameter_report()['unique']<1_000_000


def test_untrained_parser_abstains(tmp_path):
    model,tok,bundle,candidates,*_=tiny_model(tmp_path)
    with torch.no_grad(): memory=model.encode('show names 2',bundle,candidates,build_graph(bundle),tok)
    with pytest.raises(ValueError,match='no trained updates'):
        model.decode(memory,candidates,bundle)


def test_cpu_autocast_has_finite_graph_and_attention_gradients(tmp_path):
    model,tok,bundle,candidates,actions,pointers=tiny_model(tmp_path)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        memory=model.encode('show names 2',bundle,candidates,build_graph(bundle),tok)
        output=model.teacher(memory,actions,pointers,candidates,[1.,1.,1.])
    assert torch.isfinite(output['loss'])
    output['loss'].backward()
    assert torch.isfinite(model.graph.message.weight.grad).all()
