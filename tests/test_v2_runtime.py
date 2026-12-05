import torch
import pytest
from fastapi.testclient import TestClient
from nl2sql.v2.runtime import V2Engine,create_v2_app,bounded_execute
from nl2sql.v2.calibration import calibrate,calibration_metrics
from test_v2_neural import tiny_model


def test_strict_abstention_and_schema_only_api(tmp_path):
    model,tok,bundle,*_=tiny_model(tmp_path)
    engine=V2Engine(model,tok)
    with pytest.raises(ValueError,match='API_TOKEN'):
        create_v2_app(engine)
    client=TestClient(create_v2_app(engine,'test-token'))
    assert client.post('/register',json=bundle.model_dump()).status_code in (401,403)
    auth={'Authorization':'Bearer test-token'}
    assert client.post('/register',json=bundle.model_dump(),headers=auth).status_code==200
    assert client.post('/query',json={'db_id':'tiny','question':'show names'},headers=auth).json()['reason']=='v2_parser_untrained'
    assert client.post('/register',json=bundle.model_dump(),headers=auth).status_code==409
    model.trained_updates+=1
    assert engine.answer('tiny','show names')['reason']=='v2_verifier_untrained'
    model.verifier_updates+=1
    assert engine.answer('tiny','show names')['reason']=='v2_confidence_uncalibrated'


def test_calibration_and_policy(tmp_path):
    model,*_=tiny_model(tmp_path)
    before=calibration_metrics(torch.sigmoid(torch.tensor([-9.,-8.,8.,9.])),[0.,1.,0.,1.])
    report=calibrate(model,[-9.,-8.,8.,9.],[0.,1.,0.,1.],min_answers=2,target_accuracy=.5)
    assert report['brier']<=before['brier']
    assert model.calibrated.item()
    assert 0<=report['threshold']<=1
    with pytest.raises(ValueError,match='correct and incorrect'):
        calibrate(model,[1.,2.],[1.,1.])


def test_recursion_timeout_and_row_resource_bounds(tmp_path):
    import sqlite3
    path=tmp_path/'test.sqlite'
    sqlite3.connect(path).close()
    sql='WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT SUM(x) FROM n'
    assert not bounded_execute(path,sql,timeout=.01)[0]
    sql='WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<10) SELECT x FROM n'
    ok,_,_,reason=bounded_execute(path,sql,max_rows=5)
    assert not ok and reason=='result_resource_bound'


def test_infeasible_risk_policy_abstains_before_expensive_decoding(tmp_path,monkeypatch):
    model,tok,bundle,*_=tiny_model(tmp_path)
    model.trained_updates+=1;model.verifier_updates+=1;model.calibrated.fill_(True)
    engine=V2Engine(model,tok);engine.register_schema(bundle)
    monkeypatch.setattr(model,'encode',lambda *a,**k:pytest.fail('No decoding when policy rejects every answer'))
    assert engine.answer('tiny','show names')['reason']=='calibrated_policy_no_answers'
