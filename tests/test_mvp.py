import pytest
from fraudlens.data import generate,save_data,get_tx,history
from fraudlens.ml import train
from fraudlens.evidence import graph_evidence,Retriever
from fraudlens.workflow import build_workflow,investigate
from fraudlens.evaluate import evaluate

@pytest.fixture(scope="session")
def ready(tmp_path_factory):
    from fraudlens import data, ml, workflow, evaluate as evaluation, api
    temp=tmp_path_factory.mktemp("artifacts")
    with pytest.MonkeyPatch.context() as mp:
        for module in (data,ml,workflow,evaluation,api):
            mp.setattr(module,"ART",temp)
        mp.setattr(data,"DB",temp/"transactions.sqlite")
        df=generate(1500,42); save_data(df); train(df)
        yield df,build_workflow()
def test_seed():
    assert generate(1000,42).equals(generate(1000,42))
def test_history_and_graph(ready):
    df,_=ready
    for i in [0,50,1000,1499]:
        tx=get_tx(f"T{i:06d}")
        assert "is_fraud" not in tx
        assert all(r["seq"]<i for r in history(tx))
        assert graph_evidence(tx)["prior_linked_account_count"]==tx["device_prior_accounts"]
def test_retrieval():
    r=Retriever()
    assert r.search("shared device account linkage")[0]["id"]=="P02"
    assert not r.search("zzzxxyy")
def test_report(ready):
    _,flow=ready
    r=investigate(flow,"T001400")
    assert r["evidence_schema_valid"]
    assert 0<=r["risk"]["score"]<=1
    assert set(r["evidence_ids"])=={"E-RISK","E-GRAPH"}|{p["id"] for p in r["policies"]}
    assert r["recommendation"] in ("prioritize_human_review","routine_human_review")
def test_unknown(ready):
    with pytest.raises(KeyError): investigate(ready[1],"unknown")
def test_eval(ready):
    r=evaluate(5)
    assert r["schema_valid_rate"]==1 and r["as_of_graph_consistency"]==1
def test_api(ready):
    from fastapi.testclient import TestClient
    from fraudlens.api import app
    c=TestClient(app)
    assert c.get("/investigations/T001400").status_code==200
    assert c.get("/investigations/nope").status_code==404
