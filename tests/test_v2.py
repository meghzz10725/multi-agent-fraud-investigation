from test_mvp import ready
import pytest
import json
from fraudlens.evidence import Retriever
from fraudlens.workflow import investigate
from fraudlens.offline import run_offline
from fraudlens.agent import check_citations,optional_agent,optional_multi_agent
from langchain_core.messages import AIMessage,ToolMessage

def test_modes_and_no_future(ready):
    df,flow=ready; r=investigate(flow,"T001400")
    assert all(n.get("seq",0)<=1400 for n in r["graph"]["view"]["nodes"])
    assert "is_fraud" not in r["transaction"]
    ids={n["id"] for n in r["graph"]["view"]["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in r["graph"]["view"]["edges"])
    for p in r["policies"]:
        assert all(path[0] in r["evidence_ids"] and path[-1]==p["id"] for path in p["evidence_paths"])
    assert run_offline(r,"single")["notes"]==run_offline(r,"multi")["notes"]
def test_semantic_modes():
    r=Retriever()
    for mode in ("lexical","semantic","hybrid"):
        assert r.search("shared device",2,mode)
        assert not r.search("zzzxxyy",2,mode)
    assert r.search("unfamiliar handset first",3,"semantic")
def test_citations(ready):
    r=investigate(ready[1],"T001400")
    assert check_citations("E-RISK",r)["all_known"]
    assert not check_citations("P99",r)["all_known"]
    assert not check_citations("no citations",r)["all_known"]
class StubLLM:
    """Test double, not a live model."""
    def __init__(self,names=()): self.names=names
    def bind_tools(self,tools): return StubLLM(tuple(t.name for t in tools))
    def invoke(self,msgs):
        if self.names and not any(isinstance(m,ToolMessage) for m in msgs):
            return AIMessage(content="",tool_calls=[{"name":name,"args":{},"id":name} for name in self.names])
        if self.names:
            claims=[c["claim_id"] for m in msgs if isinstance(m,ToolMessage)
                    for c in json.loads(m.content)]
        else:
            claims=[c["claim_id"] for c in json.loads(msgs[-1].content)]
        return AIMessage(content=json.dumps({"claim_ids":claims}),response_metadata={"finish_reason":"stop"})
def test_agents_with_stub(ready):
    r=investigate(ready[1],"T001400")
    a=optional_agent(r,"stub",StubLLM()); b=optional_multi_agent(r,"stub",StubLLM())
    assert set(a["tool_calls"])=={"read_risk","read_graph","read_policies"}
    assert a["citation_check"]["all_known"] and a["selection"]["valid"]
    assert len(b["multi_agent_notes"])==4
    assert b["multi_agent_notes"]["risk_note"]["tool_calls"]==["read_risk"]
    assert b["citation_check"]["all_known"] and b["selection"]["valid"]
def test_api_modes(ready,monkeypatch):
    from fastapi.testclient import TestClient
    from fraudlens.api import app,workflow
    workflow.cache_clear()
    monkeypatch.delenv("GROQ_API_KEY",raising=False)
    c=TestClient(app)
    assert c.get("/").status_code==200
    assert c.get("/cases?limit=1").status_code==200
    assert len(c.get("/cases?limit=1").json())==1
    assert c.get("/cases?limit=101").status_code==422
    assert c.get("/investigations/T001400?retrieval=bad").status_code==422
    for mode in ("lexical","semantic","hybrid","graph"):
        assert c.get(f"/investigations/T001400?retrieval={mode}").status_code==200
    assert c.post("/investigations/T001400/llm").status_code==503
    workflow.cache_clear()

def test_live_eval_stub_and_failure(ready,monkeypatch,tmp_path):
    from fraudlens import llm_eval
    from fraudlens import data
    monkeypatch.setattr(llm_eval,"ART",data.ART)
    def runner(r,m,mode):
        if mode=="multi": raise TimeoutError()
        return optional_agent(r,m,StubLLM())
    result=llm_eval.live_eval("stub",1,runner=runner)
    assert result["mode_summary"]["single"]["successes"]==1
    assert result["mode_summary"]["multi"]["successes"]==0
    assert result["runs"][1]["error_type"]=="TimeoutError"
    with pytest.raises(ValueError): llm_eval.live_eval("stub",21,runner=runner)

def test_sql_input_is_data(ready):
    from fraudlens.data import get_tx
    with pytest.raises(KeyError): get_tx("' OR 1=1 --")

def test_model_features_no_label(ready):
    from fraudlens import data
    import joblib
    b=joblib.load(data.ART/"model.joblib")
    assert "is_fraud" not in b["features"] and "seq" not in b["features"]

def test_tool_loop_is_bounded(ready):
    from langgraph.errors import GraphRecursionError
    class LoopLLM(StubLLM):
        def bind_tools(self,tools): return LoopLLM(tuple(t.name for t in tools))
        def invoke(self,msgs):
            return AIMessage(content="",tool_calls=[{"name":self.names[0],"args":{},"id":str(len(msgs))}])
    r=investigate(ready[1],"T001400")
    with pytest.raises(GraphRecursionError): optional_agent(r,"stub",LoopLLM())
