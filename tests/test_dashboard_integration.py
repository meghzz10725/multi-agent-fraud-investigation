"""API integration checks using simulated provider responses."""
import json
from fastapi.testclient import TestClient
from test_mvp import ready
from test_v2 import StubLLM
from fraudlens import api, agent
from fraudlens.provider import ProviderRateLimited


def test_live_uses_displayed_retrieval(ready, monkeypatch):
    api.workflow.cache_clear()
    monkeypatch.setenv("GROQ_API_KEY", "test-placeholder")
    monkeypatch.setenv("FRAUDLENS_LLM_MODEL", "stub")
    monkeypatch.setenv("FRAUDLENS_ENABLE_LLM_HTTP", "1")
    token = "test-only-" + "a"*40
    monkeypatch.setenv("FRAUDLENS_DEMO_ACCESS_TOKEN",token)
    headers={"X-Demo-Token":token}
    original = agent.optional_agent
    calls = []
    def simulated(report, model):
        calls.append(report["retrieval_mode"])
        return original(report, model, StubLLM())
    monkeypatch.setattr(agent, "optional_agent", simulated)
    c = TestClient(api.app)
    assert c.get("/health").json()["llm_enabled"] is True
    assert c.post("/investigations/T001400/llm?mode=single").status_code == 401
    assert c.post("/investigations/T001400/llm?mode=single",headers={"X-Demo-Token":"wrong"}).status_code == 401
    assert not calls
    r = c.post("/investigations/T001400/llm?mode=single&retrieval=semantic",headers=headers)
    assert r.status_code == 200
    assert calls == ["semantic"]
    assert r.json()["context"] == {"tx_id":"T001400","mode":"single","retrieval":"semantic","model_requested":"stub"}
    assert r.json()["selection"]["valid"]
    assert c.post("/investigations/T001400/llm?retrieval=bad",headers=headers).status_code == 422
    def limited(*args):
        raise ProviderRateLimited("daily_quota", 3600)
    monkeypatch.setattr(agent, "optional_agent", limited)
    r = c.post("/investigations/T001400/llm?mode=single",headers=headers)
    assert r.status_code == 429 and "daily_quota" in r.json()["detail"]
    api.workflow.cache_clear()


def test_benchmarks_includes_saved_live_only(ready, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ART", tmp_path)
    c = TestClient(api.app)
    assert c.get("/benchmarks").json()["llm"] is None
    payload = {"status": "completed", "runs": [{"ok": True}]}
    (tmp_path/"llm_metrics_paced.json").write_text(json.dumps(payload), encoding="utf-8")
    assert c.get("/benchmarks").json()["llm"] == payload
    assert c.get("/benchmarks").json()["ml"] is None

def test_live_fails_closed_without_code_and_limits_concurrency(ready,monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY","test-placeholder")
    monkeypatch.setenv("FRAUDLENS_LLM_MODEL","stub")
    monkeypatch.setenv("FRAUDLENS_ENABLE_LLM_HTTP","1")
    monkeypatch.delenv("FRAUDLENS_DEMO_ACCESS_TOKEN",raising=False)
    c=TestClient(api.app)
    assert c.get("/health").json()["llm_enabled"] is False
    assert c.post("/investigations/T001400/llm").status_code==503
    token="test-only-"+"b"*40
    monkeypatch.setenv("FRAUDLENS_DEMO_ACCESS_TOKEN",token)
    assert api._live_lock.acquire(blocking=False)
    try:
        assert c.post("/investigations/T001400/llm",headers={"X-Demo-Token":token}).status_code==429
    finally:
        api._live_lock.release()
