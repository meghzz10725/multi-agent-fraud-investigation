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
    original = agent.optional_agent
    calls = []
    def simulated(report, model):
        calls.append(report["retrieval_mode"])
        return original(report, model, StubLLM())
    monkeypatch.setattr(agent, "optional_agent", simulated)
    c = TestClient(api.app)
    r = c.post("/investigations/T001400/llm?mode=single&retrieval=semantic")
    assert r.status_code == 200
    assert calls == ["semantic"]
    assert r.json()["context"] == {"tx_id":"T001400","mode":"single","retrieval":"semantic","model_requested":"stub"}
    assert r.json()["selection"]["valid"]
    assert c.post("/investigations/T001400/llm?retrieval=bad").status_code == 422
    def limited(*args):
        raise ProviderRateLimited("daily_quota", 3600)
    monkeypatch.setattr(agent, "optional_agent", limited)
    r = c.post("/investigations/T001400/llm?mode=single")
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
