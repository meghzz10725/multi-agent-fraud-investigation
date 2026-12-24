import json
from types import SimpleNamespace
import pytest
from fraudlens.provider import RequestGate, PacedModel, ProviderRateLimited, rate_details
from test_v2 import StubLLM
from test_mvp import ready
from fraudlens.agent import optional_agent


class FakeClock:
    def __init__(self):
        self.now = 0
    def clock(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


class RateLimitError(Exception):
    def __init__(self, message="TPM exceeded", retry_after="35"):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=429, headers={"retry-after": retry_after})


def gate():
    clock = FakeClock()
    return clock, RequestGate(clock=clock.clock, sleep=clock.sleep)


def test_shared_pacing_tool_bound_and_plain_calls():
    clock, g = gate()
    class Model:
        def bind_tools(self, tools):
            return self
        def invoke(self, messages):
            return clock.now
    m = PacedModel(Model(), g)
    assert m.bind_tools([]).invoke([]) == 0
    assert m.invoke([]) == 21
    assert m.bind_tools([]).invoke([]) == 42
    assert m.invoke([]) == 63


def test_retry_after_and_success():
    clock, g = gate()
    starts = []
    def call():
        starts.append(clock.now)
        if len(starts) == 1:
            raise RateLimitError()
        return "ok"
    assert g.invoke(call) == "ok"
    assert starts == [0, 35]


def test_daily_limit_stops_other_stages():
    clock, g = gate()
    def fail():
        raise RateLimitError("RPD exceeded", "3600")
    with pytest.raises(ProviderRateLimited) as e:
        g.invoke(fail)
    assert e.value.reason == "daily_quota"
    assert e.value.retry_after == 3600
    with pytest.raises(ProviderRateLimited):
        g.invoke(lambda: pytest.fail("blocked gate must not call provider"))
    assert clock.now == 0


def test_retries_bounded():
    clock, g = gate()
    calls = []
    def fail():
        calls.append(clock.now)
        raise RateLimitError()
    with pytest.raises(ProviderRateLimited):
        g.invoke(fail)
    assert calls == [0, 35, 70]


def test_long_retry_and_non_rate_error():
    clock, g = gate()
    with pytest.raises(ProviderRateLimited):
        g.invoke(lambda: (_ for _ in ()).throw(RateLimitError(retry_after="100")))
    assert clock.now == 0
    clock, g = gate()
    with pytest.raises(TimeoutError):
        g.invoke(lambda: (_ for _ in ()).throw(TimeoutError()))
    assert g.blocked is None
    assert rate_details(RateLimitError(retry_after="invalid"))[1] is None


def test_checkpoint_resume(ready):
    from fraudlens import llm_eval
    calls = []
    def runner(report, model, mode):
        calls.append((report["tx_id"], mode))
        if mode == "multi":
            raise RateLimitError("TPM exceeded")
        return optional_agent(report, model, StubLLM())
    first = llm_eval.live_eval("stub-checkpoint", 2, runner=runner)
    assert first["status"] == "rate_limited"
    assert len(calls) == 2
    assert first["mode_summary"]["multi"]["attempts"] == 1
    assert first["mode_summary"]["single"]["grounded_selections"] == 1
    assert llm_eval.ART.joinpath("llm_metrics_stub.json").exists()
    previous = calls[:]
    def resumed(report, model, mode):
        from fraudlens.agent import optional_multi_agent
        calls.append((report["tx_id"], mode))
        return (optional_agent if mode == "single" else optional_multi_agent)(report, model, StubLLM())
    second = llm_eval.live_eval("stub-checkpoint", 2, runner=resumed, resume=True)
    assert second["status"] == "completed"
    assert len(second["runs"]) == 4
    assert len(second["attempt_history"]) == 5
    assert calls.count(previous[0]) == 1
    assert second["mode_summary"]["multi"]["rate_limited_attempts"] == 1
    assert second["mode_summary"]["multi"]["grounded_selections"] == 2
    with pytest.raises(ValueError, match="configuration changed"):
        llm_eval.live_eval("different-model", 2, runner=resumed, resume=True)


def test_multi_agent_specialists_share_one_gate(ready):
    from fraudlens.agent import optional_multi_agent
    from fraudlens.workflow import investigate
    clock, g = gate()
    starts = []
    class Recorder:
        def __init__(self, model):
            self.model = model
        def bind_tools(self, tools):
            return Recorder(self.model.bind_tools(tools))
        def invoke(self, messages):
            starts.append(clock.now)
            return self.model.invoke(messages)
    report = investigate(ready[1], "T001400")
    result = optional_multi_agent(report, "stub", PacedModel(Recorder(StubLLM()), g))
    assert result["selection"]["valid"]
    assert len(starts) == 7   # two calls per specialist, one synthesis call
    assert starts == [21*i for i in range(7)]
