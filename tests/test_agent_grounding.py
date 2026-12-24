"""Regression tests for issues found in the real GPT-OSS 20B single-agent run."""
import json
import pytest
from langchain_core.messages import AIMessage,ToolMessage
from fraudlens.agent import claim_catalog, check_citations, validate_selection, optional_agent, optional_multi_agent
from fraudlens.workflow import investigate
from test_mvp import ready
from test_v2 import StubLLM

def test_unicode_hyphens(ready):
    r=investigate(ready[1],"T001400")
    check=check_citations("E\u2011RISK E\u2013GRAPH P99",r)
    assert set(check["cited"])=={"E-RISK","E-GRAPH","P99"}
    assert check["unknown"]==["P99"]

def test_truncated_valid_json_is_rejected(ready):
    r=investigate(ready[1],"T001400"); cat=claim_catalog(r)
    m=AIMessage(content=json.dumps({"claim_ids":list(cat)}),response_metadata={"finish_reason":"length"})
    assert validate_selection(m,cat,cat,r["evidence_ids"])["reason"]=="incomplete_model_response"

def test_truncated_json_without_metadata_is_rejected(ready):
    r=investigate(ready[1],"T001400"); cat=claim_catalog(r)
    m=AIMessage(content='{"claim_ids":["E-RISK:score",')
    assert validate_selection(m,cat,cat,r["evidence_ids"])["reason"]=="invalid_selection_json"

def test_false_prose_never_rendered(ready):
    class HallucinatingLLM(StubLLM):
        def bind_tools(self,tools): return HallucinatingLLM(tuple(t.name for t in tools))
        def invoke(self,msgs):
            if any(isinstance(m,ToolMessage) for m in msgs):
                return AIMessage(content="All transactions used one device; fraud proven.")
            return super().invoke(msgs)
    r=investigate(ready[1],"T001400")
    result=optional_agent(r,"stub",HallucinatingLLM())
    assert result["output_mode"]=="deterministic_fallback"
    assert not result["selection"]["valid"] and not result["citation_check"]["complete"]
    assert "fraud proven" not in json.dumps(result)
    assert {c["evidence_id"] for c in result["grounded_notes"]}==set(r["evidence_ids"])

def test_graph_count_and_sensitivity_are_source_derived(ready):
    r=investigate(ready[1],"T001400")
    # Explicit two-device reproduction of the observed graph error.
    r["graph"]["view"]["nodes"]=[{"id":"D1","kind":"device_id"},{"id":"D2","kind":"device_id"}]
    cat=claim_catalog(r)
    assert "2 distinct device node(s) (D1, D2)" in cat["E-GRAPH:view"]["text"]
    item=r["risk"]["sensitivity"][0]
    replacement=r["risk"]["score"]-item["score_delta"]
    assert f"to {replacement:.4f}" in cat["E-RISK:sensitivity1"]["text"]

def test_claim_selection_rejects_extra_text_unknown_or_unread(ready):
    r=investigate(ready[1],"T001400"); cat=claim_catalog(r)
    def check(obj,allowed=cat):
        return validate_selection(AIMessage(content=json.dumps(obj)),cat,allowed,r["evidence_ids"])
    assert not check({"claim_ids":list(cat),"prose":"unsupported"} )["valid"]
    assert not check({"claim_ids":list(cat)+["E-GRAPH:fake"]})["valid"]
    assert not check({"claim_ids":list(cat)},["E-RISK:score"])["valid"]
    assert not check({"claim_ids":["E-RISK:score"]})["valid"]
    assert check({"claim_ids":[c.replace("-", "\u2011") for c in cat]})["valid"]

def test_specialist_failure_cannot_be_promoted(ready):
    class BrokenGraphLLM(StubLLM):
        def bind_tools(self,tools): return BrokenGraphLLM(tuple(t.name for t in tools))
        def invoke(self,msgs):
            if self.names==("read_graph",) and any(isinstance(m,ToolMessage) for m in msgs):
                return AIMessage(content="All transactions used one device.")
            return super().invoke(msgs)
    r=investigate(ready[1],"T001400")
    out=optional_multi_agent(r,"stub",BrokenGraphLLM())
    assert out["selection"]["reason"]=="specialist_selection_failed"
    assert out["output_mode"]=="deterministic_fallback"
    assert "All transactions used one device." not in json.dumps(out)
