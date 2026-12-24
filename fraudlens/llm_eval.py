"""Explicit opt-in live provider comparison; no calls occur in default benchmarks."""
import hashlib
import json
import sys
import time
import pandas as pd
from .data import ART, ROOT
from .workflow import build_workflow,investigate
from .agent import optional_agent,optional_multi_agent
from .provider import is_rate_limit, rate_details, MIN_INTERVAL

def summarize(result,mode,allowed):
    if mode=="single":
        calls=result["tool_calls"]; tokens=result["reported_token_usage"]
    else:
        stages=result["multi_agent_notes"].values()
        calls=[c for s in stages for c in s["tool_calls"]]
        usages=[s["token_usage"] for s in stages if s["token_usage"]]
        tokens={k:sum(u.get(k,0) for u in usages) for k in ("input_tokens","output_tokens","total_tokens")} if usages else None
    check=result["citation_check"]
    return {"tool_count":len(calls),"required_tool_coverage":len(set(calls)&{"read_risk","read_graph","read_policies"})/3,
        "citation_coverage":len(set(check["cited"])&set(allowed))/len(allowed),
        "unknown_citations":len(result.get("raw_citation_check",check)["unknown"]),"tokens":tokens,
        "grounded_selection_valid":result["selection"]["valid"],"output_mode":result["output_mode"],
        "note":"ID coverage measures citation existence, not entailment."}
def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def live_eval(model, n=3, seed=42, runner=None, resume=False):
    if not 1 <= n <= 20:
        raise ValueError("Choose 1-20 cases; provider costs may apply.")
    df = pd.read_csv(ART / "transactions.csv")
    sample = df.iloc[int(len(df)*.8):].sample(n=n, random_state=seed)
    ids = sample.tx_id.tolist()
    config = {"version": "paced-v2.2", "model_requested": model, "seed": seed,
              "cases": n, "case_ids": ids,
              "execution": "stub" if runner else "live",
              "min_request_interval_s": MIN_INTERVAL,
              "inputs": {str(p.name): fingerprint(p) for p in
                         (ART/"transactions.csv", ART/"model.joblib",
                          ART/"transactions.sqlite", ROOT/"policies"/"policies.json")},
              "code": {name: fingerprint(ROOT/"fraudlens"/name) for name in
                       ("agent.py", "provider.py", "llm_eval.py", "workflow.py", "evidence.py")}}
    path = ART / ("llm_metrics_stub.json" if runner else "llm_metrics_paced.json")
    history = []
    if resume:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["config"] != config:
            raise ValueError("Checkpoint configuration changed. Start a new benchmark without --resume.")
        history = previous["attempt_history"]
    latest = {(r["case"], r["mode"]): r for r in history}
    def save(status):
        rows = list(latest.values())
        result = {"config": config, "model_requested": model, "seed": seed, "cases": n,
                  "status": status, "runs": rows, "attempt_history": history,
                  "mode_summary": {m: {
                      "successes": sum(r["ok"] for r in rows if r["mode"] == m),
                      "grounded_selections": sum(r["ok"] and r.get("grounded_selection_valid", False)
                                                  for r in rows if r["mode"] == m),
                      "attempts": sum(r["mode"] == m for r in rows),
                      "planned": n,
                      "rate_limited_attempts": sum(r.get("rate_limited", False)
                                                   for r in history if r["mode"] == m)}
                      for m in ("single", "multi")},
                  "provider_cost": "Not estimated; partial failed-call token usage may be unavailable.",
                  "limitations": "No human factual-entailment labels. Latency is wall time including pacing and retries, not pure inference latency. Pacing serializes live provider calls; not a parallel-throughput benchmark."}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tmp.replace(path)
        return result
    save("in_progress")
    flow = build_workflow()
    for case in ids:
        report = investigate(flow, case)
        for mode in ("single", "multi"):
            prior = latest.get((case, mode))
            if prior is not None and not prior.get("rate_limited", False):
                continue
            print(f"Evaluating {case} / {mode}...", file=sys.stderr, flush=True)
            start = time.perf_counter()
            try:
                out = runner(report, model, mode) if runner else (
                    optional_agent if mode == "single" else optional_multi_agent)(report, model)
                row = {"case": case, "mode": mode, "ok": True,
                       **summarize(out, mode, report["evidence_ids"])}
            except Exception as exc:
                row = {"case": case, "mode": mode, "ok": False, "error_type": type(exc).__name__}
                if is_rate_limit(exc):
                    reason, seconds = rate_details(exc)
                    row.update(rate_limited=True, rate_limit_reason=reason, retry_after_s=seconds)
            row["latency_ms"] = (time.perf_counter()-start)*1000
            history.append(row)
            latest[(case, mode)] = row
            if row.get("rate_limited"):
                return save("rate_limited")
            save("in_progress")
    return save("completed")
