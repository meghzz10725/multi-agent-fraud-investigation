import json,time
import numpy as np
import pandas as pd
from .data import ART,ROOT
from .evidence import Retriever
from .workflow import build_workflow,investigate
from .offline import run_offline

def evaluate(n=40,seed=42):
    df=pd.read_csv(ART/"transactions.csv")
    holdout=df.iloc[int(len(df)*.8):]; sample=holdout.sample(n=min(n,len(holdout)),random_state=seed)
    queries=json.loads((ROOT/"policies/eval_queries.json").read_text())
    ret=Retriever(); retrieval={}
    for mode in ("lexical","semantic","hybrid"):
        hits=[]; rr=[]
        for q,target in queries:
            ids=[p["id"] for p in ret.search(q,2,mode)]
            hits.append(target in ids); rr.append(1/(ids.index(target)+1) if target in ids else 0)
        retrieval[mode]={"recall_at_2":float(np.mean(hits)),"mrr_at_2":float(np.mean(rr))}
    flows={m:build_workflow(m) for m in ("lexical","hybrid","graph")}; rows=[]
    for row in sample.itertuples():
        reports={}; lat={}
        for mode,flow in flows.items():
            start=time.perf_counter(); reports[mode]=investigate(flow,row.tx_id); lat[mode]=(time.perf_counter()-start)*1000
        report=reports["graph"]
        # Rule-defined targets independent of retriever rankings; toy scenario labels, not expert labels.
        expected={"P03"}
        if row.device_prior_accounts: expected.add("P02")
        if row.device_new_to_account: expected.add("P06")
        if not row.prior_tx_count: expected.add("P07")
        elif row.amount>row.prior_mean_amount: expected.add("P01")
        coverage={m:len(expected&{p["id"] for p in r["policies"]})/len(expected) for m,r in reports.items()}
        comparisons={}
        for mode in ("single","multi"):
            t=time.perf_counter(); out=run_offline(report,mode)
            cites={c for note in out["notes"] for c in ([note["citation"]] if "citation" in note else note["citations"])}
            comparisons[mode]={"ms":(time.perf_counter()-t)*1000,"coverage":len(cites&set(report["evidence_ids"]))/len(report["evidence_ids"]),"calls":len(out["tool_calls"])}
        rows.append({"tx_id":row.tx_id,"latency_ms":lat["graph"],"schema_valid":report["evidence_schema_valid"],
            "graph_consistent":report["graph"]["prior_linked_account_count"]==row.device_prior_accounts,
            **{f"{m}_policy_coverage":v for m,v in coverage.items()},
            **{f"{m}_{key}":v for m,o in comparisons.items() for key,v in o.items()}})
    avg=lambda k:float(np.mean([r[k] for r in rows]))
    result={"seed":seed,"cases":len(rows),"retrieval_queries":len(queries),"retrieval":retrieval,
        "schema_valid_rate":avg("schema_valid"),"as_of_graph_consistency":avg("graph_consistent"),
        "policy_ablation":{m:avg(m+"_policy_coverage") for m in flows},
        "offline_agent_comparison":{m:{"mean_evidence_coverage":avg(m+"_coverage"),"mean_tool_calls":avg(m+"_calls"),
            "p50_ms":float(np.percentile([r[m+"_ms"] for r in rows],50))} for m in ("single","multi")},
        "workflow_p50_ms":float(np.percentile([r["latency_ms"] for r in rows],50)),
        "workflow_p95_ms":float(np.percentile([r["latency_ms"] for r in rows],95)),
        "llm_evaluation":"not run; live evaluation requires provider key",
        "limitations":"Handcrafted policy queries, rule-defined case targets and offline extractive controllers. No evidence of neural LLM quality or real fraud efficacy."}
    (ART/"workflow_metrics.json").write_text(json.dumps(result,indent=2)); pd.DataFrame(rows).to_csv(ART/"workflow_cases.csv",index=False)
    return result
