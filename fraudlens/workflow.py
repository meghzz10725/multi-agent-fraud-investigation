"""Deterministic specialist workflow and read-only structured report."""
from typing import TypedDict
import joblib
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool
from .data import ART, get_tx
from .ml import score
from .evidence import Retriever, graph_evidence

class State(TypedDict, total=False):
    tx_id:str
    tx:dict
    risk:dict
    graph:dict
    policies:list
    report:dict

def build_workflow(retrieval_mode="graph", embedding_model=None):
    bundle=joblib.load(ART/"model.joblib") # only load artifacts generated locally
    retriever=Retriever(embedding_model)

    @tool
    def risk_tool(tx_id:str)->dict:
        """Return the synthetic model risk score for a transaction."""
        return score(get_tx(tx_id),bundle)
    @tool
    def graph_tool(tx_id:str)->dict:
        """Return time-bounded transaction graph evidence."""
        return graph_evidence(get_tx(tx_id))
    @tool
    def policy_tool(tx_id:str)->list:
        """Retrieve relevant demo investigation policy excerpts."""
        tx=get_tx(tx_id)
        return retriever.for_case(tx,graph_evidence(tx),retrieval_mode)

    def supervisor(s): return {"tx":get_tx(s["tx_id"])}
    def risk_node(s): return {"risk":risk_tool.invoke({"tx_id":s["tx_id"]})}
    def graph_node(s): return {"graph":graph_tool.invoke({"tx_id":s["tx_id"]})}
    def policy_node(s): return {"policies":policy_tool.invoke({"tx_id":s["tx_id"]})}
    def synthesis(s):
        return {"report":{"tx_id":s["tx_id"],"transaction":s["tx"],"risk":s["risk"],"graph":s["graph"],
                 "policies":s["policies"],
                 "recommendation":"prioritize_human_review" if s["risk"]["review_flag"] else "routine_human_review",
                 "limitations":["Synthetic data only; no real fraud verdict.",
                    "Graph links and model scores are not proof; policy excerpts are fictional."],
                 "retrieval_mode":retrieval_mode,"evidence_ids":[s["risk"]["id"],s["graph"]["id"]]+[p["id"] for p in s["policies"]]}}
    def validate(s):
        r=s["report"]
        expected={"E-RISK","E-GRAPH"}|{d["id"] for d in s["policies"]}
        if set(r["evidence_ids"])!=expected or "is_fraud" in s["tx"]:
            raise ValueError("Evidence validation failed")
        return {"report":{**r,"evidence_schema_valid":True}}
    g=StateGraph(State)
    for name,node in [("supervisor",supervisor),("risk_specialist",risk_node),("graph_specialist",graph_node),
                      ("policy_specialist",policy_node),("synthesis",synthesis),("validate",validate)]:
        g.add_node(name,node)
    g.add_edge(START,"supervisor")
    g.add_edge("supervisor","risk_specialist")
    g.add_edge("supervisor","graph_specialist")
    g.add_edge(["risk_specialist","graph_specialist"],"policy_specialist")
    g.add_edge("policy_specialist","synthesis")
    g.add_edge("synthesis","validate")
    g.add_edge("validate",END)
    return g.compile()

def investigate(workflow,tx_id):
    return workflow.invoke({"tx_id":tx_id})["report"]
