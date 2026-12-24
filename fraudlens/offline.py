"""No-key grounded extractive investigator. Not an LLM."""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool

class NoteState(TypedDict,total=False):
    start:bool
    risk:dict
    graph:dict
    policy:dict
    summary:list

def run_offline(report,mode="multi"):
    @tool
    def risk()->dict:
        """Extract score and sensitivity from case."""
        r=report["risk"]
        return {"citation":"E-RISK","text":f"Model score {r['score']:.3f}; review threshold {r['threshold']:.3f}. Not a real fraud probability."}
    @tool
    def graph()->dict:
        """Extract observed graph facts."""
        g=report["graph"]
        return {"citation":"E-GRAPH","text":f"{g['prior_linked_account_count']} other accounts linked to the device in past observations. Links are not proof."}
    @tool
    def policy()->dict:
        """Extract cited policy evidence without inventing claims."""
        return {"citations":[p["id"] for p in report["policies"]],"text":" ".join(p["text"] for p in report["policies"])}
    if mode=="single":
        # Sequential single controller baseline; equivalent evidence budget.
        notes=[t.invoke({}) for t in (risk,graph,policy)]
    elif mode=="multi":
        g=StateGraph(NoteState)
        for name,t in [("risk",risk),("graph",graph),("policy",policy)]:
            def make_node(key,tool):
                def node(_): return {key:tool.invoke({})}
                return node
            g.add_node(name+"_node",make_node(name,t)); g.add_edge(START,name+"_node")
        g.add_node("synthesize",lambda s:{"summary":[s["risk"],s["graph"],s["policy"]]})
        g.add_edge(["risk_node","graph_node","policy_node"],"synthesize"); g.add_edge("synthesize",END)
        notes=g.compile().invoke({"start":True})["summary"]
    else: raise ValueError("Invalid offline mode")
    return {"engine":"extractive_offline","mode":mode,"notes":notes,
            "tool_calls":["risk","graph","policy"],"tokens":None}
