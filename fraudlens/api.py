from functools import lru_cache
import os,json
from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .workflow import build_workflow,investigate
from .data import ROOT,ART,list_cases
from .offline import run_offline
app=FastAPI(title="Multi-Agent Financial Fraud Investigation System",version="2.3.0")
app.mount("/static",StaticFiles(directory=ROOT/"web"),name="static")
@lru_cache(maxsize=4)
def workflow(mode="graph"): return build_workflow(mode,os.getenv("FRAUDLENS_EMBEDDING_MODEL") or None)
@app.get("/",include_in_schema=False)
def home(): return FileResponse(ROOT/"web/index.html")
@app.get("/health")
def health(): return {"status":"ok","mode":"synthetic only","ready":(ART/"model.joblib").exists(),
 "llm_enabled":bool(os.getenv("GROQ_API_KEY") and os.getenv("FRAUDLENS_LLM_MODEL") and os.getenv("FRAUDLENS_ENABLE_LLM_HTTP")=="1")}
@app.get("/cases")
def cases(limit:int=Query(30,ge=1,le=100),offset:int=Query(0,ge=0),search:str=Query("",max_length=30)):
    if not (ART/"transactions.sqlite").exists(): raise HTTPException(503,"Run prepare first")
    return list_cases(limit,offset,search)
@app.get("/benchmarks")
def benchmarks():
    def load(name):
        file=ART/name
        return json.loads(file.read_text()) if file.exists() else None
    return {"ml":load("ml_metrics.json"),"workflow":load("workflow_metrics.json"),
            "llm":load("llm_metrics_paced.json")}
@app.get("/investigations/{tx_id}")
def case(tx_id:str, retrieval:str="graph", investigator:str="multi"):
    if retrieval not in ("lexical","semantic","hybrid","graph") or investigator not in ("single","multi"):
        raise HTTPException(422,"Invalid mode")
    try:
        r=investigate(workflow(retrieval),tx_id)
        return {**r,"investigator":run_offline(r,investigator)}
    except KeyError: raise HTTPException(404,"Unknown transaction ID")
    except FileNotFoundError: raise HTTPException(503,"Run python -m fraudlens prepare first")
@app.post("/investigations/{tx_id}/llm")
def llm_case(tx_id:str, mode:str="multi", retrieval:str="graph"):
    model=os.getenv("FRAUDLENS_LLM_MODEL")
    if mode not in ("single","multi"): raise HTTPException(422,"Invalid mode")
    if not model or not os.getenv("GROQ_API_KEY") or os.getenv("FRAUDLENS_ENABLE_LLM_HTTP")!="1":
        raise HTTPException(503,"Live LLM is disabled; configure server environment.")
    r=case(tx_id,retrieval=retrieval,investigator=mode)
    try:
        from .agent import optional_agent,optional_multi_agent
        result=(optional_multi_agent if mode=="multi" else optional_agent)(r,model)
        return {**result,"context":{"tx_id":tx_id,"retrieval":retrieval,"mode":mode,"model_requested":model}}
    except Exception as exc:
        from .provider import is_rate_limit,rate_details
        if is_rate_limit(exc):
            reason,delay=rate_details(exc)
            message="Provider quota reached: "+reason+". Restart server after the quota resets."
            if delay is not None: message+=f" Provider retry-after: {delay:.0f}s."
            raise HTTPException(429,message) from exc
        raise HTTPException(502,"LLM investigation failed or exceeded its limit. Structured offline report is unchanged.")
