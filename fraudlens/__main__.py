import argparse,json
from .data import generate,save_data
from .ml import train

def main():
    p=argparse.ArgumentParser(description="Multi-Agent Fraud Investigation System")
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare"); a.add_argument("--n",type=int,default=12000); a.add_argument("--seed",type=int,default=42)
    a=sub.add_parser("investigate"); a.add_argument("tx_id"); a.add_argument("--llm-model"); a.add_argument("--multi-agent",action="store_true")
    a=sub.add_parser("evaluate"); a.add_argument("--n",type=int,default=80); a.add_argument("--seed",type=int,default=42)
    a=sub.add_parser("evaluate-llm"); a.add_argument("--llm-model",required=True); a.add_argument("--n",type=int,default=3); a.add_argument("--seed",type=int,default=42); a.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.command=="prepare":
        df=generate(args.n,args.seed); save_data(df); result=train(df,args.seed)
    elif args.command=="investigate":
        from .workflow import build_workflow,investigate
        result=investigate(build_workflow(),args.tx_id)
        if args.llm_model:
            from .agent import optional_agent, optional_multi_agent
            result["llm"]=(optional_multi_agent if args.multi_agent else optional_agent)(result,args.llm_model)
        elif args.multi_agent:
            p.error("--multi-agent requires --llm-model")
    elif args.command=="evaluate-llm":
        import os
        if not os.getenv("GROQ_API_KEY"): p.error("Set GROQ_API_KEY locally before running paid evaluation.")
        from .llm_eval import live_eval
        result=live_eval(args.llm_model,args.n,args.seed,resume=args.resume)
    else:
        from .evaluate import evaluate
        result=evaluate(args.n,args.seed)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
