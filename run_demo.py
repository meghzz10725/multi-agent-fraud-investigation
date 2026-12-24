"""Create artifacts if missing, then start local dashboard. No external calls."""
from fraudlens.data import ART,generate,save_data
from fraudlens.ml import train
def main():
    if not (ART/"model.joblib").exists() or not (ART/"transactions.sqlite").exists():
        print("Preparing seeded synthetic dataset and model...")
        df=generate(12000,42);save_data(df);train(df,42)
    if not (ART/"workflow_metrics.json").exists():
        from fraudlens.evaluate import evaluate
        print("Running evaluation...")
        evaluate(80,42)
    import uvicorn
    print("Open http://127.0.0.1:8000")
    uvicorn.run("fraudlens.api:app",host="127.0.0.1",port=8000)
if __name__=="__main__": main()
