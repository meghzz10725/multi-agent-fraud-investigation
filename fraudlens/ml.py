import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
    precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix)
from .data import ART, FEATURES, BASE_FEATURES

def metrics(y,p,threshold):
    pred=p>=threshold
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
        precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),brier=float(brier_score_loss(y,p)),
        confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())
def tune(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[np.argmax(f1)])
def train(df,seed=42):
    n=len(df); tr,val,test=df.iloc[:int(n*.6)],df.iloc[int(n*.6):int(n*.8)],df.iloc[int(n*.8):]
    if any(x.is_fraud.nunique()!=2 for x in (tr,val,test)): raise ValueError("Both labels required per split.")
    logistic=lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed))
    forest=lambda:RandomForestClassifier(n_estimators=120,min_samples_leaf=8,random_state=seed,n_jobs=1)
    candidates={"logistic_base":(logistic(),BASE_FEATURES),"forest_base":(forest(),BASE_FEATURES),
        "logistic_enhanced":(logistic(),FEATURES),"forest_enhanced":(forest(),FEATURES),
        "boosted_enhanced":(HistGradientBoostingClassifier(max_iter=100,l2_regularization=2,random_state=seed),FEATURES)}
    result={"seed":seed,"n":n,"train_n":len(tr),"validation_n":len(val),"test_n":len(test),
        "test_prevalence":float(test.is_fraud.mean()),"models":{}}
    fitted={}
    for name,(m,f) in candidates.items():
        m.fit(tr[f],tr.is_fraud); p=m.predict_proba(val[f])[:,1]; t=tune(val.is_fraud,p)
        fitted[name]=(m,f,t); result["models"][name]={"threshold":t,"features":f,"validation":metrics(val.is_fraud,p,t)}
    winner=max(fitted,key=lambda n:result["models"][n]["validation"]["average_precision"])
    for name,(m,f,t) in fitted.items():
        result["models"][name]["test"]=metrics(test.is_fraud,m.predict_proba(test[f])[:,1],t)
    result["selected"]=winner
    result["constant_baseline_test"]=metrics(test.is_fraud,np.full(len(test),tr.is_fraud.mean()),.5)
    m,f,t=fitted[winner]
    # Save training medians for one-feature-at-a-time score sensitivity (not causal attribution).
    ART.mkdir(exist_ok=True)
    joblib.dump({"model":m,"features":f,"threshold":t,"name":winner,"medians":tr[f].median().to_dict()},ART/"model.joblib")
    (ART/"ml_metrics.json").write_text(json.dumps(result,indent=2))
    return result
def score(tx,bundle):
    f=bundle["features"]; base=pd.DataFrame([tx])[f]; m=bundle["model"]
    p=float(m.predict_proba(base)[0,1])
    variants=pd.concat([base.assign(**{k:bundle["medians"][k]}) for k in f],ignore_index=True)
    deltas=p-m.predict_proba(variants)[:,1]
    sensitivity=sorted([{"feature":k,"score_delta":float(v),"observed":float(tx[k]),"reference":float(bundle["medians"][k])}
        for k,v in zip(f,deltas)],key=lambda d:-abs(d["score_delta"]))[:3]
    return {"id":"E-RISK","score":p,"threshold":bundle["threshold"],"model":bundle["name"],
        "review_flag":p>=bundle["threshold"],"sensitivity":sensitivity,
        "note":"Synthetic model score, not calibrated real-world probability. Sensitivity is non-causal; replacing correlated features may be unrealistic."}
