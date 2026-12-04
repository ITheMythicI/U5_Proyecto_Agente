"""CPU/GPU XGBoost synthetic comparison; no project dataset is opened."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sklearn.datasets import make_classification
from xgboost import XGBClassifier

x,y=make_classification(n_samples=8000,n_features=32,n_informative=18,n_redundant=6,n_classes=3,random_state=42)
results=[]
for device in ("cpu","cuda"):
    model=XGBClassifier(n_estimators=80,max_depth=6,learning_rate=.08,subsample=.8,colsample_bytree=.8,objective="multi:softprob",eval_metric="mlogloss",n_jobs=8,device=device,random_state=42)
    started=time.perf_counter()
    try:
        model.fit(x,y); p=model.predict_proba(x[:256])
        results.append({"device":device,"status":"ok","seconds":round(time.perf_counter()-started,4),"probabilities_valid":bool(np.allclose(p.sum(axis=1),1.0))})
    except Exception as exc:
        results.append({"device":device,"status":"unsupported_or_failed","seconds":round(time.perf_counter()-started,4),"error":f"{type(exc).__name__}: {exc}"})
path=Path("reports/experimental_phase_ml/hardware/xgboost_cpu_gpu.json");path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(results,indent=2),encoding="utf8")
print(json.dumps(results))
