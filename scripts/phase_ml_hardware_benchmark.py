"""Synthetic-only CPU/GPU benchmark. It never opens project datasets."""
from __future__ import annotations

import argparse, json, os, time
from datetime import datetime, timezone
from pathlib import Path

parser = argparse.ArgumentParser(); parser.add_argument("--threads", type=int, required=True); parser.add_argument("--gpu", action="store_true")
args = parser.parse_args()
# One estimator is benchmarked at a time.  Its OpenMP pool gets the requested
# width; BLAS/NumExpr stay single-threaded to avoid nested parallelism.
os.environ["OMP_NUM_THREADS"] = str(args.threads)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

x, y = make_classification(n_samples=8000, n_features=32, n_informative=18, n_redundant=6, n_classes=3, random_state=42)
models = {
    "random_forest": RandomForestClassifier(n_estimators=80,max_depth=8,min_samples_leaf=3,n_jobs=args.threads,random_state=42),
    "xgboost": XGBClassifier(n_estimators=80,max_depth=6,learning_rate=.08,subsample=.8,colsample_bytree=.8,objective="multi:softprob",eval_metric="mlogloss",n_jobs=args.threads,device="cuda" if args.gpu else "cpu",random_state=42),
    "lightgbm": LGBMClassifier(n_estimators=80,num_leaves=31,learning_rate=.08,n_jobs=args.threads,device_type="gpu" if args.gpu else "cpu",verbosity=-1,random_state=42),
}
results=[]
for name, model in models.items():
    started=time.perf_counter()
    try:
        model.fit(x,y); p=model.predict_proba(x[:256]);
        results.append({"model":name,"status":"ok","seconds":round(time.perf_counter()-started,4),"probabilities_valid":bool(np.allclose(p.sum(axis=1),1.0)),"shape":list(p.shape)})
    except Exception as exc:
        results.append({"model":name,"status":"unsupported_or_failed","error":f"{type(exc).__name__}: {exc}","seconds":round(time.perf_counter()-started,4)})
out=Path("reports/experimental_phase_ml/hardware"); out.mkdir(parents=True,exist_ok=True)
path=out/f"synthetic_{'gpu' if args.gpu else 'cpu'}_{args.threads}.json"
path.write_text(json.dumps({"created_at_utc":datetime.now(timezone.utc).isoformat(),"threads":args.threads,"gpu":args.gpu,"samples":8000,"features":32,"results":results},indent=2),encoding="utf8")
print(path); print(json.dumps(results))
