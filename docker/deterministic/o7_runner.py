"""Chronological O7 experiments using balanced logistic regression only."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, log_loss, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, PolynomialFeatures, SplineTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator,TransformerMixin
from functools import partial

TARGETS = {"1x2": "resultado_1x2", "over_under": "target_over_under", "btts": "target_btts"}
LABELS = {"1x2": ["Empate", "Local", "Visita"], "over_under": ["Over", "Under"], "btts": ["No", "Si"]}

class RedundancyFilter(BaseEstimator,TransformerMixin):
    """Training-only removal of constants, duplicates and correlated columns."""
    def __init__(self,threshold=.95):self.threshold=threshold
    def fit(self,X,y=None):
        values=np.asarray(X,dtype=float);self.keep_indices_=[]
        for index in range(values.shape[1]):
            column=values[:,index]
            if np.nanstd(column)<1e-12:continue
            if any(abs(np.corrcoef(column,values[:,prior])[0,1])>self.threshold for prior in self.keep_indices_):continue
            self.keep_indices_.append(index)
        if not self.keep_indices_:raise ValueError('no_features_after_redundancy_filter')
        return self
    def transform(self,X):return np.asarray(X)[:,self.keep_indices_]

def atomic_json(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)

def model(config):
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=False)), ("scale", StandardScaler() if config["scaler"] == "standard" else RobustScaler())]
    if config.get('correlation_threshold'):
        steps.append(('dedupe',RedundancyFilter(config['correlation_threshold'])))
    if config.get("select_k"):
        scoring=f_classif if config.get("selection","f") == "f" else partial(mutual_info_classif,random_state=42)
        steps.append(("select",SelectKBest(scoring,k=config["select_k"])))
    if config.get("pca"):
        steps.append(("pca",PCA(n_components=config["pca"],random_state=42)))
    if config.get("spline"):
        steps.append(("spline",SplineTransformer(n_knots=4,degree=2,include_bias=False)))
    if config["interaction"]:
        steps.append(("interact", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)))
    extra={"l1_ratio":config["l1_ratio"]} if config["penalty"]=="elasticnet" else {}
    steps.append(("model", LogisticRegression(C=config["C"], penalty=config["penalty"], solver="saga", class_weight="balanced", max_iter=config.get("max_iter",1600), random_state=42, **extra)))
    return Pipeline(steps)

def configs():
    return [{"C": C, "penalty": penalty, "scaler": scaler, "interaction": interaction} for interaction in (False, True) for penalty in ("l2", "l1") for scaler in ("standard", "robust") for C in (.03, .3, 3.)]

def temporal_training(train,held,policy):
    if not policy:return train,None
    cutoff=pd.to_datetime(held.match_date,utc=True).min()
    age=(cutoff-pd.to_datetime(train.match_date,utc=True)).dt.total_seconds()/86400
    if (age<=0).any():raise ValueError('noncausal_training_date')
    if policy.get('recent_days'):
        train=train.loc[age<=policy['recent_days']]
        age=age.loc[train.index]
    if train.empty or train.resultado_1x2.nunique()<3:raise ValueError('insufficient_temporal_training')
    weights=np.exp(-np.log(2)*age.to_numpy()/policy['half_life']) if policy.get('half_life') else None
    if weights is not None:weights=weights/weights.mean()
    return train,weights

def features(frame, variant):
    base = [c for c in frame if c not in {"match_id", "season", "match_date", "resultado_1x2", "home_score", "away_score", "target_over_under", "target_btts"}]
    if variant == "new":
        # A controlled 14-feature group, allowing interpretable interactions.
        names = ["home_elo_pre", "away_elo_pre", "home_pts_ult5", "away_pts_ult5", "home_gf_r3", "away_gf_r3", "home_ga_r3", "away_ga_r3", "home_gf_r10", "away_gf_r10", "home_draw_r3", "away_draw_r3", "home_over_r10", "away_over_r10"]
        return names
    return [c for c in base if c not in set(frame.columns[-26:])]

def inner(train, columns, target, grid, strict_convergence=False, warning_log=None, policy=None):
    scores = []
    for config in grid:
        fold_scores = []
        for year in sorted(train.season.unique())[1:]:
            earlier, held = train[train.season < year], train[train.season == year]
            earlier,weights=temporal_training(earlier,held,policy)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always',ConvergenceWarning)
                fitted = model(config).fit(earlier[columns], earlier[target],**({'model__sample_weight':weights} if weights is not None else {}))
            nonconverged=any(issubclass(w.category,ConvergenceWarning) for w in captured) or any(fitted[-1].n_iter_>=fitted[-1].max_iter)
            if nonconverged and warning_log is not None:warning_log.append({'phase':'inner','year':int(year),'config':config,'n_iter':fitted[-1].n_iter_.tolist(),'max_iter':fitted[-1].max_iter})
            if nonconverged and strict_convergence:
                fold_scores=[]
                break
            fold_scores.append(f1_score(held[target], fitted.predict(held[columns]), average="macro", zero_division=0))
        if len(fold_scores)==len(sorted(train.season.unique())[1:]):scores.append((float(np.mean(fold_scores)), config))
    if not scores:raise ValueError('no_converged_internal_candidate')
    return max(scores, key=lambda item: item[0])[1]

def run(source: Path, output: Path, max_seconds: int, snapshot_name="features_o7.parquet", variants_by_mode=None, feature_builder=None, configuration_grid=None, manifest_name="manifest.json", strict_convergence=False, policy_builder=None):
    manifest = json.loads((source / manifest_name).read_text(encoding="utf-8"))
    data_path = source / snapshot_name
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("snapshot_hash_mismatch")
    frame = pd.read_parquet(data_path)
    if set(frame.season) != set(range(2019, 2024)) or len(frame) != 1900 or frame.match_id.duplicated().any():
        raise ValueError("reserved_or_incomplete_data")
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    outcomes = []
    warning_log=[]
    variants_by_mode = variants_by_mode or {mode: ("original", "new") for mode in TARGETS}
    feature_builder = feature_builder or features
    configuration_grid = configuration_grid or configs
    expected_count = sum(len(variants_by_mode[mode]) for mode in TARGETS)
    for mode, target in TARGETS.items():
        for variant in variants_by_mode[mode]:
            columns = feature_builder(frame, variant)
            policy=policy_builder(variant) if policy_builder else None
            grid = configuration_grid() if variant != "original" and mode == "1x2" else [c for c in configuration_grid() if not c["interaction"]][:6]
            grid = [setting for setting in grid if setting.get("select_k",0) <= len(columns)]
            rows = []
            fold_metrics = []
            for year in (2021, 2022, 2023):
                if time.monotonic() - start > max_seconds:
                    break
                train, held = frame[frame.season < year], frame[frame.season == year]
                full_train=train
                train,weights=temporal_training(full_train,held,policy)
                try:
                    selected = inner(full_train, columns, target, grid, strict_convergence=strict_convergence, warning_log=warning_log, policy=policy)
                except ValueError:
                    atomic_json(output / "convergence_warnings.json",warning_log)
                    raise
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always',ConvergenceWarning)
                    fitted = model(selected).fit(train[columns], train[target],**({'model__sample_weight':weights} if weights is not None else {}))
                nonconverged=any(issubclass(w.category,ConvergenceWarning) for w in captured) or any(fitted[-1].n_iter_>=fitted[-1].max_iter)
                if nonconverged:
                    warning_log.append({'phase':'outer','year':int(year),'variant':variant,'config':selected,'n_iter':fitted[-1].n_iter_.tolist(),'max_iter':fitted[-1].max_iter})
                    if strict_convergence:
                        atomic_json(output / "convergence_warnings.json",warning_log)
                        raise ValueError('selected_candidate_not_converged')
                probabilities = fitted.predict_proba(held[columns])
                predicted = fitted.predict(held[columns])
                class_order = list(fitted.classes_)
                per_class = classification_report(held[target], predicted, labels=LABELS[mode], output_dict=True, zero_division=0)
                fold_metrics.append({"year": year, "accuracy": float(accuracy_score(held[target], predicted)), "f1_macro": float(f1_score(held[target], predicted, average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(held[target], predicted)), "confusion_matrix": confusion_matrix(held[target], predicted, labels=LABELS[mode]).tolist(), "recall": {label: per_class[label]["recall"] for label in LABELS[mode]}, "parameters": selected, "classes": class_order,"n_iter":fitted[-1].n_iter_.tolist(),"max_iter":fitted[-1].max_iter,"converged":not nonconverged,"training_policy":policy,"sample_weight_min_max":([float(weights.min()),float(weights.max())] if weights is not None else None),"features_after_redundancy":([columns[i] for i in fitted.named_steps['dedupe'].keep_indices_] if 'dedupe' in fitted.named_steps else columns)})
                for item, actual, guess, prob in zip(held.itertuples(), held[target], predicted, probabilities):
                    record = {"match_id": int(item.match_id), "season": year, "match_date": str(item.match_date), "actual": actual, "predicted": guess, "correct": bool(actual == guess), "home_score": int(item.home_score), "away_score": int(item.away_score)}
                    record.update({"p_" + label.lower(): float(prob[class_order.index(label)]) for label in LABELS[mode]})
                    rows.append(record)
            if len(fold_metrics) != 3:
                break
            identifier = f"{mode}_{variant}"
            pd.DataFrame(rows).to_csv(output / f"predictions_{identifier}.csv", index=False)
            outcomes.append({"id": identifier, "mode": mode, "variant": variant, "features": columns, "folds": fold_metrics, "accuracy": float(np.mean([x["accuracy"] for x in fold_metrics])), "f1_macro": float(np.mean([x["f1_macro"] for x in fold_metrics]))})
            atomic_json(output / "results.json",outcomes)
            atomic_json(output / "convergence_warnings.json",warning_log)
            pd.DataFrame([{k: v for k, v in item.items() if k not in ("features", "folds")} for item in outcomes]).to_csv(output / "results.csv", index=False)
            atomic_json(output / "state.json",{"completed": len(outcomes), "elapsed_seconds": time.monotonic() - start, "state": "RUNNING"})
    atomic_json(output / "state.json",{"completed": len(outcomes), "elapsed_seconds": time.monotonic() - start, "state": "COMPLETED" if len(outcomes) == expected_count else "TIME_LIMIT"})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=3000)
    args = parser.parse_args()
    run(args.input, args.output, args.max_seconds)
