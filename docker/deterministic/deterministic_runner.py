"""Offline deterministic runner for synthetic fixtures and historical snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
except ImportError:  # checked by the manual Docker validation
    LGBMClassifier = None

RESERVED = {2024, 2025, 2026}
LABELS = ["Empate", "Local", "Visita"]
PHASES = {"D1_E4_internal", "D2_lineups", "D3_events", "D4_combined", "D5_tuning"}
ALGORITHMS = {"LogisticRegression", "RandomForest", "LightGBM"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model(name: str, seed: int, tuning: int = 0):
    if tuning not in {0, 1, 2}:
        raise ValueError("invalid_tuning_index")
    if name == "LogisticRegression":
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1200, random_state=seed))])
    if name == "RandomForest":
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=(8, 12, 18)[tuning], max_features="sqrt", n_jobs=6, random_state=seed))])
    if name == "LightGBM" and LGBMClassifier is not None:
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("model", LGBMClassifier(n_estimators=250, learning_rate=(.03, .05, .08)[tuning], num_leaves=(7, 15, 31)[tuning], n_jobs=6, random_state=seed, verbosity=-1))])
    raise ValueError("unavailable_or_unapproved_algorithm")


def _metrics(y: pd.Series, pred: np.ndarray, probability: np.ndarray, classes: np.ndarray) -> dict:
    full = pd.DataFrame(0.0, index=range(len(y)), columns=LABELS)
    full.loc[:, classes] = probability
    report = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)), "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)), "log_loss": float(log_loss(y, full, labels=LABELS)), "coverage": 1.0, "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(), "per_class": {label: {key: float(report[label][key]) for key in ("precision", "recall", "f1-score")} for label in LABELS}}


def _historical(args: argparse.Namespace) -> dict:
    if args.manifest is None:
        raise ValueError("historical_manifest_required")
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    years = set(manifest.get("seasons", []))
    if manifest.get("kind") != "u5_historical_snapshot_v1" or not years or years & RESERVED or not years.issubset({2019, 2020, 2021, 2022, 2023}):
        raise ValueError("reserved_or_invalid_season")
    phase, algorithm = manifest.get("phase"), manifest.get("algorithm")
    if phase not in PHASES or algorithm not in ALGORITHMS:
        raise ValueError("unapproved_phase_or_algorithm")
    frame = pd.read_parquet(args.input)
    if {"match_id", "season", "match_date", "resultado_1x2"} - set(frame.columns) or not set(frame.season.unique()).issubset(years) or frame.match_id.duplicated().any() or frame.season.isin(RESERVED).any():
        raise ValueError("invalid_historical_schema")
    features = list(manifest.get("features", []))
    if not features or not set(features).issubset(frame.columns):
        raise ValueError("invalid_feature_contract")
    if phase == "D1_E4_internal" and (len(features) != 43 or any(x.startswith(("home_lineup", "away_lineup", "home_events", "away_events")) for x in features)):
        raise ValueError("d1_must_use_frozen_e4_43")
    needed = {"D2_lineups": "lineup_", "D3_events": "events_"}.get(phase)
    if needed and not any(needed in column for column in features):
        raise ValueError("phase_feature_family_missing")
    if phase == "D5_tuning" and algorithm not in {"RandomForest", "LightGBM"}:
        raise ValueError("d5_requires_tree_algorithm")
    folds, started = [], time.monotonic()
    for year in (2021, 2022, 2023):
        train, validation = frame[frame.season < year], frame[frame.season == year]
        if train.empty or validation.empty:
            continue
        model = _model(algorithm, int(manifest.get("seed", 42)), int(manifest.get("tuning_index", 0)))
        model.fit(train[features], train["resultado_1x2"])
        prediction = model.predict(validation[features])
        folds.append({"validation_year": year, "train_rows": len(train), "validation_rows": len(validation), **_metrics(validation["resultado_1x2"], prediction, model.predict_proba(validation[features]), model.classes_)})
    if not folds:
        raise ValueError("no_chronological_folds")
    return {"kind": "historical_metrics", "phase": phase, "algorithm": algorithm, "features": features, "seasons": sorted(years), "input_sha256": _sha(args.input), "manifest_sha256": _sha(args.manifest), "folds": folds, "accuracy": float(np.mean([x["accuracy"] for x in folds])), "f1_macro": float(np.mean([x["f1_macro"] for x in folds])), "accuracy_std": float(np.std([x["accuracy"] for x in folds])), "seconds": time.monotonic() - started, "reserved_seasons_blocked": True, "target_match_lineups_used": False, "target_match_events_used": False}


def _synthetic(args: argparse.Namespace) -> dict:
    payload = json.loads(args.input.read_text(encoding="utf8"))
    if payload.get("kind") != "synthetic" or RESERVED.intersection(payload.get("seasons", [])):
        raise ValueError("reserved_season")
    x, y = np.asarray(payload["x"], dtype=float), np.asarray(payload["y"])
    split = int(payload.get("split", len(y) // 2))
    if len(x) != len(y) or split < 3 or split >= len(y):
        raise ValueError("invalid_synthetic_payload")
    model = LogisticRegression(max_iter=300, random_state=int(payload.get("seed", 42))).fit(x[:split], y[:split])
    pred = model.predict(x[split:])
    return {"kind": "synthetic_metrics", "seasons": payload["seasons"], "seed": int(payload.get("seed", 42)), "accuracy": float(accuracy_score(y[split:], pred)), "f1_macro": float(f1_score(y[split:], pred, average="macro", zero_division=0)), "confusion_matrix": confusion_matrix(y[split:], pred, labels=sorted(set(y.tolist()))).tolist(), "labels": sorted(set(y.tolist())), "input_sha256": _sha(args.input)}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--input", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); parser.add_argument("--manifest", type=Path); parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    try:
        result = _synthetic(args) if args.synthetic else _historical(args)
    except (ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
