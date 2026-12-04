"""Offline, sequential O5-FAST experiment runner.

The runner deliberately receives only O5 family snapshots mounted read-only.  It
does not know the operational-model directory, raw data, or reserved seasons.
Every candidate is fixed before seeing an outer validation result; model tuning
is performed only with expanding folds inside that candidate's training period.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.tree import DecisionTreeClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError:  # The launch script validates this image capability.
    LGBMClassifier = None


LABELS = ["Empate", "Local", "Visita"]
ALLOWED_SEASONS = {2019, 2020, 2021, 2022, 2023}
OUTER_YEARS = (2021, 2022, 2023)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _validate_input(input_dir: Path) -> dict:
    report_path = input_dir / "families_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    validated = {}
    for family, metadata in report["families"].items():
        parquet = input_dir / "families" / f"{family}.parquet"
        if not parquet.exists() or _sha256(parquet).lower() != str(metadata["sha256"]).lower():
            raise ValueError(f"family_integrity_failure:{family}")
        frame = pd.read_parquet(parquet, columns=["match_id", "season", "resultado_1x2"])
        seasons = {int(year) for year in frame["season"].unique()}
        if len(frame) != 1900 or seasons != ALLOWED_SEASONS or frame["match_id"].duplicated().any():
            raise ValueError(f"invalid_family_schema:{family}")
        if not set(frame["resultado_1x2"].unique()).issubset(set(LABELS)):
            raise ValueError(f"invalid_labels:{family}")
        validated[family] = {"sha256": _sha256(parquet), "rows": len(frame), "seasons": sorted(seasons)}
    return validated


def _model(name: str, parameters: dict, seed: int):
    parameters = dict(parameters)
    selected = parameters.pop("select_k", None)
    selector = [("select", SelectKBest(f_classif, k=selected))] if selected is not None else []
    if name == "LogisticRegression":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            *selector,
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1400, random_state=seed, **parameters)),
        ])
    if name == "RandomForest":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            *selector,
            ("model", RandomForestClassifier(random_state=seed, n_jobs=6, **parameters)),
        ])
    if name == "ExtraTrees":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", ExtraTreesClassifier(random_state=seed, n_jobs=6, **parameters)),
        ])
    if name == "GaussianNB":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            *selector,
            ("scale", StandardScaler()),
            ("model", GaussianNB(**parameters)),
        ])
    if name == "DecisionTree":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            *selector,
            ("model", DecisionTreeClassifier(random_state=seed, **parameters)),
        ])
    if name == "KNN":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            *selector,
            ("scale", StandardScaler()),
            ("model", KNeighborsClassifier(**parameters)),
        ])
    if name == "LightGBM" and LGBMClassifier is not None:
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", LGBMClassifier(random_state=seed, n_jobs=6, verbosity=-1, **parameters)),
        ])
    raise ValueError(f"unsupported_algorithm:{name}")


def _metric(y, prediction, probability, classes) -> dict:
    all_probability = pd.DataFrame(0.0, index=range(len(y)), columns=LABELS)
    all_probability.loc[:, classes] = probability
    report = classification_report(y, prediction, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "f1_macro": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, prediction, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "log_loss": float(log_loss(y, all_probability, labels=LABELS)),
        "coverage": 1.0,
        "confusion_matrix": confusion_matrix(y, prediction, labels=LABELS).tolist(),
        "per_class": {label: {key: float(report[label][key]) for key in ("precision", "recall", "f1-score", "support")} for label in LABELS},
    }


def _inner_select(train: pd.DataFrame, features: list[str], algorithm: str, candidates: list[dict], seed: int) -> dict:
    """Select a setting using only years earlier than the outer holdout."""
    scores = []
    for parameters in candidates:
        values = []
        for year in sorted(int(value) for value in train["season"].unique())[1:]:
            earlier = train[train["season"] < year]
            validation = train[train["season"] == year]
            if earlier.empty or validation.empty:
                continue
            fitted = _model(algorithm, parameters, seed)
            fitted.fit(earlier[features], earlier["resultado_1x2"])
            values.append(f1_score(validation["resultado_1x2"], fitted.predict(validation[features]), average="macro", zero_division=0))
        if values:
            scores.append((float(np.mean(values)), parameters))
    if not scores:
        raise ValueError("insufficient_inner_history")
    return max(scores, key=lambda item: item[0])[1]


# Fixed before run.  This is intentionally a compact plan restricted to the
# project's existing supervised algorithms, not an externally-adaptive search.
# The reference settings come from the existing training scripts where present.
def _plan() -> list[dict]:
    grids = {
        "LogisticRegression": [
            {"C": 0.2, "class_weight": None}, {"C": 1.0, "class_weight": None},
            {"C": 0.2, "class_weight": "balanced"}, {"C": 1.0, "class_weight": "balanced"},
        ],
        "RandomForest": [
            {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": None},
            {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 8, "max_features": "sqrt", "class_weight": "balanced"},
            {"n_estimators": 450, "max_depth": None, "min_samples_leaf": 8, "max_features": 0.7, "class_weight": "balanced_subsample"},
        ],
        "ExtraTrees": [
            {"n_estimators": 350, "max_depth": 8, "min_samples_leaf": 3, "max_features": "sqrt", "class_weight": None},
            {"n_estimators": 350, "max_depth": 12, "min_samples_leaf": 6, "max_features": 0.7, "class_weight": "balanced"},
            {"n_estimators": 450, "max_depth": None, "min_samples_leaf": 8, "max_features": 0.7, "class_weight": "balanced"},
        ],
        "HistGradientBoosting": [
            {"learning_rate": 0.04, "max_iter": 180, "max_leaf_nodes": 7, "l2_regularization": 1.0},
            {"learning_rate": 0.07, "max_iter": 250, "max_leaf_nodes": 15, "l2_regularization": 2.0},
            {"learning_rate": 0.10, "max_iter": 180, "max_leaf_nodes": 7, "l2_regularization": 5.0},
        ],
        "LightGBM": [
            {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 20, "subsample": 0.9, "colsample_bytree": 0.8, "class_weight": None},
            {"n_estimators": 350, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 35, "subsample": 0.9, "colsample_bytree": 0.8, "class_weight": "balanced"},
            {"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 45, "subsample": 0.8, "colsample_bytree": 0.7, "class_weight": "balanced"},
        ],
        "GaussianNB": [
            {"var_smoothing": 1e-9}, {"var_smoothing": 1e-7}, {"var_smoothing": 1e-5},
        ],
        "DecisionTree": [
            {"max_depth": 5, "min_samples_leaf": 10, "class_weight": None},
            {"max_depth": 4, "min_samples_leaf": 10, "class_weight": "balanced"},
            {"max_depth": 7, "min_samples_leaf": 20, "class_weight": "balanced"},
        ],
        "KNN": [
            {"n_neighbors": 5, "weights": "uniform", "p": 2},
            {"n_neighbors": 9, "weights": "distance", "p": 2},
            {"n_neighbors": 15, "weights": "distance", "p": 2},
        ],
    }
    references = [
        ("F0", "LogisticRegression", {"C": 1.0, "class_weight": None}, "original_standard"),
        ("F0", "LogisticRegression", {"C": 1.0, "class_weight": "balanced"}, "original_balanced"),
        ("F0", "RandomForest", {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": None}, "reference"),
        ("F0", "LightGBM", {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 20, "subsample": 0.9, "colsample_bytree": 0.8, "class_weight": None}, "reference"),
        ("F0", "GaussianNB", {"var_smoothing": 1e-9}, "original"),
        ("F0", "DecisionTree", {"max_depth": 5, "min_samples_leaf": 10, "class_weight": None}, "original"),
        ("F0", "KNN", {"n_neighbors": 5, "weights": "uniform", "p": 2}, "original"),
    ]
    optimized = [
        (family, algorithm) for algorithm, families in {
            "LogisticRegression": ("F1", "F2", "F5", "F7", "F8"),
            "RandomForest": ("F1", "F2", "F5", "F7"),
            "LightGBM": ("F1", "F2", "F5", "F7"),
            "GaussianNB": ("F1", "F8"),
            "DecisionTree": ("F1", "F8"),
            "KNN": ("F1", "F8"),
        }.items() for family in families
    ]
    plan = []
    for family, algorithm, parameters, variant in references:
        plan.append({"family": family, "algorithm": algorithm, "inner_grid": [parameters], "variant": variant})
    for family, algorithm in optimized:
        plan.append({"family": family, "algorithm": algorithm, "inner_grid": grids[algorithm], "variant": "optimized_inner_chronological"})
    return [{"id": f"O5FAST-{number:02d}", **candidate} for number, candidate in enumerate(plan, 1)]


def _run_candidate(frame: pd.DataFrame, features: list[str], candidate: dict, seed: int) -> dict:
    folds = []
    for year in OUTER_YEARS:
        train = frame[frame["season"] < year]
        validation = frame[frame["season"] == year]
        parameters = _inner_select(train, features, candidate["algorithm"], candidate["inner_grid"], seed)
        fitted = _model(candidate["algorithm"], parameters, seed)
        fitted.fit(train[features], train["resultado_1x2"])
        predicted = fitted.predict(validation[features])
        probabilities = fitted.predict_proba(validation[features])
        ordered_probabilities = pd.DataFrame(0.0, index=range(len(validation)), columns=LABELS)
        ordered_probabilities.loc[:, fitted.classes_] = probabilities
        evidence = [{"match_id": int(match_id), "season": int(year), "match_date": str(date), "actual": str(actual), "predicted": str(prediction), "p_empate": float(prob[0]), "p_local": float(prob[1]), "p_visita": float(prob[2]), "correct": bool(actual == prediction)} for match_id, date, actual, prediction, prob in zip(validation["match_id"], validation["match_date"], validation["resultado_1x2"], predicted, ordered_probabilities.to_numpy())]
        folds.append({"validation_year": year, "train_rows": len(train), "validation_rows": len(validation), "selected_by_inner_history": parameters, "predictions": evidence, **_metric(validation["resultado_1x2"], predicted, probabilities, fitted.classes_)})
    return {
        **{key: candidate[key] for key in ("id", "family", "algorithm", "variant")},
        "feature_count": len(features), "features": features, "seed": seed, "folds": folds,
        "inner_parameter_grid": candidate["inner_grid"],
        "accuracy": float(np.mean([fold["accuracy"] for fold in folds])),
        "f1_macro": float(np.mean([fold["f1_macro"] for fold in folds])),
        "balanced_accuracy": float(np.mean([fold["balanced_accuracy"] for fold in folds])),
        "draw_recall": float(np.mean([fold["per_class"]["Empate"]["recall"] for fold in folds])),
        "accuracy_std": float(np.std([fold["accuracy"] for fold in folds])),
        # Three outer fits plus 1+2+3 inner chronological fits per setting.
        "effective_model_fits": 3 + 6 * len(candidate["inner_grid"]),
    }


def _write_report(output: Path, state: dict, results: list[dict]) -> None:
    _atomic_json(output / "state.json", state)
    _atomic_json(output / "results.json", {"results": results})
    pd.DataFrame([{key: value for key, value in row.items() if key not in {"folds", "features"}} for row in results]).to_csv(output / "results.csv", index=False)
    evidence = [{"candidate_id": row["id"], "family": row["family"], "algorithm": row["algorithm"], "validation_year": fold["validation_year"], **prediction} for row in results for fold in row["folds"] for prediction in fold["predictions"]]
    pd.DataFrame(evidence, columns=["candidate_id", "family", "algorithm", "validation_year", "match_id", "season", "match_date", "actual", "predicted", "p_empate", "p_local", "p_visita", "correct"]).to_csv(output / "predictions.csv", index=False)
    ranked = sorted(results, key=lambda row: (-row["accuracy"], -row["f1_macro"], -row["draw_recall"]))
    lines = ["# O5-FAST results", "", "Results are chronological external measurements; the fixed plan was defined before this run. Inner tuning only used earlier years of each outer fold.", "", f"Completed candidates: {len(results)}.", ""]
    for row in ranked:
        lines.append(f"- {row['id']} — {row['family']} / {row['algorithm']}: accuracy {row['accuracy']:.2%}, macro F1 {row['f1_macro']:.2%}, draw recall {row['draw_recall']:.2%}, temporal SD {row['accuracy_std']:.2%}.")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-configurations", type=int, default=26)
    parser.add_argument("--max-seconds", type=int, default=2100)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.max_configurations < 1 or args.max_configurations > 100 or args.max_seconds < 60 or args.max_seconds > 6300:
        raise SystemExit("invalid_fast_budget")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    family_hashes = _validate_input(args.input_dir)
    report = json.loads((args.input_dir / "families_report.json").read_text(encoding="utf-8"))
    candidates, results, started = _plan()[:args.max_configurations], [], time.monotonic()
    state = {"state": "RUNNING", "started_at_utc": datetime.now(timezone.utc).isoformat(), "budget": {"max_configurations": args.max_configurations, "max_seconds": args.max_seconds}, "input_families": family_hashes, "completed": 0, "effective_outer_models": 0, "effective_model_fits": 0, "algorithms_in_plan": sorted({item["algorithm"] for item in candidates}), "error": None}
    _write_report(args.output_dir, state, results)
    for candidate in candidates:
        if time.monotonic() - started >= args.max_seconds:
            state["state"] = "TIME_LIMIT"
            break
        try:
            metadata = report["families"][candidate["family"]]
            frame = pd.read_parquet(args.input_dir / "families" / f"{candidate['family']}.parquet")
            row = _run_candidate(frame, list(metadata["features"]), candidate, args.seed)
            results.append(row)
            state["completed"] = len(results)
            state["effective_outer_models"] += len(OUTER_YEARS)
            state["effective_model_fits"] = state.get("effective_model_fits", 0) + row["effective_model_fits"]
            state["last_completed"] = candidate["id"]
        except Exception as exc:  # preserve all earlier results, stop safely.
            state.update({"state": "FAILED", "error": f"{type(exc).__name__}:{exc}", "failed_candidate": candidate["id"]})
            _write_report(args.output_dir, state, results)
            return 1
        _write_report(args.output_dir, state, results)
    else:
        state["state"] = "COMPLETED"
    state["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    state["elapsed_seconds"] = time.monotonic() - started
    state["target_70_reached"] = any(row["accuracy"] >= .70 and row["f1_macro"] >= .50 and row["draw_recall"] >= .20 and row["accuracy_std"] <= .06 for row in results)
    _write_report(args.output_dir, state, results)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
