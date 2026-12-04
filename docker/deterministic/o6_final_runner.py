"""O6: fixed, restricted extension of the audited O5 chronological runner."""
from __future__ import annotations
import sys
import o5_fast_runner as base

ALLOWED = {"LogisticRegression", "RandomForest", "GaussianNB", "DecisionTree", "KNN"}

def plan():
    source = base._plan()
    # F1 and F8 have identical bytes. Keep F1 and omit the equivalent F8 runs.
    selected = [dict(item) for item in source if item["algorithm"] in ALLOWED and item["family"] != "F8"]
    # O6 search is intentionally bounded and follows the original baseline runs.
    for item in selected:
        item["id"] = item["id"].replace("O5FAST", "O6")
        if item["algorithm"] == "RandomForest" and item["variant"] == "optimized_inner_chronological":
            item["inner_grid"] = item["inner_grid"] + [
                {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 12, "max_features": "sqrt", "class_weight": None},
                {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 16, "max_features": 0.7, "class_weight": "balanced"},
                {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 12, "max_features": "sqrt", "class_weight": {"Empate": 1.4, "Local": 1.0, "Visita": 1.0}},
                {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 8, "max_features": "sqrt", "class_weight": None, "select_k": 20},
                {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 12, "max_features": 0.7, "class_weight": "balanced", "select_k": 30},
            ]
        if item["algorithm"] == "LogisticRegression" and item["variant"] == "optimized_inner_chronological":
            weight = item["inner_grid"]
            item["inner_grid"] = weight + [
                {"C": 0.03, "class_weight": None},
                {"C": 3.0, "class_weight": None},
                {"C": 0.1, "class_weight": "balanced"},
                {"C": 0.1, "class_weight": None, "select_k": 20},
                {"C": 1.0, "class_weight": "balanced", "select_k": 30},
                {"C": 0.3, "class_weight": None, "penalty": "l1", "solver": "saga", "select_k": 25},
            ]
        if item["algorithm"] == "KNN" and item["variant"] == "optimized_inner_chronological":
            item["inner_grid"] += [{"n_neighbors": 11, "weights": "distance", "p": 1, "select_k": 20}]
        if item["algorithm"] == "GaussianNB" and item["variant"] == "optimized_inner_chronological":
            item["inner_grid"] += [{"var_smoothing": 1e-7, "select_k": 20}]
        if item["algorithm"] == "DecisionTree" and item["variant"] == "optimized_inner_chronological":
            item["inner_grid"] += [{"max_depth": 4, "min_samples_leaf": 16, "ccp_alpha": 0.001, "class_weight": "balanced", "select_k": 25}]
    if any(item["algorithm"] not in ALLOWED for item in selected):
        raise ValueError("forbidden_algorithm")
    return selected

if __name__ == "__main__":
    if "--max-seconds" in sys.argv and int(sys.argv[sys.argv.index("--max-seconds") + 1]) > 6300:
        raise SystemExit("o6_experiment_budget_exceeded")
    original_plan = plan()
    base._plan = lambda: original_plan
    raise SystemExit(base.main())
