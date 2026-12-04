"""Read-only O6 balanced-logistic predictions; write independent O7 diagnostic."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/experimental_phase_ml/o6_final/runs/20261130_215353"
TARGET = ROOT / "reports/experimental_phase_ml/o7_lr_balanced"
CHOICES = {"1X": {"Local", "Empate"}, "X2": {"Empate", "Visita"}, "12": {"Local", "Visita"}}

def evaluate():
    results = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))["results"]
    frame = pd.read_csv(SOURCE / "predictions.csv")
    output = []
    historical = pd.read_parquet(ROOT / "data/experimental/o5/families/F0.parquet", columns=["season", "resultado_1x2"])
    for row in results:
        if row["algorithm"] != "LogisticRegression" or any(fold["selected_by_inner_history"].get("class_weight") != "balanced" for fold in row["folds"]):
            continue
        subset = frame[frame.candidate_id == row["id"]].copy()
        if len(subset) != 1140 or subset.match_id.duplicated().any():
            raise ValueError("incomplete_predictions")
        probabilities = np.column_stack((subset.p_local + subset.p_empate, subset.p_empate + subset.p_visita, subset.p_local + subset.p_visita))
        selected = np.array(list(CHOICES))[probabilities.argmax(axis=1)]
        hit = np.array([actual in CHOICES[choice] for actual, choice in zip(subset.actual, selected)])
        train_chosen = {}
        for year in (2021, 2022, 2023):
            training = historical[historical.season < year]
            best = max(CHOICES, key=lambda key: training.resultado_1x2.isin(CHOICES[key]).mean())
            held = subset[subset.season == year]
            train_chosen[str(year)] = {"combination": best, "accuracy": float(held.actual.isin(CHOICES[best]).mean())}
        output.append({"candidate_id": row["id"], "matches": len(subset), "hits": int(hit.sum()), "accuracy": float(hit.mean()), "selection_frequency": {key: int((selected == key).sum()) for key in CHOICES}, "constant_baselines": {key: float(subset.actual.isin(values).mean()) for key, values in CHOICES.items()}, "training_selected_constant": train_chosen, "by_season": {str(year): float(hit[subset.season.to_numpy() == year].mean()) for year in (2021, 2022, 2023)}})
    if not output:
        raise ValueError("no_verified_balanced_candidates")
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "double_chance_o6_balanced.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output

if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
