"""Independently verify all completed O7 prediction exports."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, balanced_accuracy_score, log_loss

LABELS = {"1x2": ["Empate", "Local", "Visita"], "over_under": ["Over", "Under"], "btts": ["No", "Si"]}

def verify(path: Path):
    records = json.loads((path / "results.json").read_text(encoding="utf-8"))
    verified = []
    for result in records:
        mode, identifier = result["mode"], result["id"]
        data = pd.read_csv(path / f"predictions_{identifier}.csv")
        if len(data) != 1140 or data.match_id.duplicated().any() or set(data.season) != {2021, 2022, 2023}:
            raise ValueError(f"incomplete_or_duplicate:{identifier}")
        labels = LABELS[mode]
        if not set(data.actual).issubset(labels) or not set(data.predicted).issubset(labels):
            raise ValueError(f"wrong_labels:{identifier}")
        prob = data[["p_" + label.lower() for label in labels]].to_numpy(float)
        if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1), 1, atol=1e-8):
            raise ValueError(f"invalid_probabilities:{identifier}")
        fold_values = []
        for fold in result["folds"]:
            sub = data[data.season == fold["year"]]
            actual = accuracy_score(sub.actual, sub.predicted)
            if len(sub) != 380 or not np.isclose(actual, fold["accuracy"]):
                raise ValueError(f"fold_mismatch:{identifier}")
            fold_values.append(actual)
        accuracy = float(accuracy_score(data.actual, data.predicted))
        if not np.isclose(accuracy, result["accuracy"]):
            raise ValueError(f"overall_mismatch:{identifier}")
        verified.append({"id": identifier, "mode": mode, "matches": len(data), "correct": int((data.actual == data.predicted).sum()), "accuracy": accuracy, "f1_macro": float(f1_score(data.actual, data.predicted, labels=labels, average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(data.actual, data.predicted)), "log_loss": float(log_loss(data.actual, prob, labels=labels)), "confusion_matrix": confusion_matrix(data.actual, data.predicted, labels=labels).tolist(), "fold_accuracy": fold_values})
    (path / "verificacion_accuracy.json").write_text(json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8")
    (path / "matrices_confusion.json").write_text(json.dumps({v["id"]: v["confusion_matrix"] for v in verified}, indent=2), encoding="utf-8")
    return verified

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    print(json.dumps(verify(parser.parse_args().path), ensure_ascii=False, indent=2))
