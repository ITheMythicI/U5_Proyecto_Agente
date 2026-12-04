"""Recompute O6 metrics solely from exported match predictions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, log_loss

LABELS = ["Empate", "Local", "Visita"]
PROB = ["p_empate", "p_local", "p_visita"]

def verify(directory: Path) -> dict:
    predictions = pd.read_csv(directory / "predictions.csv")
    results = json.loads((directory / "results.json").read_text(encoding="utf-8"))["results"]
    checked = []
    for row in results:
        subset = predictions[predictions.candidate_id == row["id"]]
        if len(subset) != 1140 or subset.match_id.duplicated().any() or set(subset.season) != {2021, 2022, 2023}:
            raise ValueError(f"incomplete_or_duplicate_candidate:{row['id']}")
        if not set(subset.actual).issubset(LABELS) or not set(subset.predicted).issubset(LABELS):
            raise ValueError("invalid_class")
        prob = subset[PROB].to_numpy(float)
        if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1), 1, atol=1e-8) or (prob < 0).any():
            raise ValueError("invalid_probabilities")
        fold_checks = []
        for fold in row["folds"]:
            group = subset[subset.season == fold["validation_year"]]
            if len(group) != fold["validation_rows"]:
                raise ValueError("fold_coverage_mismatch")
            accuracy = accuracy_score(group.actual, group.predicted)
            macro = f1_score(group.actual, group.predicted, labels=LABELS, average="macro", zero_division=0)
            if not np.isclose(accuracy, fold["accuracy"]) or not np.isclose(macro, fold["f1_macro"]):
                raise ValueError("runner_metric_mismatch")
            fold_checks.append({"season": int(fold["validation_year"]), "accuracy": float(accuracy), "f1_macro": float(macro)})
        accuracy = float(accuracy_score(subset.actual, subset.predicted))
        if not np.isclose(accuracy, row["accuracy"]):
            raise ValueError("overall_accuracy_mismatch")
        report = classification_report(subset.actual, subset.predicted, labels=LABELS, output_dict=True, zero_division=0)
        checked.append({"candidate_id": row["id"], "algorithm": row["algorithm"], "family": row["family"], "matches": len(subset), "correct": int((subset.actual == subset.predicted).sum()), "errors": int((subset.actual != subset.predicted).sum()), "accuracy": accuracy, "f1_macro": float(f1_score(subset.actual, subset.predicted, labels=LABELS, average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(subset.actual, subset.predicted)), "log_loss": float(log_loss(subset.actual, prob, labels=LABELS)), "per_class": {label: {key: report[label][key] for key in ("precision", "recall", "f1-score", "support")} for label in LABELS}, "confusion_matrix": confusion_matrix(subset.actual, subset.predicted, labels=LABELS).tolist(), "folds": fold_checks})
    if len(checked) != len(results) or set(predictions.candidate_id) != {row["id"] for row in results}:
        raise ValueError("unreported_predictions")
    payload = {"status": "verified", "labels": LABELS, "candidates": checked}
    (directory / "verificacion_accuracy.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "matrices_confusion.json").write_text(json.dumps({row["candidate_id"]: row["confusion_matrix"] for row in checked}, indent=2), encoding="utf-8")
    ranked = sorted(checked, key=lambda item: (-item["accuracy"], -item["f1_macro"]))
    pd.DataFrame([{key: item[key] for key in ("candidate_id", "algorithm", "family", "matches", "correct", "errors", "accuracy", "f1_macro", "balanced_accuracy", "log_loss")} for item in ranked]).to_csv(directory / "comparacion_antes_despues.csv", index=False)
    finalists = ranked[:min(3, len(ranked))]
    (directory / "hiperparametros_finalistas.json").write_text(json.dumps([{"candidate_id": item["candidate_id"], "algorithm": item["algorithm"], "family": item["family"], "features": next(row for row in results if row["id"] == item["candidate_id"])["features"], "outer_fold_parameters": [{"year": fold["validation_year"], "selected_by_inner_history": fold["selected_by_inner_history"]} for fold in next(row for row in results if row["id"] == item["candidate_id"])["folds"]]} for item in finalists], ensure_ascii=False, indent=2), encoding="utf-8")
    if finalists:
        sample = predictions[predictions.candidate_id == finalists[0]["candidate_id"]].sort_values(["season", "match_id"]).head(15)
        sample.to_csv(directory / "ejemplos_prediccion.csv", index=False)
    (directory / "metodologia_validacion.md").write_text("# Metodología O6\n\nSelección interna cronológica dentro de cada entrenamiento. Evaluación externa: 2021, 2022 y 2023, con 380 partidos por año. Las temporadas 2024–2026 permanecen excluidas. Estas particiones externas ya se observaron en trabajos previos y no son una prueba independiente intacta.\n", encoding="utf-8")
    (directory / "historial_mejoras.md").write_text("# Historial\n\nReferencia O5-FAST reportada: Random Forest F0, 55.00% accuracy. Los resultados O6 de este directorio usan las mismas temporadas externas; consultar comparacion_antes_despues.csv.\n", encoding="utf-8")
    (directory / "limitaciones.md").write_text("# Limitaciones\n\nLa búsqueda O6 es fija y acotada. No se incorporaron nuevas ventanas ni familias. La evaluación externa 2021–2023 ya se observó antes; 2025 queda reservado para confirmación independiente autorizada. Los ejemplos de 15 partidos siguen una regla fija por temporada e ID y no representan el accuracy general.\n", encoding="utf-8")
    return payload

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps({"verified_candidates": len(verify(args.directory)["candidates"])}, indent=2))
