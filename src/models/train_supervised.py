"""
Pipeline de Modelado Supervisado Alineado con el Temario de Clase (1X2).
Compara exclusivamente los algoritmos documentados en clase:
1. Baseline (Clase Mayoritaria / DummyClassifier)
2. Regresión Logística Estándar
3. Regresión Logística Multinomial Balanceada (Modelo Campeón Operativo)
4. Gaussian Naive Bayes (GaussianNB)
5. Árbol de Decisión (DecisionTreeClassifier)
6. K-Nearest Neighbors (KNeighborsClassifier)

Garantiza partición temporal estricta y causal (Train: 2022-2023, Test: 2024).
StandardScaler se ajusta exclusivamente con el conjunto de entrenamiento (cero fuga).
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

import pandas as pd
import numpy as np
import duckdb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    log_loss,
    classification_report,
    confusion_matrix
)

# Ajustar PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LAKEHOUSE_DB_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SupervisedModelingClass")

MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Lista estricta de variables predictoras (100% pre-partido, cero fuga temporal)
FEATURE_COLS = [
    "home_pts_ult5", "home_gf_ult5", "home_ga_ult5", "home_gd_ult5", "home_games_tracked",
    "away_pts_ult5", "away_gf_ult5", "away_ga_ult5", "away_gd_ult5", "away_games_tracked",
    "diff_pts_ult5", "diff_gd_ult5",
    "home_cum_pts", "home_cum_gf", "home_cum_ga", "home_cum_pj", "home_cum_ppg",
    "away_cum_pts", "away_cum_gf", "away_cum_ga", "away_cum_pj", "away_cum_ppg",
    "diff_cum_ppg",
    "home_rest_days", "away_rest_days", "diff_rest_days"
]
TARGET_COL = "resultado_1x2"
CLASSES = sorted(["Local", "Empate", "Visita"])  # ['Empate', 'Local', 'Visita'] orden lexicográfico oficial


def load_train_test_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Carga los datos de matches_features desde DuckDB y realiza la separación temporal estricta."""
    con = duckdb.connect(str(LAKEHOUSE_DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM matches_features ORDER BY match_date ASC").fetchdf()
    con.close()

    train_mask = df["split_set"] == "train"
    test_mask = df["split_set"] == "test"

    X_train = df.loc[train_mask, FEATURE_COLS].copy()
    y_train = df.loc[train_mask, TARGET_COL].copy()

    X_test = df.loc[test_mask, FEATURE_COLS].copy()
    y_test = df.loc[test_mask, TARGET_COL].copy()

    logger.info(f"Dataset cargado: Train={X_train.shape} (760), Test={X_test.shape} (380)")
    logger.info(f"Variables predictoras ({len(FEATURE_COLS)}): {FEATURE_COLS}")
    return X_train, X_test, y_train, y_test


def evaluate_model(name: str, model: Any, X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """Entrena y evalúa un modelo sobre el conjunto de prueba temporal."""
    logger.info(f"Entrenando modelo del temario: {name}...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    
    # Pérdida logarítmica (Log Loss)
    try:
        loss = log_loss(y_test, y_pred_proba, labels=CLASSES) if y_pred_proba is not None else None
    except Exception:
        loss = None

    # Métricas detalladas por clase
    clf_rep = classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

    metrics = {
        "model_name": name,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "log_loss": round(loss, 4) if loss else None,
        "per_class": {
            cls_name: {
                "precision": round(clf_rep[cls_name]["precision"], 4),
                "recall": round(clf_rep[cls_name]["recall"], 4),
                "f1_score": round(clf_rep[cls_name]["f1-score"], 4),
                "support": clf_rep[cls_name]["support"]
            }
            for cls_name in CLASSES
        },
        "confusion_matrix": cm.tolist()
    }
    return metrics


def run_supervised_experiments() -> Dict[str, Any]:
    """
    Ejecuta el entrenamiento y evaluación de los 6 modelos pertenecientes al temario de clase.
    """
    X_train, X_test, y_train, y_test = load_train_test_data()
    results = {}

    # 1. Baseline (Clase Mayoritaria)
    baseline = DummyClassifier(strategy="most_frequent")
    results["baseline_most_frequent"] = evaluate_model(
        "Baseline (Clase Mayoritaria)", baseline, X_train, y_train, X_test, y_test
    )
    joblib.dump(baseline, MODELS_DIR / "baseline_most_frequent.joblib")

    # 2. Regresión Logística Estándar (Lineal sin balanceo)
    lr_standard = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    results["logistic_regression_standard"] = evaluate_model(
        "Logistic Regression Estándar", lr_standard, X_train, y_train, X_test, y_test
    )
    joblib.dump(lr_standard, MODELS_DIR / "logistic_regression_standard.joblib")

    # 3. Regresión Logística Balanceada (CAMPEÓN OPERATIVO)
    lr_balanced = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    results["logistic_regression_balanced"] = evaluate_model(
        "Logistic Regression Balanced (Campeón)", lr_balanced, X_train, y_train, X_test, y_test
    )
    joblib.dump(lr_balanced, MODELS_DIR / "logistic_regression_balanced.joblib")

    # 4. Gaussian Naive Bayes (GaussianNB)
    gnb = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GaussianNB())
    ])
    results["gaussian_nb"] = evaluate_model(
        "Gaussian Naive Bayes (GaussianNB)", gnb, X_train, y_train, X_test, y_test
    )
    joblib.dump(gnb, MODELS_DIR / "gaussian_nb.joblib")

    # 5. Árbol de Decisión (DecisionTreeClassifier)
    dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42)
    results["decision_tree"] = evaluate_model(
        "Decision Tree (Árbol de Decisión)", dt, X_train, y_train, X_test, y_test
    )
    joblib.dump(dt, MODELS_DIR / "decision_tree.joblib")

    # 6. K-Nearest Neighbors (KNN k=5)
    knn = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5))
    ])
    results["knn"] = evaluate_model(
        "K-Nearest Neighbors (KNN k=5)", knn, X_train, y_train, X_test, y_test
    )
    joblib.dump(knn, MODELS_DIR / "knn.joblib")

    # Guardar métricas recalculadas en JSON oficial
    metrics_path = MODELS_DIR / "supervised_metrics_summary.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Métricas oficiales recalculadas guardadas en: {metrics_path}")

    # Generar visualización de matrices de confusión para los 6 modelos del temario
    plot_confusion_matrices(results)

    return results


def plot_confusion_matrices(results: Dict[str, Any]) -> None:
    """Genera gráfico comparativo de matrices de confusión normalizadas para los 6 modelos de clase."""
    models_to_plot = [
        "baseline_most_frequent",
        "logistic_regression_standard",
        "logistic_regression_balanced",
        "gaussian_nb",
        "decision_tree",
        "knn"
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, mkey in enumerate(models_to_plot):
        data = results.get(mkey)
        if not data:
            continue
        cm = np.array(data["confusion_matrix"])
        # Normalizar por fila (True label)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[idx], cbar=False
        )
        axes[idx].set_title(
            f"{data['model_name']}\nMacro-F1: {data['macro_f1']:.3f} | Acc: {data['accuracy']:.3f}",
            fontsize=11, fontweight="bold"
        )
        axes[idx].set_xlabel("Predicción")
        axes[idx].set_ylabel("Valor Real")

    plt.tight_layout()
    fig_path = FIGURES_DIR / "supervised_confusion_matrices.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    logger.info(f"Matriz de confusión comparativa guardada en: {fig_path}")


if __name__ == "__main__":
    res = run_supervised_experiments()
    print("\n" + "=" * 90)
    print(f"{'MODELO DEL TEMARIO':<40} | {'ACCURACY':<9} | {'MACRO-F1':<9} | {'WEIGHTED-F1':<11} | {'RECALL EMPATE'}")
    print("=" * 90)
    for k, v in res.items():
        rec_empate = v["per_class"]["Empate"]["recall"]
        print(f"{v['model_name']:<40} | {v['accuracy']:<9.4f} | {v['macro_f1']:<9.4f} | {v['weighted_f1']:<11.4f} | {rec_empate:.4f}")
    print("=" * 90)
