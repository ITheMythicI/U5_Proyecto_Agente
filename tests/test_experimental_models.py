"""Synthetic-only smoke tests for future P-ML estimators.

No GOAT request, operational model or lakehouse is used.
"""
import numpy as np
import pytest
import joblib


@pytest.mark.parametrize("module", ["sklearn.ensemble", "xgboost", "lightgbm"])
def test_phase_ml_dependency_imports(module):
    __import__(module)


def test_synthetic_multiclass_contract():
    from sklearn.ensemble import RandomForestClassifier
    x = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [1, 2], [2, 0]])
    y = np.array(["Empate", "Local", "Visita", "Empate", "Local", "Visita"])
    model = RandomForestClassifier(n_estimators=5, random_state=42, n_jobs=1).fit(x, y)
    probabilities = model.predict_proba(x)
    assert probabilities.shape == (6, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_phase_ml_estimators_support_multiclass_probabilities_and_serialization(tmp_path):
    from src.models.experimental.phase_ml.algorithms import experimental_estimators
    x = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [1, 2], [2, 0], [3, 3], [3, 2], [2, 3]])
    y = np.array([0, 1, 2, 0, 1, 2, 2, 1, 0])
    for name, model in experimental_estimators().items():
        model.fit(x, y)
        probabilities = model.predict_proba(x)
        assert probabilities.shape == (len(x), 3), name
        assert np.allclose(probabilities.sum(axis=1), 1.0), name
        artifact = tmp_path / f"{name}.joblib"
        joblib.dump(model, artifact)
        assert np.array_equal(model.predict(x), joblib.load(artifact).predict(x)), name


def test_phase_ml_scope_and_feature_sets_exclude_final_test_data():
    """The P-ML runner must remain bound to the pre-2025 frozen schema."""
    from src.models.experimental.phase_ml.run_phase_ml import DATASETS, load_frame

    frame = load_frame()
    assert set(frame["season"].unique()) == set(range(2019, 2025))
    assert len(DATASETS["E4"]) == 43
    assert len(DATASETS["E4_P1"]) == 61
    assert not any("xg" in feature.lower() or "rating" in feature.lower()
                   for feature_set in DATASETS.values() for feature in feature_set)
