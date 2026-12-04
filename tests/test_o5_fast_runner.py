import importlib.util
from pathlib import Path

import pandas as pd
import pytest


RUNNER = Path(__file__).resolve().parents[1] / "docker" / "deterministic" / "o5_fast_runner.py"
SPEC = importlib.util.spec_from_file_location("o5_fast_runner", RUNNER)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_fixed_plan_is_small_and_diverse():
    plan = MODULE._plan()
    assert len(plan) == 26
    assert {row["algorithm"] for row in plan} == {"LogisticRegression", "RandomForest", "LightGBM", "GaussianNB", "DecisionTree", "KNN"}
    assert {row["family"] for row in plan}.issuperset({"F0", "F1", "F2", "F5", "F7", "F8"})
    assert not {row["algorithm"] for row in plan}.intersection({"ExtraTrees", "HistGradientBoosting"})


def test_input_validation_rejects_reserved_season(tmp_path):
    (tmp_path / "families").mkdir()
    frame = pd.DataFrame({"match_id": range(1900), "season": [2024] * 1900, "resultado_1x2": ["Local"] * 1900})
    parquet = tmp_path / "families" / "F0.parquet"
    frame.to_parquet(parquet)
    report = {"families": {"F0": {"sha256": MODULE._sha256(parquet)}}}
    (tmp_path / "families_report.json").write_text(__import__("json").dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_family_schema"):
        MODULE._validate_input(tmp_path)


def test_metric_preserves_all_three_classes():
    result = MODULE._metric(pd.Series(["Empate", "Local", "Visita"]), ["Empate", "Local", "Visita"], [[.9, .05, .05], [.05, .9, .05], [.05, .05, .9]], ["Empate", "Local", "Visita"])
    assert result["coverage"] == 1.0
    assert result["per_class"]["Empate"]["recall"] == 1.0
