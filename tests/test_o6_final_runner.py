import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "deterministic"))
import o6_final_runner as o6
import o5_fast_runner as base


def test_o6_plan_excludes_prohibited_algorithms_and_duplicate_family():
    plan = o6.plan()
    assert len(plan) == 17
    assert {item["algorithm"] for item in plan} == o6.ALLOWED
    assert all(item["family"] != "F8" for item in plan)


def test_match_predictions_preserve_three_classes_and_id():
    rows = []
    for year in range(2019, 2024):
        for number in range(9):
            rows.append({"match_id": year * 100 + number, "season": year, "match_date": f"{year}-01-01", "resultado_1x2": base.LABELS[number % 3], "feature": float(number)})
    frame = pd.DataFrame(rows)
    candidate = {"id": "test", "family": "F0", "algorithm": "LogisticRegression", "variant": "original_standard", "inner_grid": [{"C": 1.0, "class_weight": None}]}
    result = base._run_candidate(frame, ["feature"], candidate, 42)
    assert [fold["validation_year"] for fold in result["folds"]] == [2021, 2022, 2023]
    assert all(len(fold["predictions"]) == 9 for fold in result["folds"])
    assert all(abs(sum(item[key] for key in ("p_empate", "p_local", "p_visita")) - 1) < 1e-9 for fold in result["folds"] for item in fold["predictions"])
