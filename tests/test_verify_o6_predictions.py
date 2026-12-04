import json
from pathlib import Path
import pandas as pd
import pytest
from scripts.verify_o6_predictions import verify

def test_known_accuracy_and_duplicate_rejection(tmp_path: Path):
    records = []
    for year in (2021, 2022, 2023):
        for number in range(380):
            records.append({"candidate_id": "one", "family": "F0", "algorithm": "RandomForest", "validation_year": year, "match_id": year * 1000 + number, "season": year, "match_date": f"{year}-01-01", "actual": "Local", "predicted": "Local" if number % 2 == 0 else "Visita", "p_empate": .1, "p_local": .7 if number % 2 == 0 else .2, "p_visita": .2 if number % 2 == 0 else .7, "correct": number % 2 == 0})
    frame = pd.DataFrame(records)
    frame.to_csv(tmp_path / "predictions.csv", index=False)
    folds = [{"validation_year": year, "validation_rows": 380, "accuracy": .5, "f1_macro": 2 / 9, "selected_by_inner_history": {"n_estimators": 100}} for year in (2021, 2022, 2023)]
    (tmp_path / "results.json").write_text(json.dumps({"results": [{"id": "one", "family": "F0", "algorithm": "RandomForest", "accuracy": .5, "features": ["x"], "folds": folds}]}), encoding="utf-8")
    result = verify(tmp_path)["candidates"][0]
    assert result["matches"] == 1140 and result["correct"] == 570 and result["errors"] == 570 and result["accuracy"] == .5
    frame.loc[1, "match_id"] = frame.loc[0, "match_id"]
    frame.to_csv(tmp_path / "predictions.csv", index=False)
    with pytest.raises(ValueError, match="incomplete_or_duplicate"):
        verify(tmp_path)
