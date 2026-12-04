import pandas as pd

from src.models.phase2_chronological_experiments import advanced_columns


def test_advanced_selector_does_not_duplicate_rest_features():
    frame = pd.DataFrame({
        "home_rest_days": [7, 8],
        "home_shots_r3": [1.0, 2.0],
        "away_shots_r3": [1.0, 2.0],
    })
    assert advanced_columns(frame, frame) == ["home_shots_r3", "away_shots_r3"]
