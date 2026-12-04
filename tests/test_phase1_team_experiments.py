import math

from src.models.phase1_team_experiments import build_features


def test_team_statistics_are_strictly_pre_match():
    """The current match's xG cannot appear in its own feature row."""
    matches = [
        {"match_id": 1, "season": 2020, "date": __import__("pandas").Timestamp("2020-01-01"), "home": 10, "away": 20, "hs": 2, "as": 0},
        {"match_id": 2, "season": 2020, "date": __import__("pandas").Timestamp("2020-01-08"), "home": 10, "away": 30, "hs": 0, "as": 1},
    ]
    stats = {
        (1, 10): {"expected_goals": 9.0},
        (1, 20): {"expected_goals": 0.1},
        # A deliberately extreme target-match value must not leak into row 2.
        (2, 10): {"expected_goals": 99.0},
    }

    frame = build_features(matches, stats, window=5)

    assert math.isnan(frame.loc[0, "home_xg_r5"])
    assert frame.loc[1, "home_xg_r5"] == 9.0
    assert frame.loc[1, "home_xg_r5"] != 99.0
