import math

import pandas as pd

from src.features.player_phase3_features import build_pre_match_player_aggregates


def test_player_metrics_are_not_available_to_their_own_match():
    matches = pd.DataFrame([
        {"match_id": 1, "date": "2024-01-01", "home_team_id": 10, "away_team_id": 20},
        {"match_id": 2, "date": "2024-01-08", "home_team_id": 10, "away_team_id": 30},
    ])
    players = pd.DataFrame([
        {"match_id": 1, "team_id": 10, "minutes_played": 90, "goals": 1, "assists": 0, "shots_total": 2, "shots_on_target": 1, "yellow_cards": 0, "red_cards": 0, "fouls_committed": 0, "fouls_suffered": 0},
        {"match_id": 2, "team_id": 10, "minutes_played": 90, "goals": 99, "assists": 0, "shots_total": 2, "shots_on_target": 1, "yellow_cards": 0, "red_cards": 0, "fouls_committed": 0, "fouls_suffered": 0},
    ])
    features = build_pre_match_player_aggregates(matches, players)
    assert math.isnan(features.loc[0, "home_players_goals_r5"])
    assert features.loc[1, "home_players_goals_r5"] == 1.0
