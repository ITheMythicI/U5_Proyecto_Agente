"""Causal player-feature specification for phase 3; no model fitting occurs here."""
from __future__ import annotations

from collections import defaultdict, deque

import pandas as pd

USABLE_PLAYER_METRICS = ("minutes_played", "goals", "assists", "shots_total", "shots_on_target", "yellow_cards", "red_cards", "fouls_committed", "fouls_suffered")
PENDING_COVERAGE_METRICS = ("expected_goals", "expected_assists", "rating", "lineup_position", "goalkeeper_saves")


def build_pre_match_player_aggregates(matches: pd.DataFrame, player_rows: pd.DataFrame, window: int = 5, decay: float = 1.0) -> pd.DataFrame:
    """Aggregate each team's players strictly before each target match.

    ``matches`` needs match_id, date, home_team_id and away_team_id. Player rows
    are joined only after a feature row is emitted, preventing target leakage.
    """
    needed = {"match_id", "date", "home_team_id", "away_team_id"}
    if not needed.issubset(matches.columns):
        raise ValueError(f"matches must contain {sorted(needed)}")
    grouped = {mid: group for mid, group in player_rows.groupby("match_id", sort=False)}
    # One deque entry represents one completed match, not one player row.
    history = defaultdict(lambda: deque(maxlen=window))
    output = []
    for match in matches.sort_values(["date", "match_id"]).to_dict("records"):
        row = {"match_id": match["match_id"]}
        for side, team_id in (("home", match["home_team_id"]), ("away", match["away_team_id"])):
            prior_matches = list(history[team_id])
            weighted_prior = [(appearance, decay ** (len(prior_matches) - 1 - idx)) for idx, completed_match in enumerate(prior_matches) for appearance in completed_match]
            prior = [appearance for appearance, _ in weighted_prior]
            for metric in USABLE_PLAYER_METRICS:
                values = [(appearance.get(metric), weight) for appearance, weight in weighted_prior if pd.notna(appearance.get(metric))]
                row[f"{side}_players_{metric}_r{window}"] = float(sum(value * weight for value, weight in values) / sum(weight for _, weight in values)) if values else float("nan")
            row[f"{side}_players_appearances_r{window}"] = len(prior)
            # Missing values are excluded, never converted to zero.  Observed
            # zero goals/shots remain legitimate observations.
            goals = {a.get("player_id"): [] for a in prior if a.get("player_id") is not None}
            assists = {a.get("player_id"): [] for a in prior if a.get("player_id") is not None}
            minutes = {a.get("player_id"): [] for a in prior if a.get("player_id") is not None}
            for appearance in prior:
                player_id = appearance.get("player_id")
                if player_id is None:
                    continue
                if pd.notna(appearance.get("goals")):
                    goals[player_id].append(appearance["goals"])
                if pd.notna(appearance.get("assists")):
                    assists[player_id].append(appearance["assists"])
                if pd.notna(appearance.get("minutes_played")):
                    minutes[player_id].append(appearance["minutes_played"])
            goal_totals = [sum(v) for v in goals.values() if v]
            assist_totals = [sum(v) for v in assists.values() if v]
            minute_totals = [sum(v) for v in minutes.values() if v]
            row[f"{side}_top_scorer_share_r{window}"] = max(goal_totals) / sum(goal_totals) if sum(goal_totals) else float("nan")
            row[f"{side}_top_creator_share_r{window}"] = max(assist_totals) / sum(assist_totals) if sum(assist_totals) else float("nan")
            row[f"{side}_goals_contributors_r{window}"] = float(sum(total > 0 for total in goal_totals)) if goal_totals else float("nan")
            row[f"{side}_assists_contributors_r{window}"] = float(sum(total > 0 for total in assist_totals)) if assist_totals else float("nan")
            row[f"{side}_player_minutes_total_r{window}"] = float(sum(minute_totals)) if minute_totals else float("nan")
            row[f"{side}_player_minutes_std_r{window}"] = float(pd.Series(minute_totals).std(ddof=0)) if minute_totals else float("nan")
            # Players observed repeatedly in completed matches: historical
            # depth/continuity proxy, not target-match lineup knowledge.
            row[f"{side}_habitual_players_r{window}"] = float(sum(len(v) >= 2 for v in minutes.values())) if minutes else float("nan")
        for metric in USABLE_PLAYER_METRICS:
            row[f"diff_players_{metric}_r{window}"] = row[f"home_players_{metric}_r{window}"] - row[f"away_players_{metric}_r{window}"]
        for metric in ("top_scorer_share", "top_creator_share", "goals_contributors", "assists_contributors", "player_minutes_total", "player_minutes_std", "habitual_players"):
            row[f"diff_{metric}_r{window}"] = row[f"home_{metric}_r{window}"] - row[f"away_{metric}_r{window}"]
        output.append(row)
        # Target-match rows become available only for later matches.
        current = grouped.get(match["match_id"], pd.DataFrame())
        if not current.empty:
            for team_id, appearances in current.groupby("team_id", sort=False):
                history[team_id].append(appearances.to_dict("records"))
    return pd.DataFrame(output)
