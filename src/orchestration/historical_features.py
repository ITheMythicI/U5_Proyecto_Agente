"""Causal lineup and event features for the isolated deterministic runner.

The functions intentionally calculate a row *before* incorporating records of
that match.  They are therefore suitable only for historical backtests, not as
evidence that an actual-match lineup was public before kick-off.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable

import numpy as np
import pandas as pd

REQUIRED_MATCH_COLUMNS = {"match_id", "match_date", "home_team_id", "away_team_id"}


def _matches(matches: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_MATCH_COLUMNS - set(matches.columns)
    if missing:
        raise ValueError(f"match_schema_missing:{','.join(sorted(missing))}")
    value = matches.copy()
    value["match_date"] = pd.to_datetime(value["match_date"], utc=True)
    if value["match_id"].duplicated().any():
        raise ValueError("duplicate_match_id")
    return value.sort_values(["match_date", "match_id"], kind="stable")


def _safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def _team_rows(rows: pd.DataFrame, match_id: int) -> dict[int, pd.DataFrame]:
    current = rows[rows["match_id"] == match_id]
    return {int(team): block for team, block in current.groupby("team_id", sort=False)}


def build_lineup_history_features(matches: pd.DataFrame, lineups: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Build team-history lineup features without looking at target-match lineups.

    ``lineups`` uses the BALLDONTLIE fields ``match_id``, ``team_id``,
    ``player`` (mapping with ``id``), ``is_starter`` and ``position``. Missing
    lineups stay missing rather than becoming an all-zero pseudo-lineup.
    """
    required = {"match_id", "team_id", "player", "is_starter", "position"}
    missing = required - set(lineups.columns)
    if missing:
        raise ValueError(f"lineup_schema_missing:{','.join(sorted(missing))}")
    by_team: dict[int, deque[tuple[set[int], int]]] = defaultdict(lambda: deque(maxlen=window))
    rows: list[dict[str, float | int]] = []
    for match in _matches(matches).itertuples(index=False):
        row: dict[str, float | int] = {"match_id": int(match.match_id)}
        for prefix, team in (("home", int(match.home_team_id)), ("away", int(match.away_team_id))):
            history = list(by_team[team])
            row[f"{prefix}_lineup_matches_observed_r{window}"] = len(history)
            row[f"{prefix}_lineup_starters_mean_r{window}"] = _safe_mean(len(players) for players, _ in history)
            transitions = [len(a & b) / max(1, len(a | b)) for (a, _), (b, _) in zip(history, history[1:])]
            row[f"{prefix}_lineup_continuity_r{window}"] = _safe_mean(transitions)
            row[f"{prefix}_lineup_position_diversity_r{window}"] = _safe_mean(positions for _, positions in history)
        row[f"diff_lineup_continuity_r{window}"] = row[f"home_lineup_continuity_r{window}"] - row[f"away_lineup_continuity_r{window}"]
        rows.append(row)
        for team, block in _team_rows(lineups, int(match.match_id)).items():
            starters = {
                int(value.get("id")) for value in block.loc[block["is_starter"].fillna(False), "player"]
                if isinstance(value, dict) and value.get("id") is not None
            }
            positions = int(block.loc[block["is_starter"].fillna(False), "position"].dropna().nunique())
            if starters:  # incomplete pages cannot overwrite valid history
                by_team[team].append((starters, positions))
    return pd.DataFrame(rows)


def build_event_history_features(matches: pd.DataFrame, events: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Build causal team event rates. Events from the target match update later."""
    required = {"match_id", "team_id", "event_type", "event_time"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"event_schema_missing:{','.join(sorted(missing))}")
    history: dict[int, deque[dict[str, float]]] = defaultdict(lambda: deque(maxlen=window))
    rows: list[dict[str, float | int]] = []
    for match in _matches(matches).itertuples(index=False):
        row: dict[str, float | int] = {"match_id": int(match.match_id)}
        for prefix, team in (("home", int(match.home_team_id)), ("away", int(match.away_team_id))):
            values = list(history[team])
            row[f"{prefix}_events_matches_observed_r{window}"] = len(values)
            for key in ("goals", "cards", "red_cards", "substitutions", "early_goals"):
                row[f"{prefix}_events_{key}_r{window}"] = _safe_mean(value[key] for value in values)
        for key in ("goals", "cards", "red_cards", "substitutions", "early_goals"):
            row[f"diff_events_{key}_r{window}"] = row[f"home_events_{key}_r{window}"] - row[f"away_events_{key}_r{window}"]
        rows.append(row)
        for team, block in _team_rows(events, int(match.match_id)).items():
            kind = block["event_type"].fillna("").str.lower()
            history[team].append({
                "goals": float((kind == "goal").sum()),
                "cards": float(kind.str.contains("card").sum()),
                "red_cards": float(kind.str.contains("red").sum()),
                "substitutions": float((kind == "substitution").sum()),
                "early_goals": float(((kind == "goal") & (pd.to_numeric(block["event_time"], errors="coerce") <= 30)).sum()),
            })
    return pd.DataFrame(rows)
