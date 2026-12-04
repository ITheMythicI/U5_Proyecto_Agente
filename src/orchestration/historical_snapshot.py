"""Create the narrow, auditable input mounted into the deterministic container."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .historical_features import build_event_history_features, build_lineup_history_features

ALLOWED_SEASONS = {2019, 2020, 2021, 2022, 2023}
TARGET = "resultado_1x2"
E4_FEATURES = [
    "home_pts_ult5", "home_gf_ult5", "home_ga_ult5", "home_gd_ult5", "away_pts_ult5", "away_gf_ult5", "away_ga_ult5", "away_gd_ult5", "diff_pts_ult5", "diff_gd_ult5", "home_cum_ppg", "away_cum_ppg", "diff_cum_ppg", "home_home_ppg_ult5", "away_away_ppg_ult5", "diff_venue_ppg_ult5", "home_home_gd_ult5", "away_away_gd_ult5", "diff_venue_gd_ult5", "h2h_home_games_tracked", "h2h_home_ppg_ult5", "h2h_home_gd_ult5", "home_elo_pre", "away_elo_pre", "elo_diff_pre", "home_rest_days", "away_rest_days", "diff_rest_days", "home_shots_r5", "away_shots_r5", "diff_shots_r5", "home_shots_on_target_r5", "away_shots_on_target_r5", "diff_shots_on_target_r5", "home_possession_r5", "away_possession_r5", "diff_possession_r5", "home_yellow_cards_r5", "away_yellow_cards_r5", "diff_yellow_cards_r5", "home_red_cards_r5", "away_red_cards_r5", "diff_red_cards_r5",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_endpoint(root: Path, endpoint: str) -> pd.DataFrame:
    rows: list[dict] = []
    for path in (root / "data" / "raw" / "extended" / endpoint).rglob("*.json"):
        try:
            rows.extend(json.loads(path.read_text(encoding="utf8")).get("data", []))
        except (OSError, json.JSONDecodeError):
            continue
    return pd.DataFrame(rows)


def _matches(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for year in sorted(ALLOWED_SEASONS):
        payload = json.loads((root / "data" / "raw" / f"matches_{year}.json").read_text(encoding="utf8"))
        for row in payload.get("data", []):
            if row.get("status_state") == "final":
                rows.append({"match_id": row["id"], "match_date": row["date"], "home_team_id": row["home_team_id"], "away_team_id": row["away_team_id"]})
    return pd.DataFrame(rows)


def build_historical_snapshot(root: Path, phase: str, algorithm: str, output_dir: Path) -> tuple[Path, Path]:
    """Write only an approved 2019--23 feature snapshot and its manifest.

    This is intentionally invoked only after the download gate accepts both
    audited endpoints. It preserves unknown coverage as NaN for fold-local
    imputation in the container.
    """
    # E4 was defined from the r5 team-history frame.  P1 is intentionally not
    # a substitute: it has r3 team columns plus player aggregates, so using it
    # would silently change the frozen 43-variable reference.
    base = pd.read_parquet(root / "data" / "experimental" / "phase1" / "features_team_r5.parquet")
    frame = base[base["season"].isin(ALLOWED_SEASONS)].copy()
    required = {"match_id", "season", "match_date", TARGET, *E4_FEATURES}
    if not required.issubset(frame.columns) or frame.match_id.duplicated().any() or not set(frame.season).issubset(ALLOWED_SEASONS):
        raise ValueError("e4_snapshot_schema_missing")
    features = list(E4_FEATURES)
    if phase in {"D2_lineups", "D4_combined"}:
        matches, lineups = _matches(root), _load_endpoint(root, "match_lineups")
        lineup = build_lineup_history_features(matches, lineups)
        frame = frame.merge(lineup, on="match_id", how="left")
        features += [column for column in lineup.columns if column != "match_id"]
    if phase in {"D3_events", "D4_combined"}:
        matches, events = _matches(root), _load_endpoint(root, "match_events")
        event = build_event_history_features(matches, events)
        frame = frame.merge(event, on="match_id", how="left")
        features += [column for column in event.columns if column != "match_id"]
    if phase == "D5_tuning":
        features = list(E4_FEATURES)
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet = output_dir / f"{phase}.parquet"; manifest = output_dir / f"{phase}.manifest.json"
    frame[["match_id", "season", "match_date", TARGET, *features]].to_parquet(parquet, index=False)
    metadata = {"kind": "u5_historical_snapshot_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(), "phase": phase, "algorithm": algorithm, "seed": 42, "seasons": sorted(ALLOWED_SEASONS), "features": features, "rows": len(frame), "input_sha256": _sha(parquet), "source": "causal derived snapshot; target-match lineups/events excluded", "reserved_seasons_excluded": [2024, 2025, 2026]}
    manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf8")
    return parquet, manifest
