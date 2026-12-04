"""Host-side contract tests; Docker execution is intentionally validated manually."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.orchestration.historical_features import build_event_history_features, build_lineup_history_features
from src.orchestration.historical_snapshot import E4_FEATURES
from src.orchestration.deterministic import Candidate, Decision, next_plan
from src.orchestration.deterministic_service import Service

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "docker" / "deterministic" / "deterministic_runner.py"


def matches() -> pd.DataFrame:
    return pd.DataFrame([
        {"match_id": 1, "match_date": "2019-01-01T00:00:00Z", "home_team_id": 10, "away_team_id": 20},
        {"match_id": 2, "match_date": "2019-01-08T00:00:00Z", "home_team_id": 10, "away_team_id": 20},
    ])


def test_target_match_lineup_and_event_never_affect_own_features():
    lineups = pd.DataFrame([
        {"match_id": 1, "team_id": 10, "player": {"id": 1}, "is_starter": True, "position": "GK"},
        {"match_id": 1, "team_id": 20, "player": {"id": 2}, "is_starter": True, "position": "GK"},
        {"match_id": 2, "team_id": 10, "player": {"id": 99}, "is_starter": True, "position": "FW"},
    ])
    events = pd.DataFrame([
        {"match_id": 1, "team_id": 10, "event_type": "goal", "event_time": 10},
        {"match_id": 1, "team_id": 20, "event_type": "substitution", "event_time": 60},
        {"match_id": 2, "team_id": 10, "event_type": "goal", "event_time": 1},
    ])
    lineup = build_lineup_history_features(matches(), lineups)
    event = build_event_history_features(matches(), events)
    assert lineup.loc[1, "home_lineup_starters_mean_r5"] == 1
    assert event.loc[1, "home_events_goals_r5"] == 1
    # Altering target match rows does not change target-match pre-match values.
    altered = events.copy(); altered.loc[altered.match_id == 2, "event_type"] = "red_card"
    assert build_event_history_features(matches(), altered).loc[1, "home_events_goals_r5"] == event.loc[1, "home_events_goals_r5"]


def _historical_fixture(path: Path) -> tuple[Path, Path]:
    rows = []
    labels = ["Local", "Empate", "Visita"]
    match_id = 1
    for season in range(2019, 2024):
        for index in range(6):
            rows.append({"match_id": match_id, "season": season, "match_date": f"{season}-08-{index + 1:02d}T12:00:00Z", "resultado_1x2": labels[(match_id + index) % 3], **{name: float((match_id + offset) % 7) for offset, name in enumerate(E4_FEATURES)}})
            match_id += 1
    parquet = path / "fixture.parquet"; pd.DataFrame(rows).to_parquet(parquet, index=False)
    manifest = path / "fixture.manifest.json"; manifest.write_text(json.dumps({"kind": "u5_historical_snapshot_v1", "phase": "D1_E4_internal", "algorithm": "LogisticRegression", "seed": 42, "seasons": [2019, 2020, 2021, 2022, 2023], "features": E4_FEATURES}), encoding="utf8")
    return parquet, manifest


def test_historical_runner_uses_chronological_folds_and_blocks_reserved(tmp_path):
    parquet, manifest = _historical_fixture(tmp_path); output = tmp_path / "result.json"
    result = subprocess.run([sys.executable, str(RUNNER), "--input", str(parquet), "--manifest", str(manifest), "--output", str(output)], text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf8"))
    assert report["kind"] == "historical_metrics"
    assert [fold["validation_year"] for fold in report["folds"]] == [2021, 2022, 2023]
    broken = json.loads(manifest.read_text(encoding="utf8")); broken["seasons"].append(2024); manifest.write_text(json.dumps(broken), encoding="utf8")
    rejected = subprocess.run([sys.executable, str(RUNNER), "--input", str(parquet), "--manifest", str(manifest), "--output", str(output)], text=True, capture_output=True, timeout=60)
    assert rejected.returncode != 0 and "reserved_or_invalid_season" in rejected.stderr


def test_d1_requires_frozen_43_features(tmp_path):
    parquet, manifest = _historical_fixture(tmp_path); payload = json.loads(manifest.read_text(encoding="utf8")); payload["features"] = payload["features"][:-1]; manifest.write_text(json.dumps(payload), encoding="utf8")
    result = subprocess.run([sys.executable, str(RUNNER), "--input", str(parquet), "--manifest", str(manifest), "--output", str(tmp_path / "out.json")], text=True, capture_output=True, timeout=60)
    assert result.returncode != 0 and "d1_must_use_frozen_e4_43" in result.stderr


def test_adaptation_is_bounded_and_stops_for_target_or_invalid_candidate():
    baseline = Candidate("D1_E4_internal", "LogisticRegression", "e4", (2019,), (2022,), .50, .42, .02)
    candidate = Candidate("D1_E4_internal", "LogisticRegression", "e4", (2019,), (2022,), .51, .42, .02)
    assert next_plan(candidate, baseline)["phase"] == "D2_lineups"
    target = Candidate("D2_lineups", "LightGBM", "lineups_historical", (2019,), (2022,), .70, .45, .02)
    assert next_plan(target, baseline) is None


def test_o4d_offline_update_and_manual_guardrails_are_explicit(tmp_path):
    dockerfile = (ROOT / "docker" / "deterministic" / "Dockerfile.o4d").read_text(encoding="utf8")
    script = (ROOT / "scripts" / "validate_o4d_manual.ps1").read_text(encoding="utf8")
    assert "FROM u5-deterministic-ml:local" in dockerfile
    assert "apt-get" not in dockerfile and "pip install" not in dockerfile
    assert "--network=none" in script and "--pull=never" in script
    assert "-m scripts.create_o4d_fixture" in script and "u5-deterministic-ml:o4d" in script
    assert "Checked 'reconstrucción offline O4-D'" in script
    assert "$PSNativeCommandUseErrorActionPreference=$false" in script
    assert "reserved_or_invalid_season" in script and "validation_binding" in script


def test_validation_hash_normalization_rejects_missing_invalid_and_different_forms():
    value = "Ab" * 32
    assert Service.sha256(value) == value.lower()
    for bad in (None, "", "a" * 63, "g" * 64):
        with pytest.raises(RuntimeError, match="invalid_validation_hash"):
            Service.sha256(bad)
