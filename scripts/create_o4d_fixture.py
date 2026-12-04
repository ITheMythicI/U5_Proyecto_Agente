"""Create a non-project fixture for Docker validation; never reads raw football data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.orchestration.historical_snapshot import E4_FEATURES


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True); parser.add_argument("--phase", default="D1_E4_internal"); parser.add_argument("--algorithm", default="LogisticRegression")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    rows, match_id = [], 1
    labels = ["Local", "Empate", "Visita"]
    for season in range(2019, 2024):
        for index in range(6):
            rows.append({"match_id": match_id, "season": season, "match_date": f"{season}-08-{index + 1:02d}T12:00:00Z", "resultado_1x2": labels[(match_id + index) % 3], **{field: float((match_id + offset) % 9) for offset, field in enumerate(E4_FEATURES)}, "home_lineup_continuity_r5": float(index % 3), "away_lineup_continuity_r5": float((index+1)%3), "home_events_goals_r5":float(index%2), "away_events_goals_r5":float((index+1)%2)})
            match_id += 1
    pd.DataFrame(rows).to_parquet(args.output / "fixture.parquet", index=False)
    extra={"D2_lineups":["home_lineup_continuity_r5","away_lineup_continuity_r5"],"D3_events":["home_events_goals_r5","away_events_goals_r5"],"D4_combined":["home_lineup_continuity_r5","away_lineup_continuity_r5","home_events_goals_r5","away_events_goals_r5"]}.get(args.phase,[])
    (args.output / "fixture.manifest.json").write_text(json.dumps({"kind": "u5_historical_snapshot_v1", "phase": args.phase, "algorithm": args.algorithm, "seed": 42, "seasons": [2019, 2020, 2021, 2022, 2023], "features": E4_FEATURES + extra}, indent=2), encoding="utf8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
