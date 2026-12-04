"""Audita los archivos de partidos GOAT sin modificar el lakehouse existente."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

from src.config import RAW_DATA_DIR, ROOT_DIR
from src.etl.player_ingest import save_atomic_json


REPORT_PATH = ROOT_DIR / "reports" / "expanded_dataset_audit.json"


def run() -> dict:
    all_matches = []
    seasons = {}
    for season in range(2019, 2027):
        path = RAW_DATA_DIR / f"matches_{season}.json"
        with path.open(encoding="utf-8") as source:
            payload = json.load(source)
        rows = payload.get("data", [])
        final_rows = [row for row in rows if row.get("status_state") == "final"]
        seasons[str(season)] = {
            "total": len(rows),
            "final": len(final_rows),
            "scheduled": sum(row.get("status_state") == "scheduled" for row in rows),
            "other_statuses": sorted({row.get("status_state") for row in rows} - {"final", "scheduled"}),
            "duplicate_ids": len(rows) - len({row.get("id") for row in rows}),
            "missing_date": sum(not row.get("date") for row in rows),
            "missing_team_id": sum(not row.get("home_team_id") or not row.get("away_team_id") for row in rows),
            "final_missing_score": sum(row.get("home_score") is None or row.get("away_score") is None for row in final_rows),
        }
        all_matches.extend(rows)
    ids = [row.get("id") for row in all_matches]
    final_rows = [row for row in all_matches if row.get("status_state") == "final"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "data/raw/matches_2019.json through matches_2026.json",
        "training_eligibility": "Only status_state=final with both scores present is eligible.",
        "totals": {
            "records": len(all_matches), "unique_match_ids": len(set(ids)),
            "duplicate_match_ids": len(ids) - len(set(ids)), "final": len(final_rows),
            "scheduled": sum(row.get("status_state") == "scheduled" for row in all_matches),
            "other_status_counts": dict(Counter(row.get("status_state") for row in all_matches if row.get("status_state") not in {"final", "scheduled"})),
            "final_missing_score": sum(row.get("home_score") is None or row.get("away_score") is None for row in final_rows),
        },
        "per_season": seasons,
    }
    save_atomic_json(REPORT_PATH, report)
    return report


if __name__ == "__main__":
    summary = run()["totals"]
    print(json.dumps(summary, ensure_ascii=False))
