"""Auditor local de cobertura e integridad para un endpoint GOAT ya descargado."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import RAW_DATA_DIR, ROOT_DIR
from src.etl.player_ingest import load_json, save_atomic_json


def completed_match_ids(season: int) -> set[int]:
    payload = load_json(RAW_DATA_DIR / f"matches_{season}.json") or {}
    return {int(row["id"]) for row in payload.get("data", []) if row.get("status_state") == "final"}


def record_key(endpoint: str, row: dict) -> tuple:
    """Claves naturales observables; dos equipos por partido no son duplicados."""
    if endpoint == "team_match_stats":
        return row.get("match_id"), row.get("team_id")
    if endpoint in {"player_match_stats", "match_best_players"}:
        return row.get("match_id"), row.get("player_id")
    if endpoint == "match_lineups":
        player = row.get("player") if isinstance(row.get("player"), dict) else {}
        return row.get("match_id"), row.get("team_id"), player.get("id")
    if row.get("id") is not None:
        return (row["id"],)
    return (row.get("match_id"), json.dumps(row, sort_keys=True, default=str))


def audit(endpoint: str) -> dict[str, Any]:
    checkpoint_path = RAW_DATA_DIR / "extended" / "checkpoints" / f"checkpoint_{endpoint}.json"
    checkpoint = load_json(checkpoint_path) or {"tasks": {}}
    tasks = checkpoint.get("tasks", {})
    season_reports: dict[str, Any] = {}
    all_fields: Counter[str] = Counter()
    all_nulls: Counter[str] = Counter()
    total_records = 0
    incomplete_tasks = []

    for season in range(2019, 2027):
        relevant = [task for task in tasks.values() if task.get("endpoint") == endpoint and f"_s{season}_" in task.get("task_id", "")]
        records: list[dict] = []
        incomplete = []
        for task in relevant:
            if task.get("status") != "completed" or task.get("next_cursor") is not None:
                incomplete.append(task.get("task_id"))
            for file_name in task.get("page_files", []):
                payload = load_json(Path(file_name)) or {}
                page = payload.get("data", [])
                records.extend(row for row in page if isinstance(row, dict))
        expected = completed_match_ids(season)
        match_ids = [row.get("match_id") for row in records if row.get("match_id") is not None]
        unique_match_ids = set(match_ids)
        record_keys = [record_key(endpoint, row) for row in records]
        for row in records:
            for key, value in row.items():
                all_fields[key] += 1
                if value is None:
                    all_nulls[key] += 1
        total_records += len(records)
        missing_matches = expected - unique_match_ids
        season_reports[str(season)] = {
            "expected_final_matches": len(expected), "requested_batches": len(relevant),
            "records": len(records), "unique_matches_covered": len(unique_match_ids),
            "coverage_pct": round(100 * len(unique_match_ids) / len(expected), 2) if expected else 0.0,
            "duplicate_records": len(record_keys) - len(set(record_keys)),
            "missing_match_count": len(missing_matches),
            "incomplete_task_count": len(incomplete), "incomplete_tasks": incomplete,
        }
        incomplete_tasks.extend(incomplete)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "endpoint": endpoint,
        "storage_root": str((RAW_DATA_DIR / "extended" / endpoint).relative_to(ROOT_DIR)),
        "total_records": total_records,
        "checkpoint_incomplete_tasks": incomplete_tasks,
        "field_presence_count": dict(sorted(all_fields.items())),
        "null_count": dict(sorted(all_nulls.items())),
        "per_season": season_reports,
    }
    output = ROOT_DIR / "reports" / f"goat_{endpoint}_coverage.json"
    save_atomic_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("endpoint")
    args = parser.parse_args()
    report = audit(args.endpoint)
    print(json.dumps({"endpoint": args.endpoint, "records": report["total_records"], "report": f"reports/goat_{args.endpoint}_coverage.json"}))
