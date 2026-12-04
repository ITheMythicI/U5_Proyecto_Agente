"""Comprueba lotes y filtros GOAT con un máximo de cinco solicitudes."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from src.config import RAW_DATA_DIR, ROOT_DIR
from src.data.balldontlie_client import BALLDONTLIEClient
from src.etl.player_ingest import save_atomic_json


REPORT_PATH = ROOT_DIR / "reports" / "goat_batch_probe_report.json"


def run() -> dict:
    with (RAW_DATA_DIR / "matches_2025.json").open(encoding="utf-8") as source:
        matches = [row for row in json.load(source)["data"] if row.get("status_state") == "final"]
    selected = matches[:2]
    match_ids = [int(row["id"]) for row in selected]
    client = BALLDONTLIEClient(allow_paid_endpoints=True, request_interval=12.5)
    checks = [
        ("team_stats_two_matches", "/team_match_stats", {"match_ids[]": match_ids, "per_page": 100}),
        ("player_stats_two_matches", "/player_match_stats", {"match_ids[]": match_ids, "per_page": 100}),
        ("lineups_two_matches", "/match_lineups", {"match_ids[]": match_ids, "per_page": 100}),
        ("events_two_matches", "/match_events", {"match_ids[]": match_ids, "per_page": 100}),
    ]
    results = {}
    for name, endpoint, params in checks:
        try:
            payload = client._request(endpoint, params=params)
            rows = payload.get("data", []) if isinstance(payload.get("data"), list) else []
            returned_match_ids = sorted({row.get("match_id") for row in rows if isinstance(row, dict)})
            results[name] = {
                "status": "success", "endpoint": endpoint, "params": params,
                "records_first_page": len(rows), "returned_match_ids": returned_match_ids,
                "all_requested_ids_returned": set(match_ids).issubset(returned_match_ids),
                "next_cursor": (payload.get("meta") or {}).get("next_cursor"),
            }
        except Exception as exc:
            results[name] = {"status": "error", "endpoint": endpoint, "params": params, "error": str(exc)}
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "match_ids": match_ids,
        "request_interval_seconds": client.request_interval, "results": results,
    }
    save_atomic_json(REPORT_PATH, report)
    return report


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, ensure_ascii=False, default=str))
