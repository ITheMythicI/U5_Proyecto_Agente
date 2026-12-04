"""Ingesta GOAT por lotes, reanudable y limitada a partidos finalizados.

Ejemplo: python -m src.run_goat_bulk_ingest --endpoints team_match_stats
Los checkpoints de RawIngestManager permiten repetir exactamente el comando sin
volver a consultar páginas ya completas.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import RAW_DATA_DIR, ROOT_DIR
from src.data.balldontlie_client import BALLDONTLIEClient
from src.etl.player_ingest import RawIngestManager, save_atomic_json


SUPPORTED = (
    "team_match_stats", "player_match_stats", "match_lineups", "match_events",
    "match_shots", "match_momentum", "match_best_players",
)
PROGRESS_PATH = ROOT_DIR / "reports" / "goat_bulk_ingest_progress.json"


def final_match_ids(season: int) -> list[int]:
    path = RAW_DATA_DIR / f"matches_{season}.json"
    with path.open(encoding="utf-8") as source:
        rows = json.load(source).get("data", [])
    return sorted(int(row["id"]) for row in rows if row.get("status_state") == "final")


def chunks(values: list[int], size: int):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def load_progress() -> dict:
    if not PROGRESS_PATH.exists():
        return {"version": 1, "runs": {}}
    with PROGRESS_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def save_progress(progress: dict) -> None:
    progress["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_atomic_json(PROGRESS_PATH, progress)


def run(endpoints: list[str], seasons: list[int], batch_size: int) -> dict:
    if batch_size < 1 or batch_size > 25:
        raise ValueError("batch_size debe estar entre 1 y 25 para mantener URLs y lotes conservadores.")
    client = BALLDONTLIEClient(allow_paid_endpoints=True, request_interval=12.5)
    manager = RawIngestManager(client=client)
    progress = load_progress()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_state = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "request_interval_seconds": client.request_interval,
        "batch_size": batch_size, "endpoints": endpoints, "seasons": seasons,
        "entries": [], "status": "running",
    }
    progress["runs"][run_id] = run_state
    save_progress(progress)

    for endpoint in endpoints:
        endpoint_failed = False
        for season in seasons:
            ids = final_match_ids(season)
            for batch_index, match_ids in enumerate(chunks(ids, batch_size), start=1):
                task_id = f"{endpoint}_s{season}_b{batch_index:03d}_{match_ids[0]}_{match_ids[-1]}"
                entry = {"endpoint": endpoint, "season": season, "batch": batch_index,
                         "match_count": len(match_ids), "first_match_id": match_ids[0],
                         "last_match_id": match_ids[-1], "task_id": task_id}
                try:
                    result = manager.ingest_paginated_endpoint(
                        endpoint=endpoint,
                        params={"match_ids[]": match_ids, "per_page": 100},
                        output_dir=RAW_DATA_DIR / "extended" / endpoint / f"season_{season}",
                        task_id=task_id,
                    )
                    entry.update({"status": result["status"], "records": result["total_records"],
                                  "pages": result["pages_downloaded"],
                                  "already_completed": result.get("already_completed", False)})
                except Exception as exc:
                    entry.update({"status": "error", "error": str(exc)})
                    endpoint_failed = True
                run_state["entries"].append(entry)
                save_progress(progress)
                if endpoint_failed:
                    break
            if endpoint_failed:
                break
        if endpoint_failed:
            continue

    run_state["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    run_state["status"] = "completed_with_errors" if any(e["status"] == "error" for e in run_state["entries"]) else "completed"
    save_progress(progress)
    return run_state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoints", nargs="+", choices=SUPPORTED, required=True)
    parser.add_argument("--seasons", nargs="+", type=int, default=list(range(2019, 2027)))
    parser.add_argument("--batch-size", type=int, default=25)
    args = parser.parse_args()
    state = run(args.endpoints, args.seasons, args.batch_size)
    print(json.dumps({"status": state["status"], "batches": len(state["entries"]), "progress": str(PROGRESS_PATH)}, ensure_ascii=False))
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
