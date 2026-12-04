"""Encadena endpoints GOAT después de player_match_stats sin solaparlos."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone

from src.audit_goat_endpoint_coverage import audit
from src.config import ROOT_DIR
from src.etl.player_ingest import save_atomic_json


PROGRESS_PATH = ROOT_DIR / "reports" / "goat_bulk_ingest_progress.json"
STATUS_PATH = ROOT_DIR / "reports" / "goat_post_player_supervisor_status.json"


def latest_run(endpoint: str) -> dict | None:
    payload = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    runs = [
        run for run in payload.get("runs", {}).values()
        if endpoint in run.get("endpoints", [])
    ]
    return max(runs, key=lambda run: run.get("started_at_utc", ""), default=None)


def persist(status: dict) -> None:
    status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_atomic_json(STATUS_PATH, status)


def wait_for_success(endpoint: str, status: dict) -> None:
    while True:
        run = latest_run(endpoint)
        if run is None:
            raise RuntimeError(f"No existe una ejecución registrada para {endpoint}.")
        state = run.get("status")
        status["waiting_for"] = endpoint
        status["observed_run_status"] = state
        persist(status)
        if state == "completed":
            return
        if state == "completed_with_errors":
            raise RuntimeError(f"{endpoint} terminó con errores; la secuencia se detiene.")
        time.sleep(30)


def run_endpoint(endpoint: str, status: dict) -> None:
    status["active_endpoint"] = endpoint
    persist(status)
    result = subprocess.run(
        [sys.executable, "-m", "src.run_goat_bulk_ingest", "--endpoints", endpoint, "--batch-size", "25"],
        cwd=ROOT_DIR,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{endpoint} terminó con código {result.returncode}.")
    report = audit(endpoint)
    if report["checkpoint_incomplete_tasks"]:
        raise RuntimeError(f"{endpoint} conserva checkpoints incompletos; la secuencia se detiene.")
    status.setdefault("audited", []).append({
        "endpoint": endpoint, "records": report["total_records"],
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    persist(status)


def main() -> int:
    status = {"status": "waiting", "started_at_utc": datetime.now(timezone.utc).isoformat(), "audited": []}
    persist(status)
    try:
        wait_for_success("player_match_stats", status)
        audit("player_match_stats")
        status["audited"].append({"endpoint": "player_match_stats", "audited_at_utc": datetime.now(timezone.utc).isoformat()})
        persist(status)
        for endpoint in ("match_lineups", "match_events"):
            run_endpoint(endpoint, status)
        status.update({"status": "completed", "active_endpoint": None, "finished_at_utc": datetime.now(timezone.utc).isoformat()})
        persist(status)
        return 0
    except Exception as exc:
        status.update({"status": "stopped_with_error", "error": str(exc), "finished_at_utc": datetime.now(timezone.utc).isoformat()})
        persist(status)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
