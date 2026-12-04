"""Read-only gate for the GOAT post-player sequence.

This module deliberately does not import any ingestion code: it only reads the
files created by it and treats partial/locked JSON as a transient non-ready
state.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ENDPOINTS = ("match_lineups", "match_events")


def _read_json(path: Path, retries: int = 3) -> tuple[dict[str, Any] | None, str | None]:
    for attempt in range(retries):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return (value, None) if isinstance(value, dict) else (None, "json_not_object")
        except (OSError, json.JSONDecodeError) as exc:
            if attempt + 1 == retries:
                return None, f"transient_read:{type(exc).__name__}"
            time.sleep(0.05 * (attempt + 1))
    return None, "unreachable"


def _latest_run(progress: dict[str, Any], endpoint: str, started_after: str | None) -> dict[str, Any] | None:
    runs = [r for r in progress.get("runs", {}).values() if endpoint in r.get("endpoints", [])]
    if started_after:
        runs = [r for r in runs if r.get("started_at_utc", "") >= started_after]
    return max(runs, key=lambda r: r.get("started_at_utc", ""), default=None)


def _checkpoint_complete(checkpoint: dict[str, Any], entries: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    tasks = checkpoint.get("tasks", {})
    problems: list[str] = []
    for entry in entries:
        task_id = entry.get("task_id")
        task = tasks.get(task_id)
        if not isinstance(task, dict) or task.get("status") != "completed" or task.get("next_cursor") is not None:
            problems.append(str(task_id))
    return not problems, problems


def inspect_download_gate(root: Path) -> dict[str, Any]:
    """Return a conservative readiness report without writing to *root*."""
    reports = root / "reports"; checkpoints = root / "data" / "raw" / "extended" / "checkpoints"
    progress, error = _read_json(reports / "goat_bulk_ingest_progress.json")
    supervisor, supervisor_error = _read_json(reports / "goat_post_player_supervisor_status.json")
    result: dict[str, Any] = {"ready": False, "reason_codes": [], "endpoints": {}, "supervisor": {}}
    if error or supervisor_error:
        result["reason_codes"].append(error or supervisor_error)
        return result
    assert progress is not None and supervisor is not None
    result["supervisor"] = {"status": supervisor.get("status"), "audited": supervisor.get("audited", [])}
    flow_start = supervisor.get("started_at_utc")
    audited = {row.get("endpoint") for row in supervisor.get("audited", []) if isinstance(row, dict)}
    for endpoint in ENDPOINTS:
        endpoint_result: dict[str, Any] = {"ready": False, "problems": []}
        run = _latest_run(progress, endpoint, flow_start)
        if not run or run.get("status") != "completed":
            endpoint_result["problems"].append("no_current_completed_run")
        else:
            entries = list(run.get("entries", []))
            if not entries or any(row.get("status") != "completed" for row in entries):
                endpoint_result["problems"].append("incomplete_or_error_entries")
            checkpoint, checkpoint_error = _read_json(checkpoints / f"checkpoint_{endpoint}.json")
            if checkpoint_error:
                endpoint_result["problems"].append(checkpoint_error)
            elif checkpoint is not None:
                complete, missing = _checkpoint_complete(checkpoint, entries)
                if not complete:
                    endpoint_result["problems"].append("checkpoint_incomplete:" + ",".join(missing[:3]))
            audit, audit_error = _read_json(reports / f"goat_{endpoint}_coverage.json")
            if audit_error or audit is None or audit.get("endpoint") != endpoint:
                endpoint_result["problems"].append("missing_current_audit")
            elif audit.get("checkpoint_incomplete_tasks"):
                endpoint_result["problems"].append("audit_incomplete_tasks")
            if endpoint not in audited:
                endpoint_result["problems"].append("not_audited_by_supervisor")
            data_dir = root / "data" / "raw" / "extended" / endpoint
            if not data_dir.is_dir() or not any(data_dir.rglob("*.json")):
                endpoint_result["problems"].append("raw_data_absent")
        endpoint_result["ready"] = not endpoint_result["problems"]
        result["endpoints"][endpoint] = endpoint_result
        result["reason_codes"].extend(f"{endpoint}:{x}" for x in endpoint_result["problems"])
    if supervisor.get("status") != "completed":
        result["reason_codes"].append("supervisor_not_completed")
    result["ready"] = not result["reason_codes"]
    return result

