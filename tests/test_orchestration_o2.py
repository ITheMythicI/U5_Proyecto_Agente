"""Fixture-only tests for O2.  No API, real Codex session, or project data."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.orchestration.contracts import ContractError, validate_executor, validate_supervisor
from src.orchestration.download_gate import inspect_download_gate
from src.orchestration.orchestrator import MAX_CYCLES, Orchestrator, RunLock
from src.orchestration.agent_specs import executor_command, supervisor_command


def put(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value), encoding="utf8")


def make_root(tmp_path: Path, *, events=True, audited=True, entry_status="completed", checkpoint_task="task") -> Path:
    root=tmp_path; reports=root/"reports"; cp=root/"data/raw/extended/checkpoints"
    endpoints=["match_lineups"] + (["match_events"] if events else [])
    runs={}
    for endpoint in endpoints:
        task=f"{endpoint}_task"; runs[endpoint]={"started_at_utc":"2026-01-01T00:00:00Z","status":"completed","endpoints":[endpoint],"entries":[{"task_id":task,"status":entry_status}]}
        put(cp/f"checkpoint_{endpoint}.json", {"tasks":{task if checkpoint_task=="task" else "old_task":{"status":"completed","next_cursor":None}}})
        put(reports/f"goat_{endpoint}_coverage.json", {"endpoint":endpoint,"checkpoint_incomplete_tasks":[]})
        put(root/f"data/raw/extended/{endpoint}/season_2024/page.json", {"data":[{}]})
    put(reports/"goat_bulk_ingest_progress.json", {"runs":runs})
    put(reports/"goat_post_player_supervisor_status.json", {"started_at_utc":"2026-01-01T00:00:00Z","status":"completed","audited":[{"endpoint":e} for e in endpoints] if audited else []})
    return root


def supervisor_payload(**changes):
    value={"version":1,"cycle_id":1,"decision":"continue","hypothesis":"lineups may help","justification":"causal history","experiment":{"name":"p2"},"algorithms":["LightGBM"],"training_years":[2019,2020,2021],"validation_years":[2022,2023],"metrics":["accuracy","f1_macro","confusion_matrix"],"acceptance":{},"risks":["no future data"],"resource_limits":{"cpu":8}}
    value.update(changes); return value


def executor_payload(**changes):
    value={"version":1,"cycle_id":1,"status":"completed","artifacts":["data/experimental/x.json"],"parameters":{},"seed":42,"training_years":[2019,2020],"validation_years":[2021],"metrics":{"accuracy":.5,"f1_macro":.4,"per_class":{},"confusion_matrix":[],"coverage":1.0},"comparison":{},"seconds":1,"resource_usage":{},"errors":[],"hashes":{},"limitations":[]}
    value.update(changes); return value


def test_gate_accepts_only_both_current_audited_downloads(tmp_path):
    assert inspect_download_gate(make_root(tmp_path))["ready"]


@pytest.mark.parametrize("kwargs", [{"events":False},{"audited":False},{"entry_status":"error"},{"checkpoint_task":"old"}])
def test_gate_rejects_pending_error_unaudited_or_old_checkpoint(tmp_path, kwargs):
    assert not inspect_download_gate(make_root(tmp_path, **kwargs))["ready"]


def test_gate_treats_partial_json_as_transient(tmp_path):
    root=make_root(tmp_path); (root/"reports/goat_bulk_ingest_progress.json").write_text("{",encoding="utf8")
    result=inspect_download_gate(root)
    assert not result["ready"] and any("transient_read" in x for x in result["reason_codes"])


def test_contracts_reject_reserved_season_invalid_response_and_dangerous_action():
    assert validate_supervisor(supervisor_payload(),1)["cycle_id"] == 1
    with pytest.raises(ContractError): validate_supervisor(supervisor_payload(training_years=[2025]),1)
    with pytest.raises(ContractError): validate_supervisor(supervisor_payload(experiment={"command":"git push"}),1)
    with pytest.raises(ContractError): validate_executor(executor_payload(metrics={}),1)


def test_lock_pause_cancel_resume_and_recovery(tmp_path):
    app=Orchestrator(tmp_path)
    with RunLock(app.lock_path):
        with pytest.raises(RuntimeError):
            with RunLock(app.lock_path): pass
    assert app.control("pause")["state"] == "PAUSED"
    assert app.control("resume")["state"] == "WAITING_DOWNLOADS"
    assert app.control("cancel")["state"] == "FAILED"
    assert app.status()["state"] == "FAILED"


def test_simulation_limits_target_and_resource_stops(tmp_path):
    app=Orchestrator(tmp_path)
    assert app.simulate()["state"] == "LIMIT_REACHED"
    assert app.simulate(True)["state"] == "TARGET_REACHED"
    assert app.stop_reason(cycles_completed=MAX_CYCLES,free_bytes=10**20) == "cycle_limit_reached"
    assert app.stop_reason(cycles_completed=0,free_bytes=0) == "insufficient_storage"
    assert app.stop_reason(cycles_completed=0,free_bytes=10**20,quota_exhausted=True) == "codex_quota_exhausted"
    assert app.stop_reason(cycles_completed=0,free_bytes=10**20,timed_out=True) == "time_limit_reached"


def test_preflight_and_real_activation_never_write_operational_file(tmp_path):
    root=make_root(tmp_path); operational=root/"models/operational.joblib"; user_change=root/"README.user_change"
    put(operational,{"unchanged":True}); user_change.write_text("preexisting",encoding="utf8")
    before=operational.read_bytes(); user_before=user_change.read_bytes(); app=Orchestrator(root); app.preflight()
    with pytest.raises(RuntimeError): app.activate()
    assert operational.read_bytes() == before
    assert user_change.read_bytes() == user_before


def test_agent_specs_keep_supervisor_readonly_and_executor_disabled(tmp_path):
    command=supervisor_command(tmp_path,tmp_path/"schema.json",tmp_path/"prompt.txt")
    assert "read-only" in command and "--json" in command and "--output-schema" in command
    with pytest.raises(RuntimeError): executor_command(tmp_path,tmp_path/"schema.json",tmp_path/"prompt.txt")
