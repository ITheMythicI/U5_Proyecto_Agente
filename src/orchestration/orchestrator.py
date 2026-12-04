"""Local O2 state machine.  Real agent execution is deliberately disabled."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from .download_gate import inspect_download_gate
from .isolation import executor_isolation_verdict


class State(StrEnum):
    WAITING_DOWNLOADS="WAITING_DOWNLOADS"; VALIDATING_DATA="VALIDATING_DATA"; READY="READY"
    SUPERVISOR_PLANNING="SUPERVISOR_PLANNING"; EXECUTOR_RUNNING="EXECUTOR_RUNNING"; VALIDATING_RESULTS="VALIDATING_RESULTS"
    SUPERVISOR_REVIEW="SUPERVISOR_REVIEW"; TARGET_REACHED="TARGET_REACHED"; LIMIT_REACHED="LIMIT_REACHED"
    PAUSED="PAUSED"; FAILED="FAILED"; COMPLETED="COMPLETED"

MAX_CYCLES = 5
MIN_FREE_BYTES = 12 * 1024**3
ESTIMATED_CYCLE_BYTES = 1 * 1024**3


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


class RunLock:
    def __init__(self, path: Path): self.path=path; self.acquired=False
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd=os.open(self.path, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError as exc: raise RuntimeError("orchestrator_lock_exists") from exc
        with os.fdopen(fd,"w",encoding="utf8") as h: json.dump({"pid":os.getpid(),"created_at_utc":datetime.now(timezone.utc).isoformat()},h)
        self.acquired=True; return self
    def __exit__(self,*_):
        if self.acquired and self.path.exists(): self.path.unlink()


class Orchestrator:
    def __init__(self, root: Path):
        self.root=root; self.runtime=root/"data"/"experimental"/"orchestration"; self.state_path=self.runtime/"state.json"; self.lock_path=self.runtime/"cycle.lock"
    def status(self) -> dict[str, Any]:
        deterministic_state=self.runtime/"deterministic"/"state.json"
        if deterministic_state.exists(): return json.loads(deterministic_state.read_text(encoding="utf8"))
        if not self.state_path.exists(): return {"state":State.WAITING_DOWNLOADS,"cycles_completed":0,"real_execution_enabled":False}
        return json.loads(self.state_path.read_text(encoding="utf8"))
    def preflight(self) -> dict[str, Any]:
        gate=inspect_download_gate(self.root); free=shutil.disk_usage(self.root).free
        return {"download_gate":gate,"free_bytes":free,"minimum_required_bytes":MIN_FREE_BYTES+ESTIMATED_CYCLE_BYTES,"isolation":executor_isolation_verdict().__dict__}
    def simulate(self, target_reached: bool=False) -> dict[str, Any]:
        """Persist a fixture-only state transition; it never invokes Codex or ML."""
        with RunLock(self.lock_path):
            state={"state":State.TARGET_REACHED if target_reached else State.LIMIT_REACHED,"cycles_completed":1 if target_reached else MAX_CYCLES,"simulation":True,"real_execution_enabled":False,"updated_at_utc":datetime.now(timezone.utc).isoformat()}
            atomic_json(self.state_path,state); return state
    def control(self, action: str) -> dict[str, Any]:
        if action not in {"pause", "cancel", "resume"}: raise ValueError("invalid_control")
        with RunLock(self.lock_path):
            deterministic_control=self.runtime/"deterministic"/"control.json"
            if deterministic_control.parent.exists():
                atomic_json(deterministic_control,{"action":action,"requested_at_utc":datetime.now(timezone.utc).isoformat()})
            previous=self.status()
            if action == "resume" and previous.get("state") != State.PAUSED:
                raise RuntimeError("only_paused_runs_can_resume")
            state={**previous, "state": State.PAUSED if action=="pause" else (State.WAITING_DOWNLOADS if action=="resume" else State.FAILED),
                   "control_action":action,"real_execution_enabled":False,"updated_at_utc":datetime.now(timezone.utc).isoformat()}
            atomic_json(self.state_path,state); return state
    @staticmethod
    def stop_reason(*, cycles_completed: int, free_bytes: int, quota_exhausted: bool=False, timed_out: bool=False, integrity_error: bool=False) -> str | None:
        if quota_exhausted: return "codex_quota_exhausted"
        if timed_out: return "time_limit_reached"
        if integrity_error: return "integrity_failure"
        if cycles_completed >= MAX_CYCLES: return "cycle_limit_reached"
        if free_bytes < MIN_FREE_BYTES + ESTIMATED_CYCLE_BYTES: return "insufficient_storage"
        return None
    def activate(self) -> None:
        verdict=executor_isolation_verdict()
        raise RuntimeError("real_execution_disabled:"+verdict.reason)


def main() -> int:
    parser=argparse.ArgumentParser(description="Disabled-by-default O2 local orchestrator")
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2]); parser.add_argument("--status",action="store_true")
    parser.add_argument("--dry-run",action="store_true"); parser.add_argument("--deterministic-dry-run",action="store_true"); parser.add_argument("--validate-deterministic",action="store_true"); parser.add_argument("--prevalidate-snapshots",action="store_true"); parser.add_argument("--recover-deterministic",action="store_true"); parser.add_argument("--enable-deterministic",action="store_true"); parser.add_argument("--simulate",choices=("limit","target")); parser.add_argument("--resume",action="store_true"); parser.add_argument("--pause",action="store_true"); parser.add_argument("--cancel",action="store_true"); parser.add_argument("--enable-real",action="store_true")
    args=parser.parse_args(); app=Orchestrator(args.root)
    if args.status: print(json.dumps(app.status(),ensure_ascii=False,default=str)); return 0
    if args.dry_run: print(json.dumps(app.preflight(),ensure_ascii=False,default=str)); return 0
    if args.deterministic_dry_run:
        from .deterministic import IMAGE, initial_plan
        from .docker_runtime import image_present
        print(json.dumps({"mode":"deterministic","enabled":False,"download_gate":inspect_download_gate(args.root),"image":IMAGE,"image_present":image_present(),"initial_plan":initial_plan()},ensure_ascii=False,default=str)); return 0
    if args.validate_deterministic:
        from .deterministic_service import Service
        print(json.dumps({"validation":str(Service(args.root).validation()),"accepted":True})); return 0
    if args.prevalidate_snapshots:
        from .deterministic_service import Service
        print(json.dumps(Service(args.root).snapshot_preflight(),ensure_ascii=False)); return 0
    if args.recover_deterministic:
        from .deterministic_service import Service
        print(json.dumps(Service(args.root).recover_interrupted_state(),ensure_ascii=False)); return 0
    if args.enable_deterministic:
        from .deterministic_service import Service
        Service(args.root).run(); return 0
    if args.simulate: print(json.dumps(app.simulate(args.simulate=="target"),ensure_ascii=False,default=str)); return 0
    if args.pause: print(json.dumps(app.control("pause"),ensure_ascii=False,default=str)); return 0
    if args.cancel: print(json.dumps(app.control("cancel"),ensure_ascii=False,default=str)); return 0
    if args.resume: print(json.dumps(app.control("resume"),ensure_ascii=False,default=str)); return 0
    if args.enable_real:
        try: app.activate()
        except RuntimeError as exc: print(str(exc),file=sys.stderr); return 2
    print("Specify --status, --dry-run, or --simulate. Real execution remains disabled."); return 0


if __name__=="__main__": raise SystemExit(main())
