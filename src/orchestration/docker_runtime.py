"""Safe Docker invocation for O3-D synthetic fixtures only."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .deterministic import IMAGE

def image_present() -> bool:
    return subprocess.run(["docker","image","inspect",IMAGE],capture_output=True).returncode==0

def run_synthetic(input_dir: Path, output_dir: Path) -> subprocess.CompletedProcess[str]:
    if not image_present(): raise RuntimeError("deterministic_image_missing")
    command=["docker","run","--rm","--pull=never","--network","none","--read-only","--cap-drop","ALL","--security-opt","no-new-privileges","--pids-limit","128","--memory","8g","--cpus","6","--tmpfs","/tmp:rw,noexec,nosuid,size=128m","--mount",f"type=bind,src={input_dir.resolve()},dst=/input,readonly","--mount",f"type=bind,src={output_dir.resolve()},dst=/output",IMAGE,"--input","/input/synthetic.json","--output","/output/result.json","--synthetic"]
    return subprocess.run(command,text=True,capture_output=True,timeout=180)


def historical_command(input_dir: Path, output_dir: Path, parquet_name: str, manifest_name: str) -> list[str]:
    """Return (but do not run) the isolated historical invocation for O4-D."""
    if not image_present(): raise RuntimeError("deterministic_image_missing")
    return ["docker","run","--rm","--pull=never","--network","none","--read-only","--cap-drop","ALL","--security-opt","no-new-privileges","--pids-limit","128","--memory","8g","--cpus","6","--tmpfs","/tmp:rw,noexec,nosuid,size=128m","--mount",f"type=bind,src={input_dir.resolve()},dst=/input,readonly","--mount",f"type=bind,src={output_dir.resolve()},dst=/output",IMAGE,"--input",f"/input/{parquet_name}","--manifest",f"/input/{manifest_name}","--output","/output/result.json"]
