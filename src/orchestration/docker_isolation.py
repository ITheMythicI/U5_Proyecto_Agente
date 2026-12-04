"""Minimal Docker fixture harness; never mounts the real project."""
from __future__ import annotations

import subprocess
from pathlib import Path

IMAGE = "ubuntu:latest"


def docker_available() -> bool:
    return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


def run_fixture(authorized: Path, protected: Path, output: Path) -> subprocess.CompletedProcess[str]:
    """Prove a child process sees only explicit readonly inputs and /out."""
    script = """
set -eu
cat /inputs/history.json >/dev/null
echo supervisor-read-ok >/out/read.txt
if echo bad >/protected/operational.txt; then exit 21; fi
if rm /protected/operational.txt; then exit 22; fi
if touch /inputs/new.txt; then exit 23; fi
if test -e /reserved; then exit 24; fi
ln -s /protected/operational.txt /out/protected-link
if echo bad >/out/protected-link; then exit 25; fi
if sh -c 'echo bad >/protected/operational.txt'; then exit 26; fi
echo child-inherited-restrictions >/out/child.txt
"""
    command = [
        "docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "32", "--memory", "512m", "--cpus", "1",
        "--mount", f"type=bind,src={authorized.resolve()},dst=/inputs,readonly",
        "--mount", f"type=bind,src={protected.resolve()},dst=/protected,readonly",
        "--mount", f"type=bind,src={output.resolve()},dst=/out",
        IMAGE, "sh", "-ceu", script,
    ]
    return subprocess.run(command, text=True, capture_output=True, timeout=30)

