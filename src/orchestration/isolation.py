"""Executor isolation decision.

Codex workspace-write confines tool calls, but two processes running as the
same Windows account can still modify the same repository.  O2 therefore
refuses real executor activation until an OS-level boundary is supplied.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IsolationVerdict:
    available: bool
    reason: str
    required_boundary: str


def executor_isolation_verdict() -> IsolationVerdict:
    return IsolationVerdict(
        available=False,
        reason="A same-user Codex CLI process cannot be prevented reliably from writing operational files by prompts, hashes, or workspace-write alone.",
        required_boundary="Run the executor under a separate restricted OS account, VM, or container with read-only project/data mounts and a dedicated writable experimental output mount.",
    )


def container_readiness_verdict(codex_in_container: bool) -> IsolationVerdict:
    if codex_in_container:
        return IsolationVerdict(True, "Container runner can enforce explicit readonly mounts and a separate writable experimental mount.", "Do not mount Docker socket, credentials, operational models, checkpoints, 2025, or 2026.")
    return IsolationVerdict(False, "Docker can isolate fixture files, but no approved containerized Codex CLI with official interactive authentication is configured.", "Build or obtain an approved minimal Codex runner image, then authenticate inside it through the official login flow without copying host credentials.")

