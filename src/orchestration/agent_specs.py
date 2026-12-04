"""Command specifications only; this module never starts an agent."""
from __future__ import annotations

from pathlib import Path

from .isolation import executor_isolation_verdict


def supervisor_command(root: Path, schema: Path, prompt_file: Path) -> list[str]:
    return ["codex", "exec", "--sandbox", "read-only", "--json", "--output-schema", str(schema), "-C", str(root), "-"]


def executor_command(root: Path, schema: Path, prompt_file: Path) -> list[str]:
    verdict = executor_isolation_verdict()
    if not verdict.available:
        raise RuntimeError(verdict.reason)
    return ["codex", "exec", "--sandbox", "workspace-write", "--json", "--output-schema", str(schema), "-C", str(root), "-"]

