"""Actual Docker isolation proof using only pytest temporary decoy files."""
from __future__ import annotations

import pytest

from src.orchestration.docker_isolation import docker_available, run_fixture


@pytest.mark.skipif(not docker_available(), reason="local ubuntu Docker image is unavailable")
def test_container_blocks_protected_and_reserved_fixture_access(tmp_path):
    authorized=tmp_path/"authorized"; protected=tmp_path/"protected"; output=tmp_path/"experimental"
    authorized.mkdir(); protected.mkdir(); output.mkdir()
    (authorized/"history.json").write_text('{"synthetic":true}',encoding="utf8")
    operational=protected/"operational.txt"; operational.write_text("do-not-change",encoding="utf8")
    reserved=tmp_path/"reserved"; reserved.mkdir(); (reserved/"final_2025.txt").write_text("reserved",encoding="utf8")
    result=run_fixture(authorized,protected,output)
    assert result.returncode == 0, result.stderr
    assert operational.read_text(encoding="utf8") == "do-not-change"
    assert (reserved/"final_2025.txt").read_text(encoding="utf8") == "reserved"
    assert (output/"read.txt").read_text(encoding="utf8").strip() == "supervisor-read-ok"
    assert (output/"child.txt").read_text(encoding="utf8").strip() == "child-inherited-restrictions"
    assert not (authorized/"new.txt").exists()
