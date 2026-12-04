"""O3-D uses synthetic fixtures only; no project data or API access."""
from __future__ import annotations

import json
import pytest

from src.orchestration.deterministic import Candidate, Decision, decide, initial_plan, validate_spec
from src.orchestration.docker_runtime import image_present, run_synthetic


def specimen(seasons=[2019,2020,2021,2022,2023]):
    return {"kind":"synthetic","seasons":seasons,"seed":42,"split":8,
            "x":[[0,0],[0,1],[1,0],[1,1],[0,.1],[.1,1],[1,.1],[.9,1],[0,.2],[.2,1],[1,.2],[.8,1]],
            "y":[0,0,1,1,0,0,1,1,0,0,1,1]}


def test_plan_rejects_reserved_years_and_deferred_xgboost():
    spec=initial_plan()[0]
    assert validate_spec(spec)["phase"] == "D1_E4_internal"
    with pytest.raises(ValueError): validate_spec({**spec,"validation_years":[2024]})
    with pytest.raises(ValueError): validate_spec({**spec,"algorithm":"XGBoost"})
    with pytest.raises(ValueError): validate_spec({**spec,"algorithm":"FLAML"})


def test_adaptation_rules_are_reproducible():
    base=Candidate("D1_E4_internal","LogisticRegression","e4",(2019,),(2022,),.52,.42,.02)
    assert decide(Candidate("D2_lineups","LightGBM","lineups_historical",(2019,),(2022,),.53,.415,.03),base) == Decision.KEEP
    assert decide(Candidate("D2_lineups","LightGBM","lineups_historical",(2019,),(2022,),.71,.40,.03),base) == Decision.TARGET
    assert decide(Candidate("D3_events","LightGBM","events_historical",(2019,),(2022,),.7,.5,.03,True),base) == Decision.INVALID


@pytest.mark.skipif(not image_present(), reason="O3-D image unavailable")
def test_cpu_container_runs_synthetic_fixture_offline_and_blocks_reserved_year(tmp_path):
    incoming=tmp_path/"incoming"; output=tmp_path/"output"; incoming.mkdir(); output.mkdir()
    (incoming/"synthetic.json").write_text(json.dumps(specimen()),encoding="utf8")
    result=run_synthetic(incoming,output)
    assert result.returncode == 0, result.stderr
    report=json.loads((output/"result.json").read_text(encoding="utf8"))
    assert report["kind"] == "synthetic_metrics" and report["seasons"][-1] == 2023
    (incoming/"synthetic.json").write_text(json.dumps(specimen([2025])),encoding="utf8")
    rejected=run_synthetic(incoming,output)
    assert rejected.returncode != 0 and "reserved_season" in rejected.stderr
