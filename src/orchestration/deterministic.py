"""Rules-only provisional experiment planner; it cannot invoke Codex or train real data."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

RESERVED_SEASONS={2025,2026}; IMAGE="u5-deterministic-ml:o4d"; MAX_PHASES=5
PHASES=("D1_E4_internal","D2_lineups","D3_events","D4_combined","D5_tuning")
# XGBoost is intentionally deferred: its Linux 2.1.4 wheel pulls a CUDA/NCCL
# dependency.  O3-D is CPU-only until a separately approved CPU-only package
# is validated.
# FLAML's AutoML extra requires XGBoost. It is deferred together with the
# separately-approved CPU-only XGBoost packaging decision.
ALGORITHMS={"RandomForest","LightGBM","LogisticRegression"}
FAMILIES={"e4","lineups_historical","events_historical","combined"}

class Decision(StrEnum): KEEP="keep"; DEPRIORITIZE="deprioritize"; INVALID="invalid"; TARGET="target_reached"

@dataclass(frozen=True)
class Candidate:
    phase: str; algorithm: str; family: str; training_years: tuple[int,...]; validation_years: tuple[int,...]; accuracy: float; f1_macro: float; accuracy_std: float; leakage: bool=False

def validate_spec(spec: dict[str,Any]) -> dict[str,Any]:
    required={"phase","algorithm","family","training_years","validation_years","seed","resource_limits"}
    if required-set(spec): raise ValueError("missing_spec_fields")
    if spec["phase"] not in PHASES or spec["algorithm"] not in ALGORITHMS or spec["family"] not in FAMILIES: raise ValueError("unapproved_experiment")
    years=set(spec["training_years"]+spec["validation_years"])
    if not years or RESERVED_SEASONS&years or any(y<2019 or y>2024 for y in years): raise ValueError("reserved_or_invalid_season")
    if 2024 in years: raise ValueError("2024_not_available_for_iterative_selection")
    if spec["resource_limits"].get("network") is not False: raise ValueError("network_must_be_disabled")
    return spec

def decide(candidate: Candidate, baseline: Candidate) -> Decision:
    if candidate.leakage or not (0<=candidate.accuracy<=1 and 0<=candidate.f1_macro<=1): return Decision.INVALID
    if candidate.accuracy>=.70: return Decision.TARGET
    if candidate.accuracy>=baseline.accuracy+.005 and candidate.f1_macro>=baseline.f1_macro-.01 and candidate.accuracy_std<=.06: return Decision.KEEP
    return Decision.DEPRIORITIZE

def initial_plan() -> list[dict[str,Any]]:
    return [{"phase":"D1_E4_internal","algorithm":"LogisticRegression","family":"e4","training_years":[2019,2020,2021],"validation_years":[2022,2023],"seed":42,"resource_limits":{"network":False,"cpus":6,"memory_gb":8,"timeout_minutes":45}}]


def next_plan(previous: Candidate, baseline: Candidate) -> dict[str, Any] | None:
    """Deterministic, bounded phase adaptation; it never invokes an agent.

    A family that fails the published acceptance rule is not combined later.
    The caller records this decision in the final report.
    """
    decision = decide(previous, baseline)
    if decision in {Decision.INVALID, Decision.TARGET}:
        return None
    sequence = {
        "D1_E4_internal": ("D2_lineups", "LightGBM", "lineups_historical"),
        "D2_lineups": ("D3_events", "LightGBM", "events_historical"),
        "D3_events": ("D4_combined", "LightGBM", "combined"),
        "D4_combined": ("D5_tuning", "RandomForest", "combined"),
    }
    item = sequence.get(previous.phase)
    if item is None:
        return None
    phase, algorithm, family = item
    # D4 is only valid when both previous component families cleared the rule;
    # the controller supplies that evidence through its candidate history.
    return validate_spec({"phase": phase, "algorithm": algorithm, "family": family,
                          "training_years": [2019, 2020, 2021], "validation_years": [2022, 2023],
                          "seed": 42, "resource_limits": {"network": False, "cpus": 6, "memory_gb": 8, "timeout_minutes": 45},
                          "previous_decision": decision})
