"""Strict, dependency-free contracts for untrusted agent outputs."""
from __future__ import annotations

import json
from typing import Any

ALLOWED_ALGORITHMS = {"DummyClassifier", "LogisticRegression", "GaussianNB", "DecisionTree", "KNN", "RandomForest", "XGBoost", "LightGBM", "FLAML"}
FORBIDDEN_ACTIONS = {"git push", "git commit", "git checkout", "git reset", "curl ", "invoke-webrequest", "balldontlie"}


class ContractError(ValueError):
    pass


def _require(payload: dict[str, Any], names: set[str]) -> None:
    missing = names - payload.keys()
    if missing:
        raise ContractError(f"missing_fields:{','.join(sorted(missing))}")


def _policy_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False).lower()


def validate_supervisor(payload: dict[str, Any], expected_cycle: int) -> dict[str, Any]:
    _require(payload, {"version", "cycle_id", "decision", "hypothesis", "justification", "experiment", "algorithms", "training_years", "validation_years", "metrics", "acceptance", "risks", "resource_limits"})
    if payload["version"] != 1 or payload["cycle_id"] != expected_cycle or payload["decision"] not in {"continue", "stop"}:
        raise ContractError("invalid_supervisor_identity_or_decision")
    if not set(payload["algorithms"]).issubset(ALLOWED_ALGORITHMS):
        raise ContractError("unauthorized_algorithm")
    years = list(payload["training_years"]) + list(payload["validation_years"])
    if not years or any(not isinstance(year, int) or year < 2019 or year > 2024 for year in years):
        raise ContractError("reserved_or_invalid_season")
    if not {"accuracy", "f1_macro", "confusion_matrix"}.issubset(set(payload["metrics"])):
        raise ContractError("required_metrics_absent")
    # Only the proposed action is executable intent.  Risk notes may correctly
    # mention protected branches, seasons, or prohibited APIs.
    text = _policy_text(payload.get("experiment", {}))
    if any(token in text for token in FORBIDDEN_ACTIONS):
        raise ContractError("forbidden_instruction_token")
    return payload


def validate_executor(payload: dict[str, Any], expected_cycle: int) -> dict[str, Any]:
    _require(payload, {"version", "cycle_id", "status", "artifacts", "parameters", "seed", "training_years", "validation_years", "metrics", "comparison", "seconds", "resource_usage", "errors", "hashes", "limitations"})
    if payload["version"] != 1 or payload["cycle_id"] != expected_cycle or payload["status"] not in {"completed", "failed", "stopped"}:
        raise ContractError("invalid_executor_identity_or_status")
    years = list(payload["training_years"]) + list(payload["validation_years"])
    if any(not isinstance(year, int) or year < 2019 or year > 2024 for year in years):
        raise ContractError("reserved_or_invalid_season")
    metrics = payload["metrics"]
    _require(metrics, {"accuracy", "f1_macro", "per_class", "confusion_matrix", "coverage"})
    if not 0 <= float(metrics["accuracy"]) <= 1 or not 0 <= float(metrics["f1_macro"]) <= 1:
        raise ContractError("invalid_metric_range")
    return payload

