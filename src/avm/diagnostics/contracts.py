"""Schemas for iterative EDA evidence; they do not calculate diagnostics."""

from __future__ import annotations

from typing import Any

EDA_CYCLE_SCHEMA = "avm.eda-cycle.v1"
EDA_STAGES = (
    "question",
    "observation",
    "hypothesis",
    "possible_action",
    "controlled_experiment",
    "decision",
    "residual_diagnostic",
)
EDA_SCOPES = frozenset({"data", "model_residual", "reference"})


def validate_eda_cycle(payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != EDA_CYCLE_SCHEMA:
        raise ValueError("Unsupported EDA cycle schema")
    if payload.get("scope") not in EDA_SCOPES:
        raise ValueError("EDA scope must be data, model_residual, or reference")
    required = (
        "cycle_id",
        "run_id",
        "dataset_version",
        "cohort_scope",
        "split_scope",
        "prediction_source",
        "feature_version",
        "reference_version",
    )
    missing = [name for name in required if not payload.get(name)]
    if missing:
        raise ValueError(f"EDA cycle missing metadata: {', '.join(missing)}")
    for stage in EDA_STAGES:
        if not isinstance(payload.get(stage), dict):
            raise ValueError(f"EDA cycle stage must be an object: {stage}")
    question = payload["question"]
    if not question.get("question_id") or not question.get("text"):
        raise ValueError("EDA question needs question_id and text")
    observation = payload["observation"]
    if not observation.get("observation_id") or not observation.get("table"):
        raise ValueError("EDA observation needs an ID and source table")
    if not observation["table"].get("path") or not observation["table"].get("sha256"):
        raise ValueError("EDA observation table needs a path and SHA-256")
    hypothesis = payload["hypothesis"]
    if not hypothesis.get("hypothesis_id") or not hypothesis.get("mechanism"):
        raise ValueError("EDA hypothesis needs hypothesis_id and mechanism")
    action = payload["possible_action"]
    if not action.get("action_id") or not action.get("description"):
        raise ValueError("EDA possible action needs an ID and description")
    experiment = payload["controlled_experiment"]
    if not experiment.get("experiment_id") or not experiment.get("single_change"):
        raise ValueError("Controlled experiment requires an ID and one declared change")
    decision = payload["decision"]
    if decision.get("outcome") not in {"accept", "reject", "defer"}:
        raise ValueError("EDA decision outcome must be accept, reject, or defer")
    residual = payload["residual_diagnostic"]
    if not residual.get("question_id") or not residual.get("diagnostic_type"):
        raise ValueError("Residual diagnostic needs a question and diagnostic type")
