from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from avm.cli import build_parser
from avm.diagnostics.contracts import EDA_CYCLE_SCHEMA, validate_eda_cycle
from avm.diagnostics.feature_consumption import (
    T00_CONSTANT_UNKNOWN_FIELDS,
    feature_gap_rows,
    read_feature_consumption_contract,
)
from avm.experiments.contracts import ArtifactPin, ExperimentSpec, RunRecord
from avm.experiments.registry import read_run_record, write_run_record
from avm.experiments.runner import (
    ReproductionError,
    _assert_optional_source_partition,
)
from avm.reporting.artifacts import artifact_table_reference, write_json_artifact

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE0_FEATURE_CONTRACT = (
    REPO_ROOT / "reports/avm/coordination_v115/phase0_research_foundation/"
    "run_20261011_phase0_seal/feature_consumption_contract.json"
)


def _cycle() -> dict:
    return {
        "schema_version": EDA_CYCLE_SCHEMA,
        "cycle_id": "cycle-fixed-01",
        "run_id": "run-fixed-01",
        "scope": "model_residual",
        "dataset_version": "dataset-fixed-01",
        "cohort_scope": "train-only synthetic IDs",
        "split_scope": "fixed folds",
        "prediction_source": "synthetic fixed predictions",
        "feature_version": "feature-fixed-01",
        "reference_version": "reference-fixed-01",
        "question": {"question_id": "q-01", "text": "Where is error concentrated?"},
        "observation": {
            "observation_id": "obs-01",
            "summary": "synthetic only",
            "table": {
                "path": "tables/residuals.json",
                "sha256": "a" * 64,
                "row_count": 2,
                "columns": ["observation_id", "signed_residual"],
            },
        },
        "hypothesis": {
            "hypothesis_id": "h-01",
            "mechanism": "synthetic grouping effect",
            "evidence_refs": ["obs-01"],
            "confounders": [],
            "leakage_risk": "none in synthetic fixture",
        },
        "possible_action": {"action_id": "a-01", "description": "test one change"},
        "controlled_experiment": {
            "experiment_id": "e-01",
            "control_run_id": "run-fixed-01",
            "single_change": "one declared change",
            "protocol_version": "fixed-v1",
            "metrics": ["mae"],
        },
        "decision": {
            "outcome": "defer",
            "rule": "predeclared rule",
            "evidence_refs": ["obs-01"],
            "limitations": ["synthetic fixture"],
        },
        "residual_diagnostic": {
            "question_id": "q-residual-01",
            "diagnostic_type": "signed_residual_by_area_band",
        },
    }


def test_reproduce_cli_requires_offline_anchor_and_output() -> None:
    args = build_parser().parse_args(
        [
            "reproduce",
            "--anchor",
            "configs/anchors/corrected_t00_20261010.toml",
            "--offline",
            "--output",
            "reports/reproductions/corrected_t00",
        ]
    )
    assert args.command == "reproduce"
    assert args.offline is True

    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "reproduce",
                "--anchor",
                "configs/anchors/corrected_t00_20261010.toml",
                "--output",
                "reports/reproductions/corrected_t00",
            ]
        )


def test_experiment_requires_single_change_and_control() -> None:
    spec = ExperimentSpec(
        experiment_id="e-01",
        hypothesis="One synthetic hypothesis.",
        control_run_id="r-00",
        single_change="switch only the synthetic numeric transform",
        data_version="d-1",
        cohort_version="c-1",
        split_version="s-1",
        feature_version="f-1",
        reference_version="ref-1",
        preprocessing_version="prep-1",
        model_config={"name": "fixed"},
        environment={"python": "3.12.10"},
        code_revision="unknown",
    )
    spec.validate()
    assert spec.to_dict()["single_change"].startswith("switch only")

    empty = ExperimentSpec(
        experiment_id="e-02",
        hypothesis="One synthetic hypothesis.",
        control_run_id="r-00",
        single_change="",
        data_version="d-1",
        cohort_version="c-1",
        split_version="s-1",
        feature_version="f-1",
        reference_version="ref-1",
        preprocessing_version="prep-1",
        model_config={"name": "fixed"},
        environment={"python": "3.12.10"},
        code_revision="unknown",
    )
    with pytest.raises(ValueError, match="single_change"):
        empty.validate()


def test_historical_query_source_can_be_id_keyed_without_partition_column() -> None:
    _assert_optional_source_partition(
        {"observation_id": "test-id-fixed", "asking_price_vnd": 123.0},
        expected_partition="test",
    )
    with pytest.raises(ReproductionError, match="conflicts with the sealed pointer"):
        _assert_optional_source_partition(
            {"partition": "train"}, expected_partition="test"
        )


def test_fresh_status_requires_fit_parity_and_prediction_metric_artifacts() -> None:
    predictions = ArtifactPin("predictions.json", "a" * 64, "predictions")
    metrics = ArtifactPin("metrics.json", "b" * 64, "metrics")
    record = RunRecord(
        run_id="r-fixed",
        run_kind="reproduction",
        status="fresh_reproduced",
        created_at_utc="2026-10-11T00:00:00+00:00",
        parity={"status": "PASS", "fresh_fit_performed": True},
        artifacts=(predictions, metrics),
    )
    record.validate()

    false_claim = RunRecord(
        run_id="r-replay",
        run_kind="reproduction",
        status="fresh_reproduced",
        created_at_utc="2026-10-11T00:00:00+00:00",
        parity={"status": "PASS", "fresh_fit_performed": False},
        artifacts=(predictions, metrics),
    )
    with pytest.raises(ValueError, match="fresh fit"):
        false_claim.validate()


def test_registry_is_append_only_and_rejects_path_traversal(tmp_path: Path) -> None:
    record = RunRecord(
        run_id="run-fixed-01",
        run_kind="reproduction",
        status="historical_replay",
        created_at_utc="2026-10-11T00:00:00+00:00",
        anchor_id="corrected_t00_20261010",
        limitations=("historical replay only",),
    )
    path = write_run_record(tmp_path, record)
    assert read_run_record(tmp_path, record.run_id)["status"] == "historical_replay"
    with pytest.raises(FileExistsError):
        write_run_record(tmp_path, record)
    with pytest.raises(ValueError, match="run_id"):
        write_run_record(tmp_path, replace(record, run_id="../escape"))
    assert path.parent == tmp_path


def test_eda_cycle_requires_question_to_residual_evidence_chain() -> None:
    cycle = _cycle()
    validate_eda_cycle(cycle)
    del cycle["residual_diagnostic"]
    with pytest.raises(ValueError, match="residual_diagnostic"):
        validate_eda_cycle(cycle)


def test_feature_gap_is_sealed_and_non_actionable_in_phase1() -> None:
    contract = read_feature_consumption_contract(PHASE0_FEATURE_CONTRACT)
    rows = feature_gap_rows(contract)
    assert {row["field_id"] for row in rows} == set(T00_CONSTANT_UNKNOWN_FIELDS)
    assert all(
        row["currently_consumed"]["status"] == "constant_unknown" for row in rows
    )
    assert all(row["encoding"]["width"] == 493 for row in rows)
    assert all(row["experiment"] is None for row in rows)
    assert all(row["decision"] == "no_change_in_phase1" for row in rows)


def test_artifact_writer_is_deterministic_hashed_and_confined(tmp_path: Path) -> None:
    payload = {"b": 2, "a": 1}
    pin = write_json_artifact(tmp_path, "nested/table.json", payload, role="table")
    raw = (tmp_path / "nested/table.json").read_bytes()
    assert pin.sha256 == hashlib.sha256(raw).hexdigest()
    assert json.loads(raw) == payload
    with pytest.raises(FileExistsError):
        write_json_artifact(tmp_path, "nested/table.json", payload, role="table")
    with pytest.raises(ValueError, match="clean path"):
        write_json_artifact(tmp_path, "../escape.json", payload, role="table")


def test_eda_table_reference_requires_repo_relative_hash(tmp_path: Path) -> None:
    reference = artifact_table_reference(
        path="eda/table.json",
        sha256="c" * 64,
        row_count=3,
        columns=["observation_id", "ape"],
    )
    assert reference["row_count"] == 3
    with pytest.raises(ValueError, match="repository-relative"):
        artifact_table_reference(
            path="../table.json",
            sha256="c" * 64,
            row_count=3,
            columns=["observation_id"],
        )
