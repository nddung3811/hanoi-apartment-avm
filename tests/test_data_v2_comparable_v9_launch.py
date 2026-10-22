import hashlib
import json

import pytest

from scripts.run_data_v2_comparable_v9_launch import launch_candidate_v9


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path):
    protocol = _write(tmp_path / "protocol.json", {"id": "protocol"})
    preflight = _write(tmp_path / "preflight.json", {"id": "preflight"})
    smoke = _write(tmp_path / "smoke.json", {"id": "smoke"})
    feature_snapshot = _write(tmp_path / "feature_snapshot.json", {"id": "fs"})
    v7_contract = _write(tmp_path / "v7_contract.json", {"id": "v7"})
    v7_snapshot = _write(tmp_path / "v7_snapshot.json", {"id": "v7s"})
    compat_snapshot = _write(tmp_path / "compat_snapshot.json", {"status": "PASS"})
    compat_contract = _write(
        tmp_path / "compat_contract.json",
        {"source_snapshot_receipt_path": "compat_snapshot.json"},
    )
    failure = _write(
        tmp_path / "failure.json",
        {
            "status": "STOPPED_FIRST_OUTER_FOLD_PRE_ESTIMATOR_FIT",
            "completed_counts": {
                "candidate_preprocessor_fit": 1,
                "candidate_estimator_fit": 0,
                "candidate_prediction": 0,
                "serialized_pipeline": 0,
                "outer_fold_predictions": 0,
                "oof_rows": 0,
                "scored_oof_rows": 0,
            },
            "heldout_access": False,
        },
    )
    compat_smoke = _write(
        tmp_path / "compat_smoke.json",
        {
            "schema_version": "avm.data-v2.comparable-v7-compat-smoke.v1",
            "status": "PASS_NO_FIT",
            "cohort_manifest_sha256": "cohort",
            "development_rows_sha256": "rows",
            "fold_assignments_sha256": "folds",
            "saved_t00_fit_matrix_sha256": "fit-matrix",
            "saved_t00_query_matrix_sha256": "query-matrix",
            "fit_rows": 6453,
            "query_rows": 1582,
            "encoded_fit_shape": [6453, 584],
            "encoded_query_shape": [1582, 584],
            "object_to_float64_comparison": "PASS_EXACT_VALUES_AND_NAN_POSITIONS",
            "candidate_preprocessor_fit_count": 0,
            "candidate_estimator_fit_count": 0,
            "prediction_or_scoring": False,
            "heldout_access": False,
        },
    )
    source = tmp_path / "source.py"
    source.write_text("pinned source", encoding="utf-8")
    source_copy = tmp_path / "source_copy.py"
    source_copy.write_bytes(source.read_bytes())
    contract = _write(
        tmp_path / "evidence_contract.json",
        {
            "schema_version": "avm.round2-extension.comparable-v9-evidence-contract.v1",
            "status": "FROZEN_PREFIT",
            "source_snapshot_receipt_path": "evidence_snapshot.json",
            "source_pins": {"source.py": _sha(source)},
            "compatibility_contract_path": "compat_contract.json",
            "compatibility_smoke_receipt_sha256": _sha(compat_smoke),
            "fit_failure_receipt_sha256": _sha(failure),
            "cohort_manifest_sha256": "cohort",
            "development_rows_sha256": "rows",
            "fold_assignments_sha256": "folds",
            "fold0_fit_matrix_sha256": "fit-matrix",
            "fold0_query_matrix_sha256": "query-matrix",
            "protocol_path": "protocol.json",
            "preflight_path": "preflight.json",
            "reference_smoke_receipt_path": "smoke.json",
            "feature_source_snapshot_receipt_path": "feature_snapshot.json",
            "v7_execution_contract_path": "v7_contract.json",
            "v7_execution_source_snapshot_receipt_path": "v7_snapshot.json",
            "protocol_sha256": _sha(protocol),
            "preflight_evidence_sha256": _sha(preflight),
            "reference_smoke_receipt_sha256": _sha(smoke),
            "feature_source_snapshot_receipt_sha256": _sha(feature_snapshot),
            "v7_execution_contract_sha256": _sha(v7_contract),
            "v7_execution_source_snapshot_receipt_sha256": _sha(v7_snapshot),
            "compatibility_contract_sha256": _sha(compat_contract),
            "compatibility_source_snapshot_receipt_sha256": _sha(compat_snapshot),
        },
    )
    evidence_snapshot = _write(
        tmp_path / "evidence_snapshot.json",
        {
            "status": "PASS",
            "evidence_contract_sha256": _sha(contract),
            "files": [
                {
                    "path": "source.py",
                    "sha256": _sha(source),
                    "snapshot_path": "source_copy.py",
                }
            ],
        },
    )
    required = {
        "evidence_gate_source_snapshot_receipt_sha256": _sha(evidence_snapshot),
        "evidence_gate_contract_sha256": _sha(contract),
        "compatibility_smoke_receipt_sha256": _sha(compat_smoke),
        "fit_failure_receipt_sha256": _sha(failure),
    }
    reviewer = _write(tmp_path / "reviewer.json", {"status": "PASS", **required})
    root_gate = _write(
        tmp_path / "root.json",
        {
            "status": "PASS",
            "fit_authorization": "AUTHORIZED_5_FOLD_COMPARABLE_V6",
            **required,
        },
    )
    args = {
        "root": tmp_path,
        "evidence_contract_path": contract,
        "compatibility_smoke_receipt_path": compat_smoke,
        "fit_failure_receipt_path": failure,
        "evidence_source_snapshot_receipt_path": evidence_snapshot,
        "v8_arguments": {
            "reviewer_gate_path": reviewer,
            "root_gate_path": root_gate,
        },
        "delegate": lambda **kwargs: {"delegated": True},
    }
    return args


@pytest.mark.parametrize(
    "bad_receipt", ["missing_smoke", "swapped_smoke", "stale_failure"]
)
def test_invalid_evidence_receipt_rejected_before_delegate(tmp_path, bad_receipt):
    args = _fixture(tmp_path)
    delegated = []
    args["delegate"] = lambda **kwargs: delegated.append(True)
    if bad_receipt == "missing_smoke":
        args["compatibility_smoke_receipt_path"] = tmp_path / "absent.json"
    elif bad_receipt == "swapped_smoke":
        path = tmp_path / "swapped_smoke.json"
        _write(path, {"status": "PASS_NO_FIT", "fit_rows": 1})
        args["compatibility_smoke_receipt_path"] = path
    else:
        _write(
            args["fit_failure_receipt_path"],
            {"status": "STOPPED", "completed_counts": {}},
        )
    with pytest.raises((ValueError, OSError)):
        launch_candidate_v9(**args)
    assert delegated == []


def test_valid_evidence_receipts_pass_before_delegate(tmp_path):
    result = launch_candidate_v9(**_fixture(tmp_path))
    assert result["evidence_gate_bindings"]["fit_failure_receipt_sha256"]
