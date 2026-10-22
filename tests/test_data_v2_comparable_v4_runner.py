import hashlib
import json

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from scripts.run_data_v2_comparable_v4 import (
    _serialized_replay_predictions,
    _validate_fit_gates,
)


class _FixedLogPrediction:
    def predict(self, matrix):
        return np.linspace(1.0, 2.0, len(matrix))


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_fit_gates_reject_preflight_from_different_protocol(tmp_path):
    protocol_path = _write(
        tmp_path / "protocol.json",
        {"status": "FROZEN_PRE_FIT", "cohort_manifest_sha256": "cohort"},
    )
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    preflight_path = _write(
        tmp_path / "preflight.json",
        {
            "schema_version": "avm.data-v2.comparable-v4-preflight.v1",
            "status": "PREFLIGHT_PASS_NO_FIT",
            "protocol_sha256": "stale-protocol-sha",
            "geo_parity_receipt_sha256": "geo",
        },
    )
    reviewer_path = _write(tmp_path / "reviewer.json", {"status": "PASS"})
    root_path = _write(tmp_path / "root.json", {"status": "PASS"})

    assert protocol_sha != "stale-protocol-sha"
    with pytest.raises(ValueError, match="preflight_protocol_hash_mismatch"):
        _validate_fit_gates(
            root=tmp_path,
            protocol_path=protocol_path,
            preflight_path=preflight_path,
            reviewer_gate_path=reviewer_path,
            root_gate_path=root_path,
            source_snapshot_receipt_path=tmp_path / "not-needed.json",
        )


def test_serialized_pipeline_replay_is_bitwise_exact_without_candidate_fit(tmp_path):
    pipeline = Pipeline(
        [
            ("preprocess", FunctionTransformer(validate=False)),
            ("model", _FixedLogPrediction()),
        ]
    )
    query = np.asarray([[1.0, 2.0], [3.0, 4.0]])

    replay = _serialized_replay_predictions(
        pipeline, tmp_path / "synthetic_pipeline.joblib", query
    )

    expected = np.exp(np.asarray([1.0, 2.0]))
    np.testing.assert_array_equal(replay, expected)


@pytest.mark.parametrize("bad_gate", ["reviewer", "root"])
def test_fit_gates_require_both_gates_to_bind_exact_preflight_bytes(tmp_path, bad_gate):
    protocol_path = _write(
        tmp_path / "protocol.json",
        {
            "status": "FROZEN_PRE_FIT",
            "cohort_manifest_sha256": "cohort",
            "geo_parity_receipt_sha256": "geo",
            "source_pins": {},
        },
    )
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    snapshot_path = _write(
        tmp_path / "snapshot.json",
        {"status": "PASS", "protocol_sha256": protocol_sha, "files": []},
    )
    snapshot_sha = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    matrix_hash = "a" * 64
    fold_rows = [
        {
            "query_rows": 1607,
            "t00_fit_raw_matrix_sha256": matrix_hash,
            "t00_query_raw_matrix_sha256": matrix_hash,
            "augmented_fit_raw_matrix_sha256": matrix_hash,
            "augmented_query_raw_matrix_sha256": matrix_hash,
        }
        for _ in range(5)
    ]
    preflight_path = _write(
        tmp_path / "preflight.json",
        {
            "schema_version": "avm.data-v2.comparable-v4-preflight.v1",
            "status": "PREFLIGHT_PASS_NO_FIT",
            "protocol_sha256": protocol_sha,
            "source_snapshot_receipt_sha256": snapshot_sha,
            "geo_parity_receipt_sha256": "geo",
            "cohort_manifest_sha256": "cohort",
            "counts": {"outer_fold_count": 5, "outer_query_row_count": 8035},
            "folds": fold_rows,
        },
    )
    preflight_sha = hashlib.sha256(preflight_path.read_bytes()).hexdigest()
    reviewer_value = {
        "status": "PASS",
        "protocol_sha256": protocol_sha,
        "preflight_evidence_sha256": preflight_sha,
        "cohort_manifest_sha256": "cohort",
        "geo_parity_receipt_sha256": "geo",
        "source_snapshot_receipt_sha256": snapshot_sha,
    }
    root_value = {
        **reviewer_value,
        "independent_reviewer_gate_sha256": "to-fill",
    }
    reviewer_path = _write(tmp_path / "reviewer.json", reviewer_value)
    root_value["independent_reviewer_gate_sha256"] = hashlib.sha256(
        reviewer_path.read_bytes()
    ).hexdigest()
    if bad_gate == "reviewer":
        reviewer_value["preflight_evidence_sha256"] = "wrong"
        _write(reviewer_path, reviewer_value)
        root_value["independent_reviewer_gate_sha256"] = hashlib.sha256(
            reviewer_path.read_bytes()
        ).hexdigest()
    else:
        root_value["source_snapshot_receipt_sha256"] = "wrong"
    root_path = _write(tmp_path / "root.json", root_value)

    with pytest.raises(ValueError, match="gate_binding_mismatch"):
        _validate_fit_gates(
            root=tmp_path,
            protocol_path=protocol_path,
            preflight_path=preflight_path,
            reviewer_gate_path=reviewer_path,
            root_gate_path=root_path,
            source_snapshot_receipt_path=snapshot_path,
        )
