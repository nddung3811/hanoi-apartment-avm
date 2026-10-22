import json

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from scripts.run_data_v2_comparable_v5 import (
    _serialized_replay_predictions,
    _validate_fit_gates,
)


class _FixedLogPrediction:
    def predict(self, matrix):
        return np.linspace(1.0, 2.0, len(matrix))


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_fit_gate_rejects_preflight_with_stale_protocol_hash(tmp_path):
    protocol_path = _write(
        tmp_path / "protocol.json",
        {"status": "FROZEN_PRE_FIT", "cohort_manifest_sha256": "cohort"},
    )
    preflight_path = _write(
        tmp_path / "preflight.json",
        {
            "schema_version": "avm.data-v2.comparable-v5-preflight.v1",
            "status": "PREFLIGHT_PASS_NO_FIT",
            "t00_reference_units": (
                "raw_reference_ppsqm_logged_once_before_v5_inner_and_outer_features"
            ),
            "protocol_sha256": "stale",
        },
    )
    with pytest.raises(ValueError, match="preflight_protocol_hash_mismatch"):
        _validate_fit_gates(
            root=tmp_path,
            protocol_path=protocol_path,
            preflight_path=preflight_path,
            reviewer_gate_path=_write(tmp_path / "reviewer.json", {"status": "PASS"}),
            root_gate_path=_write(tmp_path / "root.json", {"status": "PASS"}),
            source_snapshot_receipt_path=tmp_path / "snapshot.json",
        )


def test_synthetic_serialized_pipeline_replay_has_exact_predictions(tmp_path):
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
    np.testing.assert_array_equal(replay, np.exp(np.asarray([1.0, 2.0])))
