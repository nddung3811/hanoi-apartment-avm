from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from scipy import sparse

from avm.diagnostics.strict_json import (
    DuplicateJSONKeyError,
    strict_json_load,
    strict_json_loads,
)
from avm.experiments.phase3a_furniture import (
    _all_finite,
    _fit_predict_encoded,
    _non_furniture_projection_hash,
    _same_non_furniture,
    _validate_protocol_lineage,
    _write_jsonl,
    sha256_file,
)


def _names() -> tuple[str, ...]:
    return ("numeric_a", "listing_furniture", "category_b")


def test_single_furniture_column_change_preserves_other_logical_inputs() -> None:
    control = np.asarray([[1.0, "UNKNOWN", "x"], [2.0, "UNKNOWN", "y"]], dtype=object)
    candidate = np.asarray(
        [[1.0, "fully_furnished", "x"], [2.0, "UNKNOWN", "y"]], dtype=object
    )

    audit = _same_non_furniture(control, candidate, _names())

    assert audit["other_logical_slots_equal"] == 2
    assert audit["different_furniture_cells"] == 1
    assert _non_furniture_projection_hash(control, _names()) == (
        _non_furniture_projection_hash(candidate, _names())
    )


def test_non_furniture_change_fails_closed() -> None:
    control = np.asarray([[1.0, "UNKNOWN", "x"]], dtype=object)
    candidate = np.asarray([[1.0, "unfurnished", "changed"]], dtype=object)

    with pytest.raises(ValueError, match="non_furniture_raw_input_changed"):
        _same_non_furniture(control, candidate, _names())


def test_sparse_fit_prediction_and_jsonl_artifact_path(tmp_path: Path) -> None:
    class StubModel:
        fit_rows = None
        events = None

        def fit(self, matrix, target):
            self.events.append("fit")
            self.fit_rows = matrix.shape[0]
            self.target = target
            return self

        def predict(self, matrix):
            return np.zeros(matrix.shape[0])

    model = StubModel()
    model.events = []
    fit_matrix = sparse.csr_matrix([[0.0, 1.0], [2.0, 0.0]])
    query_matrix = sparse.csr_matrix([[1.0, 0.0]])
    prediction, elapsed = _fit_predict_encoded(
        model,
        fit_matrix,
        query_matrix,
        [{"asking_price_vnd": 100.0}, {"asking_price_vnd": 200.0}],
        on_fit_start=lambda: model.events.append("checkpoint"),
    )
    assert model.events == ["checkpoint", "fit"]
    assert model.fit_rows == 2
    assert np.allclose(model.target, np.log([100.0, 200.0]))
    assert np.array_equal(prediction, np.ones(1))
    assert elapsed >= 0
    assert _all_finite(np.asarray([[1.0, 2.0]]))

    output = tmp_path / "synthetic_oof.jsonl"
    _write_jsonl(output, [{"observation_id": "a", "prediction_vnd": 1.0}])
    assert output.read_text(encoding="utf-8") == (
        '{"observation_id": "a", "prediction_vnd": 1.0}\n'
    )


def test_sparse_nonfinite_inputs_fail_before_model_fit() -> None:
    class StubModel:
        fit_called = False

        def fit(self, matrix, target):
            self.fit_called = True

    model = StubModel()
    with pytest.raises(ValueError, match="candidate_encoded_fit_nonfinite"):
        _fit_predict_encoded(
            model,
            sparse.csr_matrix([[np.inf]]),
            sparse.csr_matrix([[0.0]]),
            [{"asking_price_vnd": 100.0}],
        )
    assert not model.fit_called


def test_stub_fit_and_output_on_saved_preprocessor_transform(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    states = joblib.load(
        root / "reports/avm/phase2_research_basis/run_20261011/oof/fold_states.joblib"
    )
    state = states["0"]
    encoded = (
        state["pipeline"].named_steps["preprocess"].transform(state["query_raw_matrix"])
    )
    assert isinstance(encoded, np.ndarray)
    assert encoded.dtype == object

    class StubModel:
        def fit(self, matrix, target):
            self.shape = matrix.shape
            self.dtype = matrix.dtype
            self.target_count = len(target)

        def predict(self, matrix):
            assert matrix.shape[1] == self.shape[1]
            return np.zeros(matrix.shape[0])

    model = StubModel()
    fit_rows = [{"asking_price_vnd": 100.0}] * encoded.shape[0]
    predictions, _ = _fit_predict_encoded(model, encoded, encoded, fit_rows)
    assert model.shape == encoded.shape
    assert model.dtype == object
    assert model.target_count == encoded.shape[0]
    rows = [
        {"observation_id": str(index), "prediction_vnd": float(value)}
        for index, value in enumerate(predictions)
    ]
    output = tmp_path / "saved_transform_oof_stub.jsonl"
    _write_jsonl(output, rows)
    assert len(output.read_text(encoding="utf-8").splitlines()) == encoded.shape[0]


def test_strict_plan_loader_rejects_nested_duplicate_freeze_key() -> None:
    document = (
        '{"plan":{"freeze_status":"FROZEN","scope":'
        '{"freeze_status":"x","freeze_status":"y"}}}'
    )

    with pytest.raises(DuplicateJSONKeyError, match="duplicate_json_key:freeze_status"):
        strict_json_loads(document, source="phase3a-test")


def test_pinned_v3_lineage_schema_used_by_runner() -> None:
    root = Path(__file__).resolve().parents[1]
    lineage_path = (
        root
        / "reports/avm/phase3a_furniture_recovery/run_20261011/analysis"
        / "protocol_lineage_v3.json"
    )
    assert sha256_file(lineage_path) == (
        "817a4f4818953cd88678712aa7a9925a747980f0c1531baa217b8a8393e2b650"
    )
    lineage = strict_json_load(lineage_path)
    _validate_protocol_lineage(lineage)
