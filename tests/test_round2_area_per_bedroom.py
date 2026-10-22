from __future__ import annotations

import math

import numpy as np
import pytest

from avm.experiments.round2_area_per_bedroom import (
    FEATURE_NAME,
    append_feature,
    candidate_contract,
    coverage_summary,
    recorded_area_per_recorded_bedroom,
)
from avm.modeling.features.contracts import FeatureContract, MatrixBundle


def test_formula_uses_only_positive_area_and_at_least_one_recorded_bedroom() -> None:
    assert recorded_area_per_recorded_bedroom(
        {"area_m2": 60, "bedrooms": 2}
    ) == pytest.approx(math.log(30))
    for row in (
        {"area_m2": 0, "bedrooms": 2},
        {"area_m2": 60, "bedrooms": 0},
        {"area_m2": 60, "bedrooms": None},
        {"area_m2": float("nan"), "bedrooms": 2},
    ):
        assert math.isnan(recorded_area_per_recorded_bedroom(row))


def test_coverage_summary_counts_only_finite_valid_formula_rows() -> None:
    rows = [
        {"area_m2": 60, "bedrooms": 2},
        {"area_m2": 30, "bedrooms": 1},
        {"area_m2": 20, "bedrooms": 0},
        {"area_m2": 0, "bedrooms": 1},
        {"area_m2": 10, "bedrooms": None},
    ]
    assert coverage_summary(rows) == {
        "rows": 5,
        "eligible": 2,
        "area_positive": 4,
        "bedroom_known": 4,
        "bedroom_zero": 1,
    }


def test_candidate_appends_one_numeric_slot_without_changing_base_slots() -> None:
    base_contract = FeatureContract(
        feature_set="test",
        logical_order=("area_log", "bedrooms", "district_missing", "city"),
        numeric_columns=("area_log", "bedrooms"),
        categorical_columns=("city",),
        encoded_width=None,
    )
    candidate = candidate_contract(base_contract)
    bundle = MatrixBundle(
        matrix=np.asarray(
            [[1.0, 2.0, 0.0, "Hanoi"], [2.0, 1.0, 1.0, "UNKNOWN"]], dtype=object
        ),
        references=(
            {"observation_id": "a"},
            {"observation_id": "b"},
        ),
        logical_columns=base_contract.logical_order,
        consumption_audit={"raw_feature_count": 4},
    )
    augmented = append_feature(
        bundle,
        {
            "a": {"area_m2": 60, "bedrooms": 2},
            "b": {"area_m2": 45, "bedrooms": 0},
        },
        candidate,
    )
    assert candidate.logical_order == (
        "area_log",
        "bedrooms",
        FEATURE_NAME,
        "district_missing",
        "city",
    )
    np.testing.assert_array_equal(augmented.matrix[:, [0, 1, 3, 4]], bundle.matrix)
    assert augmented.matrix[0, 2] == pytest.approx(math.log(30))
    assert math.isnan(float(augmented.matrix[1, 2]))


def test_candidate_rejects_mismatched_base_order() -> None:
    contract = FeatureContract(
        feature_set="test",
        logical_order=("area_log", "bedrooms", FEATURE_NAME),
        numeric_columns=("area_log", "bedrooms"),
        categorical_columns=(),
        encoded_width=None,
    )
    bundle = MatrixBundle(
        matrix=np.asarray([[1.0]], dtype=object),
        references=({"observation_id": "a"},),
        logical_columns=("wrong",),
        consumption_audit={},
    )
    with pytest.raises(ValueError, match="base_contract_order_mismatch"):
        append_feature(bundle, {"a": {"area_m2": 3, "bedrooms": 1}}, contract)
