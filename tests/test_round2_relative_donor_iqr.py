from __future__ import annotations

import copy

import numpy as np
import pytest

from avm.experiments.round2_relative_donor_iqr import (
    FEATURE_NAME,
    _donor_summary,
    build_relative_iqr_scope,
)
from avm.modeling.features.contracts import FeatureContract
from avm.modeling.historical_t00 import build_fit_matrix, historical_matrix_hash
from avm.modeling.preprocessing import (
    build_historical_preprocessor,
    fit_transform_scope,
)


def _row(index: int, *, partition: str = "train", project: str = "p1") -> dict:
    return {
        "observation_id": f"obs-{index:03d}",
        "property_cluster_id": f"cluster-{index:03d}",
        "source_listing_id": f"listing-{index:03d}",
        "partition": partition,
        "project_id": project,
        "city": "Hanoi",
        "district": "Ba Dinh",
        "area_m2": 50.0 + index,
        "bedrooms": 2,
        "bathrooms": 1,
        "listing_floor": "UNKNOWN",
        "listing_furniture": "UNKNOWN",
        "listing_legal_status_claim": "UNKNOWN",
        "listing_house_orientation": "UNKNOWN",
        "listing_balcony_orientation": "UNKNOWN",
        "area_basis": "UNKNOWN",
        "listing_building_tower": "UNKNOWN",
        "_geo_values": {},
        "asking_price_vnd": 1_000_000_000.0 + index * 25_000_000,
    }


def _base_contract() -> FeatureContract:
    numeric = ("area_log", "bedrooms", "bathrooms")
    categorical = ("district", "city")
    return FeatureContract(
        feature_set="F0",
        logical_order=(*numeric, "district_missing", *categorical),
        numeric_columns=numeric,
        categorical_columns=categorical,
        encoded_width=None,
    )


def _query_row(index: int) -> dict:
    row = _row(index, partition="query")
    row.pop("asking_price_vnd")
    return row


def test_nested_scope_adds_one_column_and_keeps_base_projection_exact() -> None:
    fit_rows = [_row(i) for i in range(25)]
    query_rows = [_query_row(i + 100) for i in range(5)]
    base = _base_contract()

    result = build_relative_iqr_scope(fit_rows, query_rows, base)
    base_fit = build_fit_matrix(fit_rows, base)

    assert result.contract.logical_order.count(FEATURE_NAME) == 1
    assert len(result.contract.logical_order) == len(base.logical_order) + 1
    assert result.fit_bundle.matrix.shape == (25, len(base.logical_order) + 1)
    assert result.query_bundle.matrix.shape == (5, len(base.logical_order) + 1)
    np.testing.assert_array_equal(
        result.fit_bundle.matrix[:, : len(base.numeric_columns)],
        base_fit.matrix[:, : len(base.numeric_columns)],
    )
    np.testing.assert_array_equal(
        result.fit_bundle.matrix[:, len(base.numeric_columns) + 1 :],
        base_fit.matrix[:, len(base.numeric_columns) :],
    )
    assert len(result.fit_rows) == 25
    assert len(result.query_rows) == 5
    assert all(row[FEATURE_NAME] >= 0 for row in (*result.fit_rows, *result.query_rows))
    assert result.audit["all_inner_query_clusters_excluded"] is True
    assert result.audit["all_outer_query_clusters_excluded"] is True
    assert all(
        fold["fit_query_cluster_overlap_count"] == 0
        for fold in result.audit["inner_folds"]
    )
    assert all(row["iqr_donor_overlap_count"] == 0 for row in result.fit_rows)
    assert all(row["iqr_donor_overlap_count"] == 0 for row in result.query_rows)

    preprocessor = build_historical_preprocessor(result.contract)
    encoded_fit, encoded_query = fit_transform_scope(
        preprocessor, result.fit_bundle.matrix, result.query_bundle.matrix
    )
    feature_names = list(map(str, preprocessor.get_feature_names_out()))
    assert encoded_fit.shape[0] == 25
    assert encoded_query.shape[0] == 5
    assert encoded_fit.shape[1] == encoded_query.shape[1] == len(feature_names)
    assert np.isfinite(np.asarray(encoded_fit).astype(float)).all()
    assert np.isfinite(np.asarray(encoded_query).astype(float)).all()
    assert "numeric__x3" in feature_names
    assert "numeric_missing__missingindicator_x3" in feature_names


def test_nan_in_unchanged_base_slot_preserves_hash_exact_projection() -> None:
    fit_rows = [_row(i) for i in range(25)]
    fit_rows[0]["bathrooms"] = None
    query_rows = [_query_row(i + 100) for i in range(5)]
    base = _base_contract()

    result = build_relative_iqr_scope(fit_rows, query_rows, base)
    base_fit = build_fit_matrix(fit_rows, base)

    assert result.audit["fit_non_iqr_raw_projection_sha256"] == (
        historical_matrix_hash(base_fit.matrix)
    )


def test_training_row_own_target_does_not_change_its_nested_feature() -> None:
    rows = [_row(i) for i in range(25)]
    before = build_relative_iqr_scope(rows, [_query_row(100)], _base_contract())
    target_row = next(
        row for row in before.fit_rows if row["observation_id"] == "obs-000"
    )
    changed = copy.deepcopy(rows)
    changed[0]["asking_price_vnd"] *= 2.0
    after = build_relative_iqr_scope(changed, [_query_row(100)], _base_contract())
    changed_row = next(
        row for row in after.fit_rows if row["observation_id"] == "obs-000"
    )

    assert target_row["relative_donor_iqr"] == changed_row["relative_donor_iqr"]
    assert (
        target_row["iqr_donor_observation_ids_sha256"]
        == changed_row["iqr_donor_observation_ids_sha256"]
    )


def test_query_target_is_rejected_before_reference_computation() -> None:
    fit_rows = [_row(i) for i in range(25)]
    query = _row(100, partition="query")
    query["asking_price_vnd"] = object()
    with pytest.raises(ValueError, match="query_target_must_be_removed"):
        build_relative_iqr_scope(fit_rows, [query], _base_contract())


def test_single_donor_has_valid_zero_iqr_and_invalid_median_fails() -> None:
    query = _query_row(101)
    donor = _row(1)
    reference = {
        "fallback_level": "project",
        "support_cluster_count": 1,
        "reference_ppsqm": donor["asking_price_vnd"] / donor["area_m2"],
    }
    buckets = {"project": {"p1": [donor]}}
    summary = _donor_summary(query, reference, buckets)
    assert summary[FEATURE_NAME] == 0.0
    assert summary["iqr_donor_count"] == 1

    bad_reference = dict(reference, reference_ppsqm=0.0)
    with pytest.raises(ValueError, match="median_reference_mismatch"):
        _donor_summary(query, bad_reference, buckets)
