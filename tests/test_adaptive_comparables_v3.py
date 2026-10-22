from copy import deepcopy

import numpy as np
import pytest

from avm.modeling.adaptive_comparables_v2 import build_query_feature
from avm.modeling.adaptive_comparables_v3 import (
    build_comparable_preprocessor_v3,
    build_inner_oof_features_v3,
    build_query_feature_v3,
    comparable_feature_contract_v3,
)
from avm.modeling.features.contracts import FeatureContract
from avm.modeling.reference_features import _fold_by_cluster, build_oof_features


def _row(
    observation,
    cluster,
    price,
    *,
    listing=None,
    area=60.0,
    bedrooms=2,
    bathrooms=1,
    city="Hanoi",
    district="Ba Dinh",
    project="p1",
):
    return {
        "observation_id": observation,
        "source_listing_id": listing or f"listing-{observation}",
        "property_cluster_id": cluster,
        "asking_price_vnd": price,
        "area_m2": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "city": city,
        "district": district,
        "project_id": project,
    }


def test_target_poison_and_both_identity_overlaps_are_guarded():
    donors = [_row(f"d{i}", f"c{i}", 3_000_000_000 + i * 10_000_000) for i in range(8)]
    query = _row("q", "q-cluster", 1, listing="q-listing")
    changed = deepcopy(query)
    changed["asking_price_vnd"] = 999_000_000_000
    args = {"t00_reference_log_ppsqm": 17.0}

    assert build_query_feature_v3(query, donors, **args) == build_query_feature_v3(
        changed, donors, **args
    )
    assert build_query_feature_v3(query, donors, **args)[
        "comparable_premium_log_ppsqm"
    ] == pytest.approx(
        build_query_feature_v3(changed, donors, **args)["comparable_premium_log_ppsqm"]
    )
    with pytest.raises(ValueError, match="query_listing_in_fit_scope"):
        build_query_feature_v3(
            query,
            donors
            + [
                _row(
                    "same-listing", "other-cluster", 4_000_000_000, listing="q-listing"
                )
            ],
            **args,
        )
    with pytest.raises(ValueError, match="query_cluster_in_fit_scope"):
        build_query_feature_v3(
            query,
            donors + [_row("same-cluster", "q-cluster", 4_000_000_000)],
            **args,
        )


def test_missing_city_and_missing_or_nonpositive_area_fail_closed():
    donors = [_row(f"d{i}", f"c{i}", 3_000_000_000) for i in range(6)]
    query = _row("q", "q", 1)
    query["city"] = None
    with pytest.raises(ValueError, match="city_required"):
        build_query_feature_v3(query, donors, t00_reference_log_ppsqm=17.0)

    query = _row("q", "q", 1, area=None)
    with pytest.raises(ValueError, match="positive_area_required"):
        build_query_feature_v3(query, donors, t00_reference_log_ppsqm=17.0)

    donors[0]["area_m2"] = 0
    query = _row("q", "q", 1)
    result = build_query_feature_v3(query, donors, t00_reference_log_ppsqm=17.0)
    assert result["selected_donor_count"] <= 5


def test_missing_city_donors_are_excluded_and_reported_not_labeled_city():
    donors = [_row(f"d{i}", f"c{i}", 3_000_000_000) for i in range(6)]
    donors[0]["city"] = None
    result = build_query_feature_v3(
        _row("q", "q", 1), donors, t00_reference_log_ppsqm=17.0
    )
    assert result["excluded_missing_city_donor_count"] == 1
    assert all(
        item["source_listing_id"] != "listing-d0"
        for item in result["selected_donor_ids"]
    )


def test_vectorized_transform_matches_v2_for_complete_structural_rows():
    donors = [
        _row(
            f"d{i}",
            f"c{i}",
            2_900_000_000 + i * 90_000_000,
            area=45 + 3 * i,
            bedrooms=1 + i % 3,
            bathrooms=1 + i % 2,
            project=f"p{i % 3}",
            district=f"district-{i % 2}",
        )
        for i in range(12)
    ]
    query = _row(
        "q",
        "q-cluster",
        1,
        area=63,
        bedrooms=2,
        bathrooms=1,
        project="p1",
        district="district-1",
    )
    v2 = build_query_feature(query, donors, t00_reference_log_ppsqm=17.0)
    v3 = build_query_feature_v3(query, donors, t00_reference_log_ppsqm=17.0)
    assert v3["comparable_premium_log_ppsqm"] == pytest.approx(
        v2["comparable_premium_log_ppsqm"]
    )
    assert v3["selected_donor_count"] == v2["selected_donor_count"]
    assert [item["property_cluster_id"] for item in v3["selected_donor_ids"]] == [
        item["property_cluster_id"] for item in v2["selected_donors"]
    ]


def test_valid_city_without_scope_donors_uses_explicit_global_parent():
    donors = [_row("d", "c", 3_000_000_000, city="Other")]
    result = build_query_feature_v3(
        _row("q", "q", 1, city="Hanoi"),
        donors,
        t00_reference_log_ppsqm=17.0,
    )
    assert result["parent_level"] == "global"
    assert result["selected_donor_count"] == 0
    assert result["effective_support"] == 0
    assert result["shrinkage_alpha"] == 0
    assert np.isfinite(result["comparable_premium_log_ppsqm"])


def test_inner_fold_mapping_must_match_t00_reference_folds_exactly():
    rows = [
        _row(f"o{i}", f"cluster-{i}", 2_500_000_000 + i * 20_000_000) for i in range(20)
    ]
    references = build_oof_features(rows, n_splits=5, seed=42, smoothing_strength=0.0)
    reference_map = {
        item["observation_id"]: item["reference_ppsqm"] for item in references
    }
    fold_map = {item["observation_id"]: item["oof_fold"] for item in references}
    generated = build_inner_oof_features_v3(
        rows,
        reference_map,
        expected_fold_by_observation=fold_map,
        n_splits=5,
        seed=42,
    )
    assert {item["observation_id"] for item in generated} == {
        row["observation_id"] for row in rows
    }
    assert all(item["query_cluster_overlap_count"] == 0 for item in generated)
    assert all(item["query_listing_overlap_count"] == 0 for item in generated)

    broken = dict(fold_map)
    broken["o0"] = (broken["o0"] + 1) % 5
    with pytest.raises(ValueError, match="inner_fold_mapping_mismatch"):
        build_inner_oof_features_v3(
            rows,
            reference_map,
            expected_fold_by_observation=broken,
            n_splits=5,
            seed=42,
        )


def test_inner_scope_requires_exact_reference_ids():
    rows = [_row(f"o{i}", f"cluster-{i}", 2_500_000_000) for i in range(10)]
    fold_by_cluster = _fold_by_cluster(
        {row["property_cluster_id"] for row in rows}, n_splits=5, seed=42
    )
    folds = {
        row["observation_id"]: fold_by_cluster[row["property_cluster_id"]]
        for row in rows
    }
    with pytest.raises(ValueError, match="reference_id_set_mismatch"):
        build_inner_oof_features_v3(
            rows,
            {row["observation_id"]: 17.0 for row in rows[:-1]},
            expected_fold_by_observation=folds,
        )


def test_contract35_appends_index34_and_preserves_fitted_t00_encoding_prefix():
    base = FeatureContract(
        feature_set="test",
        logical_order=("numeric", "district_missing")
        + tuple(f"category-{index}" for index in range(32)),
        numeric_columns=("numeric",),
        categorical_columns=tuple(f"category-{index}" for index in range(32)),
        encoded_width=None,
    )
    contract35 = comparable_feature_contract_v3(base)
    assert len(contract35.logical_order) == 35
    assert contract35.logical_order[:34] == base.logical_order
    assert contract35.logical_order[34] == "comparable_premium_log_ppsqm"

    base_matrix = np.empty((8, 34), dtype=object)
    base_matrix[:, 0] = np.arange(8, dtype=float)
    base_matrix[:, 1] = 0.0
    for col in range(2, 34):
        base_matrix[:, col] = np.asarray(["a", "b"] * 4, dtype=object)
    comparable = np.asarray([-1.0, 0.0, 0.1, 0.2, 0.3, np.nan, 0.5, 0.7]).reshape(-1, 1)
    augmented = np.column_stack((base_matrix, comparable))

    from avm.modeling.preprocessing import build_historical_preprocessor

    t00_preprocessor = build_historical_preprocessor(base)
    candidate_preprocessor = build_comparable_preprocessor_v3(base)
    t00_encoded = t00_preprocessor.fit_transform(base_matrix)
    candidate_encoded = candidate_preprocessor.fit_transform(augmented)
    base_names = list(t00_preprocessor.get_feature_names_out())
    candidate_names = list(candidate_preprocessor.get_feature_names_out())

    assert candidate_names[: len(base_names)] == base_names
    np.testing.assert_array_equal(candidate_encoded[:, : len(base_names)], t00_encoded)
    assert candidate_encoded.shape[1] == len(base_names) + 2
