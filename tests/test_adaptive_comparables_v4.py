import pytest

from avm.modeling.adaptive_comparables_v3 import (
    build_inner_oof_features_v3,
    build_query_feature_v3,
)
from avm.modeling.adaptive_comparables_v4 import (
    build_inner_oof_features_v4,
    build_query_feature_v4,
)
from avm.modeling.reference_features import _fold_by_cluster


def _row(index, *, city="Hanoi", area=None, bedrooms=None, bathrooms=None):
    return {
        "observation_id": f"obs-{index}",
        "source_listing_id": f"listing-{index}",
        "property_cluster_id": f"cluster-{index}",
        "asking_price_vnd": 2_500_000_000 + index * 25_000_000,
        "area_m2": area if area is not None else 45.0 + index % 9 * 2.5,
        "bedrooms": bedrooms if bedrooms is not None else index % 3 + 1,
        "bathrooms": bathrooms if bathrooms is not None else index % 2 + 1,
        "city": city,
        "district": f"district-{index % 2}",
        "project_id": f"project-{index % 4}",
    }


def test_v4_batched_inner_features_exactly_match_v3_with_sparse_and_missing_fields():
    rows = [_row(index) for index in range(24)]
    rows[0] = _row(0, city="Singleton City", bedrooms=None, bathrooms=None)
    rows[1] = _row(1, area=52, bedrooms=None, bathrooms=1)
    refs = {row["observation_id"]: 17.0 + index / 100 for index, row in enumerate(rows)}
    cluster_folds = _fold_by_cluster(
        {row["property_cluster_id"] for row in rows}, n_splits=5, seed=42
    )
    expected = {
        row["observation_id"]: cluster_folds[row["property_cluster_id"]] for row in rows
    }

    naive = build_inner_oof_features_v3(
        rows, refs, expected_fold_by_observation=expected
    )
    batched = build_inner_oof_features_v4(
        rows, refs, expected_fold_by_observation=expected
    )

    assert batched == naive
    sparse = next(row for row in batched if row["observation_id"] == "obs-0")
    assert sparse["parent_level"] == "global"
    assert sparse["selected_donor_count"] == 0
    assert sparse["shrinkage_alpha"] == 0


def test_v4_query_transform_matches_v3_and_keeps_identity_guards():
    donors = [_row(index) for index in range(8)]
    query = _row(20, bedrooms=None, bathrooms=1)
    assert build_query_feature_v4(
        query, donors, t00_reference_log_ppsqm=17.0
    ) == build_query_feature_v3(query, donors, t00_reference_log_ppsqm=17.0)

    poisoned = dict(query, asking_price_vnd=999_000_000_000)
    assert build_query_feature_v4(
        poisoned, donors, t00_reference_log_ppsqm=17.0
    ) == build_query_feature_v4(query, donors, t00_reference_log_ppsqm=17.0)
    with pytest.raises(ValueError, match="query_listing_in_fit_scope"):
        build_query_feature_v4(
            query,
            donors + [dict(_row(30), source_listing_id=query["source_listing_id"])],
            t00_reference_log_ppsqm=17.0,
        )
