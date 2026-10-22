from copy import deepcopy

import pytest

from avm.modeling.adaptive_comparables_v2 import (
    build_inner_oof_features,
    build_query_feature,
    build_query_features,
)
from avm.modeling.reference_features import _fold_by_cluster


def _row(
    observation,
    cluster,
    price,
    *,
    area=60.0,
    bedrooms=2,
    bathrooms=1,
    project="p1",
    city="Hanoi",
    district="Ba Dinh",
    listing=None,
):
    return {
        "observation_id": observation,
        "property_cluster_id": cluster,
        "source_listing_id": listing or f"listing-{observation}",
        "asking_price_vnd": price,
        "area_m2": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "project_id": project,
        "city": city,
        "district": district,
    }


def test_query_target_is_never_used_and_query_cluster_is_excluded():
    donors = [
        _row("same-cluster-donor", "q-cluster", 999_000_000),
        _row("d1", "d1", 3_000_000_000, project="p1"),
        _row("d2", "d2", 4_000_000_000, project="p2"),
        _row("d3", "d3", 5_000_000_000, project="p3"),
    ]
    query = _row("q", "q-cluster", 100)
    changed = deepcopy(query)
    changed["asking_price_vnd"] = 9_999_999_999_999

    first = build_query_feature(query, donors, t00_reference_log_ppsqm=17.0)
    second = build_query_feature(changed, donors, t00_reference_log_ppsqm=17.0)

    assert first == second
    assert first["query_cluster_overlap_count"] == 0
    assert all(
        donor["property_cluster_id"] != "q-cluster"
        for donor in first["selected_donors"]
    )


def test_project_match_does_not_force_selection_over_better_locality_score():
    donors = [
        _row("same-project", "p", 4_000_000_000, area=80, bedrooms=3, project="qproj"),
        _row("nearby", "near", 3_500_000_000, area=60, bedrooms=2, project="other"),
        _row(
            "district", "district", 3_000_000_000, area=60, bedrooms=2, project="other2"
        ),
        _row(
            "city",
            "city",
            2_500_000_000,
            area=60,
            bedrooms=2,
            project="other3",
            district="Tay Ho",
        ),
    ]
    query = _row("q", "q", 1, project="qproj")

    feature = build_query_feature(query, donors, t00_reference_log_ppsqm=17.0)

    selected = {donor["property_cluster_id"] for donor in feature["selected_donors"]}
    assert "near" in selected
    assert feature["selected_donors"][0]["tier"] != "same_project"
    assert feature["selected_donor_count"] <= 5


def test_single_donor_is_allowed_and_shrinks_toward_parent():
    donors = [
        _row("d1", "d1", 6_000_000_000, area=60),
        _row("d2", "d2", 3_000_000_000, area=120, city="Da Nang", district="Hai Chau"),
    ]
    query = _row("q", "q", 1, area=60)

    feature = build_query_feature(query, donors, t00_reference_log_ppsqm=17.0)

    assert feature["selected_donor_count"] == 1
    assert feature["effective_support"] == pytest.approx(1.0)
    assert feature["shrinkage_alpha"] == pytest.approx(1 / 3)
    assert feature["parent_level"] == "city_district"
    assert feature["mean_selected_score"] is not None
    assert feature["weighted_log_price_per_m2_dispersion"] == pytest.approx(0.0)


def test_parent_falls_back_city_then_global_and_excludes_query_cluster():
    donors = [
        _row("same", "q", 999_000_000, city="Hue", district="Center"),
        _row("global", "g", 5_000_000_000, city="Hue", district="West"),
    ]
    query = _row("q", "q", 1, city="Hue", district="Center", project="none")

    feature = build_query_feature(query, donors, t00_reference_log_ppsqm=17.0)
    assert feature["parent_level"] == "city"
    assert feature["parent_support_cluster_count"] == 1
    assert feature["selected_donor_count"] == 1
    assert feature["selected_donors"][0]["property_cluster_id"] == "g"

    global_query = _row("q2", "q2", 1, city="Missing City", district=None)
    global_feature = build_query_feature(
        global_query, donors, t00_reference_log_ppsqm=17.0
    )
    assert global_feature["parent_level"] == "global"
    assert global_feature["local_pool_scope"] == "city"


def test_all_missing_structural_values_produce_parent_only_feature():
    donors = [_row("d", "d", 6_000_000_000, area=60, bedrooms=None, bathrooms=None)]
    query = _row("q", "q", 10, area=None, bedrooms=None, bathrooms=None)

    feature = build_query_feature(query, donors, t00_reference_log_ppsqm=18.0)

    assert feature["eligible_local_donor_count"] == 0
    assert feature["selected_donor_count"] == 0
    assert feature["effective_support"] == 0
    assert feature["shrinkage_alpha"] == 0
    assert feature["comparable_premium_log_ppsqm"] == pytest.approx(
        feature["parent_log_ppsqm"] - 18.0
    )


def test_deterministic_representative_and_tie_breaking():
    donors = [
        _row("z", "cluster-a", 99_000_000_000, listing="z-listing"),
        _row("a", "cluster-a", 3_000_000_000, listing="a-listing"),
        _row("b", "cluster-b", 3_000_000_000),
        _row("c", "cluster-c", 3_000_000_000),
    ]
    query = _row("q", "q", 1)
    first = build_query_feature(query, donors, t00_reference_log_ppsqm=17.0)
    second = build_query_feature(
        query, list(reversed(donors)), t00_reference_log_ppsqm=17.0
    )

    assert first == second
    selected = {donor["property_cluster_id"] for donor in first["selected_donors"]}
    assert "cluster-a" in selected
    assert (
        next(
            donor["observation_id"]
            for donor in first["selected_donors"]
            if donor["property_cluster_id"] == "cluster-a"
        )
        == "a"
    )


def test_inner_oof_uses_same_cluster_fold_plan_and_excludes_held_clusters():
    rows = [
        _row(f"obs-{index}", f"cluster-{index}", 3_000_000_000 + index * 10_000_000)
        for index in range(12)
    ]
    clusters = {row["property_cluster_id"] for row in rows}
    folds = _fold_by_cluster(clusters, n_splits=5, seed=42)
    baseline = {row["observation_id"]: 17.0 for row in rows}

    features = build_inner_oof_features(rows, baseline)

    assert len(features) == len(rows)
    assert len({row["observation_id"] for row in features}) == len(rows)
    for item in features:
        assert item["inner_fold"] == folds[item["property_cluster_id"]]
        assert item["query_cluster_overlap_count"] == 0
        assert item["inner_fit_cluster_count"] < len(clusters)


def test_no_donor_pool_fails_closed_instead_of_using_query_target():
    with pytest.raises(ValueError, match="at least one fit donor"):
        build_query_feature(
            _row("q", "q", 20_000_000_000),
            [],
            t00_reference_log_ppsqm=17.0,
        )


def test_batch_index_matches_single_query_and_retains_donor_provenance():
    donors = [
        _row(f"d{i}", f"d{i}", 3_000_000_000 + i * 10_000_000, area=60 + i)
        for i in range(10)
    ]
    queries = [
        _row("q1", "q1", 1, project="unseen"),
        _row("q2", "q2", 1, project="unseen", bedrooms=3),
    ]
    baselines = {"q1": 17.0, "q2": 17.2}

    batch = build_query_features(queries, donors, baselines)
    single = [
        build_query_feature(
            query, donors, t00_reference_log_ppsqm=baselines[query["observation_id"]]
        )
        for query in queries
    ]

    assert batch == single
    assert batch[0]["selected_donors"]
    assert {
        "source_listing_id",
        "weight",
        "price_per_m2",
        "area_m2",
        "bedrooms",
        "bathrooms",
    } <= batch[0]["selected_donors"][0].keys()
