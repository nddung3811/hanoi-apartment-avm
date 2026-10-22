from copy import deepcopy

from avm.modeling.reference_features import (
    SMOOTHING_GRID,
    ReferenceIndex,
    area_basis_sensitivity,
    build_oof_features,
    build_partition_features,
    build_refit_features,
    choose_smoothing_strength,
    oof_fold_audit,
    representative_rows,
)


def _row(
    observation_id,
    cluster,
    price,
    *,
    area=50,
    listing=None,
    project="p1",
    city="Hanoi",
    district="Ba Dinh",
    area_basis="net",
):
    return {
        "observation_id": observation_id,
        "source_listing_id": listing or f"listing-{observation_id}",
        "property_cluster_id": cluster,
        "asking_price_vnd": price,
        "area_m2": area,
        "project_id": project,
        "city": city,
        "district": district,
        "area_basis": area_basis,
    }


def test_oof_reference_is_invariant_to_target_changes_inside_query_cluster():
    rows = [
        _row("a-1", "cluster-a", 1_000, listing="listing-a"),
        _row("a-2", "cluster-a", 9_000, listing="listing-b"),
        _row("b-1", "cluster-b", 2_000),
        _row("c-1", "cluster-c", 3_000),
        _row("d-1", "cluster-d", 4_000),
    ]
    original = {row["observation_id"]: row for row in build_oof_features(rows)}

    changed = deepcopy(rows)
    for row in changed:
        if row["property_cluster_id"] == "cluster-a":
            row["asking_price_vnd"] *= 100
    updated = {row["observation_id"]: row for row in build_oof_features(changed)}

    assert original["a-1"]["reference_ppsqm"] == updated["a-1"]["reference_ppsqm"]
    assert original["a-2"]["reference_ppsqm"] == updated["a-2"]["reference_ppsqm"]
    assert original["a-1"]["oof_fold"] == original["a-2"]["oof_fold"]
    assert original["a-1"]["oof_cluster_overlap_count"] == 0


def test_representative_cluster_rule_is_fixed_and_deduplicates_targets():
    rows = [
        _row("z-observation", "cluster-a", 1_000, listing="z-listing"),
        _row("a-observation", "cluster-a", 9_000, listing="a-listing"),
    ]

    representative = representative_rows(rows)

    assert [row["observation_id"] for row in representative] == ["a-observation"]
    reversed_representative = representative_rows(list(reversed(rows)))
    assert [row["observation_id"] for row in reversed_representative] == [
        "a-observation"
    ]


def test_hierarchy_fallback_uses_current_location_labels_and_finite_global():
    references = [
        _row("r1", "c1", 500, area=50, project="p1", district="D1"),
        _row("r2", "c2", 1_500, area=50, project="p1", district="D1"),
        _row("r3", "c3", 2_500, area=50, project="p2", district="D2"),
        _row("r4", "c4", 3_500, area=50, project="p3", city="Da Nang", district="D3"),
    ]
    queries = [
        _row("q-project", "q1", 1, project="p1", district="D1"),
        _row("q-district", "q2", 1, project="unseen", district="D1"),
        _row("q-city", "q3", 1, project="unseen", district="unseen"),
        _row("q-global", "q4", 1, project="unseen", city="Hue", district="unseen"),
    ]

    features = ReferenceIndex(references).transform(queries)

    assert [row["fallback_level"] for row in features] == [
        "project",
        "city_district",
        "city",
        "global",
    ]
    assert [row["reference_ppsqm"] for row in features] == [20, 20, 30, 40]
    assert [row["support_cluster_count"] for row in features] == [2, 2, 3, 4]
    assert all(
        row["baseline_total_price_vnd"] == row["reference_ppsqm"] * 50
        for row in features
    )


def test_query_cluster_is_removed_even_when_present_in_reference_pool():
    references = [
        _row("same", "query-cluster", 50_000, project="p1"),
        _row("other", "other-cluster", 1_000, project="p1"),
    ]
    query = _row("query", "query-cluster", 2_000, project="p1")

    feature = ReferenceIndex(references).transform([query])[0]

    assert feature["reference_ppsqm"] == 20
    assert feature["support_cluster_count"] == 1


def test_train_oof_does_not_depend_on_validation_or_test_targets():
    train = [
        _row(f"train-{index}", f"train-cluster-{index}", 1_000_000 + index * 10_000)
        for index in range(12)
    ]
    validation = [_row("validation", "validation-cluster", 2_000_000)]
    test = [_row("test", "test-cluster", 3_000_000)]
    baseline = build_partition_features(train, validation)

    changed_validation = deepcopy(validation)
    changed_validation[0]["asking_price_vnd"] = 900_000_000_000
    changed_partition = build_partition_features(train, changed_validation)
    changed_test = deepcopy(test)
    changed_test[0]["asking_price_vnd"] = 700_000_000_000
    refit_original = build_refit_features(train, validation, test)
    refit_test_changed = build_refit_features(train, validation, changed_test)

    assert baseline["train"] == changed_partition["train"]
    assert baseline["validation"] == changed_partition["validation"]
    assert (
        refit_original["train_validation_oof"]
        == refit_test_changed["train_validation_oof"]
    )
    refit_clusters = {
        row["property_cluster_id"] for row in train + validation
    }
    assert all(
        row["oof_cluster_overlap_count"] == 0
        for row in refit_original["train_validation_oof"]
    )
    assert all(
        row["oof_reference_cluster_count"] + row["oof_heldout_cluster_count"]
        == len(refit_clusters)
        for row in refit_original["train_validation_oof"]
    )
    assert refit_original["test"] == ReferenceIndex(train + validation).transform(test)
    assert refit_original["test"] == refit_test_changed["test"]


def test_oof_clusters_never_overlap_reference_pool_and_missing_is_explicit():
    rows = [
        _row("a1", "a", 1_000, listing="a-listing"),
        _row("a2", "a", 1_100, listing="a-repost"),
        _row("b", "b", 2_000),
        _row("c", "c", 3_000),
        _row("d", "d", 4_000),
        _row("e", "e", 5_000),
    ]

    features = build_oof_features(rows, n_splits=3)
    by_id = {row["observation_id"]: row for row in features}

    assert by_id["a1"]["oof_fold"] == by_id["a2"]["oof_fold"]
    assert all(row["oof_cluster_overlap_count"] == 0 for row in features)
    assert all(
        row["oof_reference_cluster_count"] + row["oof_heldout_cluster_count"] == 5
        for row in features
    )
    empty_reference = ReferenceIndex([]).transform([_row("q", "q", 1_000)])[0]
    assert empty_reference["reference_ppsqm"] is None
    assert empty_reference["fallback_level"] is None
    assert empty_reference["reference_missing"] is True
    assert empty_reference["support_cluster_count"] == 0
    assert empty_reference["log1p_support_cluster_count"] == 0
    assert empty_reference["baseline_total_price_vnd"] is None


def test_fold_audit_hashes_disjoint_heldout_and_reference_cluster_sets():
    rows = [
        _row(f"obs-{index}", f"cluster-{index}", 1_000 + index * 10)
        for index in range(7)
    ]

    audit = oof_fold_audit(rows, n_splits=3)

    assert len(audit) == 3
    assert all(row["cluster_overlap_count"] == 0 for row in audit)
    assert all(
        row["heldout_cluster_count"] + row["reference_cluster_count"] == 7
        for row in audit
    )
    assert all(len(row["heldout_cluster_ids_sha256"]) == 64 for row in audit)


def test_validation_transform_and_smoothing_selection_use_train_reference_pool():
    train = [
        _row(f"train-{index}", f"c{index}", 1_000_000 + index * 50_000)
        for index in range(10)
    ]
    validation = [_row("v1", "v1", 1_500_000), _row("v2", "v2", 1_700_000)]

    selected = choose_smoothing_strength(train, validation)

    assert selected["selection_source"] == "validation_only"
    assert selected["grid"] == list(SMOOTHING_GRID)
    assert selected["selected_smoothing_strength"] in SMOOTHING_GRID
    changed = deepcopy(validation)
    for row in changed:
        row["asking_price_vnd"] *= 10
    assert ReferenceIndex(train).transform(
        validation
    ) == ReferenceIndex(train).transform(changed)


def test_area_basis_sensitivity_reports_mixing_without_conversion():
    rows = [
        _row("net-row", "net-cluster", 2_000, area_basis="net"),
        _row("gross-row", "gross-cluster", 3_000, area_basis="gross"),
        _row("unknown-row", "unknown-cluster", 4_000, area_basis=None),
    ]

    result = area_basis_sensitivity(rows)

    assert result["representative_clusters"] == 3
    assert result["basis_heterogeneity_observed"] is True
    assert result["basis_mixing_unresolved"] is True
    assert result["basis_sensitivity_available"] is True
    assert result["conversion_applied"] is False
    assert result["basis_groups"]["net"]["support_cluster_count"] == 1
    assert result["basis_groups"]["gross"]["support_cluster_count"] == 1
    assert (
        result["basis_groups"]["unknown_or_unavailable"]["support_cluster_count"]
        == 1
    )
