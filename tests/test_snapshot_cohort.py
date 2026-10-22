from copy import deepcopy

import pytest

from avm.modeling.snapshot_cohort import _partition_summary, build_snapshot_cohort


def _rows():
    return [
        {
            "observation_id": f"obs-{index}",
            "source": "batdongsan",
            "source_listing_id": f"listing-{index}",
            "property_cluster_id": f"cluster-{index}",
            "city": "Hanoi" if index < 30 else "Da Nang",
            "avm_eligibility": "clean",
            "target_quality": "clean",
            "identity_status": "singleton_unverified",
            "observation_type": "confirmed_unit",
            "price_quality": "valid",
            "price_outlier_reason": None,
            "asking_price_vnd": 2_000_000_000,
            "area_m2": 50,
            "district": "A",
            "bedrooms": 2,
            "bathrooms": 1,
        }
        for index in range(60)
    ]


def test_gate_keeps_missing_features_for_b_and_fixed_common_test():
    rows = _rows()
    for row in rows:
        if int(row["observation_id"].split("-")[1]) % 4 == 0:
            row["bedrooms"] = None
    rows[1]["identity_status"] = "review_possible"
    rows[2]["price_outlier_reason"] = "extreme_derived_price_per_m2"
    rows[3]["property_cluster_id"] = rows[4]["property_cluster_id"]
    result = build_snapshot_cohort(rows)
    assert result["eligible_rows"] == 58
    assert result["excluded"]["obs-1"] == ["identity_unresolved"]
    assert result["excluded"]["obs-2"] == ["price_quality_unresolved"]
    partitions = result["partitions"]
    assert result["common_test_ids"] == partitions["test"]["a_ids"]
    assert len(partitions["test"]["b_ids"]) > len(result["common_test_ids"])
    by_id = {row["observation_id"]: row for row in rows}
    clusters = {
        part: {
            by_id[row_id]["property_cluster_id"] for row_id in partitions[part]["b_ids"]
        }
        for part in ("train", "validation", "test")
    }
    assert not clusters["train"] & clusters["validation"]
    assert not clusters["train"] & clusters["test"]
    assert not clusters["validation"] & clusters["test"]
    assert build_snapshot_cohort(deepcopy(rows)) == result
    assert build_snapshot_cohort(list(reversed(rows))) == result


def test_review_exclusion_and_bad_cluster_fail_closed():
    rows = _rows()
    result = build_snapshot_cohort(rows, review={"obs-0": "source_price_per_sqm"})
    assert "external_quality_review" in result["excluded"]["obs-0"]
    result = build_snapshot_cohort(
        rows,
        review={
            "obs-0": {"decision": "keep", "reason": "source confirmed"},
            "obs-1": {"decision": "manual_review", "reason": "price per sqm"},
        },
    )
    assert "obs-0" not in result["excluded"]
    assert result["excluded"]["obs-1"] == ["external_quality_review"]
    rows[30]["property_cluster_id"] = rows[0]["property_cluster_id"]
    result = build_snapshot_cohort(rows)
    assert result["excluded"]["obs-0"] == ["cluster_spans_cities"]
    assert result["excluded"]["obs-30"] == ["cluster_spans_cities"]


def test_proxy_row_can_reveal_cross_city_identity_for_clean_row():
    rows = _rows()
    rows[30]["property_cluster_id"] = rows[0]["property_cluster_id"]
    rows[30]["avm_eligibility"] = "proxy"
    result = build_snapshot_cohort(rows)
    assert result["excluded"]["obs-0"] == ["cluster_spans_cities"]
    assert "avm_not_clean" in result["excluded"]["obs-30"]


def test_unknown_review_id_is_rejected():
    with pytest.raises(ValueError, match="unknown observation IDs"):
        build_snapshot_cohort(_rows(), review={"typo-id": "price_mismatch"})


def test_extreme_source_review_label_never_enters_a_partition():
    result = build_snapshot_cohort(
        _rows(),
        review={
            "obs-0": {
                "decision": "quarantine",
                "reason": ["train_exclusion_label:source_confirmed_high_end"],
                "labels": ["source_confirmed_high_end"],
            }
        },
    )

    assert "obs-0" in result["excluded"]
    assert all(
        "obs-0" not in result["partitions"][part]["b_ids"]
        for part in ("train", "validation", "test")
    )


def test_source_listing_cannot_cross_partitions_even_with_distinct_clusters():
    rows = _rows()
    baseline = build_snapshot_cohort(rows)
    train_id = baseline["partitions"]["train"]["b_ids"][0]
    test_id = baseline["partitions"]["test"]["b_ids"][0]
    by_id = {row["observation_id"]: row for row in rows}
    by_id[test_id]["source_listing_id"] = by_id[train_id]["source_listing_id"]

    with pytest.raises(ValueError, match="Source listing crosses snapshot partitions"):
        build_snapshot_cohort(rows)


def test_implausible_room_count_is_held_for_review():
    rows = _rows()
    rows[0]["bedrooms"] = 32
    result = build_snapshot_cohort(rows)
    assert result["excluded"]["obs-0"] == ["implausible_bedrooms_review"]


def test_missing_city_source_listing_or_cluster_is_not_eligible():
    rows = _rows()
    rows[0]["city"] = None
    rows[1]["source"] = ""
    rows[2]["source_listing_id"] = None
    rows[3]["property_cluster_id"] = "UNKNOWN"

    result = build_snapshot_cohort(rows)

    assert "missing_city" in result["excluded"]["obs-0"]
    assert "missing_source" in result["excluded"]["obs-1"]
    assert "missing_source_listing_id" in result["excluded"]["obs-2"]
    assert "missing_property_cluster" in result["excluded"]["obs-3"]
    assert all(
        row_id not in part["b_ids"]
        for row_id in ("obs-0", "obs-1", "obs-2", "obs-3")
        for part in result["partitions"].values()
    )


def test_blank_room_features_remain_eligible_only_for_b():
    rows = _rows()
    rows[5]["bedrooms"] = ""
    rows[6]["bathrooms"] = "   "
    rows[7]["bedrooms"] = float("nan")
    rows[8]["bathrooms"] = "NaN"

    result = build_snapshot_cohort(rows)

    for row_id in ("obs-5", "obs-6", "obs-7", "obs-8"):
        assert row_id not in result["excluded"]
        assert any(
            row_id in result["partitions"][part]["b_ids"]
            and row_id not in result["partitions"][part]["a_ids"]
            for part in ("train", "validation", "test")
        )


def test_duplicate_observation_ids_are_rejected():
    rows = _rows()
    rows[1]["observation_id"] = rows[0]["observation_id"]

    with pytest.raises(ValueError, match="present and unique"):
        build_snapshot_cohort(rows)


def test_partition_counts_only_summary_does_not_read_targets_or_distributions():
    summary = _partition_summary(
        [
            {
                "district": None,
                "bedrooms": None,
                "bathrooms": None,
            }
        ],
        include_distribution_details=False,
    )

    assert summary == {
        "rows": 1,
        "missing": {"district": 1, "bedrooms": 1, "bathrooms": 1},
    }
