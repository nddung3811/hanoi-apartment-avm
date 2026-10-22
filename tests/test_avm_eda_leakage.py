from datetime import UTC, datetime, timedelta

from scripts.audit_avm_eda_leakage import audit, split_rows


def _row(index):
    return {
        "observation_id": str(index),
        "source": "fixture",
        "source_listing_id": str(index),
        "property_cluster_id": str(index),
        "observed_at": (
            datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index)
        ).isoformat(),
        "observed_at_provenance": "crawler_acquisition_time",
        "avm_eligibility": "clean",
        "target_quality": "clean",
        "identity_status": "singleton_unverified",
        "asking_price_vnd": 2_000_000_000,
        "area_m2": 50,
        "bedrooms": 2,
        "bathrooms": 1,
        "district": "A",
        "city": "Hanoi",
    }


def test_possible_identity_is_excluded_and_clusters_do_not_cross_split():
    rows = [_row(i) for i in range(20)]
    rows[0]["identity_status"] = "review_possible"
    rows[1]["property_cluster_id"] = rows[-1]["property_cluster_id"]
    result = split_rows(rows)
    assert result["eligible"] == 19
    assert result["status"] == "ok"
    assert result["cluster_overlap"] == {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }


def test_project_values_without_availability_are_flagged():
    rows = [_row(i) for i in range(10)]
    rows[0]["project_num_towers"] = 3
    result = audit(rows)
    assert result["project_temporal_leakage"]["status"] == "unverified"
    assert result["by_city"]["Hanoi"]["missing"]["project_num_towers"]["count"] == 9
