import pytest

from avm.modeling.core_modeling_view import (
    build_core_modeling_view,
    validate_core_only_policy,
)
from avm.modeling.snapshot_cohort import build_snapshot_cohort


def _candidate_row(observation_id="obs-core", *, district="District A"):
    return {
        "observation_id": observation_id,
        "source": "batdongsan",
        "source_listing_id": f"listing-{observation_id}",
        "property_cluster_id": f"cluster-{observation_id}",
        "city": "Source City",
        "district": district,
        "bedrooms": 2,
        "bathrooms": 1,
        "area_m2": 50.0,
        "asking_price_vnd": 2_000_000_000,
        "avm_eligibility": "quarantine",
        "quality_eligibility": "quarantine",
        "quality_reason": "coordinate_not_valid",
        "target_quality": "clean",
        "price_quality": "valid",
        "price_outlier_reason": None,
        "identity_eligibility": "clean",
        "identity_status": "singleton_unverified",
        "observation_type": "confirmed_unit",
        "semantic_review_label": "single_unit",
        "semantic_review_source": "fixture_review",
        "semantic_review_confidence": "high",
        "semantic_review_evidence_codes": ["one_unit"],
        "semantic_rule": "fixture-rule",
        "provenance": {
            "raw_snapshot_path": "data/raw/listing.html",
            "raw_parser_version": "fixture-v1",
            "timestamp_evidence": {"observed_at": "not a feature"},
            "project_evidence": {"project_id": "not a feature"},
        },
        "latitude": 1.0,
        "distance_park_m": 100.0,
    }


def _quality_row(row):
    return {
        "observation_id": row["observation_id"],
        "eligibility": "quarantine",
        "eligibility_reason": "coordinate_not_valid",
        "eligible_for_price_model": True,
        "eligible_for_geo_enrichment": False,
        "identity_eligibility": "clean",
        "target_status": "usable_clean",
        "price_quality": "valid",
        "price_semantics": "exact_total",
        "price_vnd": row["asking_price_vnd"],
        "area_m2": row["area_m2"],
        "city": row["city"],
        "listing_id": row["source_listing_id"],
        "observation_type": row["observation_type"],
    }


def _policy(observation_id="obs-core"):
    return {
        "status": "conservative_policy_adjudication_complete_not_cohort_frozen",
        "core_policy": (
            "Only coordinate_not_valid bypasses avm_not_clean; preserve every "
            "other gate, source-city labels; no coordinates or GEO features. "
            "City vintage remains source-labelled, not current-boundary normalized."
        ),
        "input_hashes": {"candidate": "candidate-hash", "audit": "audit-hash"},
        "source_decisions_sha256": "decisions-hash",
        "review_sources_sha256": {
            "geo_review": "geo-hash",
            "B_delta": "b-delta-hash",
            "C_full": "c-full-hash",
        },
        "adjudicator_code_sha256": "code-hash",
        "core_only_approved_exception_ids": [observation_id],
        "core_only_exception_count": 1,
    }


def _review_rows(observation_id="obs-core"):
    return [
        {
            "observation_id": observation_id,
            "quality_observation_eligibility_reason": "coordinate_not_valid",
            "eligible_for_price_model_source": "True",
            "city_address_conflict": "False",
        }
    ]


def _geo_rows(observation_id="obs-core"):
    return [
        {
            "observation_id": observation_id,
            "proposed_class": "core_candidate_no_spatial",
            "evidence": [{"path": "fixture.html", "sha256": "fixture-hash"}],
        }
    ]


def _verified_hashes():
    return {
        "candidate_dataset": "candidate-hash",
        "price_area_audit": "audit-hash",
        "source_decisions": "decisions-hash",
        "geo_review": "geo-hash",
        "source_review_B_delta": "b-delta-hash",
        "source_review_C_full": "c-full-hash",
        "adjudicator_code": "code-hash",
        "policy_sha256": "policy-hash",
    }


def test_only_coordinate_gate_can_be_validated_for_core_exception():
    row = _candidate_row()
    verified = validate_core_only_policy(
        [row],
        [_quality_row(row)],
        _review_rows(),
        _geo_rows(),
        _policy(),
        {},
        verified_hashes=_verified_hashes(),
    )

    assert verified["exception_ids"] == ["obs-core"]
    assert verified["verification"] == (
        "coordinate_not_valid_is_the_only_bypass_needed_reason"
    )


def test_mixed_gate_causes_do_not_bypass_core_exception():
    row = _candidate_row()
    row["price_outlier_reason"] = "review_outlier"

    with pytest.raises(ValueError, match="non-coordinate exclusion causes"):
        validate_core_only_policy(
            [row],
            [_quality_row(row)],
            _review_rows(),
            _geo_rows(),
            _policy(),
            {},
            verified_hashes=_verified_hashes(),
        )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (
            lambda policy: policy.update(source_decisions_sha256="wrong"),
            "SHA-256 mismatch",
        ),
        (
            lambda policy: policy.update(
                core_only_approved_exception_ids=["unknown-id"]
            ),
            "unknown candidate IDs",
        ),
    ],
)
def test_policy_hash_and_unknown_ids_fail(mutate, message):
    row = _candidate_row()
    policy = _policy()
    mutate(policy)

    with pytest.raises(ValueError, match=message):
        validate_core_only_policy(
            [row],
            [_quality_row(row)],
            _review_rows(),
            _geo_rows(),
            policy,
            {},
            verified_hashes=_verified_hashes(),
        )


def test_core_exception_cannot_clear_review_hold():
    row = _candidate_row()
    review = {
        "obs-core": {
            "decision": "manual_review",
            "reason": ["source_review_proposed_keep"],
            "approval_status": "proposed",
        }
    }

    with pytest.raises(ValueError, match="non-coordinate exclusion causes"):
        validate_core_only_policy(
            [row],
            [_quality_row(row)],
            _review_rows(),
            _geo_rows(),
            _policy(),
            review,
            verified_hashes=_verified_hashes(),
        )


def test_modeling_view_withholds_bad_district_and_preserves_labels_and_holds():
    exception = _candidate_row(district="Huyện Thanh Quan")
    held = _candidate_row("obs-held")
    held["avm_eligibility"] = "clean"
    held["quality_reason"] = None
    hold = {
        "decision": "manual_review",
        "reason": ["source_review_proposed_keep"],
        "approval_status": "proposed",
        "labels": ["secondary_inventory"],
    }
    view = build_core_modeling_view(
        [exception, held],
        core_only_exception_ids={"obs-core"},
        merged_review={"obs-held": hold},
        provenance={"candidate_dataset_sha256": "dataset-hash"},
        policy_sha256="policy-hash",
    )
    records = {row["observation_id"]: row for row in view["records"]}

    assert view["core_only_policy_sha256"] == "policy-hash"
    assert view["source_city_labels_preserved_verbatim"] is True
    assert view["boundary_mapping_applied"] is False
    assert records["obs-core"]["city"] == "Source City"
    assert records["obs-core"]["district"] is None
    assert records["obs-core"]["asking_price_vnd"] == exception["asking_price_vnd"]
    assert records["obs-core"]["area_m2"] == exception["area_m2"]
    assert records["obs-core"]["identity_status"] == exception["identity_status"]
    assert records["obs-core"]["property_cluster_id"] == exception[
        "property_cluster_id"
    ]
    assert records["obs-core"]["core_only_exception"]["applied"] is True
    assert records["obs-held"]["review_hold"] == hold
    assert records["obs-held"]["exclusion_labels"] == ["secondary_inventory"]
    assert records["obs-held"]["review_hold"]["approval_status"] == "proposed"
    assert "latitude" not in records["obs-core"]
    assert "distance_park_m" not in records["obs-core"]
    assert "project_evidence" not in records["obs-core"]["provenance"]


def test_cohort_gate_bypasses_only_avm_coordinate_hold():
    rows = []
    for index in range(30):
        row = _candidate_row(f"obs-{index}")
        row["avm_eligibility"] = "quarantine" if index == 0 else "clean"
        row["quality_reason"] = "coordinate_not_valid" if index == 0 else None
        row["city"] = "Hanoi"
        row["property_cluster_id"] = f"cluster-{index}"
        row["source_listing_id"] = f"listing-{index}"
        rows.append(row)

    cohort = build_snapshot_cohort(
        rows,
        core_only_exception_ids={"obs-0"},
        include_distribution_details=False,
    )

    assert cohort["eligible_rows"] == 30
    assert cohort["core_only_exception_ids"] == ["obs-0"]
    assert "obs-0" not in cohort["excluded"]
    assert all(
        "price_vnd" not in part["summary"]
        for part in cohort["partitions"].values()
    )
