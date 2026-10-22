from __future__ import annotations

import copy

import pytest

from avm.data import luna_21_district_version as task21


def _row(
    oid: str,
    cluster: str,
    listing: str,
    *,
    partition: str = "train",
    district: str | None = None,
    city: str = "City A",
    district_epoch_status: str = task21.SOURCE_LABEL_EPOCH,
    asking_price_vnd: int = 1000,
) -> dict:
    return {
        "observation_id": oid,
        "source_listing_id": listing,
        "property_cluster_id": cluster,
        "partition": partition,
        "city": city,
        "district": district,
        "district_missing_reason": "source_missing" if district is None else None,
        "district_epoch_status": district_epoch_status,
        "area_m2": 10.0,
        "asking_price_vnd": asking_price_vnd,
    }


def _decision(
    *,
    status: str = "accept_for_candidate_review",
    listing_value: str = "District A",
    project_value: str | None = None,
    old_value: str | None = None,
) -> tuple[dict, dict, dict[str, str]]:
    listing_hash = "a" * 64
    project_hash = "b" * 64
    evidence = [
        {
            "source_type": "listing_snapshot",
            "source_scope": "listing",
            "field": "full_location",
            "source_path": "evidence/listing.html",
            "source_sha256": listing_hash,
            "hash_status": "verified",
            "value": listing_value,
            "epoch": {"crawl_time": None},
        }
    ]
    hashes = {"evidence/listing.html": listing_hash}
    if project_value is not None:
        evidence.append(
            {
                "source_type": "verified_project_snapshot",
                "source_scope": "project",
                "field": "address",
                "source_path": "evidence/project.json",
                "source_sha256": project_hash,
                "hash_status": "verified",
                "value": project_value,
                "epoch": {"administrative_epoch": "explicit_label_epoch_not_inferred"},
            }
        )
        hashes["evidence/project.json"] = project_hash
    old_claims = {}
    if old_value is not None:
        old_claims["prior"] = {"candidate": old_value, "status": "old_claim"}
    decision = {
        "observation_id": "obs-1",
        "status": status,
        "target_used": False,
        "raw": {"city_raw": "City A"},
        "old_claims": old_claims,
        "evidence": evidence,
        "missing_reason": "evidence_not_sufficient",
    }
    overlay = {
        "observation_id": "obs-1",
        "district_candidate_legacy": {
            "status": status,
            "value": "District A" if status == "accept_for_candidate_review" else None,
            "approval_status": "proposed",
            "confidence": "high",
        },
    }
    return decision, overlay, hashes


def _apply(
    row: dict,
    decision: dict,
    overlay: dict,
    hashes: dict[str, str],
) -> tuple[list[dict], list[dict], dict]:
    updated, outcomes, application = task21.apply_district_policy(
        [row], {"obs-1": decision}, {"obs-1": overlay}, hashes
    )
    return updated, outcomes, application["counts"]


def test_explicit_hash_verified_listing_label_applies_without_approval_change() -> None:
    decision, overlay, hashes = _decision(project_value="District A")
    updated, outcomes, counts = _apply(
        _row("obs-1", "cluster-1", "listing-1"), decision, overlay, hashes
    )
    assert counts["applied"] == 1
    assert outcomes[0]["action"] == "applied"
    assert updated[0]["district"] == "District A"
    assert updated[0]["district_missing"] is False
    assert updated[0]["district_epoch_status"] == task21.SOURCE_LABEL_EPOCH
    assert (
        updated[0]["task21_district_lineage"]["historical_approval_status"]
        == "proposed"
    )
    assert updated[0]["task21_district_lineage"]["historical_approval_changed"] is False
    assert updated[0]["district_missing_reason"] is None


def test_same_value_is_noop_and_existing_other_epoch_is_deferred() -> None:
    decision, overlay, hashes = _decision()
    same, same_outcomes, same_counts = _apply(
        _row("obs-1", "cluster-1", "listing-1", district="District A"),
        decision,
        overlay,
        hashes,
    )
    assert same_counts["noop"] == 1
    assert same_outcomes[0]["action"] == "noop"
    assert same[0]["district"] == "District A"

    different, outcomes, counts = _apply(
        _row("obs-1", "cluster-1", "listing-1", district="District B"),
        decision,
        overlay,
        hashes,
    )
    assert counts["deferred"] == 1
    assert outcomes[0]["reason_code"] == "existing_district_epoch_conflict"
    assert different[0]["district"] == "District B"
    assert different[0]["district_missing"] is False


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"listing_value": "Different District"}, "insufficient_evidence"),
        ({"project_value": "Contradictory District"}, "epoch_or_source_conflict"),
        ({"old_value": "Different District"}, "epoch_or_source_conflict"),
    ],
)
def test_weak_or_conflicting_evidence_remains_missing(
    kwargs: dict, reason: str
) -> None:
    decision, overlay, hashes = _decision(**kwargs)
    updated, outcomes, counts = _apply(
        _row("obs-1", "cluster-1", "listing-1"), decision, overlay, hashes
    )
    assert counts["deferred"] == 1
    assert outcomes[0]["reason_code"] == reason
    assert updated[0]["district"] is None
    assert updated[0]["district_missing"] is True


def test_abstain_and_conflict_statuses_are_never_promoted() -> None:
    for status in ("abstain", "conflict"):
        decision, overlay, hashes = _decision(status=status)
        updated, outcomes, counts = _apply(
            _row("obs-1", "cluster-1", "listing-1"),
            decision,
            overlay,
            hashes,
        )
        assert counts["deferred"] == 1
        assert outcomes[0]["action"] == "deferred"
        assert updated[0]["district"] is None
        assert updated[0]["district_missing"] is True


def _base_features(ids: list[str]) -> dict[str, dict]:
    return {
        oid: {
            "features": {
                "district_category": "legacy",
                "project_id_category": "__MISSING__",
                "project_support_clusters_log1p": 0.0,
                "project_reference_ppsqm": None,
            }
        }
        for oid in ids
    }


def test_reference_and_encoding_are_fit_only_on_disjoint_train_clusters() -> None:
    fit = [
        _row(
            f"fit-{i}",
            f"cluster-{i}",
            f"listing-{i}",
            district="District A",
            asking_price_vnd=1000 + i,
        )
        for i in range(5)
    ]
    query = [
        _row(
            "query",
            "query-cluster",
            "query-listing",
            district="District A",
            asking_price_vnd=900000,
        )
    ]
    base = _base_features([row["observation_id"] for row in fit + query])
    features, encoding, references = task21._district_features_for_scope(
        fit,
        query,
        fit_scope="train_oof",
        base_features=base,
    )
    assert features[0]["features"]["district_missing"] == 0
    assert features[0]["features"]["city_district_reference_tier"] == "city_district"
    assert features[0]["audit"]["city_district_reference_support_clusters"] == 5
    assert encoding["fit_rows"] == 5
    assert references[0]["fit_target_policy"].startswith("train_cluster_median_oof")

    changed_query = copy.deepcopy(query)
    changed_query[0]["asking_price_vnd"] = 1
    replay, _, _ = task21._district_features_for_scope(
        fit,
        changed_query,
        fit_scope="train_oof",
        base_features=base,
    )
    assert replay[0]["features"] == features[0]["features"]

    with pytest.raises(task21.Task21Error, match="leakage"):
        task21._district_features_for_scope(
            fit,
            [_row("leak", "cluster-0", "listing-0")],
            fit_scope="train_oof",
            base_features={**base, "leak": base["query"]},
        )


def test_city_fallback_keeps_missing_district_flag() -> None:
    fit = [
        _row(
            f"fit-{i}",
            f"cluster-{i}",
            f"listing-{i}",
            district="District A",
            asking_price_vnd=2000 + i,
        )
        for i in range(5)
    ]
    query = [
        _row(
            "query",
            "query-cluster",
            "query-listing",
            district=None,
            district_epoch_status="unresolved_or_missing",
        )
    ]
    base = _base_features([row["observation_id"] for row in fit + query])
    features, _, references = task21._district_features_for_scope(
        fit,
        query,
        fit_scope="train_oof",
        base_features=base,
    )
    assert features[0]["features"]["district_missing"] == 1
    assert features[0]["features"]["city_district_reference_tier"] == "city"
    assert references[0]["key"] is None
