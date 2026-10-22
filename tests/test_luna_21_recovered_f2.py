from __future__ import annotations

import copy

from avm.modeling import luna_21_recovered_f2 as task21


def _base_row() -> dict:
    return {
        "observation_id": "obs-1",
        "source_listing_id": "listing-1",
        "property_cluster_id": "cluster-1",
        "partition": "train",
        "asking_price_vnd": 3_000_000_000,
        "area_m2": 60.0,
        "bedrooms": 2,
        "bathrooms": 1,
        "city": "Hanoi",
        "district": "District A",
        "project_id": None,
    }


def test_source_linked_identity_does_not_require_verified_profile() -> None:
    record = {
        "project_identity_status": "source_linked",
        "project_id": "batdongsan:pj20",
        "identity_evidence": {"listing_section_href": "https://example.invalid/pj20"},
        "profile_verification_status": "unverified",
    }
    project_id, evidence, status = task21._source_linked_identity(record)
    assert project_id == "batdongsan:pj20"
    assert evidence["listing_section_href"].endswith("pj20")
    assert status == "source_linked"


def test_identity_does_not_fill_district_or_profile_fields() -> None:
    base = _base_row()
    source = {
        "observation_id": base["observation_id"],
        "partition": "train",
        "project_identity_status": "source_linked",
        "project_id": "batdongsan:pj20",
        "identity_evidence": {"listing_section_href": "https://example.invalid/pj20"},
        "district": "District B",
        "district_decision_status": "unresolved",
        "profile_verification_status": "unverified",
    }
    augmented, audit = task21.augment_rows([base], [source])
    assert augmented[0]["project_id"] == "batdongsan:pj20"
    assert augmented[0]["district"] == "District A"
    assert augmented[0].get("listing_building_tower") is None
    assert audit["counts"]["source_linked_identity"] == 1
    assert audit["counts"]["district_unresolved_preserved"] == 1


def test_identity_decision_is_target_invariant() -> None:
    source = {
        "project_identity_status": "source_linked",
        "project_id": "batdongsan:pj20",
        "identity_evidence": {"listing_section_href": "https://example.invalid/pj20"},
    }
    base_a = _base_row()
    base_b = copy.deepcopy(base_a)
    base_b["asking_price_vnd"] = 99_000_000_000
    out_a, _ = task21.augment_rows([base_a], [{**source, "observation_id": "obs-1", "partition": "train"}])
    out_b, _ = task21.augment_rows([base_b], [{**source, "observation_id": "obs-1", "partition": "train"}])
    assert out_a[0]["project_id"] == out_b[0]["project_id"]
    assert out_a[0]["_task21_identity_status"] == out_b[0]["_task21_identity_status"]


def test_reference_scope_audit_checks_cluster_and_listing_isolation() -> None:
    fit = [{"property_cluster_id": "c1", "source_listing_id": "l1"}]
    query = [{"property_cluster_id": "c2", "source_listing_id": "l2"}]
    audit = task21._audit_scope("query", fit, query, [], "fit_pool_only_query_apply")
    assert audit["fit_query_cluster_overlap"] == 0
    assert audit["fit_query_source_listing_overlap"] == 0
    assert audit["reference_fit_pool_only"] is True


def test_feature_schema_has_strict_f2_geo15_columns() -> None:
    numeric, categorical = task21.snapshot_features_v3._feature_columns(task21.F2_FEATURE_SET)
    # U0 has 33 declared raw columns plus the derived district_missing flag.
    assert len(numeric) + len(categorical) + 1 == 34
    geo = task21.snapshot_features_v3.geo_features_v3
    assert len(geo.LOCATION_FIELDS) + len(geo.POI_FIELDS) == 15
