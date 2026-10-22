from copy import deepcopy
from math import log1p

import pytest

from avm.modeling.feature_f1_adapter import (
    F1B_FIELDS,
    adapt_modeling_view,
    add_fit_scoped_project_support,
)
from avm.modeling.feature_f1_modeling import (
    _reference_oof_audit,
    _reference_row,
    _support_scopes,
    select_f2_baseline,
)
from avm.modeling.reference_features import build_oof_features


def _evidence(observation_id, **extra):
    return {
        "source_observation_id": observation_id,
        "evidence_id": f"evidence-{observation_id}",
        **extra,
    }


def _feature(
    observation_id,
    value=None,
    status="missing_source_value",
    confidence="none",
    source="listing",
):
    return {
        "value": value,
        "source": source,
        "confidence": confidence,
        "resolution_status": status,
        "evidence": _evidence(observation_id),
    }


def _fixture(*, district=None, project_id=None, floor=None):
    observation_id = "listing-1:confirmed_unit"
    features = {name: _feature(observation_id) for name in F1B_FIELDS}
    features["listing_floor_claim"] = (
        _feature(
            observation_id,
            value="high_unspecified",
            status="source_listing_qualitative_floor_band",
            confidence="low",
            source="candidate_listing_field_with_verified_local_snapshot",
        )
        if floor is None
        else floor
    )
    features["listing_entrance_orientation"] = _feature(
        observation_id,
        value="NE",
        status="source_listing_compass_claim",
        confidence="high",
    )
    features["listing_legal_claim"] = _feature(
        observation_id,
        value=["certificate_claim"],
        status="ad_claim_only_unverified",
        confidence="medium",
    )
    features["train_project_cluster_support_log1p"] = _feature(
        observation_id,
        value=None,
        status="project_id_unverified",
        confidence="none",
    )
    if project_id is not None:
        features["project_id"] = _feature(
            observation_id,
            value=project_id,
            status="verified_explicit_project_href_and_project_record",
            confidence="high",
            source="explicit_listing_project_link_joined_to_verified_project_record",
        )
        features["project_id"]["evidence"].update(
            {
                "listing_snapshot_path": "data/raw/detail_html/listing.html",
                "listing_snapshot_sha256": "a" * 64,
                "project_snapshot_path": "data/raw/project_html/project.html",
                "project_snapshot_sha256": "b" * 64,
                "project_source_id": "42",
            }
        )
        features["project_building_tower_key"] = _feature(
            observation_id,
            value="toa:A1",
            status="verified_project_scoped_tower_key",
            confidence="medium",
        )
        features["train_project_cluster_support_log1p"] = _feature(
            observation_id,
            value=0.0,
            status="verified_project_seen_in_train",
            confidence="high",
        )
    return {
        "modeling_view": {
            "records": [
                {
                    "observation_id": observation_id,
                    "source": "batdongsan",
                    "source_listing_id": "listing-1",
                    "property_cluster_id": "cluster-1",
                    "city": "Hanoi",
                    "district": district,
                    "bedrooms": 2,
                    "bathrooms": 1,
                    "area_m2": 60.0,
                    "asking_price_vnd": 3_000_000_000,
                    "avm_eligibility": "eligible",
                }
            ]
        },
        "cohort": {
            "eligible_rows": 1,
            "partitions": {
                "train": {"b_ids": [observation_id], "a_ids": [observation_id]},
                "validation": {"b_ids": [], "a_ids": []},
                "test": {"b_ids": [], "a_ids": []},
            },
        },
        "feature_view": {
            "records": [
                {
                    "observation_id": observation_id,
                    "partition": "train",
                    "in_A_subset": True,
                    "in_B_subset": True,
                    "lineage": {"source_listing_id": "listing-1"},
                    "base_features": {
                        "area_m2": 60.0,
                        "bedrooms": 2,
                        "bathrooms": 1,
                        "city": "Hanoi",
                        "district": district,
                    },
                    "features": features,
                }
            ]
        },
    }


def _support_row(observation_id, cluster, project, *, target=3_000_000_000):
    return {
        "observation_id": observation_id,
        "source_listing_id": observation_id,
        "property_cluster_id": cluster,
        "partition": "train",
        "city": "Hanoi",
        "district": "Quận Ba Đình",
        "area_m2": 60.0,
        "area_basis": "net",
        "asking_price_vnd": target,
        "f1_values": {
            "project_id": project,
            "train_project_cluster_support_log1p": None,
        },
        "f1_provenance": {
            "project_id": {"evidence": {"evidence_id": f"project-{project}"}}
        },
        "f1_adaptation": {},
    }


def test_adapter_preserves_provenance_and_withholds_low_confidence_floor():
    inputs = _fixture()
    rows, coverage = adapt_modeling_view(
        inputs["modeling_view"], inputs["cohort"], inputs["feature_view"]
    )
    row = rows[0]
    original = inputs["feature_view"]["records"][0]["features"]

    assert row["f1_values"]["listing_floor_claim"] is None
    assert (
        row["f1_provenance"]["listing_floor_claim"] == original["listing_floor_claim"]
    )
    assert row["f1_values"]["listing_entrance_orientation"] == "NE"
    assert (
        row["f1_provenance"]["listing_entrance_orientation"]
        == original["listing_entrance_orientation"]
    )
    assert row["f1_values"]["listing_legal_claim"] == "certificate_claim"
    assert row["f1_verified_legal_status"] is False
    assert (
        coverage["after_adapter"]["overall"]["listing_floor_claim"]["policy_filtered"]
        == 1
    )
    assert (
        coverage["after_adapter"]["overall"]["listing_floor_claim"]["schema_loss"] == 0
    )


def test_adapter_preserves_district_withholding_target_ids_and_base_values():
    inputs = _fixture(district=None)
    rows, coverage = adapt_modeling_view(
        inputs["modeling_view"], inputs["cohort"], inputs["feature_view"]
    )
    row = rows[0]

    assert row["district"] is None
    assert row["asking_price_vnd"] == 3_000_000_000
    assert row["observation_id"] == "listing-1:confirmed_unit"
    assert row["partition"] == "train"
    assert row["in_A_subset"] is True
    assert coverage["join_cardinality"] == "one_to_one_exact_cohort_b"


def test_adapter_fails_closed_on_unknown_status_and_bad_join_cardinality():
    inputs = _fixture()
    inputs["feature_view"]["records"][0]["features"]["listing_furnishing_claim"].update(
        value="fully_furnished", confidence="high", resolution_status="invented_status"
    )
    with pytest.raises(ValueError, match="Unrecognized F1 status"):
        adapt_modeling_view(
            inputs["modeling_view"], inputs["cohort"], inputs["feature_view"]
        )

    inputs = _fixture()
    inputs["feature_view"]["records"].append(
        deepcopy(inputs["feature_view"]["records"][0])
    )
    with pytest.raises(ValueError, match="Duplicate feature_view observation_id"):
        adapt_modeling_view(
            inputs["modeling_view"], inputs["cohort"], inputs["feature_view"]
        )


def test_project_support_train_only_and_refit_train_plus_validation():
    train = [
        _support_row("a1", "cluster-a", "project-p"),
        _support_row("a2", "cluster-a", "project-p"),
        _support_row("b1", "cluster-b", "project-p"),
    ]
    validation = [_support_row("c1", "cluster-c", "project-p")]
    validation[0]["partition"] = "validation"

    train_features, train_scope = add_fit_scoped_project_support(
        train, train, fit_scope="A_train", cohort_sha256="cohort"
    )
    validation_train_only, _ = add_fit_scoped_project_support(
        train, validation, fit_scope="A_train", cohort_sha256="cohort"
    )
    refit_features, refit_scope = add_fit_scoped_project_support(
        train + validation,
        validation,
        fit_scope="A_train_validation_refit",
        cohort_sha256="cohort",
    )

    assert train_features[0]["f1_values"][
        "train_project_cluster_support_log1p"
    ] == log1p(2)
    assert train_scope["fit_cluster_count"] == 2
    assert validation_train_only[0]["f1_values"][
        "train_project_cluster_support_log1p"
    ] == log1p(2)
    assert refit_features[0]["f1_values"][
        "train_project_cluster_support_log1p"
    ] == log1p(3)
    assert refit_scope["fit_cluster_count"] == 3


def test_project_support_differs_by_fit_branch_and_unverified_ids_stay_missing():
    train_a = [_support_row("a1", "cluster-a", "project-p")]
    train_b = [*train_a, _support_row("b1", "cluster-b", "project-p")]
    query = _support_row("q1", "query", "project-p")
    a_features, a_scope = add_fit_scoped_project_support(
        train_a, [query], fit_scope="A_train", cohort_sha256="cohort"
    )
    b_features, b_scope = add_fit_scoped_project_support(
        train_b, [query], fit_scope="B_train", cohort_sha256="cohort"
    )
    unverified = _support_row("q2", "query-2", None)
    unknown_features, _ = add_fit_scoped_project_support(
        train_b, [unverified], fit_scope="B_train", cohort_sha256="cohort"
    )

    assert a_features[0]["f1_values"]["train_project_cluster_support_log1p"] == log1p(1)
    assert b_features[0]["f1_values"]["train_project_cluster_support_log1p"] == log1p(2)
    assert a_scope["fit_cluster_count"] != b_scope["fit_cluster_count"]
    assert (
        unknown_features[0]["f1_values"]["train_project_cluster_support_log1p"] is None
    )
    assert (
        unknown_features[0]["f1_provenance"]["train_project_cluster_support_log1p"][
            "resolution_status"
        ]
        == "project_id_unverified"
    )


def test_reference_oof_uses_verified_project_categories_and_excludes_query_cluster():
    rows = [
        _support_row("a", "cluster-a", "verified:p1", target=2_000_000_000),
        _support_row("b", "cluster-b", "verified:p1", target=3_000_000_000),
        _support_row("c", "cluster-c", "verified:p2", target=4_000_000_000),
        _support_row("d", "cluster-d", "verified:p2", target=5_000_000_000),
    ]
    references = [_reference_row(row, include_target=True) for row in rows]
    oof = build_oof_features(references, n_splits=2, seed=9)
    changed = deepcopy(references)
    changed[0]["asking_price_vnd"] *= 100
    changed_oof = build_oof_features(changed, n_splits=2, seed=9)
    by_id = {row["observation_id"]: row for row in oof}
    changed_by_id = {row["observation_id"]: row for row in changed_oof}

    assert all(row["oof_cluster_overlap_count"] == 0 for row in oof)
    assert by_id["a"]["reference_ppsqm"] == changed_by_id["a"]["reference_ppsqm"]
    assert references[0]["project_id"] == "verified:p1"
    assert (
        _reference_row(
            {**rows[0], "f1_values": {"project_id": None}}, include_target=False
        )["project_id"]
        is None
    )


def test_f2_uses_only_train_reference_and_does_not_read_test_target():
    rows = [
        _support_row("a1", "ca1", "verified:p1", target=2_000_000_000),
        _support_row("a2", "ca2", "verified:p1", target=2_500_000_000),
        _support_row("b1", "cb1", "verified:p1", target=3_000_000_000),
        _support_row("b2", "cb2", "verified:p2", target=4_000_000_000),
        _support_row("v1", "cv1", "verified:p1", target=2_800_000_000),
        _support_row("v2", "cv2", "verified:p2", target=4_200_000_000),
    ]
    for row in rows[4:]:
        row["partition"] = "validation"
    # The F2 function receives the test IDs in its frozen partition map but
    # deliberately never looks up or converts their target values.
    test = _support_row("t1", "ct1", "verified:p1", target=object())
    test["partition"] = "test"
    rows.append(test)
    by_id = {row["observation_id"]: row for row in rows}
    parts = {
        "train": {"a_ids": ["a1", "a2"], "b_ids": ["a1", "a2", "b1", "b2"]},
        "validation": {"a_ids": ["v1"], "b_ids": ["v1", "v2"]},
        "test": {"a_ids": ["t1"], "b_ids": ["t1"]},
    }

    result = select_f2_baseline(by_id, parts, cohort_sha256="cohort-hash")

    assert result["selected_common_validation"]["A"]["n"] == 1
    assert result["selected_common_validation"]["B"]["n"] == 1
    assert result["selected_full_validation_b"]["n"] == 2
    assert result["reference_scope"] == "A train for A; B train for B"


def test_reference_oof_and_refit_support_artifacts_keep_provenance():
    train_a = [
        _support_row("a1", "ca1", "verified:p1", target=2_000_000_000),
        _support_row("a2", "ca2", "verified:p1", target=2_500_000_000),
        _support_row("a3", "ca3", "verified:p2", target=4_000_000_000),
    ]
    train_b = [*train_a, _support_row("b1", "cb1", "verified:p1")]
    validation_a = [_support_row("va", "cva", "verified:p1")]
    validation_a[0]["partition"] = "validation"
    validation_b = [*validation_a, _support_row("vb", "cvb", None)]
    validation_b[1]["partition"] = "validation"
    rows = [*train_b, *validation_b]
    by_id = {row["observation_id"]: row for row in rows}
    partition_ids = {
        "train": {
            "a_ids": [row["observation_id"] for row in train_a],
            "b_ids": [row["observation_id"] for row in train_b],
        },
        "validation": {"a_ids": ["va"], "b_ids": ["va", "vb"]},
        "test": {"a_ids": ["test-a"], "b_ids": ["test-a"]},
    }

    support_summary, support_view = _support_scopes(
        by_id, partition_ids, cohort_sha256="cohort-hash"
    )
    oof_summary, f2_view = _reference_oof_audit(
        by_id,
        partition_ids,
        seed=42,
        smoothing_strength=0.0,
        cohort_sha256="cohort-hash",
    )

    refit_rows = support_view["fit_scopes"]["A_refit_train_plus_validation"]["features"]
    assert len(refit_rows) == 4
    assert (
        support_summary["scopes"]["A"]["refit_train_plus_validation"][
            "fit_cluster_count"
        ]
        == 4
    )
    assert all("asking_price_vnd" not in row for row in refit_rows)
    a_features = f2_view["features"]["A"]["train_oof_features"]
    assert all(row["oof_cluster_overlap_count"] == 0 for row in a_features)
    assert all(
        row["source"]
        and row["confidence"]
        and row["resolution_status"]
        and row["provenance"]["evidence_id"]
        for row in a_features
    )
    refit_reference_rows = f2_view["features"]["A"][
        "refit_train_plus_validation_oof_features"
    ]
    assert len(refit_reference_rows) == 4
    assert all(row["oof_cluster_overlap_count"] == 0 for row in refit_reference_rows)
    assert f2_view["test_rows_included"] is False
    assert oof_summary["A"]["cluster_overlap_count"] == 0
