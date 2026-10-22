from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from types import ModuleType

import numpy as np
import pytest

from avm.modeling import reference_features
from avm.modeling import snapshot_protocol_v3 as protocol_v3
from avm.modeling.feature_f1 import _evidence_sha256
from avm.modeling.snapshot_cohort import build_snapshot_cohort
from avm.modeling.snapshot_features_v3 import (
    FEATURE_SET_ALLOWLIST,
    PROTOCOL_FEATURE_SETS,
    SnapshotFeatureStateV3,
    feature_set_manifest,
    reference_rows_for_model,
    validate_and_join_feature_overlay,
)
from scripts.run_avm_snapshot_protocol_v3 import _candidate_prediction, main

DATASET_SHA = "a" * 64
CANDIDATE_MANIFEST_SHA = "b" * 64
PROJECT_SOURCE_SHA = "c" * 64
SNAPSHOT_SHA = "d" * 64
PROJECT_SNAPSHOT_SHA = "e" * 64


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _listing_evidence(row, source_field):
    evidence = {
        "source_observation_id": row["observation_id"],
        "source_listing_id": row["source_listing_id"],
        "source_field": source_field,
        "candidate_dataset_sha256": DATASET_SHA,
        "snapshot_path": "data/raw/detail_html/fixture.html",
        "snapshot_sha256": SNAPSHOT_SHA,
        "snapshot_hash_verified": True,
    }
    evidence["evidence_id"] = _evidence_sha256(evidence)
    return evidence


def _project_evidence(row, project_number):
    evidence = {
        "source_observation_id": row["observation_id"],
        "source_listing_id": row["source_listing_id"],
        "candidate_dataset_sha256": DATASET_SHA,
        "listing_snapshot_path": "data/raw/detail_html/fixture.html",
        "listing_snapshot_sha256": SNAPSHOT_SHA,
        "project_snapshot_path": "data/raw/project_html/fixture.html",
        "project_snapshot_sha256": PROJECT_SNAPSHOT_SHA,
        "project_source_id": str(project_number),
    }
    evidence["evidence_id"] = _evidence_sha256(evidence)
    return evidence


def _feature(value, *, source, confidence, status, evidence):
    return {
        "value": value,
        "source": source,
        "confidence": confidence,
        "resolution_status": status,
        "evidence": evidence,
    }


def _rows(cluster_count=48):
    rows = []
    for cluster_number in range(cluster_count):
        city = "Hanoi" if cluster_number % 2 == 0 else "Ho Chi Minh City"
        district = None if cluster_number % 7 == 0 else f"District {cluster_number % 3}"
        area = 48.0 + cluster_number % 25
        project_number = 6000 + cluster_number % 6
        for duplicate in range(1):
            listing_id = f"listing-{cluster_number:03}-{duplicate}"
            observation_id = f"{listing_id}:confirmed_unit"
            rows.append(
                {
                    "observation_id": observation_id,
                    "source": "batdongsan",
                    "source_listing_id": listing_id,
                    "property_cluster_id": f"cluster-{cluster_number:03}",
                    "city": city,
                    "district": district,
                    "bedrooms": 1 + cluster_number % 3,
                    "bathrooms": 1 + cluster_number % 2,
                    "area_m2": area,
                    "asking_price_vnd": int(
                        area * (35_000_000 + cluster_number * 750_000)
                    ),
                    "avm_eligibility": "clean",
                    "target_quality": "clean",
                    "identity_status": "singleton_unverified",
                    "observation_type": "confirmed_unit",
                    "price_quality": "valid",
                    "price_outlier_reason": None,
                    "project_number": project_number,
                }
            )
    return rows


def _build_fixture(cluster_count=48):
    rows = _rows(cluster_count)
    modeling_view = {"schema_version": "fixture-modeling-view", "records": rows}
    modeling_view_raw = _json_bytes(modeling_view)
    base_sha = hashlib.sha256(modeling_view_raw).hexdigest()
    cohort = build_snapshot_cohort(rows, seed=23)
    cohort["input_sha256"] = base_sha
    cohort["modeling_view_sha256"] = base_sha
    cohort["candidate_dataset_sha256"] = DATASET_SHA
    cohort_raw = _json_bytes(cohort)
    cohort_sha = hashlib.sha256(cohort_raw).hexdigest()
    by_id = {row["observation_id"]: row for row in rows}
    overlay_records = []
    for partition in ("train", "validation", "test"):
        a_ids = set(cohort["partitions"][partition]["a_ids"])
        for observation_id in cohort["partitions"][partition]["b_ids"]:
            row = by_id[observation_id]
            listing_id = row["source_listing_id"]
            project_number = row["project_number"]
            project_id = f"batdongsan:pj{project_number}"
            project_evidence = _project_evidence(row, project_number)
            features = {
                "listing_floor_claim": _feature(
                    str(3 + project_number % 20),
                    source="candidate_listing_field_with_verified_local_snapshot",
                    confidence="high",
                    status="source_listing_floor_number",
                    evidence=_listing_evidence(row, "listing_floor"),
                ),
                "listing_furnishing_claim": _feature(
                    "fully_furnished",
                    source="candidate_listing_field_with_verified_local_snapshot",
                    confidence="medium",
                    status="source_listing_furnishing_claim",
                    evidence=_listing_evidence(row, "listing_furniture"),
                ),
                "listing_legal_claim": _feature(
                    ["certificate_claim"],
                    source="candidate_listing_field_with_verified_local_snapshot",
                    confidence="medium",
                    status="ad_claim_only_unverified",
                    evidence=_listing_evidence(row, "listing_legal_status"),
                ),
                "listing_entrance_orientation": _feature(
                    "NE",
                    source="candidate_listing_field_with_verified_local_snapshot",
                    confidence="high",
                    status="source_listing_compass_claim",
                    evidence=_listing_evidence(row, "listing_house_orientation"),
                ),
                "listing_balcony_orientation": _feature(
                    "SE",
                    source="candidate_listing_field_with_verified_local_snapshot",
                    confidence="high",
                    status="source_listing_compass_claim",
                    evidence=_listing_evidence(row, "listing_balcony_orientation"),
                ),
                "area_basis": _feature(
                    "gross",
                    source="listing_html_explicit_area_basis",
                    confidence="high",
                    status="explicit_area_basis_matched_to_observation_area",
                    evidence={
                        **_listing_evidence(row, "area_basis"),
                        "matched_to_observation_area": True,
                    },
                ),
                "project_id": _feature(
                    project_id,
                    source="explicit_listing_project_link_joined_to_verified_project_record",
                    confidence="high",
                    status="verified_explicit_project_href_and_project_record",
                    evidence=project_evidence,
                ),
                "project_building_tower_key": _feature(
                    f"{project_id}::Tower A",
                    source="listing_building_tower_category_scoped_to_verified_project",
                    confidence="medium",
                    status="verified_project_scoped_tower_key",
                    evidence={
                        **project_evidence,
                        "source_field": "listing_building_tower",
                    },
                ),
                "train_project_cluster_support_log1p": _feature(
                    0.0,
                    source="distinct_property_clusters_in_frozen_train_partition_only",
                    confidence="high",
                    status="verified_project_seen_in_train",
                    evidence=project_evidence,
                ),
            }
            overlay_records.append(
                {
                    "observation_id": observation_id,
                    "partition": partition,
                    "in_A_subset": observation_id in a_ids,
                    "lineage": {"source_listing_id": listing_id},
                    "base_features": {
                        key: row.get(key)
                        for key in (
                            "area_m2",
                            "bedrooms",
                            "bathrooms",
                            "city",
                            "district",
                        )
                    },
                    "features": features,
                }
            )
    overlay = {
        "schema_version": "avm-feature-f1-view-v1",
        "input_hashes": {
            "candidate_dataset_sha256": DATASET_SHA,
            "candidate_manifest_sha256": CANDIDATE_MANIFEST_SHA,
            "candidate_manifest_declared_project_source_records_sha256": (
                PROJECT_SOURCE_SHA
            ),
            "project_source_records_sha256": PROJECT_SOURCE_SHA,
            "modeling_view_sha256": base_sha,
            "snapshot_cohort_sha256": cohort_sha,
        },
        "feature_sets": {"F1a": [], "F1b": []},
        "cohort_membership_source": (
            "snapshot_cohort.b_ids; retain a_ids as subset membership"
        ),
        "city_district_source": (
            "modeling_view.json copied verbatim; no boundary mapping"
        ),
        "target_included": False,
        "price_text_or_url_included": False,
        "project_id_encoding": "categorical only; never use numeric ID magnitude",
        "records": overlay_records,
        "source_conflicts": [],
    }
    overlay_raw = _json_bytes(overlay)
    overlay_sha = hashlib.sha256(overlay_raw).hexdigest()
    overlay_manifest = {
        "schema_version": "avm-feature-f1-run-manifest-v1",
        "run_id": "fixture-f1",
        "input_sha256": {
            "modeling_view_sha256": base_sha,
            "snapshot_cohort_sha256": cohort_sha,
            "candidate_manifest_sha256": CANDIDATE_MANIFEST_SHA,
            "candidate_dataset_sha256": DATASET_SHA,
            "project_source_records_sha256": PROJECT_SOURCE_SHA,
            "candidate_manifest_declared_project_source_records_sha256": (
                PROJECT_SOURCE_SHA
            ),
        },
        "outputs": {
            "feature_view": {
                "path": "feature_view.json",
                "sha256": overlay_sha,
                "bytes": len(overlay_raw),
            }
        },
    }
    overlay_manifest_raw = _json_bytes(overlay_manifest)
    manifest_sha = hashlib.sha256(overlay_manifest_raw).hexdigest()
    joined, audit = validate_and_join_feature_overlay(
        rows,
        overlay,
        overlay_manifest,
        cohort,
        base_view_sha256=base_sha,
        feature_overlay_sha256=overlay_sha,
        overlay_manifest_sha256=manifest_sha,
        cohort_sha256=cohort_sha,
    )
    return {
        "rows": joined,
        "base_rows": rows,
        "modeling_view_raw": modeling_view_raw,
        "cohort": cohort,
        "cohort_raw": cohort_raw,
        "overlay": overlay,
        "overlay_raw": overlay_raw,
        "overlay_manifest": overlay_manifest,
        "overlay_manifest_raw": overlay_manifest_raw,
        "base_sha": base_sha,
        "cohort_sha": cohort_sha,
        "overlay_sha": overlay_sha,
        "manifest_sha": manifest_sha,
        "audit": audit,
    }


def _install_tiny_ridge_registry(monkeypatch):
    registry = {"ridge": ({"alpha": 1.0},)}
    monkeypatch.setattr(
        protocol_v3, "model_registry_v3", lambda feature_set=None: registry
    )


def _select(fixture):
    return protocol_v3.select_snapshot_protocol_v3(
        fixture["rows"],
        fixture["cohort"],
        input_sha256=fixture["base_sha"],
        cohort_sha256=fixture["cohort_sha"],
        feature_overlay_sha256=fixture["overlay_sha"],
        feature_overlay_manifest_sha256=fixture["manifest_sha"],
        feature_overlay_audit=fixture["audit"],
    )


def test_metrics_formula_is_uncapped_and_reports_all_required_values():
    result = protocol_v3.metrics_v3(
        [{"asking_price_vnd": 100.0}, {"asking_price_vnd": 200.0}],
        np.asarray([-100.0, 600.0]),
    )
    assert result["N"] == 2
    assert result["mape_pct"] == pytest.approx(200.0)
    assert result["mdape_pct"] == pytest.approx(200.0)
    assert result["mae_vnd"] == pytest.approx(300.0)
    assert result["mdae_vnd"] == pytest.approx(300.0)
    assert result["within_10_percent"] == 0.0
    assert result["within_20_percent"] == 0.0
    assert result["p90_ape_pct"] == pytest.approx(200.0)
    assert result["p95_ape_pct"] == pytest.approx(200.0)
    assert result["r2"] == pytest.approx(-39.0)


@pytest.mark.parametrize("target", [0, -1, float("nan"), float("inf")])
def test_metrics_and_weight_policy_require_finite_positive_targets(target):
    with pytest.raises(ValueError, match="finite and positive"):
        protocol_v3.metrics_v3([{"asking_price_vnd": target}], np.asarray([1.0]))
    with pytest.raises(ValueError, match="finite and positive"):
        protocol_v3.inverse_target_sample_weights_v3(
            [{"observation_id": "train", "asking_price_vnd": target}]
        )


def test_inverse_target_weights_normalize_only_passed_fit_rows():
    rows = [
        {"observation_id": "train-1", "asking_price_vnd": 100.0},
        {"observation_id": "train-2", "asking_price_vnd": 200.0},
        {"observation_id": "train-3", "asking_price_vnd": 400.0},
    ]
    weights = protocol_v3.inverse_target_sample_weights_v3(rows)
    expected = np.asarray([1 / 100, 1 / 200, 1 / 400], dtype=float)
    expected /= expected.mean()
    np.testing.assert_allclose(weights, expected)
    assert float(weights.mean()) == pytest.approx(1.0)


def test_feature_allowlists_ignore_non_allowlisted_inputs_without_dropping_rows():
    fixture = _build_fixture()
    rows = fixture["rows"]
    for feature_set in PROTOCOL_FEATURE_SETS:
        state = SnapshotFeatureStateV3.fit(rows[:15], feature_set, seed=23)
        matrix = state.matrix(rows[:15], training_features=feature_set == "F2-ML")
        assert len(matrix) == len(rows[:15])
    assert "asking_price_vnd" not in set().union(
        *(set(values) for values in FEATURE_SET_ALLOWLIST.values())
    )
    assert "title" not in set().union(
        *(set(values) for values in FEATURE_SET_ALLOWLIST.values())
    )


def test_overlay_hashes_are_separate_and_mismatch_is_rejected():
    fixture = _build_fixture()
    joined = fixture["rows"]
    assert len(joined) == len(fixture["base_rows"])
    assert fixture["audit"]["base_modeling_view_sha256"] == fixture["base_sha"]
    assert fixture["audit"]["feature_overlay_sha256"] == fixture["overlay_sha"]
    assert fixture["audit"]["cohort_sha256"] == fixture["cohort_sha"]

    with pytest.raises(ValueError, match="Cohort input SHA-256"):
        validate_and_join_feature_overlay(
            fixture["base_rows"],
            fixture["overlay"],
            fixture["overlay_manifest"],
            fixture["cohort"],
            base_view_sha256="f" * 64,
            feature_overlay_sha256=fixture["overlay_sha"],
            overlay_manifest_sha256=fixture["manifest_sha"],
            cohort_sha256=fixture["cohort_sha"],
        )
    with pytest.raises(ValueError, match="snapshot_cohort_sha256 mismatch"):
        validate_and_join_feature_overlay(
            fixture["base_rows"],
            fixture["overlay"],
            fixture["overlay_manifest"],
            fixture["cohort"],
            base_view_sha256=fixture["base_sha"],
            feature_overlay_sha256=fixture["overlay_sha"],
            overlay_manifest_sha256=fixture["manifest_sha"],
            cohort_sha256="f" * 64,
        )
    tampered = deepcopy(fixture["overlay_manifest"])
    tampered["outputs"]["feature_view"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="overlay hash does not match"):
        validate_and_join_feature_overlay(
            fixture["base_rows"],
            fixture["overlay"],
            tampered,
            fixture["cohort"],
            base_view_sha256=fixture["base_sha"],
            feature_overlay_sha256=fixture["overlay_sha"],
            overlay_manifest_sha256=fixture["manifest_sha"],
            cohort_sha256=fixture["cohort_sha"],
        )


def test_overlay_keeps_district_withholding_and_refuses_overlay_core_changes():
    fixture = _build_fixture()
    by_id = {row["observation_id"]: row for row in fixture["rows"]}
    district_missing_id = next(
        row["observation_id"] for row in fixture["base_rows"] if row["district"] is None
    )
    assert by_id[district_missing_id]["district"] is None
    assert by_id[district_missing_id]["asking_price_vnd"] == next(
        row["asking_price_vnd"]
        for row in fixture["base_rows"]
        if row["observation_id"] == district_missing_id
    )

    tampered = deepcopy(fixture["overlay"])
    overlay_row = next(
        row
        for row in tampered["records"]
        if row["observation_id"] == district_missing_id
    )
    overlay_row["base_features"]["district"] = "invented district"
    with pytest.raises(ValueError, match="changes base field district"):
        validate_and_join_feature_overlay(
            fixture["base_rows"],
            tampered,
            fixture["overlay_manifest"],
            fixture["cohort"],
            base_view_sha256=fixture["base_sha"],
            feature_overlay_sha256=fixture["overlay_sha"],
            overlay_manifest_sha256=fixture["manifest_sha"],
            cohort_sha256=fixture["cohort_sha"],
        )


def test_project_id_uses_agent1_key_and_provenance_counts():
    fixture = _build_fixture()
    counts = fixture["audit"]["project_id"]
    assert counts["accepted"] == len(fixture["overlay"]["records"])
    assert counts["missing"] == 0
    assert counts["provenance_rejected"] == 0
    feature_row = fixture["overlay"]["records"][0]
    feature_row["features"]["project_id"]["evidence"]["source_listing_id"] = "other"
    joined, audit = validate_and_join_feature_overlay(
        fixture["base_rows"],
        fixture["overlay"],
        fixture["overlay_manifest"],
        fixture["cohort"],
        base_view_sha256=fixture["base_sha"],
        feature_overlay_sha256=fixture["overlay_sha"],
        overlay_manifest_sha256=fixture["manifest_sha"],
        cohort_sha256=fixture["cohort_sha"],
    )
    assert audit["project_id"]["provenance_rejected"] == 1
    rejected = next(
        row for row in joined if row["observation_id"] == feature_row["observation_id"]
    )
    assert rejected["_f1_features"]["project_id"]["value"].startswith("batdongsan:pj")
    assert "batdongsan:pj" in feature_set_manifest()["feature_source"]["project_id_key"]


def test_shared_reference_module_and_runner_feature_matrix_are_in_parity():
    fixture = _build_fixture()
    rows_by_id = {row["observation_id"]: row for row in fixture["rows"]}
    train_ids = fixture["cohort"]["partitions"]["train"]["b_ids"]
    validation_ids = fixture["cohort"]["partitions"]["validation"]["b_ids"]
    train = [rows_by_id[item] for item in train_ids]
    validation = [rows_by_id[item] for item in validation_ids]
    state = SnapshotFeatureStateV3.fit(
        train, "F2-ML", smoothing_strength=2.0, seed=fixture["cohort"]["seed"]
    )
    train_matrix = state.matrix(train, training_features=True)
    reference_train = reference_features.build_oof_features(
        reference_rows_for_model(train),
        n_splits=5,
        seed=fixture["cohort"]["seed"],
        smoothing_strength=2.0,
    )
    runner_values = {
        row["observation_id"]: matrix_row
        for row, matrix_row in zip(train, train_matrix, strict=True)
    }
    for ref in reference_train:
        row = runner_values[ref["observation_id"]]
        assert row[4] == pytest.approx(np.log(ref["reference_ppsqm"]))
        assert row[5] == pytest.approx(ref["log1p_support_cluster_count"])
        assert row[6] == pytest.approx(np.log(ref["baseline_total_price_vnd"]))
        assert ref["oof_cluster_overlap_count"] == 0
    audit = reference_features.oof_fold_audit(
        reference_rows_for_model(train), n_splits=5, seed=fixture["cohort"]["seed"]
    )
    assert len(audit) == 5
    assert all(item["cluster_overlap_count"] == 0 for item in audit)

    partition_features = reference_features.build_partition_features(
        reference_rows_for_model(train),
        reference_rows_for_model(validation),
        n_splits=5,
        seed=fixture["cohort"]["seed"],
        smoothing_strength=2.0,
    )
    validation_matrix = state.matrix(validation)
    validation_by_id = {
        row["observation_id"]: matrix_row
        for row, matrix_row in zip(validation, validation_matrix, strict=True)
    }
    for ref in partition_features["validation"]:
        matrix_row = validation_by_id[ref["observation_id"]]
        assert matrix_row[4] == pytest.approx(np.log(ref["reference_ppsqm"]))
        assert matrix_row[5] == pytest.approx(ref["log1p_support_cluster_count"])
        assert matrix_row[6] == pytest.approx(np.log(ref["baseline_total_price_vnd"]))


def test_refit_uses_train_validation_oof_and_never_reads_holdout_target():
    fixture = _build_fixture()
    by_id = {row["observation_id"]: row for row in fixture["rows"]}
    parts = fixture["cohort"]["partitions"]
    train = [by_id[item] for item in parts["train"]["b_ids"]]
    validation = [by_id[item] for item in parts["validation"]["b_ids"]]
    test = [by_id[item] for item in parts["test"]["b_ids"]]
    strength = 2.0
    fit_rows = train + validation
    state = SnapshotFeatureStateV3.fit(
        fit_rows, "F2-ML", smoothing_strength=strength, seed=fixture["cohort"]["seed"]
    )
    fit_matrix = state.matrix(fit_rows, training_features=True)
    refit = reference_features.build_refit_features(
        reference_rows_for_model(train),
        reference_rows_for_model(validation),
        [
            {**row, "asking_price_vnd": "holdout target must not be parsed"}
            for row in reference_rows_for_model(test)
        ],
        n_splits=5,
        seed=fixture["cohort"]["seed"],
        smoothing_strength=strength,
    )
    by_refit_id = {row["observation_id"]: row for row in refit["train_validation_oof"]}
    for model_row, feature_row in zip(fit_rows, fit_matrix, strict=True):
        ref = by_refit_id[model_row["observation_id"]]
        assert feature_row[4] == pytest.approx(np.log(ref["reference_ppsqm"]))
        assert feature_row[5] == pytest.approx(ref["log1p_support_cluster_count"])
        assert feature_row[6] == pytest.approx(np.log(ref["baseline_total_price_vnd"]))

    model = protocol_v3.fit_snapshot_model_v3(
        "ridge",
        "F2-ML",
        fit_rows,
        seed=fixture["cohort"]["seed"],
        config={"alpha": 1.0},
        reference_smoothing_strength=strength,
    )
    changed_holdout = [
        {**row, "asking_price_vnd": "holdout target must not be parsed"} for row in test
    ]
    np.testing.assert_allclose(model.predict(test), model.predict(changed_holdout))


def test_preprocessing_is_fitted_on_training_rows_only():
    fixture = _build_fixture()
    by_id = {row["observation_id"]: row for row in fixture["rows"]}
    train = [by_id[item] for item in fixture["cohort"]["partitions"]["train"]["a_ids"]]
    validation = [
        by_id[item] for item in fixture["cohort"]["partitions"]["validation"]["a_ids"]
    ]
    model = protocol_v3.fit_snapshot_model_v3(
        "ridge", "F1a", train, seed=23, config={"alpha": 1.0}
    )
    preprocess = model.pipeline.named_steps["preprocess"]
    imputer = preprocess.named_transformers_["numeric"].named_steps["imputer"]
    training_medians = imputer.statistics_.copy()
    one_hot = preprocess.named_transformers_["categorical"].named_steps["one_hot"]
    categories_before = [values.tolist() for values in one_hot.categories_]
    changed_validation = deepcopy(validation)
    changed_validation[0]["bedrooms"] = 999_999
    changed_validation[0]["_f1_features"]["listing_furnishing_claim"]["value"] = (
        "validation_only_category"
    )
    model.predict(changed_validation)
    np.testing.assert_equal(imputer.statistics_, training_medians)
    assert [values.tolist() for values in one_hot.categories_] == categories_before
    assert all("validation_only_category" not in values for values in categories_before)


def test_district_missing_indicator_is_not_consumed_as_a_category():
    fixture = _build_fixture()
    by_id = {row["observation_id"]: row for row in fixture["rows"]}
    train = [by_id[item] for item in fixture["cohort"]["partitions"]["train"]["b_ids"]]
    state = SnapshotFeatureStateV3.fit(train, "F0")
    train_matrix = state.matrix(train, training_features=True)
    pipeline = protocol_v3._pipeline_v3(
        "ridge", {"alpha": 1.0}, seed=42, feature_set="F0"
    )
    preprocess = pipeline.named_steps["preprocess"]
    preprocess.fit(train_matrix)
    one_hot = preprocess.named_transformers_["categorical"].named_steps["one_hot"]
    assert any(str(value).startswith("District ") for value in one_hot.categories_[0])
    assert "0.0" not in {str(value) for value in one_hot.categories_[0]}
    assert "1.0" not in {str(value) for value in one_hot.categories_[0]}
    assert "UNKNOWN" in {str(value) for value in one_hot.categories_[0]}
    assert any(str(value) == "Hanoi" for value in one_hot.categories_[1])

    known_row = next(row for row in train if row.get("district"))
    missing_row = {**known_row, "district": None}
    known_matrix = state.matrix([known_row])
    missing_matrix = state.matrix([missing_row])
    transformed_names = list(preprocess.get_feature_names_out())
    known_transformed = np.asarray(preprocess.transform(known_matrix), dtype=float)[0]
    missing_transformed = np.asarray(preprocess.transform(missing_matrix), dtype=float)[
        0
    ]
    missing_index = next(
        index
        for index, name in enumerate(transformed_names)
        if name.startswith("district_missing__")
    )
    district_indices = [
        index
        for index, name in enumerate(transformed_names)
        if name.startswith("categorical__x4_")
    ]
    unknown_district_index = next(
        index
        for index, name in enumerate(transformed_names)
        if name == "categorical__x4_UNKNOWN"
    )
    assert known_transformed[missing_index] == 0.0
    assert missing_transformed[missing_index] == 1.0
    assert np.sum(known_transformed[district_indices]) == 1.0
    assert np.sum(missing_transformed[district_indices]) == 1.0
    assert missing_transformed[unknown_district_index] == 1.0


def test_weighted_fit_and_refit_compute_weights_from_fit_rows_only(monkeypatch):
    fixture = _build_fixture()
    rows = fixture["rows"]
    config = {
        "max_iter": 5,
        "max_leaf_nodes": 3,
        "min_samples_leaf": 2,
        "l2_regularization": 1.0,
    }
    monkeypatch.setattr(
        protocol_v3,
        "model_registry_v3",
        lambda feature_set=None: {"hist_boost_inverse_target_weighted": (config,)},
    )
    observed_fit_ids = []
    original = protocol_v3.inverse_target_sample_weights_v3

    def record_weights(fit_rows):
        observed_fit_ids.append({row["observation_id"] for row in fit_rows})
        return original(fit_rows)

    monkeypatch.setattr(protocol_v3, "inverse_target_sample_weights_v3", record_weights)
    parts = fixture["cohort"]["partitions"]
    train = [
        row for row in rows if row["observation_id"] in set(parts["train"]["b_ids"])
    ]
    validation = [
        row
        for row in rows
        if row["observation_id"] in set(parts["validation"]["b_ids"])
    ]
    test_ids = set(parts["test"]["b_ids"])
    protocol_v3.fit_snapshot_model_v3(
        "hist_boost_inverse_target_weighted",
        "F0",
        train,
        seed=23,
        config=config,
    )
    assert observed_fit_ids == [{row["observation_id"] for row in train}]
    observed_fit_ids.clear()
    fit_rows = train + validation
    protocol_v3.fit_snapshot_model_v3(
        "hist_boost_inverse_target_weighted",
        "F0",
        fit_rows,
        seed=23,
        config=config,
    )
    assert observed_fit_ids == [{row["observation_id"] for row in fit_rows}]
    assert observed_fit_ids[0].isdisjoint(test_ids)


def test_smoothing_grid_uses_mape_then_mae(monkeypatch):
    class FakeReferenceIndex:
        predictions = {}

        def __init__(self, reference_rows, *, smoothing_strength):
            self.strength = float(smoothing_strength)

        def transform(self, rows):
            return [
                {
                    "observation_id": row["observation_id"],
                    "baseline_total_price_vnd": self.predictions[self.strength][
                        row["observation_id"]
                    ],
                }
                for row in rows
            ]

    FakeReferenceIndex.predictions = {
        0.0: {"v1": 101.0, "v2": 11_000.0},
        2.0: {"v1": 102.0, "v2": 10_900.0},
    }
    monkeypatch.setattr(reference_features, "ReferenceIndex", FakeReferenceIndex)
    train = []
    validation = [
        {"observation_id": "v1", "asking_price_vnd": 100.0},
        {"observation_id": "v2", "asking_price_vnd": 10_000.0},
    ]
    result = reference_features.choose_smoothing_strength(
        train, validation, grid=(0.0, 2.0), selection_metric="mape"
    )
    # Both grid values have 5.5% MAPE; strength 2 has lower MAE.
    assert result["selected_smoothing_strength"] == 2.0
    assert result["selection_metric"] == "mape"
    assert result["tie_break_metric"] == "mae"


def test_baseline_reports_a_b_common_validation_and_full_b_separately(monkeypatch):
    _install_tiny_ridge_registry(monkeypatch)
    fixture = _build_fixture()
    lock = _select(fixture)
    baseline = lock["f2_reference_baseline"]
    common_n = len(fixture["cohort"]["partitions"]["validation"]["a_ids"])
    full_b_n = len(fixture["cohort"]["partitions"]["validation"]["b_ids"])
    assert (
        baseline["common_validation_ids"]
        == fixture["cohort"]["partitions"]["validation"]["a_ids"]
    )
    assert (
        baseline["reference_pools"]["A_reference"]["common_validation"]["N"] == common_n
    )
    assert (
        baseline["reference_pools"]["B_reference"]["common_validation"]["N"] == common_n
    )
    assert (
        baseline["reference_pools"]["B_reference"]["validation_B_all_rows"]["N"]
        == full_b_n
    )
    missing_b_n = full_b_n - common_n
    assert (
        baseline["reference_pools"]["B_reference"]["validation_B_missing"]["N"]
        == missing_b_n
    )
    assert (
        baseline["selected_smoothing_strength"]
        == baseline["reference_pools"]["A_reference"]["selected_smoothing_strength"]
    )
    assert (
        baseline["selected_smoothing_strength"]
        == baseline["reference_pools"]["B_reference"]["selected_smoothing_strength"]
    )
    best = min(
        baseline["candidate_results"],
        key=lambda item: (
            item["mean_validation_mape_pct"],
            item["mean_validation_mae_vnd"],
            item["grid_order"],
        ),
    )
    assert baseline["selected_smoothing_strength"] == best["smoothing_strength"]
    assert baseline["selection_rule"].find("common-validation MAPE") >= 0


def test_f2_ml_is_f1b_plus_only_the_declared_reference_features():
    f1b = set(FEATURE_SET_ALLOWLIST["F1b"])
    f2_ml = set(FEATURE_SET_ALLOWLIST["F2-ML"])
    assert f1b <= f2_ml
    assert f2_ml - f1b == {
        "reference_ppsqm_log",
        "reference_support_clusters_log1p",
        "reference_fallback_level",
        "area_times_reference_price_log",
    }
    assert "project_id" in f2_ml
    assert "asking_price_vnd" not in f2_ml


def test_adapted_f1_values_keep_source_provenance_and_policy_filtering():
    from avm.modeling import feature_f1_adapter
    from avm.modeling.snapshot_features_v3 import _adapted_value

    fixture = _build_fixture()
    row = deepcopy(fixture["rows"][0])
    raw = row.pop("_f1_features")
    values, provenance, adaptation = {}, {}, {}
    for name, feature in raw.items():
        source = deepcopy(feature)
        if name == "listing_floor_claim":
            source["confidence"] = "medium"
            source["value"] = int(source["value"])
        value, treatment = feature_f1_adapter._validate_feature(
            name, source, row["observation_id"]
        )
        values[name] = value
        provenance[name] = source
        adaptation[name] = {
            "resolution_status": source["resolution_status"],
            "confidence": source["confidence"],
            "treatment": treatment,
        }
    row["f1_values"] = values
    row["f1_provenance"] = provenance
    row["f1_adaptation"] = adaptation
    for model_name, feature_name in (
        ("listing_floor", "listing_floor_claim"),
        ("listing_furniture", "listing_furnishing_claim"),
        ("listing_legal_status_claim", "listing_legal_claim"),
        ("listing_house_orientation", "listing_entrance_orientation"),
        ("listing_balcony_orientation", "listing_balcony_orientation"),
        ("area_basis", "area_basis"),
        ("project_id", "project_id"),
        ("listing_building_tower", "project_building_tower_key"),
    ):
        assert _adapted_value(row, model_name) == values[feature_name]
        assert (
            row["f1_provenance"][feature_name]["evidence"]
            == provenance[feature_name]["evidence"]
        )
    low_floor = deepcopy(row)
    low_floor["f1_provenance"]["listing_floor_claim"]["resolution_status"] = (
        "source_listing_qualitative_floor_band"
    )
    low_floor["f1_provenance"]["listing_floor_claim"]["confidence"] = "low"
    low_floor["f1_adaptation"]["listing_floor_claim"].update(
        resolution_status="source_listing_qualitative_floor_band",
        confidence="low",
        treatment="policy_filtered",
    )
    low_floor["f1_values"]["listing_floor_claim"] = None
    assert _adapted_value(low_floor, "listing_floor") is None


def test_project_support_is_unique_cluster_scoped_for_train_and_refit():
    fixture = _build_fixture()
    by_id = {row["observation_id"]: row for row in fixture["rows"]}
    parts = fixture["cohort"]["partitions"]
    train_a = [by_id[item] for item in parts["train"]["a_ids"]]
    train_b = [by_id[item] for item in parts["train"]["b_ids"]]
    train_validation_b = train_b + [
        by_id[item] for item in parts["validation"]["b_ids"]
    ]
    state_a = SnapshotFeatureStateV3.fit(train_a, "F1b")
    state_b = SnapshotFeatureStateV3.fit(train_b, "F1b")
    state_refit = SnapshotFeatureStateV3.fit(train_validation_b, "F2-ML")

    def expected(rows):
        clusters = {}
        for row in rows:
            project = protocol_v3.snapshot_features_v3_module._trusted_project_id(row)
            if project:
                clusters.setdefault(project, set()).add(row["property_cluster_id"])
        return {key: len(value) for key, value in clusters.items()}

    assert state_a.project_cluster_support == expected(train_a)
    assert state_b.project_cluster_support == expected(train_b)
    assert state_refit.project_cluster_support == expected(train_validation_b)
    assert state_a.project_cluster_support != state_b.project_cluster_support


def test_lock_pins_base_overlay_cohort_execution_and_allowlist(monkeypatch):
    _install_tiny_ridge_registry(monkeypatch)
    fixture = _build_fixture()
    lock = _select(fixture)
    lock_sha = protocol_v3.canonical_sha256(lock)
    assert lock["base_modeling_view_sha256"] == fixture["base_sha"]
    assert lock["feature_overlay_sha256"] == fixture["overlay_sha"]
    assert lock["feature_overlay_manifest_sha256"] == fixture["manifest_sha"]
    assert lock["cohort_sha256"] == fixture["cohort_sha"]
    fingerprint = lock["execution_code_fingerprint"]
    assert set(fingerprint["files"]) == set(protocol_v3.EXECUTION_FINGERPRINT_SCOPE_V3)
    assert "src/avm/modeling/reference_features.py" in fingerprint["files"]
    protocol_v3.validate_snapshot_protocol_lock_v3(
        lock,
        expected_lock_sha256=lock_sha,
        input_sha256=fixture["base_sha"],
        cohort_sha256=fixture["cohort_sha"],
        feature_overlay_sha256=fixture["overlay_sha"],
        feature_overlay_manifest_sha256=fixture["manifest_sha"],
        feature_overlay_audit=fixture["audit"],
        cohort=fixture["cohort"],
    )
    with pytest.raises(ValueError, match="lock SHA-256 mismatch"):
        protocol_v3.validate_snapshot_protocol_lock_v3(
            lock,
            expected_lock_sha256="0" * 64,
            input_sha256=fixture["base_sha"],
            cohort_sha256=fixture["cohort_sha"],
            feature_overlay_sha256=fixture["overlay_sha"],
            feature_overlay_manifest_sha256=fixture["manifest_sha"],
            feature_overlay_audit=fixture["audit"],
            cohort=fixture["cohort"],
        )
    for field_name, override in (
        ("input_sha256", "f" * 64),
        ("cohort_sha256", "f" * 64),
        ("feature_overlay_sha256", "f" * 64),
        ("feature_overlay_manifest_sha256", "f" * 64),
    ):
        kwargs = {
            "input_sha256": fixture["base_sha"],
            "cohort_sha256": fixture["cohort_sha"],
            "feature_overlay_sha256": fixture["overlay_sha"],
            "feature_overlay_manifest_sha256": fixture["manifest_sha"],
        }
        kwargs[field_name] = override
        with pytest.raises(ValueError, match="mismatch"):
            protocol_v3.validate_snapshot_protocol_lock_v3(
                lock,
                expected_lock_sha256=lock_sha,
                feature_overlay_audit=fixture["audit"],
                cohort=fixture["cohort"],
                **kwargs,
            )
    tampered = deepcopy(lock)
    tampered["feature_sets"]["feature_sets"]["F0"].append("asking_price_vnd")
    with pytest.raises(ValueError, match="feature allowlist mismatch"):
        protocol_v3.validate_snapshot_protocol_lock_v3(
            tampered,
            expected_lock_sha256=protocol_v3.canonical_sha256(tampered),
            input_sha256=fixture["base_sha"],
            cohort_sha256=fixture["cohort_sha"],
            feature_overlay_sha256=fixture["overlay_sha"],
            feature_overlay_manifest_sha256=fixture["manifest_sha"],
            feature_overlay_audit=fixture["audit"],
            cohort=fixture["cohort"],
        )


def test_selection_is_independent_of_test_targets_and_does_not_use_test_metrics(
    monkeypatch,
):
    _install_tiny_ridge_registry(monkeypatch)
    fixture = _build_fixture()
    original = _select(fixture)
    test_ids = set(fixture["cohort"]["partitions"]["test"]["b_ids"])
    changed_rows = deepcopy(fixture["rows"])
    for row in changed_rows:
        if row["observation_id"] in test_ids:
            row["asking_price_vnd"] = "test target must not be used"
    revised = protocol_v3.select_snapshot_protocol_v3(
        changed_rows,
        fixture["cohort"],
        input_sha256=fixture["base_sha"],
        cohort_sha256=fixture["cohort_sha"],
        feature_overlay_sha256=fixture["overlay_sha"],
        feature_overlay_manifest_sha256=fixture["manifest_sha"],
        feature_overlay_audit=fixture["audit"],
    )
    assert original["models"] == revised["models"]
    assert original["validation_ids"] == revised["validation_ids"]
    assert original["f2_reference_baseline"] == revised["f2_reference_baseline"]
    assert original["overall_winner"] == revised["overall_winner"]


def test_registry_cli_and_real_input_cli_require_modeling_view_overlay_and_cohort(
    tmp_path, monkeypatch, capsys
):
    _install_tiny_ridge_registry(monkeypatch)
    fixture = _build_fixture(cluster_count=32)
    model_view_path = tmp_path / "modeling_view.json"
    model_view_path.write_bytes(fixture["modeling_view_raw"])
    cohort_path = tmp_path / "cohort.json"
    cohort_path.write_bytes(fixture["cohort_raw"])
    overlay_path = tmp_path / "feature_view.json"
    overlay_path.write_bytes(fixture["overlay_raw"])
    overlay_manifest_path = tmp_path / "feature_manifest.json"
    overlay_manifest_path.write_bytes(fixture["overlay_manifest_raw"])
    lock_path = tmp_path / "selection_lock.json"
    assert (
        main(
            [
                "select",
                "--modeling-view",
                str(model_view_path),
                "--feature-overlay",
                str(overlay_path),
                "--feature-overlay-manifest",
                str(overlay_manifest_path),
                "--cohort",
                str(cohort_path),
                "--output",
                str(lock_path),
            ]
        )
        == 0
    )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["base_modeling_view_sha256"] == fixture["base_sha"]
    assert lock["feature_overlay_sha256"] == fixture["overlay_sha"]
    assert "model_lock_sha256=" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["select", "--input", str(model_view_path)])


def test_optional_boosters_and_equal_small_grid_budget():
    manifest = protocol_v3.protocol_manifest_v3()
    registry = manifest["registry"]["models_per_feature_set"]
    base_families = {
        "ridge",
        "hist_boost_log",
        "hist_boost_inverse_target_weighted",
    }
    optional_families = {
        "catboost": "catboost_log",
        "lightgbm": "lightgbm_log",
        "xgboost": "xgboost_log",
    }
    expected_f2 = set(base_families)
    for package, family in optional_families.items():
        availability = manifest["model_availability"][package]
        assert availability["version"] == manifest["software_versions"][package]
        if availability["available"]:
            expected_f2.add(family)
        else:
            assert availability["dependency"] == "pip install -e .[ml-boost]"
            assert "Ridge and HGB proceed" in availability["effect"]
    for feature_set in ("F0", "F1a", "F1b"):
        assert set(registry[feature_set]) == base_families
        assert all(len(configs) == 2 for configs in registry[feature_set].values())
    assert set(registry["F2-ML"]) == expected_f2
    assert all(
        len(configs)
        == (4 if family in {"catboost_log", "lightgbm_log", "xgboost_log"} else 2)
        for family, configs in registry["F2-ML"].items()
    )
    assert [item["depth"] for item in protocol_v3._CATBOOST_CONFIGS_V3] == [
        4,
        4,
        6,
        6,
    ]
    assert [item["l2_leaf_reg"] for item in protocol_v3._CATBOOST_CONFIGS_V3] == [
        3.0,
        10.0,
        3.0,
        10.0,
    ]
    assert {
        (item["num_leaves"], item["min_child_samples"])
        for item in protocol_v3._LIGHTGBM_CONFIGS_V3
    } == {
        (15, 10),
        (15, 25),
        (31, 10),
        (31, 25),
    }
    assert {
        (item["max_depth"], item["min_child_weight"])
        for item in protocol_v3._XGBOOST_CONFIGS_V3
    } == {
        (3, 1.0),
        (3, 5.0),
        (5, 1.0),
        (5, 5.0),
    }
    assert all(
        item["n_estimators"] == 500 and item["learning_rate"] == 0.05
        for configs in (
            protocol_v3._LIGHTGBM_CONFIGS_V3,
            protocol_v3._XGBOOST_CONFIGS_V3,
        )
        for item in configs
    )
    assert manifest["registry"]["f2_smoothing_grid"] == [0.0, 2.0, 8.0]


def test_reference_only_bootstrap_candidate_uses_b_missing_allowed_fit():
    fitted = {
        "supplementary_predictions": {
            "F2_reference_area_price_B_missing_allowed": {
                "common_test": np.asarray([1.0, 2.0]),
                "test_B_all_rows": np.asarray([1.0, 2.0, 3.0]),
            }
        }
    }
    candidate = {
        "feature_set": "F2-reference-only",
        "model_family": "area_times_reference_price",
    }

    result = _candidate_prediction(candidate, fitted, "test_B_all_rows")

    np.testing.assert_array_equal(result, np.asarray([1.0, 2.0, 3.0]))


@pytest.mark.parametrize(
    ("family", "package", "class_name", "config", "expected_kwargs"),
    [
        (
            "catboost_log",
            "catboost",
            "CatBoostRegressor",
            protocol_v3._CATBOOST_CONFIGS_V3[0],
            {
                "iterations": 500,
                "depth": 4,
                "learning_rate": 0.05,
                "l2_leaf_reg": 3.0,
                "random_seed": 17,
                "thread_count": 1,
                "loss_function": "RMSE",
                "verbose": False,
                "allow_writing_files": False,
            },
        ),
        (
            "lightgbm_log",
            "lightgbm",
            "LGBMRegressor",
            protocol_v3._LIGHTGBM_CONFIGS_V3[0],
            {
                **protocol_v3._LIGHTGBM_CONFIGS_V3[0],
                "objective": "regression",
                "random_state": 17,
                "n_jobs": 1,
                "verbosity": -1,
                "deterministic": True,
                "force_col_wise": True,
            },
        ),
        (
            "xgboost_log",
            "xgboost",
            "XGBRegressor",
            protocol_v3._XGBOOST_CONFIGS_V3[0],
            {
                **protocol_v3._XGBOOST_CONFIGS_V3[0],
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "random_state": 17,
                "n_jobs": 1,
                "verbosity": 0,
            },
        ),
    ],
)
def test_optional_booster_pipeline_uses_preregistered_deterministic_config(
    monkeypatch, family, package, class_name, config, expected_kwargs
):
    class StubRegressor:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    stub_package = ModuleType(package)
    setattr(stub_package, class_name, StubRegressor)
    monkeypatch.setitem(sys.modules, package, stub_package)

    pipeline = protocol_v3._pipeline_v3(family, config, seed=17, feature_set="F2-ML")

    if family == "catboost_log":
        assert isinstance(pipeline, protocol_v3.CatBoostPipelineV3)
        assert isinstance(pipeline.model, StubRegressor)
        assert pipeline.model.kwargs == expected_kwargs
        assert pipeline.categorical_feature_indices
    else:
        model = pipeline.named_steps["model"]
        assert isinstance(model, StubRegressor)
        assert model.kwargs == expected_kwargs


def test_validation_shap_explainers_additivity_and_never_read_test_targets(tmp_path):
    pytest.importorskip("shap")
    from avm.modeling.snapshot_shap_v3 import build_shap_report_v3

    fixture = _build_fixture(cluster_count=48)
    test_ids = set(fixture["cohort"]["partitions"]["test"]["b_ids"])
    rows = deepcopy(fixture["rows"])
    for row in rows:
        if row["observation_id"] in test_ids:
            row["asking_price_vnd"] = "TEST_TARGET_MUST_NOT_BE_READ"
    families = ["ridge", "hist_boost_log"]
    families.extend(
        family
        for family in ("catboost_log", "lightgbm_log", "xgboost_log")
        if family in protocol_v3.model_registry_v3("F2-ML")
    )
    train_ids = set(fixture["cohort"]["partitions"]["train"]["b_ids"])
    validation_ids = set(fixture["cohort"]["partitions"]["validation"]["a_ids"])
    for family in families:
        config = protocol_v3.model_registry_v3("F2-ML")[family][0]
        lock = {
            "seed": 42,
            "overall_winner": {
                "feature_set": "F2-ML",
                "model_family": family,
                "selected_config": config,
            },
            "f2_reference_baseline": {"selected_smoothing_strength": 0.0},
        }
        report = build_shap_report_v3(
            rows,
            fixture["cohort"],
            lock,
            tmp_path / family,
        )
        assert report["status"] == "passed"
        assert report["test_rows_used"] == 0
        assert report["additivity_global"]["passed"] is True
        assert report["additivity_local"]["passed"] is True
        assert set(report["local_ids"]) <= train_ids
        assert set(report["global_ids"]) <= validation_ids
