"""Scoped tests for TASK25 preparation gates; no test labels are used."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from avm.modeling import luna_25_final_evaluation as task25


def test_dependency_readiness_is_closed_without_pins() -> None:
    state = task25.dependency_readiness(None, None)

    assert state["ready_for_label_access"] is False
    assert state["test_labels_loaded"] is False
    assert state["task24"]["status"] == "missing_path"
    assert state["model_selection_lock"]["status"] == "missing_path"


def test_dependency_readiness_requires_completed_status(tmp_path: Path) -> None:
    task24 = tmp_path / "task24_handoff.json"
    lock = tmp_path / "selection_lock.json"
    task24.write_text(json.dumps({"status": "prompts_ready_not_executed"}), encoding="utf-8")
    lock.write_text(json.dumps({"status": "draft"}), encoding="utf-8")

    state = task25.dependency_readiness(str(task24), str(lock))

    assert state["ready_for_label_access"] is False
    assert state["test_labels_loaded"] is False
    assert state["task24"]["ready"] is False
    assert state["model_selection_lock"]["ready"] is False


def test_evaluation_contract_keeps_fixed_scopes_and_prohibitions() -> None:
    contract = task25.evaluation_contract()

    assert contract["fixed_partitions"] == {"train": 4072, "validation": 949, "train_validation": 5021, "test": 1242}
    assert contract["fixed_clusters"] == {"train": 3921, "validation": 905}
    assert contract["fold_manifest_sha256"] == task25.FOLD_SHA256
    assert contract["test_policy"]["test_not_used_for_winner_or_tuning"] is True
    assert "test_predictions.json" in contract["required_outputs_after_lock"]


def test_pinned_task24_full_version_parity_is_target_free() -> None:
    parity = task25.verify_task24_full_version()

    assert parity["status"] == "verified_task24_full_version_target_free"
    assert parity["feature_count_before_encoding"] == 22
    assert parity["partition_counts"] == {"train": 4072, "validation": 949, "test": 1242}
    assert parity["test_target_values_loaded"] is False
    assert parity["test_corrections_applied"] == 0
    assert parity["checks_verified"]["test_fit_query_cluster_and_listing_revision_disjoint"] is True


def test_feature_contract_diff_keeps_22_intermediate_and_34_logical_inputs() -> None:
    parity = task25.verify_task24_full_version()
    diff = task25.feature_contract_diff(parity)

    assert diff["source_feature_block_22"]["count"] == 22
    assert diff["source_feature_block_22"]["intermediate_only"] is True
    assert diff["logical_model_inputs_34"]["count"] == 34
    assert "distance_lake_m" in diff["missing_from_source_22"]
    assert diff["actual_encoded_matrix"]["count"] is None
    assert "do_not_drop_15_GEO_silently" in diff["guardrails"]


def test_selection_lock_requires_explicit_sha_and_content(tmp_path: Path) -> None:
    lock = tmp_path / "selection_lock.json"
    lock.write_text(json.dumps({"status": "locked"}), encoding="utf-8")

    missing_sha = task25.validate_selection_lock(lock)
    assert missing_sha["ready"] is False
    actual = task25.sha256_file(lock)
    invalid = task25.validate_selection_lock(lock, actual)
    assert invalid["ready"] is False
    assert invalid["status"] == "locked_content_invalid"
    assert "selection_criterion" in invalid["missing_sections"]


def test_synthetic_audit_and_execution_scopes_are_target_free() -> None:
    audit = task25.synthetic_contract_audit()
    assert audit["status"] == "passed"
    assert audit["geo_included"] is True
    assert audit["prediction_count_expected"] == 1
    assert task25.execution_scope("validation")["reference_fit"] == "train_only"
    assert task25.execution_scope("final_test")["reference_fit"] == "train_plus_validation_only"


def test_evaluator_fails_closed_before_label_access() -> None:
    with pytest.raises(RuntimeError, match="TASK25_SELECTION_LOCK_NOT_VALIDATED"):
        task25.evaluate_locked(None, None, "final_test", [], [], [], [])


def _synthetic_lock(tmp_path: Path, feature_order: list[str]) -> Path:
    numeric = [
        "area_log", "bedrooms", "bathrooms", "project_cluster_count_log1p", "reference_ppsqm_log",
        "reference_support_clusters_log1p", "area_times_reference_price_log", "distance_primary_center_m",
        "distance_major_road_m", "distance_airport_m", "distance_coast_m", "distance_lake_m",
        "distance_river_m", "poi_density_1km", "poi_diversity_1km", "road_density_1km", "parks_1km",
        "schools_1km", "hospitals_2km", "malls_3km", "urban_rail_stations_2km", "cultural_pois_3km", "district_missing",
    ]
    categorical = [item for item in feature_order if item not in numeric]
    module_path = Path(task25.__file__).resolve()
    fold_path = task25.FOLD_MANIFEST
    payload = {
        "schema_version": "synthetic-selection-lock-v1",
        "status": "locked",
        "dataset": {"dataset_version": "synthetic", "task24_manifest_sha256": task25.TASK24_MANIFEST_SHA256, "corrections": {"sha256": "a" * 64}},
        "feature_contract": {"logical_model_inputs": feature_order},
        "model_config": {"backend": "synthetic_linear", "params": {"ridge": 0.1}},
        "preprocess": {"feature_order": feature_order, "numeric_features": numeric, "categorical_features": categorical, "imputation": "median"},
        "reference": {"fit_scope": "fit_pool_only", "reference_code_hash": task25.FOLD_SHA256},
        "folds": {"fold_manifest_sha256": task25.FOLD_SHA256, "fixed_folds": {"outer": 5}},
        "selection_evidence": {"oof": {"status": "computed"}},
        "selection_criterion": {"name": "validation_mape", "direction": "minimize"},
        "pins": [{"path": str(module_path.relative_to(task25.ROOT)).replace("\\", "/"), "sha256": task25.sha256_file(module_path)}, {"path": str(fold_path.relative_to(task25.ROOT)).replace("\\", "/"), "sha256": task25.FOLD_SHA256}],
    }
    path = tmp_path / "selection_lock.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _synthetic_rows(feature_order: list[str]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    rows = []
    for index, partition in enumerate(("train", "train", "validation")):
        features = {name: (float(index + 1) if index < 23 else "Hanoi") for name in feature_order}
        features["district_missing"] = 0
        rows.append({"observation_id": f"o{index}", "property_cluster_id": f"c{index}", "source_listing_id": f"l{index}", "partition": partition, "features": features})
    return rows[:2], rows[2:], [{"observation_id": "o0", "asking_price_vnd": 100.0}, {"observation_id": "o1", "asking_price_vnd": 120.0}], [{"observation_id": "o2", "asking_price_vnd": 110.0}]


def test_strict_lock_rejects_null_section_and_hash_mismatch(tmp_path: Path) -> None:
    order = task25._pinned_logical_order()
    lock = _synthetic_lock(tmp_path, order)
    valid = task25.validate_selection_lock(lock, task25.sha256_file(lock))
    assert valid["ready"] is True

    payload = json.loads(lock.read_text(encoding="utf-8"))
    payload["selection_evidence"] = None
    lock.write_text(json.dumps(payload), encoding="utf-8")
    invalid = task25.validate_selection_lock(lock, task25.sha256_file(lock))
    assert invalid["ready"] is False
    assert any(item.startswith("null_or_missing_section:selection_evidence") for item in invalid["semantic_errors"])

    payload["selection_evidence"] = {"oof": {"status": "computed"}}
    payload["pins"][0]["sha256"] = "0" * 64
    lock.write_text(json.dumps(payload), encoding="utf-8")
    invalid_hash = task25.validate_selection_lock(lock, task25.sha256_file(lock))
    assert invalid_hash["ready"] is False
    assert any(item.startswith("pinned_hash_mismatch:") for item in invalid_hash["semantic_errors"])


def test_locked_synthetic_backend_fits_predicts_and_reports_metrics(tmp_path: Path) -> None:
    order = task25._pinned_logical_order()
    lock = _synthetic_lock(tmp_path, order)
    fit_rows, query_rows, fit_labels, query_labels = _synthetic_rows(order)
    result = task25.execute_locked_evaluation(str(lock), task25.sha256_file(lock), "validation", fit_rows, query_rows, fit_labels, query_labels, synthetic=True)

    assert result["status"] == "evaluation_complete"
    assert result["feature_counts"]["source_block_22"] == 22
    assert result["feature_counts"]["logical_model_inputs"] == 34
    assert result["feature_counts"]["encoded_matrix"] > 34
    assert len(result["predictions"]) == 1
    assert {"mape", "mdape", "mae", "rmse", "r2", "ape_quantiles", "within_20pct"}.issubset(result["metrics"])
    assert result["reference_isolation"]["passed"] is True


def test_real_task25_lock_v1_adapter_verifies_exact_contract_without_test_labels() -> None:
    path = task25.ROOT / "reports/avm/coordination_v115/luna_delivery/final_model_selection/run_20261010T_final_model_selection_lock_v1/model_selection_lock.json"
    result = task25.validate_selection_lock(path, "03046e06674e4177db70977f7f0d76af6b76b2ce52b31c8cb89e9a9dc225050b")

    assert result["ready"] is True
    assert result["status"] == "locked_content_valid"
    assert len(result["verified_path_sha256_pins"]) == 39
    normalized = result["normalized_contract"]
    assert normalized["model_config"]["params"]["config_id"] == "T00"
    assert normalized["model_config"]["params"]["early_stopping"] is False
    assert normalized["preprocess"]["district_missing_passthrough"] is True
    assert normalized["folds"]["fold_manifest_sha256"] == task25.FOLD_SHA256


def test_historical_reference_representative_is_cluster_deduplicated() -> None:
    from avm.modeling import reference_features

    rows = [
        {"observation_id": "o2", "property_cluster_id": "c1", "source_listing_id": "l2", "project_id": "p", "city": "Hanoi", "district": "D", "area_m2": 100.0, "asking_price_vnd": 10000000000},
        {"observation_id": "o1", "property_cluster_id": "c1", "source_listing_id": "l1", "project_id": "p", "city": "Hanoi", "district": "D", "area_m2": 100.0, "asking_price_vnd": 1000000000},
        {"observation_id": "q", "property_cluster_id": "cq", "source_listing_id": "lq", "project_id": "p", "city": "Hanoi", "district": "D", "area_m2": 100.0},
    ]

    representatives = reference_features.representative_rows(rows[:2])
    assert [item["observation_id"] for item in representatives] == ["o1"]
    transformed = reference_features.ReferenceIndex(rows[:2]).transform([rows[2]])
    assert transformed[0]["reference_ppsqm"] == 10000000.0
