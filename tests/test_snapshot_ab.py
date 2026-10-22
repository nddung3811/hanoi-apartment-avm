import hashlib
import json
from copy import deepcopy

import joblib
import numpy as np
import pytest
from sklearn.impute import MissingIndicator

import avm.modeling.snapshot_ab as snapshot_ab
from avm.modeling.snapshot_ab import (
    MODEL_REGISTRY,
    _fit_median,
    _matrix,
    canonical_sha256,
    evaluate_snapshot_models,
    fit_snapshot_model,
    metrics,
    select_snapshot_models,
)
from avm.modeling.snapshot_cohort import build_snapshot_cohort
from scripts.run_avm_snapshot_ab import _write_artifacts, main


def _rows():
    result = []
    for index in range(120):
        result.append(
            {
                "observation_id": f"obs-{index}",
                "source": "batdongsan",
                "source_listing_id": f"listing-{index}",
                "property_cluster_id": f"property-{index}",
                "city": "Hanoi" if index < 60 else "Da Nang",
                "district": None if index % 11 == 0 else "A" if index % 2 else "B",
                "bedrooms": None if index % 5 == 0 else 1 + index % 3,
                "bathrooms": None if index % 7 == 0 else 1 + index % 2,
                "area_m2": 40 + index % 30,
                "asking_price_vnd": 2_000_000_000 + index * 20_000_000,
                "project_id": None if index % 13 == 0 else f"project-{index % 8}",
                "avm_eligibility": "clean",
                "target_quality": "clean",
                "identity_status": "singleton_unverified",
                "observation_type": "confirmed_unit",
                "price_quality": "valid",
                "price_outlier_reason": None,
            }
        )
    return result


def _write_run_inputs(tmp_path, rows=None):
    rows = _rows() if rows is None else rows
    pending_id = rows[-1]["observation_id"]
    review = {pending_id: {"decision": "manual_review", "reason": "proposed"}}
    input_path = tmp_path / "dataset.json"
    input_raw = (json.dumps({"records": rows}, ensure_ascii=False) + "\n").encode()
    input_path.write_bytes(input_raw)
    input_sha256 = hashlib.sha256(input_raw).hexdigest()
    cohort = build_snapshot_cohort(rows, seed=23, review=review)
    cohort["input_sha256"] = input_sha256
    cohort["quality_review_status"] = "source_decisions_validated_pending_leader_review"
    cohort["decision_merge"] = {
        "decisions_received": 1,
        "proposed_pending_count": 1,
        "approved_count": 0,
        "audit_hold_count": 0,
        "merged_hold_count": 1,
        "approval_status_counts": {"proposed": 1},
        "label_counts": {"secondary_inventory": 1},
        "merged_hold_reasons_by_id": {pending_id: ["source_review_proposed_keep"]},
        "source_decision_pending_ids": [pending_id],
    }
    cohort_path = tmp_path / "cohort.json"
    cohort_raw = (json.dumps(cohort, ensure_ascii=False, indent=2) + "\n").encode()
    cohort_path.write_bytes(cohort_raw)
    cohort_sha256 = hashlib.sha256(cohort_raw).hexdigest()
    return rows, cohort, input_path, cohort_path, input_sha256, cohort_sha256


def _select(rows, cohort, input_sha256, cohort_sha256):
    return select_snapshot_models(
        rows,
        cohort,
        input_sha256=input_sha256,
        cohort_sha256=cohort_sha256,
    )


def test_selection_locks_common_configuration_for_both_variants():
    rows = _rows()
    cohort = build_snapshot_cohort(rows, seed=23)
    cohort["input_sha256"] = "a" * 64
    lock = _select(rows, cohort, "a" * 64, "b" * 64)

    assert set(lock["models"]) == set(MODEL_REGISTRY)
    assert lock["selection_rule"] == snapshot_ab.SELECTION_RULE
    assert lock["model_target_transforms"] == snapshot_ab.MODEL_TARGET_TRANSFORMS
    assert lock["validation_ids"] == cohort["partitions"]["validation"]["a_ids"]
    for family, result in lock["models"].items():
        assert result["selected_config"] in MODEL_REGISTRY[family]
        assert len(result["candidate_results"]) == len(MODEL_REGISTRY[family])
        assert all(
            "validation_mae_a_vnd" in candidate
            and "validation_mae_b_vnd" in candidate
            and "mean_validation_mae_vnd" in candidate
            for candidate in result["candidate_results"]
        )
    assert "test_metrics" not in json.dumps(lock).casefold()


def test_selection_scores_do_not_depend_on_fixture_test_targets():
    rows = _rows()
    cohort = build_snapshot_cohort(rows, seed=23)
    cohort["input_sha256"] = "a" * 64
    original = _select(rows, cohort, "a" * 64, "b" * 64)

    changed = deepcopy(rows)
    test_ids = set(cohort["partitions"]["test"]["b_ids"])
    for row in changed:
        if row["observation_id"] in test_ids:
            row["asking_price_vnd"] *= 9
    revised_cohort = deepcopy(cohort)
    revised_cohort["input_sha256"] = "c" * 64
    revised = _select(changed, revised_cohort, "c" * 64, "d" * 64)

    assert original["models"] == revised["models"]


def test_median_uses_total_price_with_ordered_fallbacks_and_ignores_area():
    train = [
        {
            "city": "Hanoi",
            "district": "A",
            "bedrooms": 2,
            "area_m2": 50,
            "asking_price_vnd": 100,
        },
        {
            "city": "Hanoi",
            "district": "A",
            "bedrooms": 2,
            "area_m2": 70,
            "asking_price_vnd": 300,
        },
        {
            "city": "Hanoi",
            "district": "A",
            "bedrooms": 3,
            "area_m2": 40,
            "asking_price_vnd": 80,
        },
        {
            "city": "Hanoi",
            "district": "B",
            "bedrooms": 2,
            "area_m2": 45,
            "asking_price_vnd": 90,
        },
        {
            "city": "Da Nang",
            "district": "D",
            "bedrooms": 2,
            "area_m2": 60,
            "asking_price_vnd": 700,
        },
    ]
    model = _fit_median(train)
    holdout = [
        {"city": "Hanoi", "district": "A", "bedrooms": 2, "area_m2": 900},
        {"city": "Hanoi", "district": "A", "bedrooms": 9, "area_m2": 10},
        {"city": "Hanoi", "district": "C", "bedrooms": 2, "area_m2": 10},
        {"city": "Hue", "district": None, "bedrooms": 2, "area_m2": 10},
    ]

    np.testing.assert_allclose(model.predict(holdout), [200, 100, 95, 100])


def test_median_missing_bedrooms_use_district_fallback_for_supported_forms():
    missing_values = [None, "", "   ", float("nan"), "NaN"]
    train = [
        {"city": "Hanoi", "district": "A", "bedrooms": 2, "asking_price_vnd": 100},
        {"city": "Hanoi", "district": "A", "bedrooms": 3, "asking_price_vnd": 300},
    ]
    train.extend(
        {
            "city": "Hanoi",
            "district": "A",
            "bedrooms": value,
            "asking_price_vnd": price,
        }
        for value, price in zip(
            missing_values, [500, 700, 900, 1100, 1300], strict=True
        )
    )
    train.append({"city": "Hanoi", "district": "A", "asking_price_vnd": 1500})
    model = _fit_median(train)

    predictions = model.predict(
        [
            {"city": "Hanoi", "district": "A", "bedrooms": value}
            for value in missing_values
        ]
        + [{"city": "Hanoi", "district": "A"}]
    )

    np.testing.assert_allclose(predictions, np.full(len(missing_values) + 1, 800))


def test_core_matrix_ignores_target_derived_and_quality_fields():
    rows = deepcopy(_rows()[1:4])
    baseline = _matrix(rows)
    changed = deepcopy(rows)
    for row in changed:
        row["asking_price_vnd"] *= 10
        row["price_per_m2_vnd"] = row["asking_price_vnd"] / row["area_m2"]
        row["target_quality"] = "changed"
        row["price_quality"] = "changed"
        row["price_outlier_reason"] = "changed"
        row["project_id"] = "different-project"
        row["source_listing_id"] = "different-listing"
        row["title"] = "different text"
        row["crawl_date"] = "2099-01-01"
        row["quality_flag"] = "changed"

    np.testing.assert_equal(_matrix(changed), baseline)
    assert baseline.shape[1] == 6


def test_preprocessing_and_missing_flags_are_fitted_on_each_train_branch():
    rows = _rows()
    cohort = build_snapshot_cohort(rows, seed=23)
    by_id = {row["observation_id"]: row for row in rows}
    a_ids = set(cohort["partitions"]["train"]["a_ids"])
    b_only_train_ids = set(cohort["partitions"]["train"]["b_ids"]) - a_ids
    category_only_in_b = next(iter(b_only_train_ids))
    by_id[category_only_in_b]["district"] = "C"
    a_train = [by_id[item] for item in cohort["partitions"]["train"]["a_ids"]]
    b_train = [by_id[item] for item in cohort["partitions"]["train"]["b_ids"]]
    category_schema = snapshot_ab._training_categories(a_train + b_train)
    config = MODEL_REGISTRY["ridge"][0]
    a_model = fit_snapshot_model(
        "ridge",
        a_train,
        seed=23,
        config=config,
        category_schema=category_schema,
    )
    b_model = fit_snapshot_model(
        "ridge",
        b_train,
        seed=23,
        config=config,
        category_schema=category_schema,
    )
    a_pre = a_model.estimator.named_steps["preprocess"]
    b_pre = b_model.estimator.named_steps["preprocess"]

    assert isinstance(a_pre.named_transformers_["numeric_missing"], MissingIndicator)
    assert isinstance(b_pre.named_transformers_["numeric_missing"], MissingIndicator)
    assert a_pre.named_transformers_["numeric_missing"].features_.tolist() == [0, 1, 2]
    assert b_pre.named_transformers_["numeric_missing"].features_.tolist() == [0, 1, 2]
    a_encoder = a_pre.named_transformers_["categorical"]
    b_encoder = b_pre.named_transformers_["categorical"]
    assert [item.tolist() for item in a_encoder.categories_] == [
        item.tolist() for item in b_encoder.categories_
    ]
    assert "C" in a_encoder.categories_[0]
    assert "C" not in a_encoder.categories_[1]
    a_scaler = a_pre.named_transformers_["numeric"].named_steps["scaler"]
    b_scaler = b_pre.named_transformers_["numeric"].named_steps["scaler"]
    assert not np.allclose(a_scaler.mean_, b_scaler.mean_)
    a_transformed = a_pre.transform(_matrix(a_train[:2]))
    b_transformed = b_pre.transform(_matrix(b_train[:2]))
    assert a_transformed.shape[1] == b_transformed.shape[1]
    a_missing = a_pre.named_transformers_["numeric_missing"].transform(
        np.asarray(_matrix(a_train), dtype=object)[:, :3]
    )
    b_missing = b_pre.named_transformers_["numeric_missing"].transform(
        np.asarray(_matrix(b_train), dtype=object)[:, :3]
    )
    assert a_missing.shape[1] == b_missing.shape[1] == 3
    assert a_missing.sum() == 0
    assert b_missing.sum() > 0
    assert a_pre.transform(_matrix(a_train))[:, 6].sum() == 0
    assert b_pre.transform(_matrix(b_train))[:, 6].sum() > 0

    validation_only = deepcopy(a_train[:2])
    validation_only[0]["district"] = "not-in-train"
    encoder = a_pre.named_transformers_["categorical"]
    assert "not-in-train" not in encoder.categories_[0]
    assert a_pre.transform(_matrix(validation_only)).shape[0] == 2


def test_metrics_report_units_small_groups_and_undefined_r2():
    rows = [{"asking_price_vnd": 100}, {"asking_price_vnd": 100}]
    result = metrics(rows, np.asarray([90, 110]))

    assert result["mae_vnd"] == 10
    assert result["mdae_vnd"] == 10
    assert result["mdape_pct"] == 10
    assert result["mdape_unit"] == "percent"
    assert result["r2"] is None
    assert result["sample_size_status"] == "descriptive_only"
    assert metrics(rows[:1], np.asarray([90]))["r2"] is None


def test_evaluation_uses_locked_pair_for_all_models_and_preserves_pending_status(
    tmp_path,
):
    rows, cohort, _input_path, _cohort_path, input_sha, cohort_sha = _write_run_inputs(
        tmp_path
    )
    lock = _select(rows, cohort, input_sha, cohort_sha)
    lock_sha = canonical_sha256(lock)
    report, fitted = evaluate_snapshot_models(
        rows,
        cohort,
        lock,
        expected_lock_sha256=lock_sha,
        input_sha256=input_sha,
        cohort_sha256=cohort_sha,
        return_artifacts=True,
    )

    assert set(report["models"]) == set(MODEL_REGISTRY)
    assert report["evaluation_scope"] == (
        "diagnostic_previously_viewed_during_development"
    )
    assert (
        report["quality_review_status"]
        == "source_decisions_validated_pending_leader_review"
    )
    assert report["decision_merge_summary"]["approved_count"] == 0
    assert report["decision_merge_summary"]["proposed_pending_count"] == 1
    pending_id = cohort["decision_merge"]["source_decision_pending_ids"][0]
    assert pending_id in cohort["excluded"]
    assert pending_id not in {
        row_id
        for partition in cohort["partitions"].values()
        for row_id in partition["b_ids"]
    }
    assert report["common_test_rows"] == len(cohort["common_test_ids"])
    assert report["missing_feature_test_rows"] == len(
        cohort["b_missing_feature_test_ids"]
    )
    for family, result in report["models"].items():
        assert (
            result["A_complete"]["common_test"]["overall"]["n"]
            == report["common_test_rows"]
        )
        assert (
            result["B_missing_allowed"]["missing_feature_test"]["overall"]["n"]
            == report["missing_feature_test_rows"]
        )
        missing_segments = result["B_missing_allowed"]["missing_feature_test_segments"]
        missing_test_ids = set(cohort["b_missing_feature_test_ids"])
        expected_missing_project_ids = sum(
            not snapshot_ab._is_present_text(row.get("project_id"))
            for row in rows
            if row["observation_id"] in missing_test_ids
        )
        assert (
            missing_segments["segments"]["project_id_missing"]["n"]
            == expected_missing_project_ids
        )
        assert (
            missing_segments["thresholds_from_train_a"][
                "project_support_reference_rows"
            ]
            == result["A_complete"]["common_test_segments"]["thresholds_from_train_a"][
                "project_support_reference_rows"
            ]
        )
        assert result["paired_comparison"]["n"] == report["common_test_rows"]
        assert result["paired_comparison"]["comparison"].startswith(
            "B minus A; same family and configuration"
        )
        segments = result["A_complete"]["common_test_segments"]
        thresholds = segments["thresholds_from_train_a"]
        assert thresholds["project_support_lt_observations"] == 5
        assert segments["segments"]["project_id_missing"]["n"] > 0
        assert all(
            item["sample_size_status"] == "descriptive_only"
            for item in segments["segments"].values()
        )
        assert fitted["models"][family]["A_complete"].config == result["config"]
        assert fitted["models"][family]["B_missing_allowed"].config == result["config"]


def test_execution_fingerprint_mismatch_and_legacy_lock_are_rejected(
    tmp_path, monkeypatch
):
    rows, cohort, _input_path, _cohort_path, input_sha, cohort_sha = _write_run_inputs(
        tmp_path
    )
    lock = _select(rows, cohort, input_sha, cohort_sha)
    fingerprint = lock["execution_code_fingerprint"]
    assert fingerprint["scope"] == list(snapshot_ab.EXECUTION_FINGERPRINT_SCOPE)
    assert set(fingerprint["files"]) == set(snapshot_ab.EXECUTION_FINGERPRINT_SCOPE)

    legacy_lock = deepcopy(lock)
    legacy_lock.pop("execution_code_fingerprint")
    with pytest.raises(ValueError, match="execution code fingerprint mismatch"):
        evaluate_snapshot_models(
            rows,
            cohort,
            legacy_lock,
            expected_lock_sha256=canonical_sha256(legacy_lock),
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )

    changed_fingerprint = deepcopy(fingerprint)
    changed_fingerprint["files"]["src/avm/modeling/snapshot_ab.py"] = "0" * 64
    payload = {
        key: value
        for key, value in changed_fingerprint.items()
        if key != "aggregate_sha256"
    }
    changed_fingerprint["aggregate_sha256"] = canonical_sha256(payload)
    monkeypatch.setattr(
        snapshot_ab,
        "execution_code_fingerprint",
        lambda: changed_fingerprint,
    )
    with pytest.raises(ValueError, match="execution code fingerprint mismatch"):
        evaluate_snapshot_models(
            rows,
            cohort,
            lock,
            expected_lock_sha256=canonical_sha256(lock),
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )


def test_lock_hash_input_cohort_and_registry_mismatches_are_rejected(tmp_path):
    rows, cohort, _input_path, _cohort_path, input_sha, cohort_sha = _write_run_inputs(
        tmp_path
    )
    lock = _select(rows, cohort, input_sha, cohort_sha)
    lock_sha = canonical_sha256(lock)

    tampered = deepcopy(lock)
    tampered["models"]["ridge"]["selected_config"]["alpha"] = 999
    with pytest.raises(ValueError, match="Model lock SHA-256 mismatch"):
        evaluate_snapshot_models(
            rows,
            cohort,
            tampered,
            expected_lock_sha256=lock_sha,
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )

    with pytest.raises(ValueError, match="Model lock input_sha256 mismatch"):
        snapshot_ab.validate_model_lock(
            lock,
            expected_lock_sha256=lock_sha,
            input_sha256="f" * 64,
            cohort_sha256=cohort_sha,
            cohort=cohort,
        )
    with pytest.raises(ValueError, match="Model lock cohort_sha256 mismatch"):
        snapshot_ab.validate_model_lock(
            lock,
            expected_lock_sha256=lock_sha,
            input_sha256=input_sha,
            cohort_sha256="e" * 64,
            cohort=cohort,
        )


def test_runner_rejects_unknown_or_tampered_partition_ids(tmp_path):
    rows, cohort, _input_path, _cohort_path, input_sha, cohort_sha = _write_run_inputs(
        tmp_path
    )
    wrong = deepcopy(cohort)
    wrong["partitions"]["test"]["b_ids"][0] = "unknown-observation"
    with pytest.raises(ValueError, match="unknown partition IDs"):
        select_snapshot_models(
            rows,
            wrong,
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )

    duplicate_rows = deepcopy(rows)
    duplicate_rows[-1]["observation_id"] = duplicate_rows[0]["observation_id"]
    with pytest.raises(ValueError, match="Duplicate observation IDs in input"):
        select_snapshot_models(
            duplicate_rows,
            cohort,
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )

    wrong = deepcopy(cohort)
    train_id = wrong["partitions"]["train"]["b_ids"][0]
    test_id = wrong["partitions"]["test"]["b_ids"][0]
    by_id = {row["observation_id"]: row for row in rows}
    by_id[test_id]["source_listing_id"] = by_id[train_id]["source_listing_id"]
    with pytest.raises(ValueError, match="Source listing identity overlaps"):
        select_snapshot_models(
            rows,
            wrong,
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )

    cluster_dir = tmp_path / "cluster-case"
    cluster_dir.mkdir()
    rows, cohort, _input_path, _cohort_path, input_sha, cohort_sha = _write_run_inputs(
        cluster_dir
    )
    train_id = cohort["partitions"]["train"]["b_ids"][0]
    test_id = cohort["partitions"]["test"]["b_ids"][0]
    by_id = {row["observation_id"]: row for row in rows}
    by_id[test_id]["property_cluster_id"] = by_id[train_id]["property_cluster_id"]
    with pytest.raises(ValueError, match="Property cluster overlaps"):
        select_snapshot_models(
            rows,
            cohort,
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )

    city_dir = tmp_path / "city-case"
    city_dir.mkdir()
    rows, cohort, _input_path, _cohort_path, input_sha, cohort_sha = _write_run_inputs(
        city_dir
    )
    test_id = cohort["partitions"]["test"]["b_ids"][0]
    by_id = {row["observation_id"]: row for row in rows}
    by_id[test_id]["city"] = None
    with pytest.raises(ValueError, match="Partition row is missing city"):
        select_snapshot_models(
            rows,
            cohort,
            input_sha256=input_sha,
            cohort_sha256=cohort_sha,
        )


def test_selection_evaluation_cli_requires_lock_hash_and_writes_artifacts(
    tmp_path, capsys
):
    _rows_data, _cohort_data, input_path, cohort_path, _input_sha, _cohort_sha = (
        _write_run_inputs(tmp_path)
    )
    lock_path = tmp_path / "model_lock.json"
    output_path = tmp_path / "evaluation.json"
    artifacts_dir = tmp_path / "artifacts"

    assert (
        main(
            [
                "select",
                "--input",
                str(input_path),
                "--cohort",
                str(cohort_path),
                "--output",
                str(lock_path),
            ]
        )
        == 0
    )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_sha = canonical_sha256(lock)
    select_output = capsys.readouterr().out
    assert f"model_lock_sha256={lock_sha}" in select_output
    assert "model_lock_sha256_kind=canonical_json" in select_output
    assert hashlib.sha256(lock_path.read_bytes()).hexdigest() != lock_sha
    with pytest.raises(ValueError, match="Model lock SHA-256 mismatch"):
        evaluate_snapshot_models(
            _rows_data,
            _cohort_data,
            lock,
            expected_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
            input_sha256=_input_sha,
            cohort_sha256=_cohort_sha,
        )
    assert (
        main(
            [
                "evaluate",
                "--input",
                str(input_path),
                "--cohort",
                str(cohort_path),
                "--model-lock",
                str(lock_path),
                "--model-lock-sha256",
                lock_sha,
                "--output",
                str(output_path),
                "--artifacts-dir",
                str(artifacts_dir),
            ]
        )
        == 0
    )

    report = json.loads(output_path.read_text(encoding="utf-8"))
    artifact_manifest = json.loads(
        (artifacts_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert report["model_lock_sha256"] == lock_sha
    assert report["model_lock_sha256_kind"] == "canonical_json"
    assert artifact_manifest["model_lock_sha256"] == lock_sha
    assert artifact_manifest["model_lock_sha256_kind"] == "canonical_json"
    for family, variants in artifact_manifest["models"].items():
        for variant, item in variants.items():
            model = joblib.load(artifacts_dir / item["model_file"])
            assert model.config == report["models"][family]["config"]
            assert variant in {"A_complete", "B_missing_allowed"}


def test_saved_models_reproduce_locked_common_test_predictions(tmp_path):
    rows, cohort, _input_path, _cohort_path, input_sha, cohort_sha = _write_run_inputs(
        tmp_path
    )
    lock = _select(rows, cohort, input_sha, cohort_sha)
    lock_sha = canonical_sha256(lock)
    report, fitted = evaluate_snapshot_models(
        rows,
        cohort,
        lock,
        expected_lock_sha256=lock_sha,
        input_sha256=input_sha,
        cohort_sha256=cohort_sha,
        return_artifacts=True,
    )
    output_dir = tmp_path / "artifact-files"
    manifest_path = _write_artifacts(
        output_dir,
        rows,
        cohort,
        report,
        fitted,
        input_sha256=input_sha,
        cohort_sha256=cohort_sha,
        model_lock_sha256=lock_sha,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {row["observation_id"]: row for row in rows}
    common_test = [by_id[row_id] for row_id in cohort["common_test_ids"]]

    for family, variants in manifest["models"].items():
        for variant, item in variants.items():
            saved = joblib.load(output_dir / item["model_file"])
            np.testing.assert_allclose(
                saved.predict(common_test),
                fitted["predictions"][family][variant]["common_test"],
            )
