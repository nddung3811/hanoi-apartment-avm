from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_phase3a_house_recovery as recovery  # noqa: E402


def test_recovery_plan_semantics_only_ignores_explicit_lineage_metadata() -> None:
    original = {
        "experiment": "prior run",
        "freeze_status": "FROZEN_BEFORE_CANDIDATE_FIT",
        "scope": {"candidate_fields_changed": ["listing_house_orientation"]},
    }
    recovered = copy.deepcopy(original)
    recovered["experiment"] = "new protocol recovery run"
    recovered["recovery_lineage"] = {"source_reconstruction_claim": False}
    assert recovery._semantic_plan(recovered) == recovery._semantic_plan(original)
    recovered["scope"]["candidate_fields_changed"] = ["listing_balcony_orientation"]
    assert recovery._semantic_plan(recovered) != recovery._semantic_plan(original)


def test_recovery_protocol_comparison_ignores_only_run_identity() -> None:
    original = {
        "experiment_id": "old",
        "status": "FROZEN_BEFORE_CANDIDATE_FIT",
        "feature": {"logical_field": "listing_house_orientation"},
    }
    recovered = {**original, "experiment_id": "new-recovery"}
    assert recovery._semantic_protocol(recovered) == recovery._semantic_protocol(
        original
    )
    recovered["feature"] = {"logical_field": "listing_balcony_orientation"}
    assert recovery._semantic_protocol(recovered) != recovery._semantic_protocol(
        original
    )


def test_oof_recovery_comparator_requires_exact_prediction_equality() -> None:
    old = [
        {
            "observation_id": "obs-a",
            "property_cluster_id": "cluster-a",
            "fold": 0,
            "target_vnd": 100.0,
            "prediction_vnd": 110.0,
        }
    ]
    assert (
        recovery.compare_oof_predictions(old, copy.deepcopy(old), expected_rows=1)[
            "status"
        ]
        == "PASS"
    )
    changed = copy.deepcopy(old)
    changed[0]["prediction_vnd"] += 1e-12
    result = recovery.compare_oof_predictions(old, changed, expected_rows=1)
    assert result["status"] == "BLOCKED"
    assert result["exact_prediction_equality"] is False


def test_oof_recovery_comparator_blocks_duplicate_ids_and_missing_rows() -> None:
    row = {
        "observation_id": "obs-a",
        "property_cluster_id": "cluster-a",
        "fold": 0,
        "target_vnd": 100.0,
        "prediction_vnd": 110.0,
    }
    assert (
        recovery.compare_oof_predictions([row, row], [row], expected_rows=1)["reason"]
        == "duplicate_observation_id"
    )
    assert (
        recovery.compare_oof_predictions([row], [], expected_rows=1)["reason"]
        == "oof_id_set_mismatch"
    )


def test_historical_house_ids_match_the_manifest_canonical_digest() -> None:
    manifest_path = (
        recovery.ROOT / recovery.OLD_CANDIDATE_REL / "candidate_run_manifest.json"
    )
    oof_path = (
        recovery.ROOT / recovery.OLD_CANDIDATE_REL / "candidate_oof_predictions.jsonl"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = {
        str(json.loads(line)["observation_id"])
        for line in oof_path.read_text(encoding="utf-8").splitlines()
    }
    assert len(ids) == 4072
    assert (
        recovery.runner.canonical_ids_sha256(ids)
        == manifest["train_observation_ids_sha256"]
    )
    assert recovery.runner.canonical_ids_sha256(ids) == recovery.runner.TRAIN_IDS_SHA256
    assert recovery.runner.canonical_ids_sha256(ids) != recovery.runner.sha256_ids(ids)


def test_historical_feature_report_matches_raw_cache_after_display_normalization() -> (
    None
):
    old_path = (
        recovery.ROOT / recovery.OLD_CANDIDATE_REL / "candidate_oof_predictions.jsonl"
    )
    cache_path = (
        recovery.ROOT / "reports/avm/phase3a_field_recovery/run_20261012/"
        "recovery/house_recovery_v2/preflight_attempt_001/"
        "candidate_train_covariates.jsonl"
    )
    old_rows = [
        json.loads(line) for line in old_path.read_text(encoding="utf-8").splitlines()
    ]
    cache_rows = [
        json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines()
    ]
    old_by_id = {str(row["observation_id"]): row for row in old_rows}
    cache_by_id = {str(row["observation_id"]): row for row in cache_rows}
    assert len(old_by_id) == len(cache_by_id) == 4072
    assert set(old_by_id) == set(cache_by_id)
    mismatches = [
        observation_id
        for observation_id, old in old_by_id.items()
        if old["listing_house_orientation"]
        != recovery.normalized_house_report_value(
            cache_by_id[observation_id].get("listing_house_orientation")
        )
    ]
    assert mismatches == []
    assert sum(
        row.get("listing_house_orientation") is None for row in cache_rows
    ) == sum(row.get("listing_house_orientation") == "UNKNOWN" for row in old_rows)


def test_historical_projection_key_aliases_have_exact_digest_equality() -> None:
    old_path = recovery.ROOT / recovery.OLD_CANDIDATE_REL / "candidate_fold_audit.json"
    v3_path = (
        recovery.ROOT / "reports/avm/phase3a_field_recovery/run_20261012/recovery/"
        "house_recovery_v3/preflight_attempt_001/preflight_evidence.json"
    )
    old = json.loads(old_path.read_text(encoding="utf-8"))
    current = json.loads(v3_path.read_text(encoding="utf-8"))
    old_folds = {int(row["fold"]): row for row in old["folds"]}
    current_folds = {int(row["fold"]): row for row in current["folds"]}
    assert set(old_folds) == set(current_folds) == set(range(5))
    for fold in range(5):
        checks = recovery.compare_projection_digest_aliases(
            old_folds[fold], current_folds[fold]
        )
        assert set(checks) == {
            "fit_non_house_raw_projection_sha256",
            "query_non_house_raw_projection_sha256",
        }
        assert all(check["exact_digest_match"] for check in checks.values())
        assert all(
            check["historical_sha256"] == check["current_sha256"]
            for check in checks.values()
        )


def test_projection_alias_comparator_blocks_a_real_digest_difference() -> None:
    old = {
        "fit_non_house_raw_projection_sha256": "a" * 64,
        "query_non_house_raw_projection_sha256": "b" * 64,
    }
    current = {
        "fit_non_candidate_raw_projection_sha256": "c" * 64,
        "query_non_candidate_raw_projection_sha256": "b" * 64,
    }
    checks = recovery.compare_projection_digest_aliases(old, current)
    assert checks["fit_non_house_raw_projection_sha256"]["exact_digest_match"] is False
    assert checks["query_non_house_raw_projection_sha256"]["exact_digest_match"] is True


def test_v3_prefit_packet_passes_complete_no_rescan_recovery_validation() -> None:
    result = recovery.validate_v3_packet_without_rescan()
    assert result["status"] == "PASS"
    assert result["fit_count"] == 0
    assert result["source_rescan_performed"] is False
    assert result["input_runtime_and_code_pins_reverified"] is True
    historical = result["historical_comparison"]
    assert historical["historical_oof_rows"] == 4072
    assert historical["row_equivalence"]["rows_compared"] == 4072
    assert historical["row_equivalence"]["mismatch_counts"] == {}
    assert len(historical["fold_checks"]) == 5
    assert all(
        check["status"] == "PASS"
        and all(
            projection["exact_digest_match"]
            for projection in check["projection_digest_alias_checks"].values()
        )
        for check in historical["fold_checks"]
    )
