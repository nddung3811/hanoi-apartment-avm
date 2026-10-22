"""Run the frozen final four-family AVM round on the materialized V2 cohorts.

Phases are append-only and deliberately separated:
  prepare  -> rebuild fold-local target-derived features and encode matrices
  fit      -> run the frozen 48-candidate / 240-fit OOF round and write PRETEST
  score    -> only after PRETEST, replay the retained historical test rows once

The script inherits the prior round's exact search grid and feature contracts.
It does not edit the policy, its thresholds, or the frozen cohort.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V2_ROOT = Path("reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001")
OLD_ROOT = Path("reports/avm/data_v2/run_20261013/final_4model_round_attempt_001")
OLD_HELDOUT_ROOT = Path("reports/avm/data_v2/run_20261013/heldout_query_packet_7023_v1")
POLICY_ROOT = Path("reports/avm/data_cleaning_v2_design_20261014/final_policy")
POLICY_HASH = "9593b97ddf9acec1e8e6778510e1f602aa579d95f7ab36e08c1fd465805b99ab"
EXPECTED = {"DEV_A": 7842, "DEV_B": 8819, "HISTORICAL_TEST": 1229}
FAMILIES = ("LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"expected_json_object:{path}")
    return result


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def _write_csv(path: Path, rows: list[Mapping[str, Any]], columns: list[str]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_runner():
    sys.path.insert(0, str(ROOT))
    import scripts.run_final_4model_round as runner

    return runner


def _verify_data_freeze(output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    verification = _read_json(output / "data_v2_verification.json")
    manifest = _read_json(output / "data_v2_manifest.json")
    if verification.get("DATA_V2_VERIFICATION") != "PASS" or manifest.get("status") != "DATA_V2_MATERIALIZED_FROZEN_VERIFIED":
        raise ValueError("DATA_V2_VERIFICATION_NOT_PASS")
    if manifest.get("policy_hash") != POLICY_HASH:
        raise ValueError("DATA_V2_POLICY_HASH_MISMATCH")
    for relative, expected in verification.get("artifact_hashes", {}).items():
        path = output / relative
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"DATA_V2_FROZEN_ARTIFACT_HASH_MISMATCH:{relative}")
    provenance = manifest.get("source_hashes", {})
    for group in ("input_hashes", "policy_code_hashes", "policy_output_hashes"):
        for relative, expected in provenance.get(group, {}).items():
            path = ROOT / relative
            if not path.is_file() or _sha(path) != expected:
                raise ValueError(f"DATA_V2_SOURCE_PIN_MISMATCH:{group}:{relative}")
    materializer = ROOT / "scripts/materialize_data_cleaning_v2_cohort.py"
    if _sha(materializer) != provenance.get("current_materializer_sha256"):
        raise ValueError("DATA_V2_MATERIALIZER_CODE_CHANGED_AFTER_FREEZE")
    counts = manifest.get("counts", {})
    for name, expected in EXPECTED.items():
        if int(counts.get(name, -1)) != expected:
            raise ValueError(f"DATA_V2_COUNT_MISMATCH:{name}")
    if int(counts.get("hard_excluded_model_scope", -1)) != 37 or int(counts.get("quarantine_review_model_scope", -1)) != 131:
        raise ValueError("DATA_V2_EXCLUSION_COUNTS_MISMATCH")
    return verification, manifest


def _policy_rows_by_id() -> dict[str, dict[str, str]]:
    path = ROOT / POLICY_ROOT / "data_cleaning_v2_all_rows.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        result = {}
        for row in rows:
            oid = str(row["observation_id"])
            if oid in result:
                raise ValueError(f"policy_action_duplicate_id:{oid}")
            result[oid] = row
    return result


def _prepare_v2_context(output: Path, runner) -> dict[str, Any]:
    data_verification, data_manifest = _verify_data_freeze(output)
    dev_a = runner.read_jsonl(output / "DEV_A/development_rows.jsonl")
    dev_b = runner.read_jsonl(output / "DEV_B/development_rows.jsonl")
    test_queries = runner.read_jsonl(output / "HISTORICAL_TEST/targetfree_query_rows.jsonl")
    test_provenance = runner.read_jsonl(output / "HISTORICAL_TEST/partition_provenance.jsonl")
    ids_a = {str(row["observation_id"]) for row in dev_a}
    ids_b = {str(row["observation_id"]) for row in dev_b}
    ids_test = {str(row["observation_id"]) for row in test_queries}
    if (len(ids_a), len(ids_b), len(ids_test)) != (7842, 8819, 1229):
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:written_rows")
    if not ids_a <= ids_b or len(ids_b - ids_a) != 977:
        raise ValueError("DATA_V2_DEV_POPULATION_RELATIONSHIP_MISMATCH")

    # Test labels remain sealed. Before PRETEST, compare only target-free query
    # covariates with the prior frozen target-free packet.
    if set(data_manifest["retained_ids"]["HISTORICAL_TEST"]) != ids_test:
        raise ValueError("DATA_V2_TEST_RETAINED_ID_MANIFEST_MISMATCH")
    old_test_queries = runner.read_jsonl(ROOT / OLD_HELDOUT_ROOT / "targetfree_inference_rows.jsonl")
    old_test_by_id = {
        str(row["observation_id"]): row
        for row in old_test_queries
        if str(row["observation_id"]) in ids_test
    }
    if set(old_test_by_id) != ids_test:
        raise ValueError("DATA_V2_TEST_QUERY_SOURCE_ID_SET_MISMATCH")
    test_area_parity = True
    for row in test_queries:
        oid = str(row["observation_id"])
        try:
            if not math.isclose(float(row["area_m2"]), float(old_test_by_id[oid]["area_m2"]), rel_tol=0.0, abs_tol=1e-7):
                test_area_parity = False
                raise ValueError(f"DATA_V2_TEST_AREA_MISMATCH:{oid}")
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("DATA_V2_TEST_AREA_MISMATCH"):
                raise
            raise ValueError(f"DATA_V2_TEST_AREA_MISSING:{oid}") from None
    if not test_area_parity:
        raise ValueError("DATA_V2_TEST_AREA_PARITY_FAIL")

    heldout_dir = output / "HISTORICAL_TEST"
    inference_path = heldout_dir / "targetfree_inference_rows.jsonl"
    if inference_path.exists():
        raise FileExistsError("v2_test_query_copy_is_append_only")
    _write_jsonl = runner._write_jsonl
    _write_jsonl(inference_path, test_queries)
    provenance_path = heldout_dir / "partition_provenance.jsonl"
    if len(test_provenance) != len(ids_test) or {str(row["observation_id"]) for row in test_provenance} != ids_test:
        raise ValueError("DATA_V2_TEST_PROVENANCE_SET_MISMATCH")
    for row in test_provenance:
        if row.get("partition") != "test":
            raise ValueError(f"DATA_V2_TEST_PROVENANCE_PARTITION_MISMATCH:{row.get('observation_id')}")
    query_hash = _sha(inference_path)
    provenance_hash = _sha(provenance_path)
    old_packet = _read_json(ROOT / OLD_HELDOUT_ROOT / "query_packet_manifest.json")
    packet_manifest = {
        "schema_version": "avm.t00.targetfree-heldout-query-packet.v1",
        "status": "TARGET_FREE_V2_HISTORICAL_TEST_QUERY_FROZEN_NO_LABELS",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "validation": 0,
            "test": len(ids_test),
            "total": len(ids_test),
            "sorted_observation_ids_sha256": runner._id_hash(sorted(ids_test)),
        },
        "inputs": {
            "canonical_source_path": old_packet["inputs"]["canonical_source_path"],
            "canonical_source_sha256": old_packet["inputs"]["canonical_source_sha256"],
            "prior_query_packet_manifest_sha256": _sha(ROOT / OLD_HELDOUT_ROOT / "query_packet_manifest.json"),
            "v2_data_manifest_sha256": _sha(output / "data_v2_manifest.json"),
            "v2_area_parity_checked": True,
        },
        "outputs": {
            "inference_rows_path": str(inference_path.relative_to(ROOT)).replace("\\", "/"),
            "inference_rows_sha256": query_hash,
            "partition_provenance_path": str(provenance_path.relative_to(ROOT)).replace("\\", "/"),
            "partition_provenance_sha256": provenance_hash,
        },
        "contract": {
            "logical_feature_width": 34,
            "target_keys_present": False,
            "historical_test_exposed_for_pipeline_revision": True,
        },
    }
    _write_json(output / "HISTORICAL_TEST/query_packet_manifest.json", packet_manifest)

    ids_map_a = {str(row["observation_id"]): row for row in runner.read_jsonl(output / "DEV_A/fold_assignments.jsonl")}
    fold_rows_b = runner.read_jsonl(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl")
    ids_map_b = {str(row["observation_id"]): row for row in fold_rows_b}
    if set(ids_map_a) != ids_a or set(ids_map_b) != ids_b:
        raise ValueError("DATA_V2_FOLD_MAP_ID_SET_MISMATCH")
    default_b_fold_path = output / "DEV_B/fold_assignments.jsonl"
    if default_b_fold_path.exists():
        raise FileExistsError("v2_devb_fold_map_is_append_only")
    runner._write_jsonl(default_b_fold_path, fold_rows_b)
    if any(int(ids_map_a[oid]["fold_id"]) != int(ids_map_b[oid]["fold_id"]) for oid in ids_a):
        raise ValueError("DATA_V2_SHARED_FOLD_PARITY_FAIL")
    fold_integrity = runner._verify_fold_isolation(
        dev_a, {oid: int(ids_map_a[oid]["fold_id"]) for oid in ids_a}
    )
    fold_integrity += runner._verify_fold_isolation(
        dev_b, {oid: int(ids_map_b[oid]["fold_id"]) for oid in ids_b}
    )
    identity_rows = sorted(
        (str(row["observation_id"]), str(row["source_listing_id"]), str(row["property_cluster_id"]))
        for row in test_provenance
    )
    scope_manifest = {
        "schema_version": "avm.final-four-model-round.scope-manifest.v1",
        "status": "DEV_A_DEV_B_FROZEN_TEST_LABELS_UNOPENED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "policy_hash": POLICY_HASH,
        "scope": {
            "DEV_A": {"total": len(ids_a), "v2_retained": len(ids_a)},
            "DEV_B": {"total": len(ids_b), "v2_retained": len(ids_b)},
            "test": len(ids_test),
        },
        "source_pins": {
            "data_v2_manifest": _sha(output / "data_v2_manifest.json"),
            "data_v2_verification": _sha(output / "data_v2_verification.json"),
            "dev_a_rows": _sha(output / "DEV_A/development_rows.jsonl"),
            "dev_a_folds": _sha(output / "DEV_A/fold_assignments.jsonl"),
            "dev_b_rows": _sha(output / "DEV_B/development_rows.jsonl"),
            "dev_b_folds": _sha(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl"),
            "targetfree_test_queries": query_hash,
            "test_partition_provenance": provenance_hash,
        },
        "populations": {
            "DEV_A": {"row_count": len(ids_a), "sorted_id_hash": runner._id_hash(sorted(ids_a))},
            "DEV_B": {"row_count": len(ids_b), "sorted_id_hash": runner._id_hash(sorted(ids_b))},
            "HISTORICAL_TEST": {"row_count": len(ids_test), "sorted_id_hash": runner._id_hash(sorted(ids_test))},
        },
        "test_partition_identity_only": {
            "row_count": len(ids_test),
            "sorted_id_hash": runner._id_hash(sorted(ids_test)),
            "identity_hash": runner._canonical_hash(identity_rows),
            "test_targets_opened": False,
        },
        "checks": {
            "policy_v2_verification_pass": True,
            "dev_a_n_7842": len(ids_a) == 7842,
            "dev_b_n_8819": len(ids_b) == 8819,
            "test_n_1229": len(ids_test) == 1229,
            "devb_is_deva_plus_977": len(ids_b - ids_a) == 977,
            "shared_fold_assignments_preserved": True,
            "zero_listing_cluster_fold_leakage": True,
            "historical_test_target_keys_absent": all(
                not (runner.TARGET_FIELD_ALIASES & set(row)) for row in test_queries
            ),
            "historical_test_area_parity": test_area_parity,
            "test_targets_opened": False,
        },
        "fold_integrity": fold_integrity,
    }
    _write_json(output / "scope_manifest.json", scope_manifest)

    extension = {
        "schema_version": "avm.final-four-model-round-devb-fold-extension.v1",
        "status": "DEV_B_FOLD_MAP_EXTENDED_FROM_PRIOR_WITHOUT_RESHUFFLE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dev_a_rows": len(ids_a),
        "dev_b_rows": len(ids_b),
        "shared_row_fold_parity": True,
        "shared_row_fold_parity_count": len(ids_a),
        "components_merging_dev_a_folds": 0,
        "dev_a_fold_assignments_sha256": _sha(output / "DEV_A/fold_assignments.jsonl"),
        "dev_b_fold_assignments_sha256": _sha(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl"),
        "test_targets_opened": False,
    }
    _write_json(output / "devb_fold_extension_manifest_v1.json", extension)

    # Preserve the exact logical feature contract and the exact 18 comparable
    # slots. The encoded matrix width is recorded separately by the cache code.
    from avm.data.lineage import load_anchor
    from avm.modeling.features.contracts import feature_contract
    import scripts.run_data_v2_donor_profile_block_7023_v2 as profile_builder

    anchor_path = ROOT / "configs/anchors/corrected_t00_20261010.toml"
    donor_contract_path = ROOT / "reports/avm/data_v2/run_20261013/donor_profile_full_block_attempt_001/feature_contract_18_final_v1.json"
    contract = feature_contract(load_anchor(anchor_path, repo_root=ROOT).payload)
    donor_contract = _read_json(donor_contract_path)
    profile_names = tuple(item["name"] for item in donor_contract["profile_slots"])
    if len(contract.logical_order) != 34 or len(profile_names) != 18 or profile_names != tuple(profile_builder.PROFILE_NAMES):
        raise ValueError("DATA_V2_FEATURE_CONTRACT_MISMATCH")
    contract_verification = {
        "schema_version": "avm.data-cleaning-v2-feature-contract-verification.v1",
        "status": "PASS",
        "base_logical_contract_width": 34,
        "base_logical_feature_names": list(contract.logical_order),
        "extended_logical_contract_width": 52,
        "comparable_feature_width": 18,
        "comparable_feature_names": list(profile_names),
        "donor_profile_contract_sha256": _sha(donor_contract_path),
        "anchor_sha256": _sha(anchor_path),
        "reference_hierarchy": "unchanged_from_prior_frozen_round",
        "v6_comparable_semantics": "unchanged_from_prior_frozen_round",
        "preprocessing_contract": "same build_historical_preprocessor / _build_candidate_preprocessor",
        "target_derived_cache_reuse": False,
    }
    _write_json(output / "feature_contract_verification.json", contract_verification)

    # Rebuild target-derived features from scratch for each V2 development pool.
    # These names are kept because the existing encoder consumes them; the V1
    # cache contents are not read or copied.
    feature_a = runner.materialize_features(
        ROOT, output, cache_name="fold_feature_cache_attempt_004", scope_names=("DEV_A",)
    )
    feature_b = runner.materialize_features(
        ROOT, output, cache_name="fold_feature_cache_devb_shared_v1", scope_names=("DEV_B",)
    )
    old_search = _read_json(ROOT / OLD_ROOT / "search_config_manifest_v1.json")
    search = deepcopy(old_search)
    search.update(
        {
            "schema_version": "avm.final-four-model-round-search-config.v1",
            "status": "BOUNDED_SEARCH_FROZEN_BEFORE_CV",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "scope_manifest_sha256": _sha(output / "scope_manifest.json"),
            "devb_fold_extension_manifest_sha256": _sha(output / "devb_fold_extension_manifest_v1.json"),
            "dev_a_feature_cache_manifest_sha256": _sha(output / "fold_feature_cache_attempt_004/feature_cache_manifest.json"),
            "dev_b_feature_cache_manifest_sha256": _sha(output / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json"),
            "populations": {"DEV_A": len(ids_a), "DEV_B": len(ids_b)},
            "inherited_search_grid_manifest_sha256": _sha(ROOT / OLD_ROOT / "search_config_manifest_v1.json"),
            "inherited_search_grid_sha256": _canonical_hash(old_search["search_grid"]),
            "estimator_fit_count_planned": 240,
            "estimator_fit_count_at_freeze": 0,
            "test_targets_opened": False,
        }
    )
    _write_json(output / "search_config_manifest_v1.json", search)
    encoded = runner.materialize_encoded_cv_cache(ROOT, output)
    if encoded.get("test_rows_or_labels_read") is not False:
        raise ValueError("encoded_v2_cache_touched_test_labels")
    result = {
        "status": "V2_PREPARED_FOR_GROUPED_CV_NO_FIT",
        "DATA_V2_VERIFICATION": data_verification["DATA_V2_VERIFICATION"],
        "counts": EXPECTED,
        "test_area_parity": test_area_parity,
        "feature_contract_verification_sha256": _sha(output / "feature_contract_verification.json"),
        "dev_a_feature_cache_sha256": _sha(output / "fold_feature_cache_attempt_004/feature_cache_manifest.json"),
        "dev_b_feature_cache_sha256": _sha(output / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json"),
        "encoded_cache_sha256": _sha(output / "encoded_cv_cache_v1/encoded_cv_cache_manifest.json"),
        "search_grid_sha256": _sha(output / "search_config_manifest_v1.json"),
        "candidate_count": 48,
        "fit_count_planned": 240,
        "target_derived_cache_reused": False,
    }
    _write_json(output / "v2_preflight_ready.json", result)
    return result


def _candidate_rank(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    metrics = candidate["pooled_oof_metrics"]
    return (
        float(metrics["mape_fraction"]),
        float(metrics["p95_ape_fraction"]),
        float(metrics["mdape_fraction"]),
        abs(float(metrics["signed_percentage_bias"])),
        -float(metrics["within_20_fraction"]),
        int(candidate["feature_width"]),
        str(candidate["population"]),
        str(candidate["config_id"]),
    )


def _freeze_v2_selected_configs(output: Path, runner) -> dict[str, Any]:
    summary_path = output / "grouped_cv_candidate_summary_v1.json"
    config_path = output / "search_config_manifest_v1.json"
    scope_path = output / "scope_manifest.json"
    extension_path = output / "devb_fold_extension_manifest_v1.json"
    summary, search, scope = _read_json(summary_path), _read_json(config_path), _read_json(scope_path)
    extension = _read_json(extension_path)
    if summary.get("status") != "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED":
        raise ValueError("V2_GROUPED_CV_NOT_COMPLETE")
    candidates = summary.get("candidates", [])
    if len(candidates) != 48 or summary.get("total_estimator_fits") != 240:
        raise ValueError("V2_CANDIDATE_OR_FIT_COUNT_MISMATCH")
    if search.get("status") != "BOUNDED_SEARCH_FROZEN_BEFORE_CV" or search.get("test_targets_opened") is not False:
        raise ValueError("V2_SEARCH_GRID_NOT_FROZEN_BEFORE_CV")
    if scope["scope"]["DEV_A"]["total"] != 7842 or scope["scope"]["DEV_B"]["total"] != 8819:
        raise ValueError("V2_SCOPE_COUNT_MISMATCH")
    if extension.get("shared_row_fold_parity") is not True or extension.get("shared_row_fold_parity_count") != 7842:
        raise ValueError("V2_SHARED_FOLD_PARITY_NOT_PASS")

    rows_by_scope = {
        name: runner.read_jsonl(output / name / "development_rows.jsonl")
        for name in ("DEV_A", "DEV_B")
    }
    fold_rows_by_scope = {
        "DEV_A": runner.read_jsonl(output / "DEV_A/fold_assignments.jsonl"),
        "DEV_B": runner.read_jsonl(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl"),
    }
    fold_maps = {
        name: {str(row["observation_id"]): int(row["fold_id"]) for row in records}
        for name, records in fold_rows_by_scope.items()
    }
    scope_ids = {name: {str(row["observation_id"]) for row in records} for name, records in rows_by_scope.items()}
    for name in ("DEV_A", "DEV_B"):
        if len(rows_by_scope[name]) != EXPECTED[name]:
            raise ValueError(f"V2_ROWS_COUNT_MISMATCH:{name}")
        runner._verify_fold_isolation(rows_by_scope[name], fold_maps[name])
    shared_ids = scope_ids["DEV_A"] & scope_ids["DEV_B"]
    if shared_ids != scope_ids["DEV_A"] or any(
        fold_maps["DEV_A"][oid] != fold_maps["DEV_B"][oid] for oid in shared_ids
    ):
        raise ValueError("V2_SHARED_ID_FOLD_PARITY_FAIL")

    for candidate in candidates:
        prediction_path = output / candidate["oof_predictions_path"]
        if _sha(prediction_path) != candidate["oof_predictions_sha256"]:
            raise ValueError(f"V2_OOF_PREDICTION_HASH_MISMATCH:{prediction_path.name}")
        predictions = runner.read_jsonl(prediction_path)
        population = str(candidate["population"])
        ids = [str(row["observation_id"]) for row in predictions]
        if len(ids) != len(scope_ids[population]) or set(ids) != scope_ids[population]:
            raise ValueError(f"V2_OOF_ID_COVERAGE_MISMATCH:{prediction_path.name}")
        if any(int(row["fold_id"]) != fold_maps[population][str(row["observation_id"])] for row in predictions):
            raise ValueError(f"V2_OOF_FOLD_ASSIGNMENT_MISMATCH:{prediction_path.name}")
        recomputed = runner._metrics(
            np.asarray([float(row["target_vnd"]) for row in predictions]),
            np.asarray([float(row["prediction_vnd"]) for row in predictions]),
        )
        for key, expected in candidate["pooled_oof_metrics"].items():
            if not math.isclose(float(recomputed[key]), float(expected), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"V2_OOF_METRIC_RECOMPUTATION_MISMATCH:{prediction_path.name}:{key}")

    if {str(row["model_family"]) for row in candidates} != set(FAMILIES):
        raise ValueError("V2_MODEL_FAMILY_COVERAGE_MISMATCH")
    family_winners = {}
    for family in FAMILIES:
        family_candidates = [row for row in candidates if row["model_family"] == family]
        if len(family_candidates) != 12:
            raise ValueError(f"V2_CANDIDATE_GRID_CARDINALITY:{family}:{len(family_candidates)}")
        winner = min(family_candidates, key=_candidate_rank)
        family_winners[family] = {
            key: winner[key]
            for key in (
                "population", "feature_width", "config_id", "params", "pooled_oof_metrics",
                "mean_fold_mape_fraction", "std_fold_mape_fraction", "fold_metrics",
                "oof_predictions_path", "oof_predictions_sha256", "candidate_runtime_seconds",
            )
        }
    primary = min(candidates, key=_candidate_rank)
    family_winner = family_winners[str(primary["model_family"])]
    if any(family_winner[key] != primary[key] for key in ("population", "feature_width", "config_id")):
        raise ValueError("V2_PRIMARY_NOT_FAMILY_WINNER")
    frozen = {
        "schema_version": "avm.final-four-model-round-selected-configs.v1",
        "status": "FOUR_FINAL_CONFIGS_FROZEN_BEFORE_TEST",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "policy_hash": POLICY_HASH,
        "scope_manifest_sha256": _sha(scope_path),
        "search_config_manifest_sha256": _sha(config_path),
        "grouped_cv_summary_sha256": _sha(summary_path),
        "devb_fold_extension_manifest_sha256": _sha(extension_path),
        "shared_row_fold_parity_count": len(shared_ids),
        "cv_oof_files_verified": len(candidates),
        "estimator_fits_verified": summary["total_estimator_fits"],
        "selection_rule": search["cv_design"]["primary_selection_metric"],
        "tie_breakers": search["cv_design"]["tie_breakers"],
        "selected_models": family_winners,
        "primary_model": {
            "population": primary["population"],
            "feature_width": primary["feature_width"],
            "model_family": primary["model_family"],
            "config_id": primary["config_id"],
            "params": primary["params"],
            "pooled_oof_metrics": primary["pooled_oof_metrics"],
            "oof_predictions_path": primary["oof_predictions_path"],
            "oof_predictions_sha256": primary["oof_predictions_sha256"],
        },
        "primary_selected_by": "minimum pooled OOF MAPE among all 48 candidates, followed by frozen tie-breakers",
        "test_labels_opened": False,
    }
    path = output / "selected_final_configs_frozen_v1.json"
    _write_json(path, frozen)
    return {**frozen, "frozen_manifest_sha256": _sha(path)}


def _write_pretest_freeze(output: Path, frozen_configs: dict[str, Any], runner) -> dict[str, Any]:
    model_manifest_path = output / "full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json"
    model_manifest = _read_json(model_manifest_path)
    if model_manifest.get("test_labels_opened") is not False or not model_manifest.get("saved_pipeline_replay_all_exact"):
        raise ValueError("V2_PRETEST_MODEL_FREEZE_NOT_VALID")
    prediction_path = output / model_manifest["test_predictions_path"]
    if _sha(prediction_path) != model_manifest["test_predictions_sha256"]:
        raise ValueError("V2_PRETEST_TARGETFREE_PREDICTION_HASH_MISMATCH")
    primary = frozen_configs["primary_model"]
    doc_path = output / "PRETEST_V2_FREEZE.md"
    with doc_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "# PRETEST V2 FREEZE\n\n"
            "HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION = YES\n\n"
            "Test labels were not opened for V2 model selection or full fit. "
            "The four family configurations and the primary candidate were selected from OOF only.\n\n"
            f"POLICY_HASH = `{POLICY_HASH}`\n\n"
            f"DEV_A_N = {EXPECTED['DEV_A']}\n\n"
            f"DEV_B_N = {EXPECTED['DEV_B']}\n\n"
            f"HISTORICAL_TEST_N = {EXPECTED['HISTORICAL_TEST']}\n\n"
            "## Primary model\n\n"
            f"- Cohort: {primary['population']}\n"
            f"- Logical feature contract: {primary['feature_width']}\n"
            f"- Family: {primary['model_family']}\n"
            f"- Config: {primary['config_id']}\n"
            f"- OOF MAPE: {primary['pooled_oof_metrics']['mape_fraction']:.12g}\n\n"
            "## Frozen family configurations\n\n"
        )
        for family in FAMILIES:
            item = frozen_configs["selected_models"][family]
            stream.write(
                f"- {family}: {item['population']} / logical {item['feature_width']} / "
                f"{item['config_id']}\n"
            )
        stream.write(
            "\nFold assignments, donor/reference features, comparable features, preprocessing, "
            "model artifacts and target-free predictions are pinned in `pretest_v2_manifest.json`.\n"
        )
    tracked_paths = [
        output / "data_v2_manifest.json",
        output / "data_v2_verification.json",
        output / "scope_manifest.json",
        output / "devb_fold_extension_manifest_v1.json",
        output / "feature_contract_verification.json",
        output / "search_config_manifest_v1.json",
        output / "selected_final_configs_frozen_v1.json",
        output / "grouped_cv_candidate_summary_v1.json",
        output / "encoded_cv_cache_v1/encoded_cv_cache_manifest.json",
        output / "fold_feature_cache_attempt_004/feature_cache_manifest.json",
        output / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json",
        model_manifest_path,
        prediction_path,
        output / "HISTORICAL_TEST/query_packet_manifest.json",
        output / "HISTORICAL_TEST/targetfree_inference_rows.jsonl",
    ]
    artifacts = {str(path.relative_to(output)).replace("\\", "/"): _sha(path) for path in tracked_paths}
    for key, item in model_manifest["selected_models"].items():
        model_path = output / item["pipeline_path"]
        artifacts[str(model_path.relative_to(output)).replace("\\", "/")] = _sha(model_path)
    artifacts["PRETEST_V2_FREEZE.md"] = _sha(doc_path)
    manifest = {
        "schema_version": "avm.data-cleaning-v2-pretest-freeze.v1",
        "status": "PRETEST_V2_FROZEN_TEST_LABELS_NOT_OPENED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "policy_hash": POLICY_HASH,
        "HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION": "YES",
        "primary_model": primary,
        "selected_family_models": frozen_configs["selected_models"],
        "primary_selection_metric": "pooled OOF MAPE over 48 candidates",
        "test_labels_opened": False,
        "saved_pipeline_replay_all_exact": model_manifest["saved_pipeline_replay_all_exact"],
        "feature_contract_verification_sha256": _sha(output / "feature_contract_verification.json"),
        "fold_feature_cache_manifest_sha256": {
            "DEV_A": _sha(output / "fold_feature_cache_attempt_004/feature_cache_manifest.json"),
            "DEV_B": _sha(output / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json"),
        },
        "encoded_cv_cache_manifest_sha256": _sha(output / "encoded_cv_cache_v1/encoded_cv_cache_manifest.json"),
        "selected_config_manifest_sha256": _sha(output / "selected_final_configs_frozen_v1.json"),
        "pretest_model_manifest_sha256": _sha(model_manifest_path),
        "targetfree_test_predictions_sha256": _sha(prediction_path),
        "artifacts": artifacts,
    }
    manifest["freeze_document_sha256"] = _sha(doc_path)
    manifest_path = output / "pretest_v2_manifest.json"
    _write_json(manifest_path, manifest)
    manifest["manifest_sha256"] = _sha(manifest_path)
    return manifest


def prepare_phase(output: Path) -> dict[str, Any]:
    runner = _load_runner()
    return _prepare_v2_context(output, runner)


def _cv_candidate_specs(search: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs = []
    for population in ("DEV_A", "DEV_B"):
        for width in (34, 52):
            for family, family_configs in search["search_grid"].items():
                for config in family_configs:
                    specs.append({
                        "population": population,
                        "feature_width": width,
                        "model_family": family,
                        "config": config,
                        "candidate_key": f"{population}__{width}__{family}__{config['config_id']}",
                    })
    if len(specs) != 48 or len({item["candidate_key"] for item in specs}) != 48:
        raise ValueError("V2_FROZEN_CANDIDATE_GRID_CARDINALITY_MISMATCH")
    return specs


def _summarize_saved_cv_candidate(
    output: Path,
    runner,
    spec: Mapping[str, Any],
    rows_by_scope: Mapping[str, list[dict[str, Any]]],
    fold_by_id_by_scope: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    population = str(spec["population"])
    width = int(spec["feature_width"])
    family = str(spec["model_family"])
    config = spec["config"]
    candidate_key = str(spec["candidate_key"])
    prediction_path = output / "cv_predictions_v1" / f"{candidate_key}.jsonl"
    predictions = runner.read_jsonl(prediction_path)
    expected_rows = {str(row["observation_id"]): row for row in rows_by_scope[population]}
    fold_map = fold_by_id_by_scope[population]
    seen_ids: set[str] = set()
    fold_rows: dict[int, list[dict[str, Any]]] = {fold_id: [] for fold_id in range(5)}
    for record in predictions:
        oid = str(record.get("observation_id", ""))
        if oid not in expected_rows or oid in seen_ids:
            raise ValueError(f"V2_CV_RESUME_UNKNOWN_OR_DUPLICATE_ID:{candidate_key}:{oid}")
        seen_ids.add(oid)
        row = expected_rows[oid]
        expected_fields = {
            "population": population,
            "feature_width": width,
            "model_family": family,
            "config_id": str(config["config_id"]),
            "fold_id": fold_map[oid],
            "source_listing_id": str(row["source_listing_id"]),
            "property_cluster_id": str(row["property_cluster_id"]),
            "origin_group": str(row["origin_group"]),
        }
        for field, expected in expected_fields.items():
            if record.get(field) != expected:
                raise ValueError(f"V2_CV_RESUME_RECORD_MISMATCH:{candidate_key}:{oid}:{field}")
        target = float(row["asking_price_vnd"])
        prediction = float(record["prediction_vnd"])
        if float(record["target_vnd"]) != target or not math.isfinite(prediction) or prediction <= 0:
            raise ValueError(f"V2_CV_RESUME_TARGET_OR_PREDICTION_INVALID:{candidate_key}:{oid}")
        fold_rows[int(record["fold_id"])].append(record)
    if seen_ids != set(expected_rows):
        raise ValueError(f"V2_CV_RESUME_ID_COVERAGE_MISMATCH:{candidate_key}")

    pooled_metrics = runner._metrics(
        np.asarray([float(row["target_vnd"]) for row in predictions], dtype=float),
        np.asarray([float(row["prediction_vnd"]) for row in predictions], dtype=float),
    )
    fold_metrics: dict[str, Any] = {}
    fold_mape = []
    for fold_id, fold_records in fold_rows.items():
        if not fold_records:
            raise ValueError(f"V2_CV_RESUME_EMPTY_FOLD:{candidate_key}:{fold_id}")
        metrics = runner._metrics(
            np.asarray([float(row["target_vnd"]) for row in fold_records], dtype=float),
            np.asarray([float(row["prediction_vnd"]) for row in fold_records], dtype=float),
        )
        fold_mape.append(float(metrics["mape_fraction"]))
        fold_metrics[str(fold_id)] = {
            "n": len(fold_records),
            "metrics": metrics,
            # Historical fold fit timings were not captured in the prediction artifact.
            "fit_runtime_seconds": None,
        }
    return {
        "population": population,
        "population_rows": len(expected_rows),
        "feature_width": width,
        "model_family": family,
        "config_id": str(config["config_id"]),
        "params": config["params"],
        "pooled_oof_metrics": pooled_metrics,
        "mean_fold_mape_fraction": float(np.mean(fold_mape)),
        "std_fold_mape_fraction": float(np.std(fold_mape, ddof=0)),
        "fold_metrics": fold_metrics,
        "oof_rows": len(predictions),
        "oof_predictions_path": str(prediction_path.relative_to(output)),
        "oof_predictions_sha256": _sha(prediction_path),
        # This value is not needed for selection and cannot be reconstructed from OOF rows.
        "candidate_runtime_seconds": None,
    }


def _resume_grouped_cv(output: Path, runner, *, execute: bool) -> dict[str, Any]:
    """Verify durable OOF checkpoints and optionally continue the frozen grid in order."""
    config_path = output / "search_config_manifest_v1.json"
    config_manifest = _read_json(config_path)
    encoded_root = output / "encoded_cv_cache_v1"
    encoded_manifest_path = encoded_root / "encoded_cv_cache_manifest.json"
    encoded_manifest = _read_json(encoded_manifest_path)
    if encoded_manifest.get("status") != "ENCODED_FOLD_MATRICES_READY_FOR_CV":
        raise ValueError("encoded_cv_cache_not_frozen")
    if encoded_manifest.get("search_config_manifest_sha256") != _sha(config_path):
        raise ValueError("encoded_cache_config_pin_mismatch")

    specs = _cv_candidate_specs(config_manifest)
    prediction_root = output / "cv_predictions_v1"
    summary_path = output / "grouped_cv_candidate_summary_v1.json"
    if summary_path.is_file():
        completed = _read_json(summary_path)
        if (
            completed.get("status") != "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED"
            or len(completed.get("candidates", [])) != 48
            or completed.get("total_estimator_fits") != 240
            or completed.get("search_config_manifest_sha256") != _sha(config_path)
            or completed.get("encoded_cv_cache_manifest_sha256") != _sha(encoded_manifest_path)
            or completed.get("test_labels_opened") is not False
        ):
            raise ValueError("V2_EXISTING_CV_SUMMARY_INVALID")
        return completed

    existing_names = set()
    if prediction_root.exists():
        existing_names = {path.name for path in prediction_root.glob("*.jsonl")}
        unexpected = {path.name for path in prediction_root.iterdir() if path.is_file() and path.suffix != ".jsonl"}
        if unexpected:
            raise ValueError(f"V2_CV_RESUME_UNEXPECTED_FILES:{sorted(unexpected)}")
    expected_names = [f"{spec['candidate_key']}.jsonl" for spec in specs]
    expected_prefix = set(expected_names[: len(existing_names)])
    if existing_names != expected_prefix:
        raise ValueError("V2_CV_RESUME_CANDIDATES_NOT_CONTIGUOUS_PREFIX")
    if len(existing_names) == 48:
        raise ValueError("V2_CV_RESUME_SUMMARY_MISSING_AFTER_ALL_CANDIDATES")

    rows_by_scope = {
        scope: runner.read_jsonl(output / scope / "development_rows.jsonl")
        for scope in ("DEV_A", "DEV_B")
    }
    fold_by_id_by_scope = {
        "DEV_A": {str(row["observation_id"]): int(row["fold_id"]) for row in runner.read_jsonl(output / "DEV_A/fold_assignments.jsonl")},
        "DEV_B": {str(row["observation_id"]): int(row["fold_id"]) for row in runner.read_jsonl(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl")},
    }
    summaries = [
        _summarize_saved_cv_candidate(output, runner, spec, rows_by_scope, fold_by_id_by_scope)
        for spec in specs[: len(existing_names)]
    ]
    progress_path = output / "cv_progress_v1.json"
    if summaries:
        progress = _read_json(progress_path)
        last = summaries[-1]
        if (
            progress.get("completed_candidates") != len(summaries)
            or progress.get("total_candidates") != 48
            or progress.get("completed_estimator_fits") != len(summaries) * 5
            or progress.get("total_estimator_fits") != 240
            or progress.get("last_candidate") != specs[len(summaries) - 1]["candidate_key"]
            or not math.isclose(
                float(progress.get("last_candidate_mape_fraction", float("nan"))),
                float(last["pooled_oof_metrics"]["mape_fraction"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("V2_CV_RESUME_PROGRESS_CHECKPOINT_MISMATCH")
    elif progress_path.exists():
        raise ValueError("V2_CV_RESUME_PROGRESS_WITHOUT_CANDIDATES")

    next_index = len(summaries)
    if not execute:
        return {
            "status": "V2_CV_RESUME_AUDIT_PASS",
            "completed_candidates": next_index,
            "total_candidates": len(specs),
            "completed_estimator_fits": next_index * 5,
            "total_estimator_fits": 240,
            "next_candidate": specs[next_index]["candidate_key"] if next_index < len(specs) else None,
            "test_labels_opened": False,
        }

    if not prediction_root.exists():
        prediction_root.mkdir()
    started = perf_counter()
    fit_count = next_index * 5
    origin_by_id = {
        scope: {str(row["observation_id"]): str(row["origin_group"]) for row in rows}
        for scope, rows in rows_by_scope.items()
    }
    row_by_id = {
        scope: {str(row["observation_id"]): row for row in rows}
        for scope, rows in rows_by_scope.items()
    }
    for spec in specs[next_index:]:
        population = str(spec["population"])
        width = int(spec["feature_width"])
        family = str(spec["model_family"])
        candidate = spec["config"]
        candidate_key = str(spec["candidate_key"])
        candidate_started = perf_counter()
        prediction_rows = []
        fold_metrics = {}
        for fold_id in range(5):
            fold_dir = encoded_root / population / f"fold_{fold_id}"
            with np.load(fold_dir / f"encoded_{width}.npz", allow_pickle=False) as data:
                fit_ids = [str(value) for value in data["fit_observation_ids"].tolist()]
                query_ids = [str(value) for value in data["query_observation_ids"].tolist()]
                x_fit = data["fit_encoded"]
                x_query = data["query_encoded"]
            fold_map = fold_by_id_by_scope[population]
            if any(fold_map[oid] == fold_id for oid in fit_ids) or any(fold_map[oid] != fold_id for oid in query_ids):
                raise ValueError(f"oof_fold_assignment_matrix_mismatch:{population}:{fold_id}")
            fit_rows = [row_by_id[population][oid] for oid in fit_ids]
            query_rows = [row_by_id[population][oid] for oid in query_ids]
            y_fit = np.log(runner.positive_target(fit_rows))
            y_true = runner.positive_target(query_rows)
            estimator = runner._build_estimator(family, candidate, seed=42 + fold_id)
            fit_started = perf_counter()
            estimator.fit(x_fit, y_fit)
            fit_seconds = perf_counter() - fit_started
            with np.errstate(over="ignore", invalid="ignore"):
                prediction = np.exp(np.asarray(estimator.predict(x_query), dtype=float))
            if not np.isfinite(prediction).all() or (prediction <= 0).any():
                raise ValueError(f"nonfinite_prediction:{population}:{width}:{family}:{candidate['config_id']}:{fold_id}")
            fit_count += 1
            fold_metrics[str(fold_id)] = {
                "n": len(query_ids),
                "metrics": runner._metrics(y_true, prediction),
                "fit_runtime_seconds": fit_seconds,
            }
            for oid, truth, predicted in zip(query_ids, y_true, prediction, strict=True):
                row = row_by_id[population][oid]
                prediction_rows.append({
                    "population": population,
                    "feature_width": width,
                    "model_family": family,
                    "config_id": candidate["config_id"],
                    "fold_id": fold_id,
                    "observation_id": oid,
                    "source_listing_id": str(row["source_listing_id"]),
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "origin_group": origin_by_id[population][oid],
                    "target_vnd": float(truth),
                    "prediction_vnd": float(predicted),
                })
        expected_ids = set(row_by_id[population])
        observed_ids = [row["observation_id"] for row in prediction_rows]
        if len(observed_ids) != len(expected_ids) or set(observed_ids) != expected_ids:
            raise ValueError(f"oof_prediction_coverage_mismatch:{population}:{width}:{family}:{candidate['config_id']}")
        pooled_metrics = runner._metrics(
            np.asarray([row["target_vnd"] for row in prediction_rows], dtype=float),
            np.asarray([row["prediction_vnd"] for row in prediction_rows], dtype=float),
        )
        fold_mape = np.asarray([fold_metrics[str(index)]["metrics"]["mape_fraction"] for index in range(5)], dtype=float)
        prediction_path = prediction_root / f"{candidate_key}.jsonl"
        runner._write_jsonl(prediction_path, prediction_rows)
        candidate_summary = {
            "population": population,
            "population_rows": len(expected_ids),
            "feature_width": width,
            "model_family": family,
            "config_id": candidate["config_id"],
            "params": candidate["params"],
            "pooled_oof_metrics": pooled_metrics,
            "mean_fold_mape_fraction": float(fold_mape.mean()),
            "std_fold_mape_fraction": float(fold_mape.std(ddof=0)),
            "fold_metrics": fold_metrics,
            "oof_rows": len(prediction_rows),
            "oof_predictions_path": str(prediction_path.relative_to(output)),
            "oof_predictions_sha256": _sha(prediction_path),
            "candidate_runtime_seconds": perf_counter() - candidate_started,
        }
        summaries.append(candidate_summary)
        progress = {
            "completed_candidates": len(summaries),
            "total_candidates": 48,
            "completed_estimator_fits": fit_count,
            "total_estimator_fits": 240,
            "last_candidate": candidate_key,
            "last_candidate_mape_fraction": pooled_metrics["mape_fraction"],
            "elapsed_seconds": perf_counter() - started,
        }
        runner._write_json(output / "cv_progress_v1.json", progress)
        print(json.dumps(progress), flush=True)

    if summary_path.exists():
        raise FileExistsError("V2_CV_SUMMARY_APPEND_ONLY")
    runner._write_json(summary_path, {
        "schema_version": "avm.final-four-model-round-grouped-cv-summary.v1",
        "status": "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "search_config_manifest_sha256": _sha(config_path),
        "encoded_cv_cache_manifest_sha256": _sha(encoded_manifest_path),
        "total_estimator_fits": fit_count,
        "expected_estimator_fits": 240,
        "candidates": summaries,
        "runtime_seconds": perf_counter() - started,
        "test_labels_opened": False,
    })
    return _read_json(summary_path)


def audit_resume_phase(output: Path) -> dict[str, Any]:
    runner = _load_runner()
    _verify_data_freeze(output)
    ready = _read_json(output / "v2_preflight_ready.json")
    if ready.get("status") != "V2_PREPARED_FOR_GROUPED_CV_NO_FIT" or ready.get("target_derived_cache_reused") is not False:
        raise ValueError("V2_PREPARE_PHASE_NOT_PASS")
    if _sha(output / "search_config_manifest_v1.json") != ready.get("search_grid_sha256"):
        raise ValueError("V2_SEARCH_CONFIG_CHANGED_AFTER_PREPARE")
    return _resume_grouped_cv(output, runner, execute=False)


def fit_phase(output: Path) -> dict[str, Any]:
    runner = _load_runner()
    _verify_data_freeze(output)
    ready = _read_json(output / "v2_preflight_ready.json")
    if ready.get("status") != "V2_PREPARED_FOR_GROUPED_CV_NO_FIT" or ready.get("target_derived_cache_reused") is not False:
        raise ValueError("V2_PREPARE_PHASE_NOT_PASS")
    if _sha(output / "search_config_manifest_v1.json") != ready.get("search_grid_sha256"):
        raise ValueError("V2_SEARCH_CONFIG_CHANGED_AFTER_PREPARE")
    cv = _resume_grouped_cv(output, runner, execute=True)
    if cv.get("total_estimator_fits") != 240 or len(cv.get("candidates", [])) != 48:
        raise ValueError("V2_CV_FIT_OR_CANDIDATE_COUNT_MISMATCH")
    frozen = _freeze_v2_selected_configs(output, runner)
    runner.EXPECTED = {**runner.EXPECTED, "test": EXPECTED["HISTORICAL_TEST"]}
    runner.HELDOUT_ROOT = V2_ROOT / "HISTORICAL_TEST"
    pretest_models = runner.fit_final_models_and_freeze_test_predictions(ROOT, output)
    if pretest_models.get("test_labels_opened") is not False:
        raise ValueError("V2_TEST_LABELS_OPENED_BEFORE_PRETEST_FREEZE")
    pretest_manifest = _write_pretest_freeze(output, frozen, runner)
    return {
        "status": "PRETEST_V2_FREEZE_PASS_TEST_LABELS_NOT_OPENED",
        "candidate_count": len(cv["candidates"]),
        "estimator_fit_count": cv["total_estimator_fits"],
        "primary_model": frozen["primary_model"],
        "pretest_manifest_sha256": _sha(output / "pretest_v2_manifest.json"),
        "pretest_document_sha256": pretest_manifest["freeze_document_sha256"],
        "test_labels_opened": False,
    }


def score_phase(output: Path) -> dict[str, Any]:
    runner = _load_runner()
    pretest_manifest_path = output / "pretest_v2_manifest.json"
    pretest_doc_path = output / "PRETEST_V2_FREEZE.md"
    pretest = _read_json(pretest_manifest_path)
    if pretest.get("status") != "PRETEST_V2_FROZEN_TEST_LABELS_NOT_OPENED" or pretest.get("test_labels_opened") is not False:
        raise ValueError("V2_TEST_SCORE_BEFORE_PRETEST_FREEZE")
    if _sha(pretest_doc_path) != pretest.get("freeze_document_sha256"):
        raise ValueError("V2_PRETEST_DOCUMENT_HASH_MISMATCH")
    for relative, expected in pretest["artifacts"].items():
        path = output / relative
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"V2_PRETEST_ARTIFACT_HASH_MISMATCH:{relative}")
    runner.EXPECTED = {**runner.EXPECTED, "test": EXPECTED["HISTORICAL_TEST"]}
    runner.HELDOUT_ROOT = V2_ROOT / "HISTORICAL_TEST"
    result = runner.score_frozen_test_once(ROOT, output)
    scored_path = output / result["scored_predictions_path"]
    predictions = runner.read_jsonl(scored_path)
    if len(predictions) != 4 * EXPECTED["HISTORICAL_TEST"]:
        raise ValueError("V2_TEST_SCORING_ROW_COUNT_MISMATCH")

    # The target is read only after the PRETEST artifacts and manifest passed.
    policy_by_id = _policy_rows_by_id()
    targets_by_id: dict[str, float] = {}
    for row in predictions:
        oid = str(row["observation_id"])
        target = float(row["target_vnd"])
        if oid in targets_by_id and targets_by_id[oid] != target:
            raise ValueError(f"V2_TEST_TARGET_DIFFERS_ACROSS_FAMILIES:{oid}")
        targets_by_id[oid] = target
        policy_target = float(policy_by_id[oid]["asking_price_vnd"])
        if not math.isclose(target, policy_target, rel_tol=0.0, abs_tol=1e-7):
            raise ValueError(f"V2_TEST_TARGET_DIFFERS_FROM_FROZEN_POLICY:{oid}")
    if len(targets_by_id) != EXPECTED["HISTORICAL_TEST"]:
        raise ValueError("V2_TEST_TARGET_ID_COUNT_MISMATCH")

    cv = _read_json(output / "grouped_cv_candidate_summary_v1.json")
    selected = _read_json(output / "selected_final_configs_frozen_v1.json")
    old_results = _read_json(ROOT / OLD_ROOT / "final_4model_results_v1.json")
    family_rows = []
    for family in FAMILIES:
        item = selected["selected_models"][family]
        oof = item["pooled_oof_metrics"]
        test = result["metrics"][family]
        family_rows.append(
            {
                "model_family": family,
                "population": item["population"],
                "development_rows": EXPECTED[item["population"]],
                "logical_feature_width": item["feature_width"],
                "config_id": item["config_id"],
                "OOF_MAPE": oof["mape_fraction"],
                "OOF_MDAPE": oof["mdape_fraction"],
                "OOF_MAE": oof["mae_vnd"],
                "OOF_RMSE": oof["rmse_vnd"],
                "OOF_P90": oof["p90_ape_fraction"],
                "OOF_P95": oof["p95_ape_fraction"],
                "OOF_BIAS": oof["signed_percentage_bias"],
                "OOF_WITHIN20": oof["within_20_fraction"],
                "OOF_R2": oof.get("r2"),
                "TEST_MAPE": test["mape_fraction"],
                "TEST_MDAPE": test["mdape_fraction"],
                "TEST_MAE": test["mae_vnd"],
                "TEST_RMSE": test["rmse_vnd"],
                "TEST_P90": test["p90_ape_fraction"],
                "TEST_P95": test["p95_ape_fraction"],
                "TEST_BIAS": test["signed_percentage_bias"],
                "TEST_WITHIN20": test["within_20_fraction"],
                "TEST_R2": test.get("r2"),
            }
        )
    _write_csv(
        output / "final_4model_table_v2.csv",
        family_rows,
        list(family_rows[0].keys()),
    )
    primary = selected["primary_model"]
    primary_family_row = next(row for row in family_rows if row["model_family"] == primary["model_family"])
    result_v2 = {
        "schema_version": "avm.data-cleaning-v2-final-four-model-results.v1",
        "status": "DATA_V2_FINAL_ROUND_COMPLETE_HISTORICAL_TEST_EXPOSED_NO_TUNING",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "POLICY_HASH": POLICY_HASH,
        "DATA_V2_VERIFICATION": "PASS",
        "HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION": "YES",
        "DEV_A_N": EXPECTED["DEV_A"],
        "DEV_B_N": EXPECTED["DEV_B"],
        "HISTORICAL_TEST_N": EXPECTED["HISTORICAL_TEST"],
        "grouped_cv_candidates": len(cv["candidates"]),
        "grouped_cv_estimator_fits": cv["total_estimator_fits"],
        "primary_model": primary,
        "primary_metrics": {
            "OOF": primary["pooled_oof_metrics"],
            "HISTORICAL_EXPOSED_TEST": {
                "mape_fraction": primary_family_row["TEST_MAPE"],
                "mdape_fraction": primary_family_row["TEST_MDAPE"],
                "mae_vnd": primary_family_row["TEST_MAE"],
                "rmse_vnd": primary_family_row["TEST_RMSE"],
                "p90_ape_fraction": primary_family_row["TEST_P90"],
                "p95_ape_fraction": primary_family_row["TEST_P95"],
                "signed_percentage_bias": primary_family_row["TEST_BIAS"],
                "within_20_fraction": primary_family_row["TEST_WITHIN20"],
                "r2": primary_family_row["TEST_R2"],
            },
        },
        "family_winners": family_rows,
        "test_score_manifest_sha256": _sha(output / "test_scoring_once_manifest_v1.json"),
        "pretest_freeze_manifest_sha256": _sha(pretest_manifest_path),
        "prior_v1_results_sha256": _sha(ROOT / OLD_ROOT / "final_4model_results_v1.json"),
        "post_test_tuning": False,
    }
    _write_json(output / "final_4model_results_v2.json", result_v2)
    return result_v2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "score", "resume-audit"))
    parser.add_argument("--output", type=Path, default=V2_ROOT)
    args = parser.parse_args()
    output = args.output.resolve() if args.output.is_absolute() else (ROOT / args.output).resolve()
    if ROOT not in output.parents:
        raise ValueError("output_must_be_inside_repository")
    if args.phase == "prepare":
        result = prepare_phase(output)
    elif args.phase == "fit":
        result = fit_phase(output)
    elif args.phase == "resume-audit":
        result = audit_resume_phase(output)
    else:
        result = score_phase(output)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
