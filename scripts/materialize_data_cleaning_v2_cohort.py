"""Materialize and freeze the approved Data Cleaning V2 cohort.

This script consumes only the frozen policy action sets. It never changes rules,
thresholds, targets, areas, or fold assignments. Modeling must remain a separate
phase and must refuse to start unless data_v2_verification.json is PASS.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = Path("reports/avm/data_cleaning_v2_design_20261014/final_policy")
POLICY_HASH = "9593b97ddf9acec1e8e6778510e1f602aa579d95f7ab36e08c1fd465805b99ab"
OLD_ROUND = Path("reports/avm/data_v2/run_20261013/final_4model_round_attempt_001")
OLD_T00 = Path("reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1")
OLD_EXTENDED = Path("reports/avm/data_v2/run_20261012/extracted_cleanup_t00_attempt_003")
HELDOUT = Path("reports/avm/data_v2/run_20261013/heldout_query_packet_7023_v1")
MODEL_DATASET = Path(
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
)
DEFAULT_OUTPUT = Path(
    "reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001"
)

MODEL_SCOPES = {"DEV_A", "NEW_CLEAN_DEV_B_ONLY", "HISTORICAL_TEST"}
TARGET_FIELD_ALIASES = {
    "asking_price_vnd",
    "target_vnd",
    "target",
    "label",
    "price_vnd",
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected_json_object:{path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"expected_jsonl_object:{path}:{line_number}")
                rows.append(value)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            stream.write("\n")


def _read_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["observation_id"]:
            raise ValueError(f"unexpected_id_csv_columns:{path}:{reader.fieldnames}")
        values = [str(row["observation_id"]).strip() for row in reader]
    if not values or any(not value for value in values) or len(values) != len(set(values)):
        raise ValueError(f"invalid_or_duplicate_ids:{path}")
    return set(values)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[Mapping[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _unique_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        oid = str(row.get("observation_id") or "")
        if not oid or oid in result:
            raise ValueError(f"duplicate_or_missing_observation_id:{label}:{oid}")
        result[oid] = row
    return result


def _verify_hash_map(expected: Mapping[str, str], label: str) -> dict[str, str]:
    checked: dict[str, str] = {}
    for relative, expected_hash in expected.items():
        path = ROOT / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(f"pinned_artifact_missing:{label}:{relative}")
        actual = _sha(path)
        if actual != str(expected_hash).lower():
            raise ValueError(f"pinned_artifact_hash_mismatch:{label}:{relative}:{expected_hash}:{actual}")
        checked[relative] = actual
    return checked


def _verify_policy_and_inputs() -> dict[str, Any]:
    policy_root = ROOT / POLICY_DIR
    freeze_path = policy_root / "DATA_CLEANING_V2_FREEZE.md"
    freeze_text = freeze_path.read_text(encoding="utf-8")
    if f"POLICY_HASH = `{POLICY_HASH}`" not in freeze_text:
        raise ValueError("policy_hash_text_mismatch")
    freeze = _read_json(policy_root / "freeze_manifest.json")
    if freeze.get("POLICY_HASH") != POLICY_HASH or freeze.get("status") != "POLICY_SPEC_FROZEN_NOT_APPLIED":
        raise ValueError("policy_freeze_manifest_mismatch")

    input_manifest = _read_json(policy_root / "input_manifest.json")
    output_hashes = freeze.get("output_hashes")
    code_hashes = freeze.get("code_hashes")
    if not isinstance(output_hashes, dict) or not isinstance(code_hashes, dict):
        raise ValueError("policy_hash_manifests_missing")
    input_hashes = _verify_hash_map(input_manifest, "policy_input")
    verified_code_hashes = _verify_hash_map(code_hashes, "policy_code")
    verified_policy_outputs = _verify_hash_map(
        {str(Path(POLICY_DIR / name)): value for name, value in output_hashes.items()},
        "policy_output",
    )

    # Check the prior final-round source pins, while using its frozen search grid
    # only. Previous target-derived feature caches will never be reused.
    old_scope_path = ROOT / OLD_ROUND / "scope_manifest.json"
    old_scope = _read_json(old_scope_path)
    old_scope_pins = old_scope.get("source_pins", {})
    prior_paths = {
        "trusted_manifest": OLD_T00 / "cohort/cohort_manifest.json",
        "trusted_rows": OLD_T00 / "cohort/development_rows.jsonl",
        "extended_manifest": OLD_EXTENDED / "cohort_manifest.json",
        "extended_rows": OLD_EXTENDED / "development_rows.jsonl",
        "research_new_clean": OLD_T00 / "cohort/research_only_excluded_new_clean_rows.jsonl",
        "membership_ledger": OLD_T00 / "cohort/population_membership_ledger.jsonl",
        "heldout_manifest": HELDOUT / "query_packet_manifest.json",
        "heldout_rows": HELDOUT / "targetfree_inference_rows.jsonl",
        "partition_provenance": HELDOUT / "partition_provenance.jsonl",
        "validation_labels": Path(
            "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
            "sealed_validation_baseline_attempt_001/validation_baseline_run_v3/"
            "validation_baseline_packet.jsonl"
        ),
        "validation_receipt": Path(
            "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
            "sealed_validation_baseline_attempt_001/validation_baseline_run_v3/"
            "validation_baseline_receipt.json"
        ),
        "anchor": Path("configs/anchors/corrected_t00_20261010.toml"),
        "donor_contract": Path(
            "reports/avm/data_v2/run_20261013/donor_profile_full_block_attempt_001/"
            "feature_contract_18_final_v1.json"
        ),
    }
    if set(old_scope_pins) != set(prior_paths):
        raise ValueError("prior_final_round_source_pin_labels_mismatch")
    prior_pins = {
        label: str(old_scope_pins[label]) for label in sorted(old_scope_pins)
    }
    for label, relative in prior_paths.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"prior_final_round_input_missing:{label}:{relative}")
        actual = _sha(path)
        if actual != prior_pins[label]:
            raise ValueError(f"prior_final_round_input_hash_mismatch:{label}")

    heldout_manifest = _read_json(ROOT / HELDOUT / "query_packet_manifest.json")
    if _sha(ROOT / MODEL_DATASET) != heldout_manifest["inputs"]["canonical_source_sha256"]:
        raise ValueError("canonical_model_dataset_hash_mismatch")

    search_path = ROOT / OLD_ROUND / "search_config_manifest_v1.json"
    search = _read_json(search_path)
    if search.get("status") != "BOUNDED_SEARCH_FROZEN_BEFORE_CV":
        raise ValueError("prior_search_grid_not_frozen")
    for rel, key in (
        (OLD_ROUND / "scope_manifest.json", "scope_manifest_sha256"),
        (OLD_ROUND / "devb_fold_extension_manifest_v1.json", "devb_fold_extension_manifest_sha256"),
        (OLD_ROUND / "fold_feature_cache_attempt_004/feature_cache_manifest.json", "dev_a_feature_cache_manifest_sha256"),
        (OLD_ROUND / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json", "dev_b_feature_cache_manifest_sha256"),
    ):
        if _sha(ROOT / rel) != search.get(key):
            raise ValueError(f"prior_search_dependency_hash_mismatch:{key}")
    anchor_path = ROOT / "configs/anchors/corrected_t00_20261010.toml"
    donor_contract_path = ROOT / prior_paths["donor_contract"]
    if _sha(anchor_path) != search.get("anchor_sha256"):
        raise ValueError("prior_search_anchor_hash_mismatch")
    if _sha(donor_contract_path) != search.get("donor_profile_contract_sha256"):
        raise ValueError("prior_search_donor_contract_hash_mismatch")

    # Verify that the current frozen round implementation still constructs the
    # exact old grid, including the anchor-derived LightGBM configuration.
    import sys

    sys.path.insert(0, str(ROOT))
    from avm.data.lineage import load_anchor
    from scripts.run_final_4model_round import _search_configurations

    current_grid = _search_configurations(load_anchor(anchor_path, repo_root=ROOT).payload)
    if _canonical_hash(current_grid) != _canonical_hash(search.get("search_grid")):
        raise ValueError("current_final_round_grid_differs_from_frozen_grid")

    return {
        "policy_hash": POLICY_HASH,
        "input_hashes": input_hashes,
        "policy_code_hashes": verified_code_hashes,
        "policy_output_hashes": verified_policy_outputs,
        "prior_final_round_source_pins": prior_pins,
        "prior_search_config_manifest_sha256": _sha(search_path),
        "prior_search_grid_sha256": _canonical_hash(search["search_grid"]),
        "prior_scope_manifest_sha256": _sha(old_scope_path),
        "prior_heldout_query_manifest_sha256": _sha(ROOT / HELDOUT / "query_packet_manifest.json"),
        "prior_targetfree_query_sha256": _sha(ROOT / HELDOUT / "targetfree_inference_rows.jsonl"),
        "prior_partition_provenance_sha256": _sha(ROOT / HELDOUT / "partition_provenance.jsonl"),
        "canonical_model_dataset_sha256": _sha(ROOT / MODEL_DATASET),
        "current_materializer_sha256": _sha(ROOT / Path(__file__).relative_to(ROOT)),
        "current_final_round_entrypoint_sha256": _sha(ROOT / "scripts/run_final_4model_round.py"),
        "current_v6_engine_sha256": _sha(ROOT / "src/avm/modeling/adaptive_comparables_v6.py"),
        "current_donor_profile_builder_sha256": _sha(ROOT / "scripts/run_data_v2_donor_profile_block_7023_v2.py"),
        "current_base_feature_builder_sha256": _sha(ROOT / "scripts/run_data_v2_t00_closeout_7023_v1.py"),
        "anchor_sha256": _sha(anchor_path),
        "donor_contract_sha256": _sha(donor_contract_path),
        "search_grid": search["search_grid"],
    }


def _verify_prior_round_artifacts() -> dict[str, Any]:
    output = ROOT / OLD_ROUND
    results = _read_json(output / "final_4model_results_v1.json")
    if (
        results.get("status") != "FINAL_4MODEL_ROUND_COMPLETE_NO_POST_TEST_TUNING"
        or results.get("grouped_cv_candidates") != 48
        or results.get("grouped_cv_estimator_fits") != 240
    ):
        raise ValueError("prior_final_round_does_not_match_frozen_48x5_design")
    if results.get("DEV_A_N") != 7972 or results.get("DEV_B_N") != 8974:
        raise ValueError("prior_final_round_population_count_mismatch")
    if len(results.get("final_4model_table", [])) != 4:
        raise ValueError("prior_final_round_family_count_mismatch")
    return {
        "results_sha256": _sha(output / "final_4model_results_v1.json"),
        "selected_config_sha256": _sha(output / "selected_final_configs_frozen_v1.json"),
        "search_grid_sha256": _sha(output / "search_config_manifest_v1.json"),
        "old_dev_a_n": 7972,
        "old_dev_b_n": 8974,
        "old_test_n": 1242,
        "candidate_count": 48,
        "fold_fit_count": 240,
    }


def _fold_map(path: Path) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl(path)
    result = _unique_by_id(rows, str(path))
    for oid, row in result.items():
        fold = int(row["fold_id"])
        if fold not in range(5):
            raise ValueError(f"invalid_old_fold_id:{oid}:{fold}")
    return result


def _verify_fold_isolation(rows: list[dict[str, Any]], folds: Mapping[str, int], label: str) -> list[dict[str, Any]]:
    if set(folds) != {str(row["observation_id"]) for row in rows}:
        raise ValueError(f"fold_id_set_mismatch:{label}")
    output = []
    for fold_id in range(5):
        query = [row for row in rows if folds[str(row["observation_id"])] == fold_id]
        fit = [row for row in rows if folds[str(row["observation_id"])] != fold_id]
        fit_listing = {str(row["source_listing_id"]) for row in fit}
        query_listing = {str(row["source_listing_id"]) for row in query}
        fit_cluster = {str(row["property_cluster_id"]) for row in fit}
        query_cluster = {str(row["property_cluster_id"]) for row in query}
        listing_overlap = fit_listing & query_listing
        cluster_overlap = fit_cluster & query_cluster
        if listing_overlap or cluster_overlap:
            raise ValueError(f"fold_identity_leakage:{label}:{fold_id}:{len(listing_overlap)}:{len(cluster_overlap)}")
        output.append(
            {
                "scope": label,
                "fold_id": fold_id,
                "fit_rows": len(fit),
                "query_rows": len(query),
                "fit_listing_count": len(fit_listing),
                "query_listing_count": len(query_listing),
                "fit_cluster_count": len(fit_cluster),
                "query_cluster_count": len(query_cluster),
                "fit_query_listing_overlap_count": 0,
                "fit_query_cluster_overlap_count": 0,
            }
        )
    return output


def _numeric_equal(left: Any, right: Any, *, label: str) -> bool:
    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        raise ValueError(f"numeric_value_missing:{label}") from None
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError(f"numeric_value_not_finite:{label}")
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-7)


def materialize(output_relative: Path) -> dict[str, Any]:
    if output_relative.is_absolute():
        output = output_relative.resolve()
    else:
        output = (ROOT / output_relative).resolve()
    if output == ROOT or ROOT not in output.parents:
        raise ValueError("output_must_be_inside_repository")
    if output.exists():
        raise FileExistsError(f"v2_materialization_output_exists:{output}")

    # All policy, code, source, and previous-round pins are checked before any
    # output is created and before any model work can begin.
    provenance = _verify_policy_and_inputs()
    old_round = _verify_prior_round_artifacts()
    policy_root = ROOT / POLICY_DIR

    keep_a = _read_ids(policy_root / "proposed_DEV_A_keep_ids.csv")
    keep_b = _read_ids(policy_root / "proposed_DEV_B_keep_ids.csv")
    keep_test = _read_ids(policy_root / "proposed_HISTORICAL_TEST_keep_ids.csv")
    if (len(keep_a), len(keep_b), len(keep_test)) != (7842, 8819, 1229):
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:proposal_keep_counts")

    action_rows = _read_csv(policy_root / "data_cleaning_v2_all_rows.csv")
    actions_by_id = _unique_by_id(action_rows, "policy_all_rows")
    action_scope_by_id = {oid: str(row.get("scope") or "") for oid, row in actions_by_id.items()}
    current_model_scope_ids = {
        oid for oid, scope in action_scope_by_id.items() if scope in MODEL_SCOPES
    }
    hard_rows_full = _read_csv(policy_root / "proposed_hard_exclusion_rows.csv")
    review_rows_full = _read_csv(policy_root / "proposed_review_quarantine_rows.csv")
    hard_rows = [row for row in hard_rows_full if row.get("scope") in MODEL_SCOPES]
    review_rows = [row for row in review_rows_full if row.get("scope") in MODEL_SCOPES]
    hard_by_id = _unique_by_id(hard_rows, "model_scope_hard_exclusions")
    review_by_id = _unique_by_id(review_rows, "model_scope_quarantine")
    hard_ids, review_ids = set(hard_by_id), set(review_by_id)
    retained_unique_ids = keep_b | keep_test
    if len(retained_unique_ids) != 10048 or len(hard_ids) != 37 or len(review_ids) != 131:
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:proposal_action_counts")
    if (retained_unique_ids & hard_ids) or (retained_unique_ids & review_ids) or (hard_ids & review_ids):
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:overlapping_keep_hard_review_ids")
    if current_model_scope_ids != retained_unique_ids | hard_ids | review_ids:
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:model_scope_partition_ids")
    if len(current_model_scope_ids) != 10216:
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:previous_model_scope_ids")
    if not keep_a <= keep_b:
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:dev_a_not_subset_of_dev_b")

    old_a_rows = _read_jsonl(ROOT / OLD_ROUND / "DEV_A/development_rows.jsonl")
    old_b_rows = _read_jsonl(ROOT / OLD_ROUND / "DEV_B/development_rows.jsonl")
    old_a = _unique_by_id(old_a_rows, "old_DEV_A")
    old_b = _unique_by_id(old_b_rows, "old_DEV_B")
    if (len(old_a), len(old_b)) != (7972, 8974):
        raise ValueError("prior_development_row_counts_mismatch")
    if not keep_a <= set(old_a) or not keep_b <= set(old_b):
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:proposal_ids_not_in_frozen_development")
    if not keep_a <= keep_b or {oid for oid in keep_b - keep_a if old_b[oid].get("origin_group") == "new_clean"} != keep_b - keep_a:
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:dev_b_extension_identity")
    if len(keep_b - keep_a) != 977:
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:dev_b_extension_count")

    dev_a_folds_old = _fold_map(ROOT / OLD_ROUND / "DEV_A/fold_assignments.jsonl")
    dev_b_folds_old = _fold_map(ROOT / OLD_ROUND / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl")
    if set(dev_a_folds_old) != set(old_a) or set(dev_b_folds_old) != set(old_b):
        raise ValueError("prior_fold_map_id_set_mismatch")
    shared_old = set(old_a) & set(old_b)
    if any(
        int(dev_a_folds_old[oid]["fold_id"]) != int(dev_b_folds_old[oid]["fold_id"])
        for oid in shared_old
    ):
        raise ValueError("prior_shared_fold_map_parity_failure")

    policy_values = actions_by_id
    dev_a = [old_a[oid] for oid in sorted(keep_a)]
    dev_b = [old_b[oid] for oid in sorted(keep_b)]
    for scope, rows in (("DEV_A", dev_a), ("DEV_B", dev_b)):
        for row in rows:
            oid = str(row["observation_id"])
            policy_row = policy_values.get(oid)
            if policy_row is None:
                raise ValueError(f"policy_row_missing_for_retained_development_id:{scope}:{oid}")
            if str(policy_row.get("scope")) not in ({"DEV_A"} if scope == "DEV_A" else {"DEV_A", "NEW_CLEAN_DEV_B_ONLY"}):
                raise ValueError(f"policy_scope_mismatch_for_retained_id:{scope}:{oid}")
            if not str(policy_row.get("proposed_action", "")).startswith("KEEP_"):
                raise ValueError(f"non_keep_policy_action_in_retained_ids:{scope}:{oid}")
            if str(row.get("source_listing_id")) != str(policy_row.get("source_listing_id")):
                raise ValueError(f"source_listing_id_diff:{scope}:{oid}")
            if str(row.get("property_cluster_id")) != str(policy_row.get("property_cluster_id")):
                raise ValueError(f"property_cluster_id_diff:{scope}:{oid}")
            if not _numeric_equal(row.get("asking_price_vnd"), policy_row.get("asking_price_vnd"), label=f"{scope}:{oid}:asking_price_vnd"):
                raise ValueError(f"target_diff_from_frozen_policy:{scope}:{oid}")
            if not _numeric_equal(row.get("area_m2"), policy_row.get("area_m2"), label=f"{scope}:{oid}:area_m2"):
                raise ValueError(f"area_diff_from_frozen_policy:{scope}:{oid}")

    dev_a_folds = {oid: int(dev_a_folds_old[oid]["fold_id"]) for oid in keep_a}
    dev_b_folds = {oid: int(dev_b_folds_old[oid]["fold_id"]) for oid in keep_b}
    for oid in keep_a:
        if dev_a_folds[oid] != dev_b_folds[oid]:
            raise ValueError(f"surviving_shared_fold_assignment_changed:{oid}")

    # Read only target-free heldout covariates here. Historical labels are scored
    # by the separate post-PRETEST phase.
    heldout_queries = _read_jsonl(ROOT / HELDOUT / "targetfree_inference_rows.jsonl")
    heldout_by_id = _unique_by_id(heldout_queries, "targetfree_heldout_queries")
    provenance_rows = _read_jsonl(ROOT / HELDOUT / "partition_provenance.jsonl")
    provenance_by_id = _unique_by_id(provenance_rows, "heldout_partition_provenance")
    old_test_ids = {
        oid for oid, row in provenance_by_id.items() if row.get("partition") == "test"
    }
    if len(old_test_ids) != 1242 or not keep_test <= old_test_ids:
        raise ValueError("DATA_V2_MATERIALIZATION_MISMATCH:historical_test_identity_set")
    test_queries = [heldout_by_id[oid] for oid in sorted(keep_test)]
    test_provenance = [provenance_by_id[oid] for oid in sorted(keep_test)]
    for query, provenance_row in zip(test_queries, test_provenance, strict=True):
        oid = str(query["observation_id"])
        if TARGET_FIELD_ALIASES & set(query):
            raise ValueError(f"historical_test_target_leaked_into_query:{oid}")
        for field in ("source_listing_id", "property_cluster_id"):
            if str(query.get(field)) != str(provenance_row.get(field)):
                raise ValueError(f"historical_test_query_provenance_mismatch:{oid}:{field}")

    correction_path = ROOT / OLD_T00 / "cohort/correction_application_ledger.jsonl"
    corrections = _read_jsonl(correction_path)
    if len(corrections) != 4 or any(not row.get("applied") for row in corrections):
        raise ValueError("preserved_four_corrections_ledger_mismatch")
    corrections_by_id = _unique_by_id(corrections, "approved_corrections")
    for oid, correction in corrections_by_id.items():
        if oid not in old_b or oid not in keep_b:
            raise ValueError(f"preserved_correction_not_in_v2_dev_b:{oid}")
        applied_pair = correction.get("applied_pair") or {}
        if not _numeric_equal(old_b[oid].get("asking_price_vnd"), applied_pair.get("asking_price_vnd"), label=f"correction:{oid}:price"):
            raise ValueError(f"preserved_correction_price_mismatch:{oid}")
        if not _numeric_equal(old_b[oid].get("area_m2"), applied_pair.get("area_m2"), label=f"correction:{oid}:area"):
            raise ValueError(f"preserved_correction_area_mismatch:{oid}")

    output.mkdir(parents=True, exist_ok=False)
    for scope, rows in (("DEV_A", dev_a), ("DEV_B", dev_b)):
        _write_jsonl(output / scope / "development_rows.jsonl", rows)
    _write_jsonl(output / "HISTORICAL_TEST/targetfree_query_rows.jsonl", test_queries)
    _write_jsonl(output / "HISTORICAL_TEST/partition_provenance.jsonl", test_provenance)

    fold_rows_a = []
    for oid in sorted(keep_a):
        old = dev_a_folds_old[oid]
        fold_rows_a.append(
            {
                "observation_id": oid,
                "source_listing_id": str(old["source_listing_id"]),
                "property_cluster_id": str(old["property_cluster_id"]),
                "identity_component_id": str(old["identity_component_id"]),
                "fold_id": int(old["fold_id"]),
                "origin_group": str(old.get("origin_group") or old_a[oid].get("origin_group") or ""),
            }
        )
    fold_rows_b = []
    for oid in sorted(keep_b):
        old = dev_b_folds_old[oid]
        fold_rows_b.append(
            {
                "observation_id": oid,
                "source_listing_id": str(old["source_listing_id"]),
                "property_cluster_id": str(old["property_cluster_id"]),
                "identity_component_id": str(old["identity_component_id"]),
                "fold_id": int(old["fold_id"]),
                "origin_group": str(old.get("origin_group") or old_b[oid].get("origin_group") or ""),
            }
        )
    _write_jsonl(output / "DEV_A/fold_assignments.jsonl", fold_rows_a)
    _write_jsonl(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl", fold_rows_b)

    # Use the policy's exact action sets; outside-final-scope records remain out
    # of model materialization and are not promoted.
    action_columns = [
        "observation_id", "source_listing_id", "property_cluster_id", "scope",
        "proposed_action", "rule_ids", "blocking_review_rules", "evidence_json",
        "current_value_source", "asking_price_vnd", "area_m2", "snapshot_sha256",
    ]
    _write_csv(output / "data_v2_excluded_rows.csv", hard_rows, action_columns)
    _write_csv(output / "data_v2_quarantine_rows.csv", review_rows, action_columns)

    test_by_id = {str(row["observation_id"]): row for row in test_queries}
    dev_a_by_id = _unique_by_id(dev_a, "materialized_DEV_A")
    dev_b_by_id = _unique_by_id(dev_b, "materialized_DEV_B")
    final_ids = []
    all_ids = keep_b | keep_test
    for oid in sorted(all_ids):
        if oid in keep_test:
            row = test_by_id[oid]
            partition, fold = "HISTORICAL_TEST", ""
            origin_group = "historical_test"
        else:
            row = dev_a_by_id.get(oid) or dev_b_by_id[oid]
            partition = "DEV_A_AND_DEV_B" if oid in keep_a else "DEV_B_ONLY"
            fold = dev_a_folds[oid] if oid in keep_a else dev_b_folds[oid]
            origin_group = str(row.get("origin_group") or "")
        final_ids.append(
            {
                "observation_id": oid,
                "source_listing_id": str(row["source_listing_id"]),
                "property_cluster_id": str(row["property_cluster_id"]),
                "partition": partition,
                "in_dev_a": oid in keep_a,
                "in_dev_b": oid in keep_b,
                "in_historical_test": oid in keep_test,
                "fold_id": fold,
                "origin_group": origin_group,
            }
        )
    _write_csv(
        output / "data_v2_final_ids.csv",
        final_ids,
        [
            "observation_id", "source_listing_id", "property_cluster_id", "partition",
            "in_dev_a", "in_dev_b", "in_historical_test", "fold_id", "origin_group",
        ],
    )

    fold_integrity = _verify_fold_isolation(dev_a, dev_a_folds, "DEV_A")
    fold_integrity += _verify_fold_isolation(dev_b, dev_b_folds, "DEV_B")
    for oid in keep_a:
        if dev_a_folds[oid] != int(dev_a_folds_old[oid]["fold_id"]):
            raise ValueError(f"dev_a_fold_not_preserved:{oid}")
    for oid in keep_b:
        if dev_b_folds[oid] != int(dev_b_folds_old[oid]["fold_id"]):
            raise ValueError(f"dev_b_fold_not_preserved:{oid}")
    _write_csv(
        output / "data_v2_fold_integrity.csv",
        fold_integrity,
        [
            "scope", "fold_id", "fit_rows", "query_rows", "fit_listing_count",
            "query_listing_count", "fit_cluster_count", "query_cluster_count",
            "fit_query_listing_overlap_count", "fit_query_cluster_overlap_count",
        ],
    )

    output_hashes = {
        str(path.relative_to(output)).replace("\\", "/"): _sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    listings = {
        "DEV_A": {oid: str(dev_a_by_id[oid]["source_listing_id"]) for oid in sorted(keep_a)},
        "DEV_B": {oid: str(dev_b_by_id[oid]["source_listing_id"]) for oid in sorted(keep_b)},
        "HISTORICAL_TEST": {oid: str(test_by_id[oid]["source_listing_id"]) for oid in sorted(keep_test)},
    }
    clusters = {
        "DEV_A": {oid: str(dev_a_by_id[oid]["property_cluster_id"]) for oid in sorted(keep_a)},
        "DEV_B": {oid: str(dev_b_by_id[oid]["property_cluster_id"]) for oid in sorted(keep_b)},
        "HISTORICAL_TEST": {oid: str(test_by_id[oid]["property_cluster_id"]) for oid in sorted(keep_test)},
    }
    manifest = {
        "schema_version": "avm.data-cleaning-v2-materialized-freeze.v1",
        "status": "DATA_V2_MATERIALIZED_PENDING_VERIFICATION",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "policy_hash": POLICY_HASH,
        "historical_test_exposed_for_pipeline_revision": True,
        "source_hashes": provenance,
        "prior_final_round": old_round,
        "counts": {
            "source_population_rows": len(actions_by_id),
            "previous_model_scope_rows": len(current_model_scope_ids),
            "DEV_A": len(keep_a),
            "DEV_B": len(keep_b),
            "HISTORICAL_TEST": len(keep_test),
            "hard_excluded_model_scope": len(hard_ids),
            "quarantine_review_model_scope": len(review_ids),
            "retained_unique_model_scope": len(retained_unique_ids),
        },
        "retained_ids": {
            "DEV_A": sorted(keep_a),
            "DEV_B": sorted(keep_b),
            "HISTORICAL_TEST": sorted(keep_test),
        },
        "hard_excluded_rows": [
            {key: row.get(key, "") for key in action_columns} for row in sorted(hard_rows, key=lambda item: item["observation_id"])
        ],
        "quarantined_rows": [
            {key: row.get(key, "") for key in action_columns} for row in sorted(review_rows, key=lambda item: item["observation_id"])
        ],
        "preserved_corrections": [corrections_by_id[oid] for oid in sorted(corrections_by_id)],
        "listing_ids_by_cohort": listings,
        "property_cluster_ids_by_cohort": clusters,
        "fold_assignments": {
            "DEV_A": {oid: dev_a_folds[oid] for oid in sorted(dev_a_folds)},
            "DEV_B": {oid: dev_b_folds[oid] for oid in sorted(dev_b_folds)},
        },
        "output_hashes": output_hashes,
        "checks": {
            "policy_and_input_hashes_verified": True,
            "exact_keep_id_sets": True,
            "keep_hard_review_disjoint": True,
            "model_scope_partition_exact": True,
            "source_listing_and_cluster_identity_parity": True,
            "surviving_targets_and_areas_match_v2_policy_values": True,
            "four_previous_corrections_preserved": True,
            "surviving_fold_assignments_unchanged": True,
            "zero_listing_or_cluster_leakage_between_folds": True,
            "historical_test_queries_target_free": True,
            "target_derived_caches_reused": False,
            "source_data_overwritten": False,
        },
        "fold_integrity_summary": fold_integrity,
    }
    manifest_path = output / "data_v2_manifest.json"
    _write_json(manifest_path, manifest)

    # Independently reopen written files and verify their exact contents and pins.
    verify_a = _unique_by_id(_read_jsonl(output / "DEV_A/development_rows.jsonl"), "written_DEV_A")
    verify_b = _unique_by_id(_read_jsonl(output / "DEV_B/development_rows.jsonl"), "written_DEV_B")
    verify_test = _unique_by_id(_read_jsonl(output / "HISTORICAL_TEST/targetfree_query_rows.jsonl"), "written_test_queries")
    checks = {
        "dev_a_count": len(verify_a) == 7842,
        "dev_b_count": len(verify_b) == 8819,
        "historical_test_count": len(verify_test) == 1229,
        "hard_excluded_count": len(_read_csv(output / "data_v2_excluded_rows.csv")) == 37,
        "quarantine_count": len(_read_csv(output / "data_v2_quarantine_rows.csv")) == 131,
        "all_three_keep_id_sets_exact": set(verify_a) == keep_a and set(verify_b) == keep_b and set(verify_test) == keep_test,
        "target_area_and_identity_parity": all(
            str(verify_a[oid]["source_listing_id"]) == str(old_a[oid]["source_listing_id"])
            and str(verify_a[oid]["property_cluster_id"]) == str(old_a[oid]["property_cluster_id"])
            and _numeric_equal(verify_a[oid]["asking_price_vnd"], policy_values[oid]["asking_price_vnd"], label=f"verify:DEV_A:{oid}:price")
            and _numeric_equal(verify_a[oid]["area_m2"], policy_values[oid]["area_m2"], label=f"verify:DEV_A:{oid}:area")
            for oid in verify_a
        ) and all(
            str(verify_b[oid]["source_listing_id"]) == str(old_b[oid]["source_listing_id"])
            and str(verify_b[oid]["property_cluster_id"]) == str(old_b[oid]["property_cluster_id"])
            and _numeric_equal(verify_b[oid]["asking_price_vnd"], policy_values[oid]["asking_price_vnd"], label=f"verify:DEV_B:{oid}:price")
            and _numeric_equal(verify_b[oid]["area_m2"], policy_values[oid]["area_m2"], label=f"verify:DEV_B:{oid}:area")
            for oid in verify_b
        ),
        "surviving_shared_ids_keep_folds": all(dev_a_folds[oid] == dev_b_folds[oid] for oid in keep_a),
        "fold_leakage_zero": all(
            row["fit_query_listing_overlap_count"] == 0 and row["fit_query_cluster_overlap_count"] == 0
            for row in fold_integrity
        ),
        "test_queries_target_free": all(not (TARGET_FIELD_ALIASES & set(row)) for row in verify_test.values()),
        "written_artifact_hashes_match": all(
            _sha(output / relative) == expected_hash for relative, expected_hash in output_hashes.items()
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    verification = {
        "schema_version": "avm.data-cleaning-v2-verification.v1",
        "status": status,
        "DATA_V2_VERIFICATION": status,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "checks": checks,
        "counts": manifest["counts"],
        "manifest_sha256_before_verification": _sha(manifest_path),
        "artifact_hashes": output_hashes,
    }
    _write_json(output / "data_v2_verification.json", verification)
    if status != "PASS":
        raise ValueError(f"DATA_V2_MATERIALIZATION_MISMATCH:{checks}")

    manifest["status"] = "DATA_V2_MATERIALIZED_FROZEN_VERIFIED"
    manifest["verification_sha256"] = _sha(output / "data_v2_verification.json")
    manifest["output_hashes"] = {
        str(path.relative_to(output)).replace("\\", "/"): _sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "data_v2_manifest.json"
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    freeze_doc = output / "DATA_CLEANING_V2_MATERIALIZED_FREEZE.md"
    with freeze_doc.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "# DATA CLEANING V2 — MATERIALIZED FREEZE\n\n"
            f"DATA_V2_VERIFICATION = PASS\n\n"
            f"POLICY_HASH = `{POLICY_HASH}`\n\n"
            f"DEV_A_N = {len(keep_a)}\n\n"
            f"DEV_B_N = {len(keep_b)}\n\n"
            f"HISTORICAL_TEST_N = {len(keep_test)}\n\n"
            f"HARD_EXCLUDED_MODEL_SCOPE_N = {len(hard_ids)}\n\n"
            f"QUARANTINE_REVIEW_MODEL_SCOPE_N = {len(review_ids)}\n\n"
            "All surviving development rows retain the prior frozen fold assignments. "
            "The V2 run must rebuild all target-derived features and must not read the "
            "historical test labels before PRETEST_V2_FREEZE.md is written.\n"
        )
    return verification


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = materialize(args.output)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
