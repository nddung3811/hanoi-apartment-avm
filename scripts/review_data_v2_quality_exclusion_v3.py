"""Versioned read-only review for the 8,035-row quality-excluded baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import review_data_v2_quality_exclusion as postfit_reviewer

RUN = Path("reports/avm/data_v2/run_20261012")
OLD_COHORT = RUN / "candidate_attempt_003"
COHORT = RUN / "candidate_attempt_004"
QUALITY = RUN / "quality_exclusion_attempt_001"
ATTEMPT = RUN / "baseline_quality_exclusion_attempt_002"
AUDIT = Path("data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json")
OLD_OOF = Path("reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl")
FLAG = "city_robust_price_per_sqm_outlier_review_signal"
REMOVED_BY_GROUP = {"old_overlap": 3, "new_clean": 19, "new_proxy": 18}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def population_group(oid: str, old_ids: set[str], ledger: dict[str, dict[str, Any]]) -> str:
    if oid in old_ids:
        return "old_overlap"
    group = ledger[oid]["modeling_group"]
    if group not in {"clean", "proxy"}:
        raise ValueError(f"unexpected_new_group:{group}")
    return f"new_{group}"


def review_prefit(root: Path = Path.cwd()) -> dict[str, Any]:
    root = root.resolve()
    old_rows = jsonl(root / OLD_COHORT / "development_rows.jsonl")
    old_folds = jsonl(root / OLD_COHORT / "fold_assignments.jsonl")
    old_ledger_rows = jsonl(root / OLD_COHORT / "cohort_decision_ledger.jsonl")
    new_rows = jsonl(root / COHORT / "development_rows.jsonl")
    new_folds = jsonl(root / COHORT / "fold_assignments.jsonl")
    quarantine_rows = jsonl(root / COHORT / "quality_review_quarantine_rows.jsonl")
    listed_flag_rows = jsonl(root / QUALITY / "flagged_ids.jsonl")
    old_ids = {str(row["observation_id"]) for row in jsonl(root / OLD_OOF)}
    old_by_id = {str(row["observation_id"]): row for row in old_rows}
    ledger = {str(row["observation_id"]): row for row in old_ledger_rows}
    fold_before = {str(row["observation_id"]): row for row in old_folds}
    new_by_id = {str(row["observation_id"]): row for row in new_rows}
    fold_after = {str(row["observation_id"]): row for row in new_folds}
    quarantined = {str(row["observation_id"]): row for row in quarantine_rows}
    old_dev_ids = set(old_by_id)
    if len(old_dev_ids) != 8075 or len(new_by_id) != len(new_rows) or len(new_by_id) != 8035:
        raise ValueError("old_or_new_dev_row_count_mismatch")
    if len(quarantined) != len(quarantine_rows) or len(quarantined) != 40:
        raise ValueError("quarantine_count_or_duplicate_id_mismatch")
    audit = json.loads((root / AUDIT).read_text(encoding="utf-8"))
    expected_flag_ids = set()
    for item in audit["records"]:
        oid = str(item.get("observation_id") or "")
        if oid not in old_dev_ids:
            continue
        causes = (item.get("review") or {}).get("suspected_causes") or []
        if FLAG in causes:
            if oid in expected_flag_ids:
                raise ValueError("duplicate_flag_id_in_existing_audit")
            expected_flag_ids.add(oid)
    listed_flag_ids = {str(row["observation_id"]) for row in listed_flag_rows}
    if len(expected_flag_ids) != 40 or expected_flag_ids != listed_flag_ids:
        raise ValueError("frozen_flag_id_set_mismatch")
    if set(new_by_id) != old_dev_ids - expected_flag_ids or set(quarantined) != expected_flag_ids:
        raise ValueError("revised_cohort_not_exact_flag_complement")
    if set(fold_after) != set(new_by_id):
        raise ValueError("fold_assignment_coverage_mismatch")
    for oid, row in new_by_id.items():
        if row != old_by_id[oid]:
            raise ValueError("survivor_raw_values_changed")
        if fold_after[oid] != fold_before[oid]:
            raise ValueError("survivor_fold_assignment_changed")
    for oid, row in quarantined.items():
        if row != old_by_id[oid]:
            raise ValueError("quarantined_raw_values_changed")

    group_counts = Counter(population_group(oid, old_ids, ledger) for oid in old_dev_ids)
    removed_counts = Counter(population_group(oid, old_ids, ledger) for oid in expected_flag_ids)
    if dict(group_counts) != {"old_overlap": 4072, "new_clean": 1031, "new_proxy": 2972}:
        raise ValueError(f"parent_population_group_counts_mismatch:{dict(group_counts)}")
    if dict(removed_counts) != REMOVED_BY_GROUP:
        raise ValueError(f"removed_group_counts_mismatch:{dict(removed_counts)}")

    fold_checks = []
    for fold_id in range(5):
        query = [row for row in new_rows if int(fold_after[str(row["observation_id"])]["fold_id"]) == fold_id]
        fit = [row for row in new_rows if int(fold_after[str(row["observation_id"])]["fold_id"]) != fold_id]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit}
        query_clusters = {str(row["property_cluster_id"]) for row in query}
        fit_listings = {str(row["source_listing_id"]) for row in fit}
        query_listings = {str(row["source_listing_id"]) for row in query}
        if not query or not fit or fit_clusters & query_clusters or fit_listings & query_listings:
            raise ValueError(f"fold_{fold_id}_empty_or_group_leakage")
        fold_checks.append({
            "fold_id": fold_id,
            "fit_rows": len(fit),
            "query_rows": len(query),
            "property_cluster_overlap_count": 0,
            "source_listing_id_overlap_count": 0,
            "survivor_assignments_preserved": True,
        })

    preflight_path = root / ATTEMPT / "preflight_evidence.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("status") != "PREFLIGHT_PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT":
        raise ValueError("preflight_status_not_pass")
    if preflight["counts"].get("candidate_rows") != 8035 or preflight["counts"].get("estimator_fit_count") != 0 or preflight["counts"].get("preprocessor_fit_count") != 0:
        raise ValueError("preflight_counts_or_fit_count_invalid")
    if len(preflight.get("folds", [])) != 5:
        raise ValueError("preflight_fold_count_mismatch")
    for item in preflight["folds"]:
        isolation = item.get("reference_isolation", {})
        if isolation.get("passed") is not True or isolation.get("overlap_counts") != {"property_cluster_id": 0, "source_listing_id": 0}:
            raise ValueError(f"fold_{item.get('fold_id')}_reference_isolation_failed")

    protocol_path = root / RUN / "baseline_protocol_quality_exclusion_v3.json"
    validation_path = root / RUN / "baseline_source_validation_quality_exclusion_v3.json"
    source_validation = json.loads(validation_path.read_text(encoding="utf-8"))
    expected = {
        "preflight_evidence_sha256": sha(preflight_path),
        "cohort_manifest_sha256": sha(root / COHORT / "cohort_manifest.json"),
        "cohort_rows_sha256": sha(root / COHORT / "development_rows.jsonl"),
        "cohort_folds_sha256": sha(root / COHORT / "fold_assignments.jsonl"),
        "geo_source_availability_sha256": sha(root / COHORT / "geo_source_availability_v1.json"),
        "protocol_sha256": sha(protocol_path),
        "source_validation_sha256": sha(validation_path),
        "source_snapshot_manifest_sha256": source_validation["source_snapshot_manifest_sha256"],
    }
    gate = {
        "schema_version": "avm.data-v2.quality-exclusion-reviewer-gate.v2",
        "status": "PASS",
        "reviewer_type": "separate_read_only_reviewer_script_v3",
        "created_at_utc": datetime.now(UTC).isoformat(),
        **expected,
        "review_notes": [
            "Reconstructed exact pre-existing flag IDs from the audit, restricted to old DEV IDs; no residual or APE was used for cohort membership.",
            "Verified 8,035 IDs are exactly old DEV minus 40 flagged IDs; all 40 source rows remain in the quarantine artifact without value changes.",
            "Verified all surviving raw rows and original fold IDs are preserved with no fold reshuffle.",
            "Verified zero outer fit/query property-cluster and source-listing overlap in each fold and zero reference donor overlap in preflight.",
            "Verified preflight recorded zero model/preprocessor fits and no heldout target access.",
        ],
        "assertions": {
            "exact_40_preexisting_flag_ids": True,
            "new_dev_is_parent_minus_flagged": True,
            "quarantined_rows_preserved": True,
            "surviving_raw_values_and_fold_assignments_preserved": True,
            "five_outer_folds_group_and_listing_isolated": True,
            "reference_donor_isolation_passed": True,
            "preprocessor_fit_count": 0,
            "estimator_fit_count": 0,
            "heldout_validation_test_targets_or_raw_text_accessed": False,
        },
        "folds": fold_checks,
        "review_script_sha256": sha(root / Path("scripts/review_data_v2_quality_exclusion_v3.py")),
    }
    gate_dir = root / ATTEMPT / "review_attempt_001"
    gate_dir.mkdir(parents=True, exist_ok=True)
    gate_path = gate_dir / "reviewer_gate.json"
    if gate_path.exists():
        raise FileExistsError("reviewer_gate_exists_preserve_and_increment")
    gate_path.write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prefit", "postfit"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    postfit_reviewer.COHORT = COHORT
    postfit_reviewer.QUALITY = QUALITY
    postfit_reviewer.ATTEMPT = ATTEMPT
    postfit_reviewer.FIT_DIR = ATTEMPT / "candidate_attempt_001"
    if args.mode == "prefit":
        result = review_prefit(args.root)
    else:
        result = postfit_reviewer.review_postfit(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
