"""Independent read-only checks for the filtered cohort and its T00 OOF fit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

RUN = Path("reports/avm/data_v2/run_20261012")
OLD_COHORT = RUN / "candidate_attempt_003"
COHORT = RUN / "candidate_attempt_004"
QUALITY = RUN / "quality_exclusion_attempt_001"
ATTEMPT = RUN / "baseline_quality_exclusion_attempt_001"
FIT_DIR = ATTEMPT / "candidate_attempt_001"
AUDIT = Path("data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json")
OLD_OOF = Path("reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl")
FLAG = "city_robust_price_per_sqm_outlier_review_signal"
EXPECTED_REMOVALS = {"old_overlap": 3, "new_clean": 19, "new_proxy": 18}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _group(
    observation_id: str,
    old_ids: set[str],
    ledger_by_id: dict[str, dict[str, Any]],
) -> str:
    if observation_id in old_ids:
        return "old_overlap"
    return f"new_{ledger_by_id[observation_id]['modeling_group']}"


def _flag_ids(dev_ids: set[str]) -> set[str]:
    payload = json.loads(AUDIT.read_text(encoding="utf-8"))
    selected = set()
    for row in payload["records"]:
        observation_id = str(row.get("observation_id") or "")
        if observation_id not in dev_ids:
            continue
        causes = (row.get("review") or {}).get("suspected_causes") or []
        if FLAG in causes:
            if observation_id in selected:
                raise ValueError("duplicate_preexisting_quality_flag_id")
            selected.add(observation_id)
    return selected


def _expected_bindings(root: Path, preflight_path: Path) -> dict[str, str]:
    source_validation = json.loads(
        (root / RUN / "baseline_source_validation_quality_exclusion_v1.json").read_text(
            encoding="utf-8"
        )
    )
    protocol_path = root / RUN / "baseline_protocol_quality_exclusion_v1.json"
    manifest_path = root / COHORT / "cohort_manifest.json"
    rows_path = root / COHORT / "development_rows.jsonl"
    folds_path = root / COHORT / "fold_assignments.jsonl"
    geo_path = root / COHORT / "geo_source_availability_v1.json"
    return {
        "preflight_evidence_sha256": sha256(preflight_path),
        "cohort_manifest_sha256": sha256(manifest_path),
        "cohort_rows_sha256": sha256(rows_path),
        "cohort_folds_sha256": sha256(folds_path),
        "geo_source_availability_sha256": sha256(geo_path),
        "protocol_sha256": sha256(protocol_path),
        "source_validation_sha256": sha256(
            root / RUN / "baseline_source_validation_quality_exclusion_v1.json"
        ),
        "source_snapshot_manifest_sha256": source_validation[
            "source_snapshot_manifest_sha256"
        ],
    }


def review_prefit(root: Path) -> dict[str, Any]:
    root = root.resolve()
    old_rows = read_jsonl(root / OLD_COHORT / "development_rows.jsonl")
    old_ledger = read_jsonl(root / OLD_COHORT / "cohort_decision_ledger.jsonl")
    old_folds = read_jsonl(root / OLD_COHORT / "fold_assignments.jsonl")
    rows = read_jsonl(root / COHORT / "development_rows.jsonl")
    folds = read_jsonl(root / COHORT / "fold_assignments.jsonl")
    excluded = read_jsonl(root / COHORT / "quality_review_quarantine_rows.jsonl")
    flag_rows = read_jsonl(root / QUALITY / "flagged_ids.jsonl")
    dev_ids = {str(row["observation_id"]) for row in old_rows}
    old_ids = {str(row["observation_id"]) for row in read_jsonl(root / OLD_OOF)}
    ledger_by_id = {str(row["observation_id"]): row for row in old_ledger}
    rows_by_id = {str(row["observation_id"]): row for row in old_rows}
    fold_by_id = {str(row["observation_id"]): row for row in old_folds}
    new_by_id = {str(row["observation_id"]): row for row in rows}
    new_fold_by_id = {str(row["observation_id"]): row for row in folds}
    excluded_by_id = {str(row["observation_id"]): row for row in excluded}
    if len(dev_ids) != 8075 or len(new_by_id) != 8035 or len(excluded_by_id) != 40:
        raise ValueError("old_new_or_quarantine_row_count_mismatch")
    if len(new_by_id) != len(rows) or len(excluded_by_id) != len(excluded):
        raise ValueError("duplicate_ids_in_new_cohort_or_quarantine")
    expected_flags = _flag_ids(dev_ids)
    flag_set = {str(row["observation_id"]) for row in flag_rows}
    if expected_flags != flag_set or len(flag_set) != 40:
        raise ValueError("frozen_flag_id_set_does_not_match_preexisting_audit")
    if set(new_by_id) != dev_ids - flag_set or set(excluded_by_id) != flag_set:
        raise ValueError("new_cohort_is_not_exact_preexisting_flag_complement")
    if set(new_fold_by_id) != set(new_by_id):
        raise ValueError("surviving_row_missing_or_duplicate_fold_assignment")
    for observation_id, row in new_by_id.items():
        if row != rows_by_id[observation_id]:
            raise ValueError("surviving_raw_row_was_changed")
        if new_fold_by_id[observation_id] != fold_by_id[observation_id]:
            raise ValueError("surviving_fold_assignment_was_changed")
    for observation_id, row in excluded_by_id.items():
        if row != rows_by_id[observation_id]:
            raise ValueError("quarantine_source_row_was_changed")

    group_counts = Counter(_group(oid, old_ids, ledger_by_id) for oid in dev_ids)
    removed_counts = Counter(_group(oid, old_ids, ledger_by_id) for oid in flag_set)
    if dict(removed_counts) != EXPECTED_REMOVALS:
        raise ValueError(f"removed_group_counts_mismatch:{dict(removed_counts)}")
    if dict(group_counts) != {"old_overlap": 4072, "new_clean": 1031, "new_proxy": 2972}:
        raise ValueError(f"source_group_counts_mismatch:{dict(group_counts)}")

    for fold_id in range(5):
        query = [row for row in rows if new_fold_by_id[str(row["observation_id"])] == fold_id]
        fit = [row for row in rows if new_fold_by_id[str(row["observation_id"])] != fold_id]
        if not query or not fit:
            raise ValueError(f"fold_{fold_id}_empty")
        clusters_fit = {str(row["property_cluster_id"]) for row in fit}
        clusters_query = {str(row["property_cluster_id"]) for row in query}
        listings_fit = {str(row["source_listing_id"]) for row in fit}
        listings_query = {str(row["source_listing_id"]) for row in query}
        if clusters_fit & clusters_query:
            raise ValueError(f"fold_{fold_id}_property_cluster_leakage")
        if listings_fit & listings_query:
            raise ValueError(f"fold_{fold_id}_source_listing_leakage")

    preflight_path = root / ATTEMPT / "preflight_evidence.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("status") != "PREFLIGHT_PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT":
        raise ValueError("preflight_not_pass_without_fit")
    if preflight["counts"]["candidate_rows"] != 8035 or preflight["counts"]["estimator_fit_count"] != 0:
        raise ValueError("preflight_count_or_fit_gate_mismatch")
    expected = _expected_bindings(root, preflight_path)
    gate = {
        "schema_version": "avm.data-v2.quality-exclusion-reviewer-gate.v1",
        "status": "PASS",
        "reviewer_type": "independent_read_only_artifact_replay_script",
        "created_at_utc": datetime.now(UTC).isoformat(),
        **expected,
        "review_notes": [
            "Recomputed the 40-ID exclusion set from the pre-existing flag and exact old DEV IDs; no residual or APE participated in membership.",
            "Verified new DEV IDs are exactly old DEV minus the 40 flagged IDs; quarantine rows preserve their exact prior source row values.",
            "Verified all 8,035 surviving source rows and original fold IDs are byte-value equivalent to the parent cohort; no reassignment or identity mutation.",
            "Verified each fold has zero property_cluster_id overlap and zero source_listing_id overlap between fit and query.",
            "Preflight has zero preprocessor/estimator fits; heldout partitions remain outside the cohort and their files were not read by this reviewer.",
        ],
        "assertions": {
            "exact_40_preexisting_flag_ids": True,
            "new_ids_exact_parent_minus_flagged": True,
            "quarantined_rows_preserve_source_values": True,
            "surviving_rows_preserve_raw_values": True,
            "surviving_fold_assignments_preserved": True,
            "all_five_cluster_and_listing_isolation_pass": True,
            "preprocessor_fit_count": 0,
            "estimator_fit_count": 0,
            "heldout_validation_test_targets_or_raw_text_accessed": False,
        },
    }
    gate_dir = root / ATTEMPT / "review_attempt_001"
    gate_dir.mkdir(parents=True, exist_ok=True)
    gate_path = gate_dir / "reviewer_gate.json"
    if gate_path.exists():
        raise FileExistsError("reviewer_gate_already_exists_preserve_and_increment")
    gate_path.write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return gate


def _metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    y = np.asarray([float(row["target_vnd"]) for row in rows], dtype=float)
    pred = np.asarray([float(row["prediction_vnd"]) for row in rows], dtype=float)
    error = pred - y
    ape = np.abs(error) / y
    return {
        "n": int(len(y)),
        "mape_fraction": float(np.mean(ape)),
        "mdape_fraction": float(np.median(ape)),
        "mae_vnd": float(np.mean(np.abs(error))),
        "rmse_vnd": float(np.sqrt(np.mean(error**2))),
        "p90_ape_fraction": float(np.quantile(ape, 0.9, method="linear")),
        "p95_ape_fraction": float(np.quantile(ape, 0.95, method="linear")),
        "within_20_fraction": float(np.mean(ape <= 0.2)),
        "signed_percentage_bias": float(100.0 * np.mean(error / y)),
    }


def review_postfit(root: Path) -> dict[str, Any]:
    root = root.resolve()
    rows = read_jsonl(root / COHORT / "development_rows.jsonl")
    folds = read_jsonl(root / COHORT / "fold_assignments.jsonl")
    predictions = read_jsonl(root / FIT_DIR / "oof_predictions.jsonl")
    scored = read_jsonl(root / FIT_DIR / "scored_oof_train_only.jsonl")
    manifest = json.loads((root / FIT_DIR / "fit_manifest.json").read_text(encoding="utf-8"))
    data = {str(row["observation_id"]): row for row in rows}
    fold_by_id = {str(row["observation_id"]): int(row["fold_id"]) for row in folds}
    pred_by_id = {str(row["observation_id"]): row for row in predictions}
    score_by_id = {str(row["observation_id"]): row for row in scored}
    if manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE" or manifest.get("fit_count") != 5:
        raise ValueError("five_fold_fit_not_complete")
    if len(data) != 8035 or not (set(data) == set(fold_by_id) == set(pred_by_id) == set(score_by_id)):
        raise ValueError("postfit_id_set_or_count_mismatch")
    if any(len(index) != len(source) for index, source in ((data, rows), (fold_by_id, folds), (pred_by_id, predictions), (score_by_id, scored))):
        raise ValueError("duplicate_id_in_postfit_artifacts")

    replay_results = []
    for fold in manifest["folds"]:
        fold_id = int(fold["fold_id"])
        state_path = root / FIT_DIR / fold["scope_state_path"]
        pipeline_path = root / FIT_DIR / fold["pipeline_path"]
        if sha256(state_path) != fold["scope_state_sha256"] or sha256(pipeline_path) != fold["pipeline_sha256"]:
            raise ValueError(f"fold_{fold_id}_artifact_hash_mismatch")
        state = joblib.load(state_path)
        pipeline = joblib.load(pipeline_path)
        query_ids = [str(value) for value in state["query_observation_ids"]]
        fit_ids = [str(value) for value in state["fit_observation_ids"]]
        expected_query = {oid for oid, f in fold_by_id.items() if f == fold_id}
        expected_fit = set(data) - expected_query
        if set(query_ids) != expected_query or len(query_ids) != len(expected_query) or set(fit_ids) != expected_fit or len(fit_ids) != len(expected_fit):
            raise ValueError(f"fold_{fold_id}_saved_scope_id_mismatch")
        fit_rows = [data[oid] for oid in fit_ids]
        query_rows = [data[oid] for oid in query_ids]
        if {r["property_cluster_id"] for r in fit_rows} & {r["property_cluster_id"] for r in query_rows}:
            raise ValueError(f"fold_{fold_id}_cluster_overlap")
        if {r["source_listing_id"] for r in fit_rows} & {r["source_listing_id"] for r in query_rows}:
            raise ValueError(f"fold_{fold_id}_listing_overlap")
        replay = np.exp(pipeline.predict(state["query_raw_matrix"]))
        recorded = np.asarray([pred_by_id[oid]["prediction_vnd"] for oid in query_ids], dtype=float)
        if not np.array_equal(replay, recorded):
            raise ValueError(f"fold_{fold_id}_pipeline_replay_mismatch")
        replay_results.append({"fold_id": fold_id, "rows": len(query_ids), "exact_pipeline_replay": True, "cluster_overlap": 0, "listing_overlap": 0})

    for observation_id, item in score_by_id.items():
        if float(item["target_vnd"]) != float(data[observation_id]["asking_price_vnd"]):
            raise ValueError("scored_target_does_not_match_dev_row")
        if int(item["fold"]) != fold_by_id[observation_id]:
            raise ValueError("scored_fold_does_not_match_frozen_fold")
        if float(item["prediction_vnd"]) != float(pred_by_id[observation_id]["prediction_vnd"]):
            raise ValueError("scored_prediction_mismatch")

    old_ids = {str(row["observation_id"]) for row in read_jsonl(root / OLD_OOF)}
    old_ledger = read_jsonl(root / OLD_COHORT / "cohort_decision_ledger.jsonl")
    ledger_by_id = {str(row["observation_id"]): row for row in old_ledger}
    grouped: dict[str, list[dict[str, Any]]] = {key: [] for key in ("old_overlap", "new_clean", "new_proxy")}
    for row in scored:
        oid = str(row["observation_id"])
        grouped[_group(oid, old_ids, ledger_by_id)].append(row)
    subgroup_metrics = {group: _metrics(group_rows) for group, group_rows in grouped.items()}
    total_metrics = _metrics(scored)
    if sum(item["n"] for item in subgroup_metrics.values()) != 8035:
        raise ValueError("subgroup_rows_do_not_sum_to_cohort")
    output = {
        "schema_version": "avm.data-v2.quality-exclusion-baseline-postfit-review.v1",
        "status": "INDEPENDENT_READ_ONLY_POSTFIT_REPLAY_PASS",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "cohort_manifest_sha256": sha256(root / COHORT / "cohort_manifest.json"),
        "development_rows_sha256": sha256(root / COHORT / "development_rows.jsonl"),
        "fold_assignments_sha256": sha256(root / COHORT / "fold_assignments.jsonl"),
        "fit_manifest_sha256": sha256(root / FIT_DIR / "fit_manifest.json"),
        "oof_predictions_sha256": sha256(root / FIT_DIR / "oof_predictions.jsonl"),
        "scored_oof_sha256": sha256(root / FIT_DIR / "scored_oof_train_only.jsonl"),
        "assertions": {
            "all_8035_rows_have_exactly_one_prediction_and_fold": True,
            "targets_match_development_rows_exactly": True,
            "all_five_saved_pipelines_replay_exactly": True,
            "all_five_cluster_and_listing_overlap_zero": True,
            "validation_test_targets_or_raw_text_accessed": False,
        },
        "folds": replay_results,
        "overall_metrics": total_metrics,
        "subgroup_metrics": subgroup_metrics,
    }
    output_path = root / FIT_DIR / "postfit_review_quality_exclusion_v1.json"
    if output_path.exists():
        raise FileExistsError("postfit_review_already_exists_preserve_and_increment")
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    output["review_artifact_sha256"] = sha256(output_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prefit", "postfit"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = review_prefit(args.root) if args.mode == "prefit" else review_postfit(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
