"""Analyze the exact paired DEV OOF results for the comparable candidate.

This script consumes already-fitted OOF artifacts. It never fits or scores a
model and never opens validation/test data. Input and output hashes are written
with the analysis receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from avm.diagnostics.round2_paired_oof import (
    _bootstrap,
    _comparison,
    analyze_paired_oof,
)
from scripts.diagnose_data_v2_new_clean_anomaly import load_whitelisted_jsonl
from scripts.run_data_v2_t00_baseline import read_jsonl

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_004"
CONTROL = RUN / "baseline_quality_exclusion_attempt_002/candidate_attempt_001"
QUALITY = RUN / "quality_exclusion_attempt_001"
COORD = Path("reports/avm/round2_extension/run_20261012/research_coordination_attempt_001")
PROTOCOL = COORD / "comparable_protocol_v4.json"
PREFLIGHT = COORD / "comparable_preflight_attempt_004/preflight_evidence.json"
SMOKE = COORD / "comparable_reference_smoke_attempt_002/reference_smoke_receipt.json"
FEATURE_SNAPSHOT = COORD / "source_snapshot_attempt_004/source_snapshot_receipt.json"
EXECUTION_CONTRACT = COORD / "comparable_execution_contract_v1.json"
EXECUTION_SNAPSHOT = COORD / "execution_source_snapshot_attempt_005/source_snapshot_receipt.json"
REVIEWER = COORD / "comparable_review_attempt_005/independent_reviewer_gate_v4.json"
FIT_OUTPUT = COORD / "comparable_fit_attempt_003/model_artifacts"
ANOMALY_RECEIPT = Path(
    "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/final_receipt.json"
)
EXPECTED_ROWS = 8035
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"analysis_expected_json_object:{path.as_posix()}")
    return value


def verify_fit_inputs(root: Path, fit_dir: Path, root_gate_path: Path) -> dict[str, Any]:
    protocol_path = root / PROTOCOL
    preflight_path = root / PREFLIGHT
    smoke_path = root / SMOKE
    feature_snapshot_path = root / FEATURE_SNAPSHOT
    execution_contract_path = root / EXECUTION_CONTRACT
    execution_snapshot_path = root / EXECUTION_SNAPSHOT
    reviewer_path = root / REVIEWER
    root_gate_path = root_gate_path if root_gate_path.is_absolute() else root / root_gate_path
    root_gate_path = root_gate_path.resolve()
    protocol = load_object(protocol_path)
    preflight = load_object(preflight_path)
    smoke = load_object(smoke_path)
    feature_snapshot = load_object(feature_snapshot_path)
    execution_contract = load_object(execution_contract_path)
    execution_snapshot = load_object(execution_snapshot_path)
    reviewer = load_object(reviewer_path)
    root_gate = load_object(root_gate_path)
    fit_manifest_path = fit_dir / "fit_manifest.json"
    candidate_manifest = load_object(fit_manifest_path)
    control_manifest_path = root / CONTROL / "fit_manifest.json"
    control_manifest = load_object(control_manifest_path)

    protocol_sha = sha256(protocol_path)
    preflight_sha = sha256(preflight_path)
    smoke_sha = sha256(smoke_path)
    feature_snapshot_sha = sha256(feature_snapshot_path)
    execution_contract_sha = sha256(execution_contract_path)
    execution_snapshot_sha = sha256(execution_snapshot_path)
    reviewer_sha = sha256(reviewer_path)
    root_gate_sha = sha256(root_gate_path)

    source_pins = protocol.get("source_pins")
    if not isinstance(source_pins, dict) or not source_pins:
        raise ValueError("analysis_protocol_source_pins_missing")
    for relative, expected_sha in source_pins.items():
        pinned_path = root / relative
        if not pinned_path.is_file() or sha256(pinned_path) != expected_sha:
            raise ValueError(f"analysis_source_pin_mismatch:{relative}")

    if protocol.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("analysis_feature_protocol_not_frozen")
    if preflight.get("status") != "PREFLIGHT_PASS_NO_FIT":
        raise ValueError("analysis_preflight_not_pass")
    if smoke.get("status") != "PASS_NO_FIT":
        raise ValueError("analysis_reference_smoke_not_pass")
    if reviewer.get("status") != "PASS":
        raise ValueError("analysis_reviewer_bridge_not_pass")
    if root_gate.get("status") != "PASS" or root_gate.get("fit_authorization") != "AUTHORIZED_5_FOLD_COMPARABLE_V6":
        raise ValueError("analysis_root_fit_authorization_not_pass")
    if feature_snapshot.get("status") != "PASS" or execution_snapshot.get("status") != "PASS":
        raise ValueError("analysis_source_snapshot_not_pass")
    if execution_contract.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("analysis_execution_contract_not_frozen")

    expected_artifact_bindings = {
        "protocol_sha256": protocol_sha,
        "preflight_evidence_sha256": preflight_sha,
        "reference_smoke_receipt_sha256": smoke_sha,
        "source_snapshot_receipt_sha256": feature_snapshot_sha,
        "execution_contract_sha256": execution_contract_sha,
        "execution_source_snapshot_receipt_sha256": execution_snapshot_sha,
        "cohort_manifest_sha256": protocol["cohort_manifest_sha256"],
        "development_rows_sha256": protocol["development_rows_sha256"],
        "fold_assignments_sha256": protocol["fold_assignments_sha256"],
        "t00_fit_manifest_sha256": protocol["t00_fit_manifest_sha256"],
    }
    for key, expected in expected_artifact_bindings.items():
        if reviewer.get(key) != expected or root_gate.get(key) != expected:
            raise ValueError(f"analysis_reviewer_binding_mismatch:{key}")
    if root_gate.get("independent_reviewer_gate_sha256") != reviewer_sha:
        raise ValueError("analysis_root_gate_reviewer_binding_mismatch")
    root_anomaly_sha = root_gate.get("bindings", {}).get(
        "anomaly_final_receipt_sha256",
        root_gate.get("anomaly_final_receipt_sha256"),
    )
    if root_anomaly_sha != sha256(root / ANOMALY_RECEIPT):
        raise ValueError("analysis_root_gate_anomaly_receipt_binding_mismatch")

    control_scored = root / CONTROL / "scored_oof_train_only.jsonl"
    candidate_scored = fit_dir / "scored_oof_train_only.jsonl"
    if candidate_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE":
        raise ValueError("analysis_candidate_fit_manifest_not_complete")
    if candidate_manifest.get("candidate_protocol_sha256") != protocol_sha:
        raise ValueError("analysis_candidate_protocol_hash_mismatch")
    if candidate_manifest.get("no_fit_preflight_sha256") != preflight_sha:
        raise ValueError("analysis_candidate_preflight_hash_mismatch")
    if candidate_manifest.get("reviewer_gate_sha256") != reviewer_sha:
        raise ValueError("analysis_candidate_reviewer_hash_mismatch")
    if candidate_manifest.get("root_gate_sha256") != root_gate_sha:
        raise ValueError("analysis_candidate_root_gate_hash_mismatch")
    if candidate_manifest.get("candidate_fit_count") != 5:
        raise ValueError("analysis_candidate_fit_count_mismatch")
    if candidate_manifest.get("candidate_preprocessor_fit_count") != 5:
        raise ValueError("analysis_candidate_preprocessor_fit_count_mismatch")
    if candidate_manifest.get("baseline_fit_count") != 0:
        raise ValueError("analysis_baseline_was_refit")
    if candidate_manifest.get("oof_row_count") != EXPECTED_ROWS:
        raise ValueError("analysis_candidate_oof_row_count_mismatch")
    if candidate_manifest.get("heldout_target_or_raw_text_accessed") is not False:
        raise ValueError("analysis_candidate_heldout_access_claim_mismatch")
    if sha256(candidate_scored) != candidate_manifest.get("scored_oof_sha256"):
        raise ValueError("analysis_candidate_scored_oof_hash_mismatch")
    if sha256(control_scored) != control_manifest.get("scored_oof_sha256"):
        raise ValueError("analysis_control_scored_oof_hash_mismatch")
    if control_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE":
        raise ValueError("analysis_control_fit_manifest_not_complete")
    if control_manifest.get("fit_count") != 5 or control_manifest.get("preprocessor_fit_count") != 5:
        raise ValueError("analysis_control_fit_count_mismatch")
    if control_manifest.get("heldout_target_or_raw_text_accessed") is not False:
        raise ValueError("analysis_control_heldout_access_claim_mismatch")
    fold_summaries = candidate_manifest.get("folds", [])
    if len(fold_summaries) != 5:
        raise ValueError("analysis_candidate_fold_summary_count_mismatch")
    for fold in fold_summaries:
        if fold.get("baseline_encoded_prefix_unchanged") is not True:
            raise ValueError(f"analysis_candidate_t00_prefix_changed:{fold.get('fold_id')}")
        if fold.get("serialized_replay_exact") is not True:
            raise ValueError(f"analysis_candidate_replay_not_exact:{fold.get('fold_id')}")
        if fold.get("estimator_fit_count") != 1 or fold.get("candidate_preprocessor_fit_count") != 1:
            raise ValueError(f"analysis_candidate_fold_fit_count_mismatch:{fold.get('fold_id')}")
        if fold.get("baseline_refit_count") != 0:
            raise ValueError(f"analysis_baseline_fold_refit:{fold.get('fold_id')}")

    return {
        "protocol_sha256": protocol_sha,
        "preflight_sha256": preflight_sha,
        "smoke_sha256": smoke_sha,
        "feature_snapshot_sha256": feature_snapshot_sha,
        "execution_contract_sha256": execution_contract_sha,
        "execution_snapshot_sha256": execution_snapshot_sha,
        "reviewer_gate_sha256": reviewer_sha,
        "root_gate_sha256": root_gate_sha,
        "anomaly_final_receipt_sha256": sha256(root / ANOMALY_RECEIPT),
        "candidate_fit_manifest_sha256": sha256(fit_manifest_path),
        "candidate_scored_oof_sha256": sha256(candidate_scored),
        "control_fit_manifest_sha256": sha256(control_manifest_path),
        "control_scored_oof_sha256": sha256(control_scored),
        "cohort_manifest_sha256": protocol["cohort_manifest_sha256"],
        "development_rows_sha256": protocol["development_rows_sha256"],
        "fold_assignments_sha256": protocol["fold_assignments_sha256"],
        "t00_fit_manifest_sha256": protocol["t00_fit_manifest_sha256"],
        "candidate_root_gate_sha256": root_gate_sha,
    }


def build_paired_rows(root: Path, fit_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    cohort_rows = read_jsonl(root / COHORT / "development_rows.jsonl")
    fold_rows = read_jsonl(root / COHORT / "fold_assignments.jsonl")
    allowed = {str(row["observation_id"]) for row in cohort_rows}
    disposition = load_whitelisted_jsonl(root / QUALITY / "flag_disposition_all_dev.jsonl", allowed)
    if len(allowed) != EXPECTED_ROWS or len(disposition) != EXPECTED_ROWS:
        raise ValueError("analysis_dev_or_disposition_row_count_mismatch")
    group_by_id = {str(row["observation_id"]): str(row["population_group"]) for row in disposition}
    if set(group_by_id) != allowed:
        raise ValueError("analysis_population_group_id_set_mismatch")
    fold_by_id = {str(row["observation_id"]): int(row["fold_id"]) for row in fold_rows}
    if set(fold_by_id) != allowed:
        raise ValueError("analysis_fold_id_set_mismatch")

    control_rows = read_jsonl(root / CONTROL / "scored_oof_train_only.jsonl")
    candidate_rows = read_jsonl(fit_dir / "scored_oof_train_only.jsonl")
    if len(control_rows) != EXPECTED_ROWS or len(candidate_rows) != EXPECTED_ROWS:
        raise ValueError("analysis_scored_oof_coverage_mismatch")
    context_by_id = {}
    for row in cohort_rows:
        identifier = str(row["observation_id"])
        context_by_id[identifier] = {
            "population_group": group_by_id[identifier],
            "fold": fold_by_id[identifier],
            "city": row.get("city") or "UNKNOWN",
            "district": row.get("district") or "UNKNOWN",
            "semantic_review_label": row.get("semantic_review_label") or "UNKNOWN",
            "semantic_rule": row.get("semantic_rule") or "UNKNOWN",
            "property_cluster_id": str(row["property_cluster_id"]),
            "source_listing_id": str(row["source_listing_id"]),
        }

    def adapt(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        seen: set[str] = set()
        for item in rows:
            identifier = str(item.get("observation_id") or "")
            if not identifier or identifier in seen or identifier not in context_by_id:
                raise ValueError("analysis_scored_oof_identity_invalid")
            seen.add(identifier)
            context = context_by_id[identifier]
            scored_fold = item.get("fold_id", item.get("fold"))
            if scored_fold is None or int(scored_fold) != context["fold"]:
                raise ValueError(f"analysis_oof_fold_mismatch:{identifier}")
            if str(item.get("property_cluster_id")) != context["property_cluster_id"]:
                raise ValueError(f"analysis_oof_cluster_mismatch:{identifier}")
            if item.get("source_listing_id") is not None and str(item["source_listing_id"]) != context["source_listing_id"]:
                raise ValueError(f"analysis_oof_listing_mismatch:{identifier}")
            result.append(
                {
                    "observation_id": identifier,
                    "property_cluster_id": str(item["property_cluster_id"]),
                    "source_listing_id": context["source_listing_id"],
                    "fold": context["fold"],
                    "fold_id": context["fold"],
                    "target_vnd": float(item["target_vnd"]),
                    "prediction_vnd": float(item["prediction_vnd"]),
                    **context,
                }
            )
        if seen != allowed:
            raise ValueError("analysis_scored_oof_identity_set_mismatch")
        return result

    control = adapt(control_rows)
    candidate = adapt(candidate_rows)
    # Verify target values against the frozen DEV source row set only.
    target_by_id = {str(row["observation_id"]): float(row["asking_price_vnd"]) for row in cohort_rows}
    for arm_name, rows in (("control", control), ("candidate", candidate)):
        for row in rows:
            if row["target_vnd"] != target_by_id[row["observation_id"]]:
                raise ValueError(f"analysis_{arm_name}_target_mismatch:{row['observation_id']}")
    return control, candidate, {"dev_rows": len(cohort_rows), "population_counts": dict(sorted(__import__("collections").Counter(group_by_id.values()).items()))}


def _paired_point(control: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    from avm.diagnostics.round2_paired_oof import _validate_pairs

    rows = _validate_pairs(
        control,
        candidate,
        control_prediction_field="prediction_vnd",
        candidate_prediction_field="prediction_vnd",
        expected_rows=None,
    )
    result = _comparison(rows)
    ape_improved = ape_worsened = ape_tied = 0
    absolute_error_improved = absolute_error_worsened = absolute_error_tied = 0
    for row in rows:
        target = float(row["target_vnd"])
        control_error = abs(float(row["control_prediction_vnd"]) - target)
        candidate_error = abs(float(row["candidate_prediction_vnd"]) - target)
        ape_delta = candidate_error / target - control_error / target
        absolute_delta = candidate_error - control_error
        if ape_delta < -1e-12:
            ape_improved += 1
        elif ape_delta > 1e-12:
            ape_worsened += 1
        else:
            ape_tied += 1
        if absolute_delta < -1e-6:
            absolute_error_improved += 1
        elif absolute_delta > 1e-6:
            absolute_error_worsened += 1
        else:
            absolute_error_tied += 1
    result["row_error_outcomes"] = {
        "ape_candidate_better": ape_improved,
        "ape_candidate_worse": ape_worsened,
        "ape_tied_within_1e_12_fraction": ape_tied,
        "absolute_error_candidate_better": absolute_error_improved,
        "absolute_error_candidate_worse": absolute_error_worsened,
        "absolute_error_tied_within_1e_6_vnd": absolute_error_tied,
        "interpretation": "Paired row outcome counts are descriptive and do not account for within-property dependence; cluster bootstrap intervals carry the cluster-level uncertainty summary.",
    }
    return result


def analyze(root: Path, fit_dir: Path, output_dir: Path, root_gate_path: Path) -> dict[str, Any]:
    root = root.resolve()
    fit_dir = fit_dir if fit_dir.is_absolute() else root / fit_dir
    fit_dir = fit_dir.resolve()
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError("comparable_analysis_attempt_exists")
    inputs = verify_fit_inputs(root, fit_dir, root_gate_path)
    control, candidate, counts = build_paired_rows(root, fit_dir)
    paired = analyze_paired_oof(
        control,
        candidate,
        expected_rows=EXPECTED_ROWS,
        n_resamples=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    control_by_id = {row["observation_id"]: row for row in control}
    candidate_by_id = {row["observation_id"]: row for row in candidate}
    group_results = {}
    for group in ("old_overlap", "new_clean", "new_proxy"):
        ids = [
            identifier
            for identifier, row in control_by_id.items()
            if row["population_group"] == group
        ]
        left = [control_by_id[identifier] for identifier in ids]
        right = [candidate_by_id[identifier] for identifier in ids]
        group_results[group] = _paired_point(left, right)
    fold_results = {}
    for fold in range(5):
        ids = [identifier for identifier, row in control_by_id.items() if row["fold"] == fold]
        fold_results[str(fold)] = _paired_point(
            [control_by_id[identifier] for identifier in ids],
            [candidate_by_id[identifier] for identifier in ids],
        )

    paired_rows = []
    for identifier in sorted(control_by_id):
        left = control_by_id[identifier]
        right = candidate_by_id[identifier]
        paired_rows.append(
            {
                **left,
                "control_prediction_vnd": left["prediction_vnd"],
                "candidate_prediction_vnd": right["prediction_vnd"],
                "candidate_minus_control_prediction_vnd": right["prediction_vnd"] - left["prediction_vnd"],
                "control_ape_fraction": abs(left["prediction_vnd"] - left["target_vnd"]) / left["target_vnd"],
                "candidate_ape_fraction": abs(right["prediction_vnd"] - right["target_vnd"]) / right["target_vnd"],
            }
        )

    # A single shared 2,000-draw cluster bootstrap is also summarized by
    # population so the new_clean uncertainty is directly visible.
    group_bootstrap = {}
    for group in ("old_overlap", "new_clean", "new_proxy"):
        ids = [identifier for identifier, row in control_by_id.items() if row["population_group"] == group]
        subset = [
            {
                **control_by_id[identifier],
                "control_prediction_vnd": control_by_id[identifier]["prediction_vnd"],
                "candidate_prediction_vnd": candidate_by_id[identifier]["prediction_vnd"],
            }
            for identifier in ids
        ]
        group_bootstrap[group] = _bootstrap(
            subset, n_resamples=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
        )

    paired_rows_by_id = {row["observation_id"]: row for row in paired_rows}
    # Stable tail slices are ranked only by the frozen control OOF APE.
    control_ape_sorted = sorted(
        paired_rows,
        key=lambda row: (row["control_ape_fraction"], row["observation_id"]),
    )
    tail_rows = {}
    n = len(control_ape_sorted)
    for label, lo, hi in (("p90_p95", .90, .95), ("p95_p99", .95, .99), ("top_1pct", .99, 1.0)):
        members = control_ape_sorted[int(lo * n):int(hi * n)]
        tail_rows[label] = {
            "n_observations": len(members),
            "n_clusters": len({row["property_cluster_id"] for row in members}),
            "population_counts": dict(sorted(__import__("collections").Counter(row["population_group"] for row in members).items())),
            "new_clean_rows": sum(row["population_group"] == "new_clean" for row in members),
            "paired_metrics": _paired_point(
                [control_by_id[row["observation_id"]] for row in members],
                [candidate_by_id[row["observation_id"]] for row in members],
            ) if members else None,
        }

    classification = "INCONCLUSIVE"
    mape_ci = paired["paired_cluster_bootstrap"]["metrics"]["mape_fraction"]["ci95_percentile_raw"]
    p95_delta = paired["overall"]["delta_candidate_minus_control_raw"]["p95_ape_fraction"]
    if mape_ci and mape_ci[1] < 0 and p95_delta is not None and p95_delta <= 0:
        classification = "PROMISING"
    elif mape_ci and mape_ci[0] > 0:
        classification = "REGRESSIVE"
    elif all(
        (interval := paired["paired_cluster_bootstrap"]["metrics"][metric]["ci95_percentile_raw"])
        and interval[0] <= 0 <= interval[1]
        for metric in ("mape_fraction", "mdape_fraction", "mae_vnd", "p95_ape_fraction")
    ):
        classification = "NEUTRAL"

    fit_manifest = load_object(fit_dir / "fit_manifest.json")
    preflight = load_object(root / PREFLIGHT)
    analysis = {
        "schema_version": "avm.data-v2.comparable-paired-oof-analysis.v1",
        "status": "PAIRED_DEV_OOF_ANALYSIS_COMPLETE",
        "classification": classification,
        "classification_basis": "Descriptive only. PROMISING requires paired MAPE CI strictly below zero and non-worsening P95 point delta; REGRESSIVE requires MAPE CI strictly above zero; NEUTRAL requires primary interval crossings around zero; otherwise INCONCLUSIVE. No business threshold or promotion is applied.",
        "input_bindings": inputs,
        "scope": {**counts, "paired_rows": len(paired_rows), "population_group_field": "quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl:population_group", "heldout_access": False},
        "overall": paired,
        "population_groups": group_results,
        "population_group_cluster_bootstrap": group_bootstrap,
        "folds": fold_results,
        "control_ape_ranked_tails": tail_rows,
        "feature_support": {
            "per_fold_fit_and_query_diagnostics": [
                {"fold_id": fold["fold_id"], "fit": fold["fit_feature_diagnostics"], "query": fold["query_feature_diagnostics"]}
                for fold in preflight["folds"]
            ],
            "feature_recomputation_runtime_seconds": None,
            "runtime_note": "Preflight evidence records no elapsed duration. Fit runner does not separately record feature-generation wall time. Do not infer either from artifact timestamps.",
        },
        "model_complexity_and_runtime": {
            "candidate_estimator_fits": fit_manifest["candidate_fit_count"],
            "candidate_preprocessor_fits": fit_manifest["candidate_preprocessor_fit_count"],
            "baseline_refits": fit_manifest["baseline_fit_count"],
            "logical_input_columns": fit_manifest["raw_feature_count"],
            "baseline_encoded_prefix_unchanged_each_fold": all(f["baseline_encoded_prefix_unchanged"] for f in fit_manifest["folds"]),
            "serialized_pipeline_replay_exact_each_fold": all(f["serialized_replay_exact"] for f in fit_manifest["folds"]),
            "fit_wall_seconds": None,
            "runtime_versions": fit_manifest["folds"][0]["runtime_versions"],
            "runtime_note": "Fit manifest does not expose per-fold elapsed fit seconds; not reconstructed or guessed.",
        },
        "limitations": [
            "Cluster-bootstrap intervals are descriptive and use shared cluster draws with replacement, retaining multiplicity.",
            "Subgroup and fold point estimates can be noisy; small cluster support is descriptive.",
            "Donor-support summaries are fold-aggregate; candidate per-row donor diagnostics are not persisted in the fit OOF artifact.",
            "No feature selection, tuning, residual-based exclusion, SHAP, heldout evaluation or automatic promotion is performed.",
        ],
    }
    output_dir.mkdir(parents=True)
    analysis_path = output_dir / "analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    rows_path = output_dir / "paired_oof_rows.jsonl"
    rows_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in paired_rows),
        encoding="utf-8",
        newline="\n",
    )
    receipt = {
        "schema_version": "avm.data-v2.comparable-analysis-receipt.v1",
        "status": "PASS_ANALYSIS_ONLY",
        "analysis_sha256": sha256(analysis_path),
        "paired_rows_sha256": sha256(rows_path),
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "fit_count": 0,
        "heldout_access": False,
        "source_hashes": inputs,
    }
    receipt_path = output_dir / "analysis_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {**receipt, "output_path": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--fit-dir", type=Path, default=FIT_OUTPUT)
    parser.add_argument("--root-gate", type=Path, default=Path("reports/avm/round2_extension/run_20261012/research_coordination_attempt_001/comparable_root_gate_attempt_006/root_fit_gate.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/avm/round2_extension/run_20261012/comparable_analysis_attempt_001"),
    )
    args = parser.parse_args()
    print(json.dumps(analyze(args.root, args.fit_dir, args.output, args.root_gate), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
