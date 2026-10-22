"""Read-only integrity review for the completed Data v2 baseline OOF artifacts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_003"
ATTEMPT = RUN / "baseline_attempt_001"
OUTPUT = ATTEMPT / "candidate_attempt_001/postfit_review_v2.json"
SCRIPT = Path("scripts/review_data_v2_baseline.py")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def build_review(root: Path | None = None) -> dict[str, Any]:
    root = (root or Path.cwd()).resolve()
    cohort = root / COHORT
    attempt = root / ATTEMPT
    fit_dir = attempt / "candidate_attempt_001"
    manifest_path = fit_dir / "fit_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    preflight_path = attempt / "preflight_evidence.json"
    reviewer_path = attempt / "review_attempt_001/reviewer_gate.json"
    correction_path = attempt / "review_attempt_001/reviewer_gate_correction_v1.json"
    root_gate_path = attempt / "root_gate.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    reviewer = json.loads(reviewer_path.read_text(encoding="utf-8"))
    root_gate = json.loads(root_gate_path.read_text(encoding="utf-8"))
    data_rows = _jsonl(cohort / "development_rows.jsonl")
    fold_rows = _jsonl(cohort / "fold_assignments.jsonl")
    prediction_rows = _jsonl(fit_dir / "oof_predictions.jsonl")
    scored_rows = _jsonl(fit_dir / "scored_oof_train_only.jsonl")
    ledger = _jsonl(attempt / "fit_fold_ledger.jsonl")
    if manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE":
        raise ValueError("baseline_fit_manifest_not_complete")
    if reviewer.get("status") != "PASS" or root_gate.get("status") != "PASS":
        raise ValueError("required_fit_gates_not_pass")
    if (
        preflight.get("status") != "PREFLIGHT_PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT"
        or preflight["counts"]["preprocessor_fit_count"] != 0
        or preflight["counts"]["estimator_fit_count"] != 0
    ):
        raise ValueError("preflight_status_or_fit_count_invalid")
    if manifest["preflight_evidence_sha256"] != _sha256(preflight_path):
        raise ValueError("fit_manifest_preflight_pin_mismatch")
    if manifest["reviewer_gate_sha256"] != _sha256(reviewer_path):
        raise ValueError("fit_manifest_reviewer_gate_pin_mismatch")
    if manifest["root_gate_sha256"] != _sha256(root_gate_path):
        raise ValueError("fit_manifest_root_gate_pin_mismatch")
    if _sha256(correction_path) != root_gate["reviewer_gate_correction_sha256"]:
        raise ValueError("reviewer_correction_pin_mismatch")

    data_by_id = {str(row["observation_id"]): row for row in data_rows}
    pred_by_id = {str(row["observation_id"]): row for row in prediction_rows}
    score_by_id = {str(row["observation_id"]): row for row in scored_rows}
    fold_by_id = {str(row["observation_id"]): int(row["fold_id"]) for row in fold_rows}
    if any(
        len(index) != len(rows)
        for index, rows in (
            (data_by_id, data_rows),
            (pred_by_id, prediction_rows),
            (score_by_id, scored_rows),
            (fold_by_id, fold_rows),
        )
    ):
        raise ValueError("duplicate_observation_id_in_baseline_artifacts")
    expected_ids = set(data_by_id)
    if not (set(pred_by_id) == set(score_by_id) == set(fold_by_id) == expected_ids):
        raise ValueError("baseline_prediction_or_fold_id_set_mismatch")
    if len(expected_ids) != 8075:
        raise ValueError("data_v2_expected_8075_development_rows")
    for identifier, row in score_by_id.items():
        if float(row["target_vnd"]) != float(
            data_by_id[identifier]["asking_price_vnd"]
        ):
            raise ValueError("scored_target_not_exact_development_row_target")
        if float(row["prediction_vnd"]) != float(
            pred_by_id[identifier]["prediction_vnd"]
        ):
            raise ValueError("scored_prediction_not_exact_unlabelled_prediction")
        if int(row["fold"]) != fold_by_id[identifier]:
            raise ValueError("oof_prediction_wrong_frozen_fold")

    replay_checks = []
    fold_row_checks = []
    for fold_id in range(5):
        entry = manifest["folds"][fold_id]
        state_path = fit_dir / entry["scope_state_path"]
        pipeline_path = fit_dir / entry["pipeline_path"]
        if _sha256(state_path) != entry["scope_state_sha256"]:
            raise ValueError(f"fold_{fold_id}_scope_state_hash_mismatch")
        if _sha256(pipeline_path) != entry["pipeline_sha256"]:
            raise ValueError(f"fold_{fold_id}_pipeline_hash_mismatch")
        state = joblib.load(state_path)
        pipeline = joblib.load(pipeline_path)
        query_ids = [str(value) for value in state["query_observation_ids"]]
        query_clusters = [str(value) for value in state["query_cluster_ids"]]
        if len(query_ids) != entry["query_rows"] or any(
            fold_by_id[identifier] != fold_id for identifier in query_ids
        ):
            raise ValueError(f"fold_{fold_id}_query_id_or_count_mismatch")
        replay = np.exp(pipeline.predict(state["query_raw_matrix"]))
        stored = np.asarray(
            [pred_by_id[identifier]["prediction_vnd"] for identifier in query_ids]
        )
        if not np.array_equal(replay, stored):
            raise ValueError(
                f"fold_{fold_id}_independent_saved_pipeline_replay_mismatch"
            )
        # The state stores fit IDs; check cluster/listing isolation against frozen rows.
        fit_ids = [str(value) for value in state["fit_observation_ids"]]
        expected_fit_ids = {
            identifier
            for identifier in expected_ids
            if fold_by_id[identifier] != fold_id
        }
        if set(fit_ids) != expected_fit_ids or len(fit_ids) != len(expected_fit_ids):
            raise ValueError(f"fold_{fold_id}_fit_id_or_count_mismatch")
        if len(query_ids) != len(set(query_ids)):
            raise ValueError(f"fold_{fold_id}_duplicate_query_id")
        fit_rows = [data_by_id[identifier] for identifier in fit_ids]
        query_rows = [data_by_id[identifier] for identifier in query_ids]
        if query_clusters != [str(row["property_cluster_id"]) for row in query_rows]:
            raise ValueError(f"fold_{fold_id}_saved_query_cluster_id_mismatch")
        fit_cluster_ids = {str(row["property_cluster_id"]) for row in fit_rows}
        query_cluster_ids = {str(row["property_cluster_id"]) for row in query_rows}
        fit_listing_ids = {str(row["source_listing_id"]) for row in fit_rows}
        query_listing_ids = {str(row["source_listing_id"]) for row in query_rows}
        if fit_cluster_ids & query_cluster_ids or fit_listing_ids & query_listing_ids:
            raise ValueError(f"fold_{fold_id}_group_or_listing_leakage")
        replay_checks.append(
            {
                "fold_id": fold_id,
                "query_rows": len(query_ids),
                "pipeline_sha256": _sha256(pipeline_path),
                "scope_state_sha256": _sha256(state_path),
                "saved_pipeline_replay_exact": True,
                "cluster_overlap_count": 0,
                "listing_overlap_count": 0,
            }
        )
        fold_row_checks.append(
            {
                "fold_id": fold_id,
                "fit_rows": entry["fit_rows"],
                "query_rows": entry["query_rows"],
                "encoded_feature_width": entry["encoded_feature_width"],
                "prediction_replay_exact_recorded": entry["prediction_replay_exact"],
            }
        )

    events = [row["event"] for row in ledger]
    completed = [row for row in ledger if row["event"] == "fold_fit_completed"]
    if (
        len(completed) != 5
        or manifest["fit_count"] != 5
        or manifest["preprocessor_fit_count"] != 5
    ):
        raise ValueError("baseline_exactly_five_fits_required")
    if manifest["oof_rows"] != len(expected_ids) or manifest["candidate_rows"] != len(
        expected_ids
    ):
        raise ValueError("baseline_fit_manifest_row_count_mismatch")
    if manifest.get("heldout_target_or_raw_text_accessed") is not False:
        raise ValueError("heldout_access_not_closed_in_fit_manifest")

    return {
        "schema_version": "avm.data-v2.t00-baseline-postfit-review.v1",
        "status": "INDEPENDENT_POSTFIT_REPLAY_PASS",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "cohort_manifest_sha256": _sha256(cohort / "cohort_manifest.json"),
        "development_rows_sha256": _sha256(cohort / "development_rows.jsonl"),
        "fold_assignments_sha256": _sha256(cohort / "fold_assignments.jsonl"),
        "fit_manifest_sha256": _sha256(manifest_path),
        "oof_predictions_sha256": _sha256(fit_dir / "oof_predictions.jsonl"),
        "scored_oof_sha256": _sha256(fit_dir / "scored_oof_train_only.jsonl"),
        "preflight_evidence_sha256": _sha256(preflight_path),
        "reviewer_gate_sha256": _sha256(reviewer_path),
        "reviewer_gate_correction_sha256": _sha256(correction_path),
        "root_gate_sha256": _sha256(root_gate_path),
        "review_script_path": str(SCRIPT),
        "review_script_sha256": _sha256(root / SCRIPT),
        "assertions": {
            "all_8075_development_ids_predicted_exactly_once": True,
            "all_scored_targets_exactly_match_development_rows": True,
            "all_oof_folds_match_frozen_assignments": True,
            "all_five_saved_pipeline_replays_exact": True,
            "all_five_outer_cluster_and_listing_overlap_zero": True,
            "preprocessor_fit_count": 5,
            "estimator_fit_count": 5,
            "heldout_validation_test_target_or_raw_text_accessed": False,
        },
        "folds": fold_row_checks,
        "independent_replay": replay_checks,
        "fit_ledger_event_counts": dict(sorted(Counter(events).items())),
        "metrics": manifest["metrics"],
        "metric_units": manifest["metric_units"],
    }


def main() -> None:
    root = Path.cwd()
    output = root / OUTPUT
    if output.exists():
        raise FileExistsError("baseline_postfit_review_output_already_exists")
    report = build_review(root)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "path": str(OUTPUT),
                "sha256": _sha256(output),
                "status": report["status"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
