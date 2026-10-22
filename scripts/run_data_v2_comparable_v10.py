"""Run the gated 5-fold OOF comparable candidate; never use for heldout data.

This runner is deliberately inert without a frozen protocol, full GEO parity
receipt, no-fit preflight, independent reviewer gate, and root gate. It has not
been executed in the current task.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.data.lineage import load_anchor
from avm.modeling.adaptive_comparables_v6 import (
    CANDIDATE_FEATURE,
    build_comparable_preprocessor_v6,
    build_inner_oof_features_v6,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from avm.modeling.models import build_historical_pipeline, positive_target
from avm.modeling.preprocessing import fit_transform_scope
from scripts.prepare_data_v2_comparable_v6 import (
    ANCHOR,
    CHECKPOINT,
    COHORT,
    CONTROL,
    EXPECTED_LOGICAL_FEATURES,
    _append_one_column,
    _sha256,
    _validate_reference_matrix,
    _validate_reference_units,
    _verify_checkpoint,
    _verify_source_snapshot,
)
from scripts.run_data_v2_t00_baseline import (
    _feature_rows,
    _fold_split,
    _metrics,
    read_jsonl,
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("comparable_v6_gate_json_must_be_object")
    return value


def _validate_fit_gates(
    *,
    root: Path,
    protocol_path: Path,
    preflight_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
    source_snapshot_receipt_path: Path,
) -> dict[str, Any]:
    protocol = _load_json(protocol_path)
    if protocol.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("comparable_v6_protocol_not_frozen")
    preflight = _load_json(preflight_path)
    reviewer = _load_json(reviewer_gate_path)
    root_gate = _load_json(root_gate_path)
    if preflight.get("status") != "PREFLIGHT_PASS_NO_FIT":
        raise ValueError("comparable_v6_no_fit_preflight_not_pass")
    if preflight.get("schema_version") != "avm.data-v2.comparable-v6-preflight.v1":
        raise ValueError("comparable_v6_preflight_schema_mismatch")
    if preflight.get("t00_reference_units") != (
        "raw_reference_ppsqm_logged_once_before_v6_inner_and_outer_features"
    ):
        raise ValueError("comparable_v6_preflight_reference_units_mismatch")
    if reviewer.get("status") != "PASS":
        raise ValueError("comparable_v6_independent_reviewer_gate_not_pass")
    if root_gate.get("status") != "PASS":
        raise ValueError("comparable_v6_root_fit_gate_not_pass")
    protocol_sha = _sha256(protocol_path)
    preflight_sha = _sha256(preflight_path)
    reviewer_sha = _sha256(reviewer_gate_path)
    if preflight.get("protocol_sha256") != protocol_sha:
        raise ValueError("comparable_v6_preflight_protocol_hash_mismatch")
    source_snapshot_sha = _verify_source_snapshot(
        root,
        protocol_path,
        protocol,
        source_snapshot_receipt_path,
    )
    if preflight.get("source_snapshot_receipt_sha256") != source_snapshot_sha:
        raise ValueError("comparable_v6_preflight_source_snapshot_hash_mismatch")
    counts = preflight.get("counts", {})
    folds = preflight.get("folds", [])
    if counts.get("outer_fold_count") != 5 or len(folds) != 5:
        raise ValueError("comparable_v6_preflight_fold_count_mismatch")
    if (
        counts.get("outer_query_row_count") != 8035
        or sum(item.get("query_rows", 0) for item in folds) != 8035
    ):
        raise ValueError("comparable_v6_preflight_query_coverage_mismatch")
    for item in folds:
        for key in (
            "t00_fit_raw_matrix_sha256",
            "t00_query_raw_matrix_sha256",
            "augmented_fit_raw_matrix_sha256",
            "augmented_query_raw_matrix_sha256",
        ):
            if not isinstance(item.get(key), str) or len(item[key]) != 64:
                raise ValueError(f"comparable_v6_preflight_matrix_hash_missing:{key}")
    expected = {
        "protocol_sha256": protocol_sha,
        "preflight_evidence_sha256": preflight_sha,
        "cohort_manifest_sha256": protocol["cohort_manifest_sha256"],
        "geo_parity_receipt_sha256": protocol["geo_parity_receipt_sha256"],
        "source_snapshot_receipt_sha256": source_snapshot_sha,
    }
    if (
        preflight.get("geo_parity_receipt_sha256")
        != expected["geo_parity_receipt_sha256"]
    ):
        raise ValueError("comparable_v6_preflight_geo_receipt_hash_mismatch")
    for key, value in expected.items():
        if reviewer.get(key) != value or root_gate.get(key) != value:
            raise ValueError(f"comparable_v6_gate_binding_mismatch:{key}")
    if root_gate.get("independent_reviewer_gate_sha256") != reviewer_sha:
        raise ValueError("comparable_v6_root_gate_reviewer_hash_mismatch")
    return {
        "protocol_sha256": protocol_sha,
        "preflight_evidence_sha256": preflight_sha,
        "reviewer_gate_sha256": reviewer_sha,
        "root_gate_sha256": _sha256(root_gate_path),
        "geo_parity_receipt_sha256": expected["geo_parity_receipt_sha256"],
    }


def _verify_protocol_source_pins(root: Path, protocol: dict[str, Any]) -> None:
    pins = protocol.get("source_pins")
    if not isinstance(pins, dict) or not pins:
        raise ValueError("comparable_v6_protocol_source_pins_missing")
    for relative, expected in pins.items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"comparable_v6_protocol_source_pin_mismatch:{relative}")


def _runtime_versions() -> dict[str, str]:
    import lightgbm
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def _install_fitted_preprocessor(pipeline: Any, preprocessor: Any) -> None:
    """Attach the same fitted preprocessor to the actual serialized Pipeline."""
    pipeline.set_params(preprocess=preprocessor)


def _same_encoded(left: Any, right: Any) -> bool:
    a = np.asarray(left)
    b = np.asarray(right)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def _serialized_replay_predictions(
    pipeline: Any, pipeline_path: Path, query_matrix: Any
) -> np.ndarray:
    joblib.dump(pipeline, pipeline_path)
    replay = joblib.load(pipeline_path)
    encoded = replay.named_steps["preprocess"].transform(query_matrix)
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.exp(replay.named_steps["model"].predict(encoded))
    return np.asarray(predictions, dtype=float)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def run_candidate(
    *,
    root: Path,
    protocol_path: Path,
    preflight_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
    source_snapshot_receipt_path: Path,
    output: Path,
) -> dict[str, Any]:
    root = root.resolve()
    protocol_path = (
        protocol_path if protocol_path.is_absolute() else root / protocol_path
    )
    preflight_path = (
        preflight_path if preflight_path.is_absolute() else root / preflight_path
    )
    reviewer_gate_path = (
        reviewer_gate_path
        if reviewer_gate_path.is_absolute()
        else root / reviewer_gate_path
    )
    root_gate_path = (
        root_gate_path if root_gate_path.is_absolute() else root / root_gate_path
    )
    source_snapshot_receipt_path = (
        source_snapshot_receipt_path
        if source_snapshot_receipt_path.is_absolute()
        else root / source_snapshot_receipt_path
    )
    output = output if output.is_absolute() else root / output
    output = output.resolve()
    if output.exists():
        raise FileExistsError("comparable_v6_candidate_attempt_exists")

    # Gate checks happen before reading cohort labels or constructing features.
    gate_pins = _validate_fit_gates(
        root=root,
        protocol_path=protocol_path,
        preflight_path=preflight_path,
        reviewer_gate_path=reviewer_gate_path,
        root_gate_path=root_gate_path,
        source_snapshot_receipt_path=source_snapshot_receipt_path,
    )
    checkpoint_check = _verify_checkpoint(root)
    protocol = _load_json(protocol_path)
    preflight = _load_json(preflight_path)
    _verify_protocol_source_pins(root, protocol)
    runtime_versions = _runtime_versions()
    if runtime_versions != protocol.get("runtime_versions"):
        raise ValueError("comparable_v6_runtime_version_pin_mismatch")
    cohort_manifest_path = root / COHORT / "cohort_manifest.json"
    cohort_manifest_sha = _sha256(cohort_manifest_path)
    if cohort_manifest_sha != protocol["cohort_manifest_sha256"]:
        raise ValueError("comparable_v6_cohort_manifest_pin_mismatch")
    if preflight.get("cohort_manifest_sha256") != cohort_manifest_sha:
        raise ValueError("comparable_v6_preflight_cohort_binding_mismatch")

    fit_manifest = _load_json(root / CONTROL / "fit_manifest.json")
    rows = read_jsonl(root / COHORT / "development_rows.jsonl")
    folds = read_jsonl(root / COHORT / "fold_assignments.jsonl")
    checkpoint = _load_json(root / CHECKPOINT)
    row_sha = _sha256(root / COHORT / "development_rows.jsonl")
    fold_sha = _sha256(root / COHORT / "fold_assignments.jsonl")
    if row_sha != checkpoint["current_control"]["development_rows"]["sha256"]:
        raise ValueError("comparable_v6_development_rows_pin_mismatch")
    if fold_sha != checkpoint["current_control"]["fold_assignments"]["sha256"]:
        raise ValueError("comparable_v6_fold_assignments_pin_mismatch")

    anchor = load_anchor(root / ANCHOR, repo_root=root)
    base_contract = feature_contract(anchor.payload)
    if len(base_contract.logical_order) != EXPECTED_LOGICAL_FEATURES:
        raise ValueError("comparable_v6_t00_contract34_mismatch")
    feature_rows = _feature_rows(rows)
    output.mkdir(parents=True, exist_ok=False)
    oof_rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    for fold_id, (outer_fit, outer_query) in enumerate(
        _fold_split(feature_rows, folds)
    ):
        _verify_protocol_source_pins(root, protocol)
        if _runtime_versions() != protocol.get("runtime_versions"):
            raise ValueError("comparable_v6_runtime_version_pin_mismatch")
        matrices = build_scope_matrices(
            outer_fit,
            [
                {key: value for key, value in row.items() if key != "asking_price_vnd"}
                for row in outer_query
            ],
            anchor=anchor,
        )
        baseline_fold = fit_manifest["folds"][fold_id]
        if (
            historical_matrix_hash(matrices.fit.matrix)
            != baseline_fold["fit_raw_matrix_sha256"]
        ):
            raise ValueError(f"comparable_v6_saved_t00_fit_matrix_mismatch:{fold_id}")
        if (
            historical_matrix_hash(matrices.query.matrix)
            != baseline_fold["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"comparable_v6_saved_t00_query_matrix_mismatch:{fold_id}")

        fit_references = {
            str(item["observation_id"]): item for item in matrices.fit.references
        }
        fit_ids = [str(row["observation_id"]) for row in outer_fit]
        if set(fit_references) != set(fit_ids):
            raise ValueError(f"comparable_v6_inner_reference_ids_mismatch:{fold_id}")
        train_features = build_inner_oof_features_v6(
            outer_fit,
            _validate_reference_matrix(
                ids=fit_ids,
                base_matrix=matrices.fit.matrix,
                reference_rows=fit_references,
                feature_contract_order=tuple(base_contract.logical_order),
            ),
            expected_fold_by_observation={
                identifier: int(fit_references[identifier]["oof_fold"])
                for identifier in fit_ids
            },
        )
        query_references = {
            str(item["observation_id"]): item for item in matrices.query.references
        }
        query_reference_log_map = _validate_reference_matrix(
            ids=[str(row["observation_id"]) for row in outer_query],
            base_matrix=matrices.query.matrix,
            reference_rows=query_references,
            feature_contract_order=tuple(base_contract.logical_order),
        )
        from avm.modeling.adaptive_comparables_v6 import PreparedComparableIndexV6

        donor_index = PreparedComparableIndexV6(outer_fit)
        query_features = []
        for row in outer_query:
            identifier = str(row["observation_id"])
            reference = query_references[identifier].get("reference_ppsqm")
            if reference is None:
                raise ValueError(
                    f"comparable_v6_query_reference_missing:{fold_id}:{identifier}"
                )
            targetless = {
                key: value for key, value in row.items() if key != "asking_price_vnd"
            }
            query_features.append(
                donor_index.transform(
                    targetless,
                    t00_reference_log_ppsqm=query_reference_log_map[identifier],
                )
            )
        query_ids = [str(row["observation_id"]) for row in outer_query]
        donor_log_values = [
            float(np.log(float(row["asking_price_vnd"]) / float(row["area_m2"])))
            for row in outer_fit
            if float(row["asking_price_vnd"]) > 0 and float(row["area_m2"]) > 0
        ]
        if not donor_log_values:
            raise ValueError("comparable_v6_outer_fit_has_no_eligible_price_area")
        donor_log_min = min(donor_log_values)
        donor_log_max = max(donor_log_values)
        _validate_reference_units(
            ids=fit_ids,
            base_matrix=matrices.fit.matrix,
            reference_rows=fit_references,
            features=train_features,
            feature_contract_order=tuple(base_contract.logical_order),
            allowed_log_price_min=donor_log_min,
            allowed_log_price_max=donor_log_max,
        )
        _validate_reference_units(
            ids=query_ids,
            base_matrix=matrices.query.matrix,
            reference_rows=query_references,
            features=query_features,
            feature_contract_order=tuple(base_contract.logical_order),
            allowed_log_price_min=donor_log_min,
            allowed_log_price_max=donor_log_max,
        )
        fit_35 = _append_one_column(matrices.fit.matrix, fit_ids, train_features)
        query_35 = _append_one_column(matrices.query.matrix, query_ids, query_features)

        baseline_pipeline_path = root / CONTROL / baseline_fold["pipeline_path"]
        if _sha256(baseline_pipeline_path) != baseline_fold["pipeline_sha256"]:
            raise ValueError(
                f"comparable_v6_saved_t00_pipeline_hash_mismatch:{fold_id}"
            )
        saved_t00 = joblib.load(baseline_pipeline_path)
        saved_preprocessor = saved_t00.named_steps["preprocess"]
        candidate_pipeline = build_historical_pipeline(base_contract, anchor.payload)
        candidate_preprocessor = build_comparable_preprocessor_v6(base_contract)
        _install_fitted_preprocessor(candidate_pipeline, candidate_preprocessor)
        fit_encoded, query_encoded = fit_transform_scope(
            candidate_preprocessor, fit_35, query_35
        )
        t00_fit_encoded = saved_preprocessor.transform(matrices.fit.matrix)
        t00_query_encoded = saved_preprocessor.transform(matrices.query.matrix)
        candidate_names = [
            str(value) for value in candidate_preprocessor.get_feature_names_out()
        ]
        t00_names = [str(value) for value in saved_preprocessor.get_feature_names_out()]
        if candidate_names[: len(t00_names)] != t00_names:
            raise ValueError(f"comparable_v6_encoded_name_prefix_mismatch:{fold_id}")
        if not _same_encoded(fit_encoded[:, : len(t00_names)], t00_fit_encoded):
            raise ValueError(f"comparable_v6_t00_fit_encoding_changed:{fold_id}")
        if not _same_encoded(query_encoded[:, : len(t00_names)], t00_query_encoded):
            raise ValueError(f"comparable_v6_t00_query_encoding_changed:{fold_id}")

        fit_target = positive_target(outer_fit)
        candidate_pipeline.named_steps["model"].fit(fit_encoded, np.log(fit_target))
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = np.exp(
                candidate_pipeline.named_steps["model"].predict(query_encoded)
            )
        if not np.isfinite(predictions).all() or (predictions <= 0).any():
            raise ValueError("comparable_v6_invalid_prediction")
        query_target = positive_target(outer_query)
        metrics = _metrics(query_target, predictions)

        pipeline_path = output / f"fold_{fold_id}_pipeline.joblib"
        replay_predictions = _serialized_replay_predictions(
            candidate_pipeline, pipeline_path, query_35
        )
        if not np.array_equal(predictions, replay_predictions):
            raise ValueError(f"comparable_v6_serialized_replay_mismatch:{fold_id}")
        fold_summaries.append(
            {
                "fold_id": fold_id,
                "fit_rows": len(outer_fit),
                "query_rows": len(outer_query),
                "fit_matrix_35_sha256": historical_matrix_hash(fit_35),
                "query_matrix_35_sha256": historical_matrix_hash(query_35),
                "baseline_t00_encoded_names_sha256": hashlib.sha256(
                    json.dumps(t00_names, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "candidate_encoded_names_sha256": hashlib.sha256(
                    json.dumps(candidate_names, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "baseline_encoded_prefix_unchanged": True,
                "metrics": metrics,
                "pipeline_path": pipeline_path.name,
                "pipeline_sha256": _sha256(pipeline_path),
                "serialized_replay_exact": True,
                "serialized_replay_prediction_sha256": hashlib.sha256(
                    replay_predictions.astype("<f8", copy=False).tobytes()
                ).hexdigest(),
                "runtime_versions": runtime_versions,
                "estimator_fit_count": 1,
                "candidate_preprocessor_fit_count": 1,
                "baseline_refit_count": 0,
            }
        )
        oof_rows.extend(
            {
                "observation_id": str(row["observation_id"]),
                "source_listing_id": str(row["source_listing_id"]),
                "property_cluster_id": str(row["property_cluster_id"]),
                "fold_id": fold_id,
                "prediction_vnd": float(prediction),
                "target_vnd": float(target),
            }
            for row, prediction, target in zip(
                outer_query, predictions, query_target, strict=True
            )
        )

    identifiers = [row["observation_id"] for row in oof_rows]
    if len(identifiers) != len(set(identifiers)) or len(identifiers) != len(rows):
        raise ValueError("comparable_v6_oof_identity_coverage_mismatch")
    y_true = np.asarray([row["target_vnd"] for row in oof_rows], dtype=float)
    y_pred = np.asarray([row["prediction_vnd"] for row in oof_rows], dtype=float)
    oof_path = output / "oof_predictions.jsonl"
    scored_path = output / "scored_oof_train_only.jsonl"
    prediction_rows = [
        {key: value for key, value in row.items() if key != "target_vnd"}
        for row in oof_rows
    ]
    prediction_lines = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        for row in prediction_rows
    )
    scored_lines = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in oof_rows
    )
    oof_path.write_text(prediction_lines, encoding="utf-8", newline="\n")
    scored_path.write_text(scored_lines, encoding="utf-8", newline="\n")
    manifest = {
        "schema_version": "avm.data-v2.comparable-v6-fit-manifest.v1",
        "status": "FIVE_FOLD_OOF_FIT_COMPLETE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "cohort_version": "data_v2_quality_flag_exclusion_v1",
        "cohort_manifest_sha256": cohort_manifest_sha,
        "development_rows_sha256": row_sha,
        "fold_assignments_sha256": fold_sha,
        "t00_fit_manifest_sha256": _sha256(root / CONTROL / "fit_manifest.json"),
        "candidate_protocol_sha256": gate_pins["protocol_sha256"],
        "no_fit_preflight_sha256": gate_pins["preflight_evidence_sha256"],
        "geo_parity_receipt_sha256": gate_pins["geo_parity_receipt_sha256"],
        "reviewer_gate_sha256": gate_pins["reviewer_gate_sha256"],
        "root_gate_sha256": gate_pins["root_gate_sha256"],
        "checkpoint_verification": checkpoint_check,
        "candidate_feature": CANDIDATE_FEATURE,
        "raw_feature_count": EXPECTED_LOGICAL_FEATURES + 1,
        "candidate_fit_count": 5,
        "candidate_preprocessor_fit_count": 5,
        "baseline_fit_count": 0,
        "heldout_target_or_raw_text_accessed": False,
        "oof_row_count": len(oof_rows),
        "oof_predictions_sha256": _sha256(oof_path),
        "scored_oof_sha256": _sha256(scored_path),
        "metrics": _metrics(y_true, y_pred),
        "metric_units": {
            "mape_fraction": "fraction",
            "mdape_fraction": "fraction",
            "mae_vnd": "VND",
            "rmse_vnd": "VND",
            "p90_ape_fraction": "fraction",
            "p95_ape_fraction": "fraction",
            "within_10_fraction": "fraction",
            "within_20_fraction": "fraction",
            "signed_percentage_bias": "percentage_points",
            "r2": "r2_units",
        },
        "folds": fold_summaries,
    }
    manifest_path = output / "fit_manifest.json"
    _write_json(manifest_path, manifest)
    manifest["fit_manifest_sha256"] = _sha256(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--reviewer-gate", type=Path, required=True)
    parser.add_argument("--root-gate", type=Path, required=True)
    parser.add_argument("--source-snapshot-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_candidate(
        root=args.root,
        protocol_path=args.protocol,
        preflight_path=args.preflight,
        reviewer_gate_path=args.reviewer_gate,
        root_gate_path=args.root_gate,
        source_snapshot_receipt_path=args.source_snapshot_receipt,
        output=args.output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
