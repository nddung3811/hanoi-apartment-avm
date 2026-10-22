"""Run or preflight the T00 control on the frozen Data v2 cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import sklearn
from sklearn.metrics import r2_score

from avm.data.lineage import load_anchor
from avm.modeling import geo_features_v3
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import (
    build_scope_matrices,
    historical_matrix_hash,
)
from avm.modeling.models import (
    build_historical_pipeline,
    model_config,
    positive_target,
)
from avm.modeling.preprocessing import fit_transform_scope

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_003"
GEO_AUDIT = COHORT / "geo_source_availability_v1.json"
RECEIPT = RUN / "reproduction_attempt_001/reproduction_receipt.json"
ANCHOR = Path("configs/anchors/corrected_t00_20261010.toml")
PROTOCOL = RUN / "baseline_protocol_v1.json"
SOURCE_VALIDATION = RUN / "baseline_source_validation_v1.json"
BASELINE = RUN / "baseline_attempt_001"
GEO_FIELDS = geo_features_v3.LOCATION_FIELDS + geo_features_v3.POI_FIELDS
SEVEN_LOCKED_FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)
METRIC_UNITS = {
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
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _feature_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        item: dict[str, Any] = {
            "observation_id": str(row["observation_id"]),
            "source_listing_id": str(row["source_listing_id"]),
            "property_cluster_id": str(row["property_cluster_id"]),
            "area_m2": row.get("area_m2"),
            "bedrooms": row.get("bedrooms"),
            "bathrooms": row.get("bathrooms"),
            "city": row.get("city"),
            "district": row.get("district"),
            "project_id": row.get("project_id"),
            "_geo_values": {field: row.get(field) for field in GEO_FIELDS},
        }
        item.update({field: None for field in SEVEN_LOCKED_FIELDS})
        if "asking_price_vnd" in row:
            item["asking_price_vnd"] = row["asking_price_vnd"]
        result.append(item)
    return result


def _fold_split(
    rows: list[dict[str, Any]], folds: list[dict[str, Any]]
) -> list[tuple[list[dict], list[dict]]]:
    assignment = {str(row["observation_id"]): int(row["fold_id"]) for row in folds}
    if set(assignment) != {str(row["observation_id"]) for row in rows}:
        raise ValueError("cohort_fold_observation_id_set_mismatch")
    output = []
    for fold_id in range(5):
        fit = [row for row in rows if assignment[str(row["observation_id"])] != fold_id]
        query = [
            row for row in rows if assignment[str(row["observation_id"])] == fold_id
        ]
        if not fit or not query:
            raise ValueError("empty_outer_fold")
        if {r["property_cluster_id"] for r in fit} & {
            r["property_cluster_id"] for r in query
        }:
            raise ValueError("outer_fold_cluster_leakage")
        if {r["source_listing_id"] for r in fit} & {
            r["source_listing_id"] for r in query
        }:
            raise ValueError("outer_fold_listing_leakage")
        output.append((fit, query))
    return output


def _metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float | None]:
    if len(y_true) == 0 or len(y_true) != len(prediction):
        raise ValueError("metric_length_or_empty")
    error = prediction - y_true
    ape = np.abs(error) / y_true
    r2 = float(r2_score(y_true, prediction)) if len(y_true) > 1 else None
    values = {
        "mape_fraction": float(np.mean(ape)),
        "mdape_fraction": float(np.median(ape)),
        "mae_vnd": float(np.mean(np.abs(error))),
        "rmse_vnd": float(np.sqrt(np.mean(error**2))),
        "p90_ape_fraction": float(np.quantile(ape, 0.90, method="linear")),
        "p95_ape_fraction": float(np.quantile(ape, 0.95, method="linear")),
        "within_10_fraction": float(np.mean(ape <= 0.10)),
        "within_20_fraction": float(np.mean(ape <= 0.20)),
        "signed_percentage_bias": float(100.0 * np.mean(error / y_true)),
        "r2": r2,
    }
    return values


def _encoded_feature_names(
    preprocessor: Any, fit_matrix: np.ndarray, query_matrix: np.ndarray
) -> list[str]:
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    if fit_matrix.shape[1] != query_matrix.shape[1] or fit_matrix.shape[1] != len(
        names
    ):
        raise ValueError("t00_dynamic_encoded_width_mismatch")
    return names


def _check_pins(
    root: Path,
) -> tuple[dict[str, Any], dict[str, Any], Any, dict[str, Any], dict[str, Any]]:
    cohort_manifest_path = root / COHORT / "cohort_manifest.json"
    receipt_path = root / RECEIPT
    protocol_path = root / PROTOCOL
    source_validation_path = root / SOURCE_VALIDATION
    manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    source_validation = json.loads(source_validation_path.read_text(encoding="utf-8"))
    geo_audit = json.loads((root / GEO_AUDIT).read_text(encoding="utf-8"))
    if source_validation.get("status") != "PASS":
        raise ValueError("source_validation_not_pass")
    if receipt.get("status") != "PASS_EXACT_DECISIONS_ROWS_AND_FOLDS_REPRODUCED":
        raise ValueError("cohort_reproduction_receipt_not_pass")
    if receipt["attempt_manifest_sha256"] != sha256(cohort_manifest_path):
        raise ValueError("cohort_receipt_manifest_pin_mismatch")
    if protocol.get("cohort_manifest_sha256") != sha256(cohort_manifest_path):
        raise ValueError("protocol_cohort_manifest_pin_mismatch")
    if protocol.get("cohort_rows_sha256") != sha256(
        root / COHORT / "development_rows.jsonl"
    ):
        raise ValueError("protocol_cohort_rows_pin_mismatch")
    if protocol.get("cohort_folds_sha256") != sha256(
        root / COHORT / "fold_assignments.jsonl"
    ):
        raise ValueError("protocol_cohort_folds_pin_mismatch")
    if geo_audit.get("cohort_manifest_sha256") != sha256(
        cohort_manifest_path
    ) or geo_audit.get("development_rows_sha256") != sha256(
        root / COHORT / "development_rows.jsonl"
    ):
        raise ValueError("geo_availability_audit_cohort_pin_mismatch")
    if protocol.get("data_anchor_id") != "data_v2_candidate_attempt_003_t00_template":
        raise ValueError("data_v2_anchor_id_mismatch")
    if protocol.get("metrics", {}).get("metric_units") != METRIC_UNITS:
        raise ValueError("metric_contract_mismatch")
    return manifest, receipt, protocol, source_validation, geo_audit


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def _assert_source_pins(root: Path, source_validation: dict[str, Any]) -> None:
    pins = source_validation.get("source_pins")
    if not isinstance(pins, dict) or not pins:
        raise ValueError("source_validation_pins_missing")
    for relative, expected in pins.items():
        path = root / Path(relative)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"source_pin_changed:{relative}")
    if source_validation.get("runtime") != _runtime_versions():
        raise ValueError("runtime_pin_mismatch")


def preflight(root: Path, output: Path) -> dict[str, Any]:
    root, output = root.resolve(), output.resolve()
    manifest, receipt, protocol, source_validation, geo_audit = _check_pins(root)
    _assert_source_pins(root, source_validation)
    if output.exists():
        raise FileExistsError("data_v2_baseline_attempt_exists")
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    contract = feature_contract(anchor.payload)
    if len(contract.logical_order) != 34:
        raise ValueError("t00_logical_feature_count_mismatch")
    rows = read_jsonl(root / COHORT / "development_rows.jsonl")
    fold_rows = read_jsonl(root / COHORT / "fold_assignments.jsonl")
    feature_rows = _feature_rows(rows)
    fold_details = []
    for fold_id, (fit_rows, query_rows) in enumerate(
        _fold_split(feature_rows, fold_rows)
    ):
        query_ids = {str(row["observation_id"]) for row in query_rows}
        query_x = [
            {key: value for key, value in row.items() if key != "asking_price_vnd"}
            for row in query_rows
        ]
        matrices = build_scope_matrices(fit_rows, query_x, anchor=anchor)
        if matrices.fit.matrix.shape != (
            len(fit_rows),
            34,
        ) or matrices.query.matrix.shape != (len(query_rows), 34):
            raise ValueError("t00_raw_matrix_shape_mismatch")
        if {
            str(item["observation_id"]) for item in matrices.query.references
        } != query_ids:
            raise ValueError("query_reference_id_set_mismatch")
        if {str(item["property_cluster_id"]) for item in matrices.query.references} != {
            str(row["property_cluster_id"]) for row in query_rows
        }:
            raise ValueError("query_reference_cluster_set_mismatch")
        seven_null = matrices.fit.consumption_audit["seven_fields"]
        if any(seven_null.get(field) != len(fit_rows) for field in SEVEN_LOCKED_FIELDS):
            raise ValueError("locked_seven_feature_values_not_unknown")
        fold_details.append(
            {
                "fold_id": fold_id,
                "fit_rows": len(fit_rows),
                "query_rows": len(query_rows),
                "fit_observation_ids_sha256": json_sha(
                    sorted(row["observation_id"] for row in fit_rows)
                ),
                "query_observation_ids_sha256": json_sha(
                    sorted(row["observation_id"] for row in query_rows)
                ),
                "fit_cluster_count": len(
                    {row["property_cluster_id"] for row in fit_rows}
                ),
                "query_cluster_count": len(
                    {row["property_cluster_id"] for row in query_rows}
                ),
                "fit_listing_count": len(
                    {row["source_listing_id"] for row in fit_rows}
                ),
                "query_listing_count": len(
                    {row["source_listing_id"] for row in query_rows}
                ),
                "fit_query_cluster_overlap_count": 0,
                "fit_query_listing_overlap_count": 0,
                "raw_feature_names": list(matrices.fit.logical_columns),
                "fit_raw_matrix_sha256": historical_matrix_hash(matrices.fit.matrix),
                "query_raw_matrix_sha256": historical_matrix_hash(
                    matrices.query.matrix
                ),
                "reference_isolation": matrices.isolation,
                "preprocessor_fit_count": 0,
                "estimator_fit_count": 0,
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "schema_version": "avm.data-v2.t00-baseline-preflight.v1",
        "status": "PREFLIGHT_PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "data_anchor_id": protocol["data_anchor_id"],
        "cohort_manifest_sha256": sha256(root / COHORT / "cohort_manifest.json"),
        "cohort_rows_sha256": sha256(root / COHORT / "development_rows.jsonl"),
        "cohort_folds_sha256": sha256(root / COHORT / "fold_assignments.jsonl"),
        "cohort_reproduction_receipt_sha256": sha256(root / RECEIPT),
        "geo_source_availability_sha256": sha256(root / GEO_AUDIT),
        "protocol_sha256": sha256(root / PROTOCOL),
        "source_validation_sha256": sha256(root / SOURCE_VALIDATION),
        "source_snapshot_manifest_sha256": source_validation[
            "source_snapshot_manifest_sha256"
        ],
        "source_validation_status": source_validation["status"],
        "source_validation_pins": source_validation.get("source_pins", {}),
        "runtime": _runtime_versions(),
        "anchor_template_sha256": sha256(root / ANCHOR),
        "anchor_template_use": (
            "T00 config/feature semantics only; data-v2 has a distinct anchor id"
        ),
        "feature_count": len(contract.logical_order),
        "logical_feature_names": list(contract.logical_order),
        "reference_config": {"n_splits": 5, "seed": 42, "smoothing_strength": 0.0},
        "model_config": model_config(anchor.payload),
        "folds": fold_details,
        "counts": {
            "candidate_rows": len(rows),
            "fold_assignment_rows": len(fold_rows),
            "preprocessor_fit_count": 0,
            "estimator_fit_count": 0,
            "heldout_target_or_raw_text_accessed": False,
        },
        "data_manifest_status": manifest["status"],
        "receipt_status": receipt["status"],
        "geo_source_counts": geo_audit["source_counts"],
        "geo_feature_availability": geo_audit["feature_availability_by_source"],
    }
    evidence_path = output / "preflight_evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    evidence["preflight_evidence_sha256"] = sha256(evidence_path)
    return evidence


def _validate_gate(path: Path, *, expected: dict[str, str], gate_name: str) -> None:
    if not path.is_file():
        raise ValueError(f"{gate_name}_missing")
    gate = json.loads(path.read_text(encoding="utf-8"))
    if gate.get("status") != "PASS":
        raise ValueError(f"{gate_name}_not_pass")
    for key, value in expected.items():
        if gate.get(key) != value:
            raise ValueError(f"{gate_name}_binding_mismatch:{key}")


def fit(root: Path, attempt: Path) -> dict[str, Any]:
    """Fit the exact five-fold T00 baseline, only after both immutable PASS gates."""
    root, attempt = root.resolve(), attempt.resolve()
    manifest, _, protocol, source_validation, _ = _check_pins(root)
    preflight_path = attempt / "preflight_evidence.json"
    preflight_evidence = json.loads(preflight_path.read_text(encoding="utf-8"))
    expected = {
        "preflight_evidence_sha256": sha256(preflight_path),
        "cohort_manifest_sha256": sha256(root / COHORT / "cohort_manifest.json"),
        "cohort_rows_sha256": sha256(root / COHORT / "development_rows.jsonl"),
        "cohort_folds_sha256": sha256(root / COHORT / "fold_assignments.jsonl"),
        "geo_source_availability_sha256": sha256(root / GEO_AUDIT),
        "protocol_sha256": sha256(root / PROTOCOL),
        "source_validation_sha256": sha256(root / SOURCE_VALIDATION),
        "source_snapshot_manifest_sha256": source_validation[
            "source_snapshot_manifest_sha256"
        ],
    }
    _validate_gate(
        attempt / "review_attempt_001/reviewer_gate.json",
        expected=expected,
        gate_name="reviewer_gate",
    )
    _validate_gate(attempt / "root_gate.json", expected=expected, gate_name="root_gate")
    _assert_source_pins(root, source_validation)
    if (
        preflight_evidence.get("status")
        != "PREFLIGHT_PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT"
    ):
        raise ValueError("preflight_not_pass")
    if attempt.exists() and any(attempt.iterdir()):
        allowed = {"preflight_evidence.json", "review_attempt_001", "root_gate.json"}
        unexpected = {item.name for item in attempt.iterdir()} - allowed
        if unexpected:
            raise ValueError("baseline_attempt_contains_unexpected_fit_artifacts")
    fit_ledger_path = attempt / "fit_fold_ledger.jsonl"
    if fit_ledger_path.exists() and fit_ledger_path.stat().st_size:
        raise ValueError("fit_attempt_already_started_preserve_and_use_new_attempt")
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    contract = feature_contract(anchor.payload)
    rows = read_jsonl(root / COHORT / "development_rows.jsonl")
    fold_rows = read_jsonl(root / COHORT / "fold_assignments.jsonl")
    feature_rows = _feature_rows(rows)
    preflight_folds = preflight_evidence["folds"]
    fit_ledger_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir = attempt / "candidate_attempt_001"
    output_dir.mkdir(parents=True, exist_ok=False)
    fold_outputs = []
    for fold_id, (fit_rows, query_rows) in enumerate(
        _fold_split(feature_rows, fold_rows)
    ):
        # Recheck live gates and every frozen pin immediately before this fold.
        _validate_gate(
            attempt / "review_attempt_001/reviewer_gate.json",
            expected=expected,
            gate_name="reviewer_gate",
        )
        _validate_gate(
            attempt / "root_gate.json", expected=expected, gate_name="root_gate"
        )
        _assert_source_pins(root, source_validation)
        for path, digest in (
            (
                root / COHORT / "cohort_manifest.json",
                expected["cohort_manifest_sha256"],
            ),
            (root / COHORT / "development_rows.jsonl", expected["cohort_rows_sha256"]),
            (root / COHORT / "fold_assignments.jsonl", expected["cohort_folds_sha256"]),
            (root / GEO_AUDIT, expected["geo_source_availability_sha256"]),
            (root / PROTOCOL, expected["protocol_sha256"]),
            (root / SOURCE_VALIDATION, expected["source_validation_sha256"]),
        ):
            if sha256(path) != digest:
                raise ValueError("frozen_input_changed_before_fold")
        query_x = [
            {key: value for key, value in row.items() if key != "asking_price_vnd"}
            for row in query_rows
        ]
        matrices = build_scope_matrices(fit_rows, query_x, anchor=anchor)
        expected_fold = preflight_folds[fold_id]
        if (
            historical_matrix_hash(matrices.fit.matrix)
            != expected_fold["fit_raw_matrix_sha256"]
            or historical_matrix_hash(matrices.query.matrix)
            != expected_fold["query_raw_matrix_sha256"]
            or list(matrices.fit.logical_columns) != expected_fold["raw_feature_names"]
        ):
            raise ValueError("preflight_raw_matrix_parity_mismatch")
        pipeline = build_historical_pipeline(contract, anchor.payload)
        started = time.perf_counter()
        with fit_ledger_path.open("a", encoding="utf-8", newline="\n") as ledger:
            ledger.write(
                json.dumps(
                    {
                        "event": "preprocessor_fit_started",
                        "fold_id": fold_id,
                        "estimator_fit_count_so_far": fold_id,
                        "preprocessor_fit_count_so_far": fold_id,
                        "fit_raw_matrix_sha256": historical_matrix_hash(
                            matrices.fit.matrix
                        ),
                        "query_raw_matrix_sha256": historical_matrix_hash(
                            matrices.query.matrix
                        ),
                        "started_at_utc": datetime.now(UTC).isoformat(),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            ledger.flush()
        fit_encoded, query_encoded = fit_transform_scope(
            pipeline.named_steps["preprocess"],
            matrices.fit.matrix,
            matrices.query.matrix,
        )
        encoded_names = _encoded_feature_names(
            pipeline.named_steps["preprocess"], fit_encoded, query_encoded
        )
        with fit_ledger_path.open("a", encoding="utf-8", newline="\n") as ledger:
            ledger.write(
                json.dumps(
                    {
                        "event": "estimator_fit_started",
                        "fold_id": fold_id,
                        "estimator_fit_count_so_far": fold_id,
                        "preprocessor_fit_count_so_far": fold_id + 1,
                        "fit_encoded_width": int(fit_encoded.shape[1]),
                        "encoded_names_sha256": json_sha(encoded_names),
                        "started_at_utc": datetime.now(UTC).isoformat(),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            ledger.flush()
        pipeline.named_steps["model"].fit(
            fit_encoded, np.log(positive_target(fit_rows))
        )
        predictions = np.exp(pipeline.named_steps["model"].predict(query_encoded))
        elapsed = time.perf_counter() - started
        if not np.isfinite(predictions).all() or (predictions <= 0).any():
            raise ValueError("nonfinite_or_nonpositive_guarded_prediction")
        pipeline_path = output_dir / f"fold_{fold_id}_pipeline.joblib"
        joblib.dump(pipeline, pipeline_path)
        saved_pipeline = joblib.load(pipeline_path)
        replay = np.exp(saved_pipeline.predict(matrices.query.matrix))
        if not np.array_equal(replay, predictions):
            raise ValueError("saved_pipeline_prediction_replay_mismatch")
        raw_state_path = output_dir / f"fold_{fold_id}_scope_state.joblib"
        joblib.dump(
            {
                "fit_raw_matrix": matrices.fit.matrix,
                "query_raw_matrix": matrices.query.matrix,
                "fit_references": matrices.fit.references,
                "query_references": matrices.query.references,
                "raw_feature_names": matrices.fit.logical_columns,
                "fit_observation_ids": [row["observation_id"] for row in fit_rows],
                "query_observation_ids": [row["observation_id"] for row in query_rows],
                "query_cluster_ids": [row["property_cluster_id"] for row in query_rows],
            },
            raw_state_path,
        )
        with fit_ledger_path.open("a", encoding="utf-8", newline="\n") as ledger:
            ledger.write(
                json.dumps(
                    {
                        "event": "fold_fit_completed",
                        "fold_id": fold_id,
                        "estimator_fit_count_completed": fold_id + 1,
                        "preprocessor_fit_count_completed": fold_id + 1,
                        "fit_seconds": time.perf_counter() - started,
                        "completed_at_utc": datetime.now(UTC).isoformat(),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            ledger.flush()
        fold_outputs.append(
            {
                "fold_id": fold_id,
                "fit_rows": fit_rows,
                "query_rows": query_rows,
                "matrices": matrices,
                "pipeline": pipeline,
                "fit_encoded": fit_encoded,
                "query_encoded": query_encoded,
                "encoded_names": encoded_names,
                "predictions": predictions,
                "fit_seconds": elapsed,
                "pipeline_path": pipeline_path,
                "pipeline_sha256": sha256(pipeline_path),
                "scope_state_path": raw_state_path,
                "scope_state_sha256": sha256(raw_state_path),
                "prediction_replay_exact": True,
            }
        )
    # Freeze all fold predictions before joining train labels for scoring.
    oof = []
    fold_manifest = []
    for item in fold_outputs:
        fold_id = item["fold_id"]
        name_list = item["encoded_names"]
        for row, prediction in zip(
            item["query_rows"], item["predictions"], strict=True
        ):
            oof.append(
                {
                    "observation_id": row["observation_id"],
                    "property_cluster_id": row["property_cluster_id"],
                    "fold": fold_id,
                    "prediction_vnd": float(prediction),
                }
            )
        fold_manifest.append(
            {
                "fold_id": fold_id,
                "fit_seconds": item["fit_seconds"],
                "fit_rows": len(item["fit_rows"]),
                "query_rows": len(item["query_rows"]),
                "fit_raw_matrix_sha256": historical_matrix_hash(
                    item["matrices"].fit.matrix
                ),
                "query_raw_matrix_sha256": historical_matrix_hash(
                    item["matrices"].query.matrix
                ),
                "fit_encoded_matrix_sha256": historical_matrix_hash(
                    item["fit_encoded"]
                ),
                "query_encoded_matrix_sha256": historical_matrix_hash(
                    item["query_encoded"]
                ),
                "encoded_feature_names_sha256": json_sha(name_list),
                "encoded_feature_width": len(name_list),
                "model_params": item["pipeline"].named_steps["model"].get_params(),
                "pipeline_path": item["pipeline_path"].name,
                "pipeline_sha256": item["pipeline_sha256"],
                "scope_state_path": item["scope_state_path"].name,
                "scope_state_sha256": item["scope_state_sha256"],
                "prediction_replay_exact": True,
            }
        )
    oof.sort(key=lambda row: row["observation_id"])
    target_by_id = {
        str(row["observation_id"]): float(row["asking_price_vnd"]) for row in rows
    }
    scored = [
        {
            **row,
            "target_vnd": target_by_id[row["observation_id"]],
        }
        for row in oof
    ]
    y_true = np.asarray([row["target_vnd"] for row in scored], dtype=float)
    y_pred = np.asarray([row["prediction_vnd"] for row in scored], dtype=float)
    result = {
        "schema_version": "avm.data-v2.t00-baseline-fit-manifest.v1",
        "status": "FIVE_FOLD_OOF_FIT_COMPLETE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "data_anchor_id": protocol["data_anchor_id"],
        "cohort_manifest_sha256": sha256(root / COHORT / "cohort_manifest.json"),
        "protocol_sha256": sha256(root / PROTOCOL),
        "source_validation_sha256": sha256(root / SOURCE_VALIDATION),
        "preflight_evidence_sha256": sha256(preflight_path),
        "reviewer_gate_sha256": sha256(
            attempt / "review_attempt_001/reviewer_gate.json"
        ),
        "root_gate_sha256": sha256(attempt / "root_gate.json"),
        "fit_count": len(fold_outputs),
        "preprocessor_fit_count": len(fold_outputs),
        "candidate_rows": len(rows),
        "oof_rows": len(oof),
        "folds": fold_manifest,
        "oof_predictions_path": "candidate_attempt_001/oof_predictions.jsonl",
        "metrics": _metrics(y_true, y_pred),
        "metric_units": METRIC_UNITS,
        "heldout_target_or_raw_text_accessed": False,
    }
    (output_dir / "oof_predictions.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in oof
        ),
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "scored_oof_train_only.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in scored
        ),
        encoding="utf-8",
        newline="\n",
    )
    result["oof_predictions_sha256"] = sha256(output_dir / "oof_predictions.jsonl")
    result["scored_oof_sha256"] = sha256(output_dir / "scored_oof_train_only.jsonl")
    manifest_path = output_dir / "fit_manifest.json"
    manifest_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    result["fit_manifest_sha256"] = sha256(manifest_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--mode", choices=("preflight", "fit"), required=True)
    parser.add_argument("--attempt", type=Path, default=BASELINE)
    args = parser.parse_args()
    if args.mode == "preflight":
        result = preflight(args.root, args.attempt)
    else:
        result = fit(args.root, args.attempt)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
