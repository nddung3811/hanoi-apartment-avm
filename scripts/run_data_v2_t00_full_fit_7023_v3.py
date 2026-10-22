"""One-shot, gated full-DEV T00 deployment fit for the frozen 7023 cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas
import sklearn
import scipy
import threadpoolctl

from avm.data.lineage import load_anchor
from avm.modeling.deployment_t00 import predict_targetless_rows
from avm.modeling import geo_features_v3
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_fit_matrix, historical_matrix_hash
from avm.modeling.models import build_historical_pipeline, positive_target
from avm.modeling.preprocessing import fit_transform_scope

RUN = Path("reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1")
COHORT = RUN / "cohort"
PROTOCOL = COHORT / "full_fit_protocol_v4.json"
SOURCE_MANIFEST = COHORT / "full_fit_source_runtime_manifest_v4.json"
FULL_FIT_REVIEW_RECEIPT = COHORT / "full_fit_review_receipt_v1.json"
OOF_ATTEMPT = COHORT / "fit_attempt_002"
DEFAULT_ATTEMPT = COHORT / "full_fit_attempt_001"
ROOT_GATE = COHORT / "full_fit_root_gate.json"
ANCHOR = Path("configs/anchors/corrected_t00_20261010.toml")
SOURCE_PATHS = (
    "src/avm/__init__.py",
    "src/avm/data/__init__.py",
    "src/avm/data/lineage.py",
    "src/avm/modeling/__init__.py",
    "src/avm/modeling/deployment_t00.py",
    "src/avm/modeling/features/__init__.py",
    "src/avm/modeling/features/contracts.py",
    "src/avm/modeling/feature_f1_adapter.py",
    "src/avm/modeling/geo_features_v3.py",
    "src/avm/modeling/historical_t00.py",
    "src/avm/modeling/models.py",
    "src/avm/modeling/preprocessing.py",
    "src/avm/modeling/reference_features.py",
    "src/avm/modeling/snapshot_features_v3.py",
    "src/avm/modeling/snapshot_cohort.py",
    "src/avm/modeling/splits.py",
    "scripts/run_data_v2_t00_full_fit_7023_v3.py",
    "scripts/predict_data_v2_t00_7023.py",
    str(ANCHOR).replace("\\", "/"),
)
DATA_PATHS = (
    str(COHORT / "cohort_manifest.json").replace("\\", "/"),
    str(COHORT / "development_rows.jsonl").replace("\\", "/"),
    str(COHORT / "fold_assignments.jsonl").replace("\\", "/"),
    str(COHORT / "geo_source_availability_v1.json").replace("\\", "/"),
    str(COHORT / "cohort_reproduction_receipt_v2.json").replace("\\", "/"),
    str(COHORT / "baseline_protocol_v2.json").replace("\\", "/"),
    str(OOF_ATTEMPT / "candidate_attempt_001/fit_manifest.json").replace("\\", "/"),
    str(OOF_ATTEMPT / "review_attempt_001/review_receipt.json").replace("\\", "/"),
)
GATE_SCHEMA = "avm.final-trusted-dev.full-fit-root-gate.v1"
AUTHORIZATION = "ONE_FULL_DEV_7023_T00_DEPLOYMENT_FIT"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def runtime() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": joblib.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "threadpoolctl": threadpoolctl.__version__,
    }


def _pin_table(root: Path, paths: tuple[str, ...]) -> dict[str, str]:
    return {rel: sha256(root / Path(rel)) for rel in paths}


def write_draft(root: Path) -> None:
    """Create deterministic pin manifest and protocol draft; never fits."""
    root = root.resolve()
    source_pins = _pin_table(root, SOURCE_PATHS)
    data_pins = _pin_table(root, DATA_PATHS)
    source_manifest = {
        "schema_version": "avm.data-v2.full-fit-source-runtime-manifest.v1",
        "status": "DRAFT_FOR_INDEPENDENT_REVIEW",
        "runtime": runtime(),
        "source_pins": source_pins,
        "data_pins": data_pins,
        "dependency_scope": "direct T00 implementation, its inference adapter, and anchor; no network resources",
    }
    source_path = root / SOURCE_MANIFEST
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    oof_fit_path = root / OOF_ATTEMPT / "candidate_attempt_001/fit_manifest.json"
    oof_receipt_path = root / OOF_ATTEMPT / "review_attempt_001/review_receipt.json"
    if not oof_fit_path.is_file() or not oof_receipt_path.is_file():
        raise FileNotFoundError("reviewed_oof_fit_manifest_and_receipt_required_before_protocol_v3")
    protocol = {
        "schema_version": "avm.final-trusted-dev.full-fit-protocol.v1",
        "status": "DRAFT_FOR_INDEPENDENT_REVIEW",
        "authorization_required": AUTHORIZATION,
        "cohort_manifest_sha256": data_pins[str(COHORT / "cohort_manifest.json").replace("\\", "/")],
        "development_rows_sha256": data_pins[str(COHORT / "development_rows.jsonl").replace("\\", "/")],
        "fold_assignments_sha256": data_pins[str(COHORT / "fold_assignments.jsonl").replace("\\", "/")],
        "source_runtime_manifest_path": str(SOURCE_MANIFEST).replace("\\", "/"),
        "source_runtime_manifest_sha256": sha256(source_path),
        "oof_fit_manifest_path": str(OOF_ATTEMPT / "candidate_attempt_001/fit_manifest.json").replace("\\", "/"),
        "oof_review_receipt_path": str(OOF_ATTEMPT / "review_attempt_001/review_receipt.json").replace("\\", "/"),
        "oof_fit_manifest_sha256": sha256(oof_fit_path),
        "oof_review_receipt_sha256": sha256(oof_receipt_path),
        "full_fit_review_receipt_path": str(FULL_FIT_REVIEW_RECEIPT).replace("\\", "/"),
        "full_fit": {
            "rows": 7023,
            "logical_feature_count": 34,
            "preprocessor_fit_count": 1,
            "estimator_fit_count": 1,
            "target": "log(positive finite asking_price_vnd)",
            "training_reference_features": "build_fit_matrix / deterministic 5-fold cluster OOF references",
            "inference_reference_pool": "all DEV rows; query excludes rows sharing property_cluster_id, source_listing_id, or observation_id",
            "heldout_targets_authorized": False,
            "validation_or_test_targets_authorized": False,
            "seven_locked_fields": ["area_basis", "listing_floor", "listing_furniture", "listing_legal_status_claim", "listing_house_orientation", "listing_balcony_orientation", "listing_building_tower"],
            "query_contract": "positive finite area_m2; target-free 34-feature contract; known GEO values preserved; unavailable GEO stays missing",
        },
        "root_gate": {
            "schema_version": GATE_SCHEMA,
            "expected_status": "PASS",
            "authorization": AUTHORIZATION,
            "max_estimator_fits": 1,
            "max_preprocessor_fits": 1,
            "heldout_targets_authorized": False,
            "authorized_output_directory": str(DEFAULT_ATTEMPT).replace("\\", "/"),
            "required_object_paths": ["cohort_manifest", "development_rows", "fold_assignments", "reviewed_oof_fit_manifest", "reviewed_oof_receipt", "full_fit_protocol", "source_runtime_manifest", "full_fit_review_receipt"],
        },
        "output_path": str(DEFAULT_ATTEMPT).replace("\\", "/"),
    }
    (root / PROTOCOL).write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8", newline="\n")


def _require_object_pin(root: Path, obj: dict[str, Any], label: str) -> None:
    path = obj.get("path")
    digest = obj.get("sha256")
    if not isinstance(path, str) or not isinstance(digest, str):
        raise ValueError(f"root_gate_object_pin_invalid:{label}")
    file = root / Path(path)
    if not file.is_file() or sha256(file) != digest:
        raise ValueError(f"root_gate_object_pin_mismatch:{label}")


def _check_oof(root: Path, protocol: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fit_path = root / Path(protocol["oof_fit_manifest_path"])
    receipt_path = root / Path(protocol["oof_review_receipt_path"])
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if fit.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE" or fit.get("fit_count") != 5:
        raise ValueError("reviewed_oof_fit_manifest_not_complete")
    if receipt.get("status") != "PASS":
        raise ValueError("oof_review_receipt_not_pass")
    if receipt.get("fit_manifest_sha256") != sha256(fit_path):
        raise ValueError("oof_review_receipt_fit_manifest_pin_mismatch")
    if protocol.get("oof_fit_manifest_sha256") != sha256(fit_path):
        raise ValueError("full_fit_protocol_oof_manifest_pin_mismatch")
    if protocol.get("oof_review_receipt_sha256") != sha256(receipt_path):
        raise ValueError("full_fit_protocol_oof_receipt_pin_mismatch")
    return fit, receipt


def _validate(root: Path, attempt: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    protocol_path = root / PROTOCOL
    source_path = root / SOURCE_MANIFEST
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "DRAFT_FOR_INDEPENDENT_REVIEW":
        raise ValueError("full_fit_protocol_status_changed_from_frozen_draft")
    if protocol.get("source_runtime_manifest_sha256") != sha256(source_path):
        raise ValueError("source_runtime_manifest_protocol_pin_mismatch")
    if source.get("runtime") != runtime():
        raise ValueError("full_fit_runtime_pin_mismatch")
    for table in (source.get("source_pins", {}), source.get("data_pins", {})):
        for rel, digest in table.items():
            path = root / Path(rel)
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f"full_fit_source_pin_changed:{rel}")
    oof_fit, oof_receipt = _check_oof(root, protocol)
    review_path = root / FULL_FIT_REVIEW_RECEIPT
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if review.get("schema_version") != "avm.final-trusted-dev.full-fit-protocol-review.v1":
        raise ValueError("full_fit_protocol_review_receipt_schema_mismatch")
    if review.get("status") != "PASS":
        raise ValueError("full_fit_protocol_review_receipt_not_pass")
    if review.get("full_fit_protocol_sha256") != sha256(protocol_path):
        raise ValueError("full_fit_protocol_review_receipt_protocol_pin_mismatch")
    if review.get("source_runtime_manifest_sha256") != sha256(source_path):
        raise ValueError("full_fit_protocol_review_receipt_source_pin_mismatch")
    if review.get("runtime") != source.get("runtime"):
        raise ValueError("full_fit_protocol_review_receipt_runtime_mismatch")
    if review.get("source_pins") != source.get("source_pins"):
        raise ValueError("full_fit_protocol_review_receipt_source_pins_mismatch")
    if review.get("oof_review_receipt_sha256") != protocol.get("oof_review_receipt_sha256"):
        raise ValueError("full_fit_protocol_review_receipt_oof_pin_mismatch")
    gate_path = root / ROOT_GATE
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("schema_version") != GATE_SCHEMA or gate.get("status") != "PASS":
        raise ValueError("full_fit_root_gate_not_pass")
    expected = {
        "authorization": AUTHORIZATION,
        "max_estimator_fits": 1,
        "max_preprocessor_fits": 1,
        "heldout_targets_authorized": False,
        "authorized_output_directory": str(DEFAULT_ATTEMPT).replace("\\", "/"),
    }
    for key, value in expected.items():
        if gate.get(key) != value:
            raise ValueError(f"full_fit_root_gate_binding_mismatch:{key}")
    objects = gate.get("objects")
    if not isinstance(objects, dict):
        raise ValueError("full_fit_root_gate_objects_missing")
    for key in ("cohort_manifest", "development_rows", "fold_assignments", "reviewed_oof_fit_manifest", "reviewed_oof_receipt", "full_fit_protocol", "source_runtime_manifest", "full_fit_review_receipt"):
        _require_object_pin(root, objects.get(key, {}), key)
    if objects["reviewed_oof_fit_manifest"]["sha256"] != sha256(root / Path(protocol["oof_fit_manifest_path"])):
        raise ValueError("root_gate_oof_fit_pin_protocol_mismatch")
    if objects["reviewed_oof_receipt"]["sha256"] != sha256(root / Path(protocol["oof_review_receipt_path"])):
        raise ValueError("root_gate_oof_receipt_pin_protocol_mismatch")
    if objects["full_fit_review_receipt"]["sha256"] != sha256(root / FULL_FIT_REVIEW_RECEIPT):
        raise ValueError("root_gate_full_fit_review_receipt_pin_mismatch")
    rows = read_jsonl(root / Path(DATA_PATHS[1]))
    return protocol, {"gate": gate, "oof_fit": oof_fit, "oof_receipt": oof_receipt}, rows


def fit(root: Path, attempt: Path) -> dict[str, Any]:
    root, attempt = root.resolve(), attempt.resolve()
    if attempt != (root / DEFAULT_ATTEMPT).resolve():
        raise ValueError("full_fit_attempt_path_differs_from_root_authorized_output")
    if attempt.exists():
        raise FileExistsError("full_fit_attempt_exists_preserve_and_use_new_attempt")
    protocol, bound, rows = _validate(root, attempt)
    if len(rows) != 7023:
        raise ValueError("full_fit_development_row_count_mismatch")
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    contract = feature_contract(anchor.payload)
    if len(contract.logical_order) != 34:
        raise ValueError("full_fit_feature_contract_width_not_34")
    feature_rows = []
    for row in rows:
        for key in ("observation_id", "source_listing_id", "property_cluster_id"):
            if not row.get(key):
                raise ValueError(f"full_fit_row_missing_identity:{key}")
        adapted = {
            "observation_id": str(row["observation_id"]),
            "source_listing_id": str(row["source_listing_id"]),
            "property_cluster_id": str(row["property_cluster_id"]),
            "area_m2": row.get("area_m2"),
            "bedrooms": row.get("bedrooms"),
            "bathrooms": row.get("bathrooms"),
            "city": row.get("city"),
            "district": row.get("district"),
            "project_id": row.get("project_id"),
            "_geo_values": {field: row.get(field) for field in geo_features_v3.LOCATION_FIELDS + geo_features_v3.POI_FIELDS},
            "asking_price_vnd": row.get("asking_price_vnd"),
        }
        adapted.update({field: None for field in ("area_basis", "listing_floor", "listing_furniture", "listing_legal_status_claim", "listing_house_orientation", "listing_balcony_orientation", "listing_building_tower")})
        feature_rows.append(adapted)
    # Atomic attempt folder and a durable quota ledger before the sole .fit().
    attempt.mkdir(parents=True, exist_ok=False)
    shutil.copy2(root / ROOT_GATE, attempt / "full_fit_root_gate.json")
    snapshot = attempt / "source_snapshot"
    for relative in SOURCE_PATHS:
        destination = snapshot / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / Path(relative), destination)
    ledger = attempt / "fit_ledger.jsonl"
    with ledger.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"event": "full_fit_started", "preprocessor_fit_count": 0, "estimator_fit_count": 0, "started_at_utc": datetime.now(UTC).isoformat(), "root_gate_sha256": sha256(attempt / "full_fit_root_gate.json")}) + "\n")
    matrix = build_fit_matrix(feature_rows, contract)
    if matrix.matrix.shape != (7023, 34) or matrix.consumption_audit.get("row_count") != 7023:
        raise ValueError("full_fit_training_matrix_shape_mismatch")
    pipeline = build_historical_pipeline(contract, anchor.payload)
    with ledger.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"event": "preprocessor_fit_started", "preprocessor_fit_count": 1, "estimator_fit_count": 0, "at_utc": datetime.now(UTC).isoformat()}) + "\n")
    fit_encoded, _ = fit_transform_scope(pipeline.named_steps["preprocess"], matrix.matrix, matrix.matrix[:1])
    with ledger.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"event": "preprocessor_fit_completed", "preprocessor_fit_count": 1, "estimator_fit_count": 0, "at_utc": datetime.now(UTC).isoformat()}) + "\n")
        stream.write(json.dumps({"event": "estimator_fit_started", "preprocessor_fit_count": 1, "estimator_fit_count": 1, "at_utc": datetime.now(UTC).isoformat()}) + "\n")
    pipeline.named_steps["model"].fit(fit_encoded, np.log(positive_target(feature_rows)))
    with ledger.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"event": "estimator_fit_completed", "preprocessor_fit_count": 1, "estimator_fit_count": 1, "at_utc": datetime.now(UTC).isoformat()}) + "\n")
    if pipeline.named_steps["preprocess"].n_features_in_ != 34:
        raise ValueError("full_fit_preprocessor_input_width_mismatch")
    bundle_path = attempt / "trusted_dev_t00_bundle.joblib"
    manifest = {
        "schema_version": "avm.data-v2.full-dev-t00-deployment-manifest.v1",
        "status": "FULL_DEV_DEPLOYMENT_FIT_COMPLETE",
        "cohort_manifest_sha256": sha256(root / COHORT / "cohort_manifest.json"),
        "development_rows_sha256": sha256(root / COHORT / "development_rows.jsonl"),
        "fold_assignments_sha256": sha256(root / COHORT / "fold_assignments.jsonl"),
        "protocol_sha256": sha256(root / PROTOCOL),
        "source_runtime_manifest_sha256": sha256(root / SOURCE_MANIFEST),
        "root_gate_sha256": sha256(attempt / "full_fit_root_gate.json"),
        "reviewed_oof_fit_manifest_sha256": sha256(root / Path(protocol["oof_fit_manifest_path"])),
        "reviewed_oof_receipt_sha256": sha256(root / Path(protocol["oof_review_receipt_path"])),
        "data_anchor_id": "data_v2_closeout_7023_old_overlap_plus_new_proxy_v1",
        "development_rows": len(rows),
        "logical_feature_count": 34,
        "preprocessor_fit_count": 1,
        "estimator_fit_count": 1,
        "heldout_targets_authorized": False,
        "runtime": runtime(),
        "training_matrix_sha256": historical_matrix_hash(matrix.matrix),
        "encoded_feature_names": [str(n) for n in pipeline.named_steps["preprocess"].get_feature_names_out()],
        "training_reference_strategy": "5-fold property-cluster cross-fitted target-derived references",
        "query_reference_strategy": "full DEV target-derived reference pool, identity-excluded per query",
    }
    # Target-free smoke queries: self, shared source listing, shared property cluster.
    first = feature_rows[0]
    smoke_rows = [{k: v for k, v in first.items() if k != "asking_price_vnd"}]
    listing_query = dict(smoke_rows[0])
    listing_query.update({"observation_id": "smoke-listing-exclusion", "property_cluster_id": "smoke:listing-exclusion"})
    cluster_query = dict(smoke_rows[0])
    cluster_query.update({"observation_id": "smoke-cluster-exclusion", "source_listing_id": "smoke:cluster-exclusion"})
    smoke_rows.extend((listing_query, cluster_query))
    smoke_path = attempt / "inference_smoke_input_targetless.jsonl"
    smoke_path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in smoke_rows), encoding="utf-8", newline="\n")
    # In-memory prediction and identity-exclusion evidence before serialization.
    from avm.data.lineage import AnchorSpec
    from avm.modeling.historical_t00 import build_query_matrix
    expected_predictions = []
    expected_reference_removals = []
    for query in smoke_rows:
        donors = [r for r in feature_rows if r["property_cluster_id"] != query["property_cluster_id"] and r["source_listing_id"] != query["source_listing_id"] and r["observation_id"] != query["observation_id"]]
        if not donors:
            raise ValueError("inference_smoke_reference_pool_empty")
        expected_reference_removals.append(len(feature_rows) - len(donors))
        query_matrix, isolation = build_query_matrix(donors, [query], contract)
        if not isolation.get("passed") or any(isolation.get("overlap_counts", {}).values()):
            raise ValueError("inference_smoke_reference_identity_overlap")
        encoded = pipeline.named_steps["preprocess"].transform(query_matrix.matrix)
        expected_predictions.append(float(np.exp(pipeline.named_steps["model"].predict(encoded)[0])))
    joblib.dump({"schema_version": "avm.data-v2.full-dev-t00-deployment-bundle.v1", "pipeline": pipeline, "anchor_payload": anchor.payload, "reference_rows": feature_rows, "manifest": manifest}, bundle_path)
    cli_output_path = attempt / "inference_smoke_predictions.jsonl"
    subprocess.run(
        [sys.executable, str(root / "scripts/predict_data_v2_t00_7023.py"), "--bundle", str(bundle_path), "--input-jsonl", str(smoke_path), "--output-jsonl", str(cli_output_path)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    predictions = read_jsonl(cli_output_path)
    saved_predictions = np.asarray([item["predicted_total_price_vnd"] for item in predictions])
    if not np.array_equal(saved_predictions, np.asarray(expected_predictions)):
        raise ValueError("inference_smoke_in_memory_vs_saved_prediction_mismatch")
    single_predictions = []
    for index, query in enumerate(smoke_rows):
        single_input = attempt / f"inference_smoke_input_single_{index}.jsonl"
        single_output = attempt / f"inference_smoke_predictions_single_{index}.jsonl"
        single_input.write_text(json.dumps(query, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        subprocess.run(
            [sys.executable, str(root / "scripts/predict_data_v2_t00_7023.py"), "--bundle", str(bundle_path), "--input-jsonl", str(single_input), "--output-jsonl", str(single_output)],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        single_predictions.append(read_jsonl(single_output)[0]["predicted_total_price_vnd"])
    if not np.array_equal(saved_predictions, np.asarray(single_predictions)):
        raise ValueError("inference_smoke_cli_batch_single_mismatch")
    if predictions[1]["reference_identity_exclusion"]["rows_matching_query_listing"] < 1:
        raise ValueError("inference_smoke_listing_identity_exclusion_not_exercised")
    if predictions[2]["reference_identity_exclusion"]["rows_matching_query_cluster"] < 1:
        raise ValueError("inference_smoke_cluster_identity_exclusion_not_exercised")
    if any(item["reference_identity_exclusion"]["rows_matching_query_cluster_after"] or item["reference_identity_exclusion"]["rows_matching_query_listing_after"] or item["reference_identity_exclusion"]["rows_matching_query_observation_after"] for item in predictions):
        raise ValueError("inference_smoke_donor_identity_leaked_after_exclusion")
    invalid_area = dict(smoke_rows[0], area_m2=0)
    try:
        predict_targetless_rows(bundle_path, [invalid_area])
    except ValueError as exc:
        if "invalid_area_m2" not in str(exc):
            raise
    else:
        raise ValueError("inference_smoke_invalid_area_not_rejected")
    manifest["bundle_sha256"] = sha256(bundle_path)
    manifest["inference_smoke_exact_saved_loaded"] = True
    manifest["inference_smoke_subprocess_cli_batch_single_exact"] = True
    manifest["inference_smoke_expected_reference_rows_removed"] = expected_reference_removals
    manifest["inference_smoke_target_rows"] = 0
    manifest["smoke_prediction_vnd"] = predictions[0]["predicted_total_price_vnd"]
    manifest_path = attempt / "full_fit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    with ledger.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"event": "full_fit_completed", "preprocessor_fit_count": 1, "estimator_fit_count": 1, "bundle_sha256": sha256(bundle_path), "completed_at_utc": datetime.now(UTC).isoformat()}) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--write-draft", action="store_true")
    args = parser.parse_args()
    if args.write_draft:
        write_draft(args.root)
        print("full_fit_protocol_draft_written")
    else:
        print(json.dumps(fit(args.root, args.root / DEFAULT_ATTEMPT), indent=2))


if __name__ == "__main__":
    main()
