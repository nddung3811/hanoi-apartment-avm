"""Root-gated, single full-DEV fit for the frozen 7,023-row T00 cohort.

This command consumes development rows only. It does not open validation/test
partitions, and refuses to read the target until all root-gate pins pass.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import sklearn

from avm.data.lineage import AnchorSpec
from avm.modeling import geo_features_v3
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_fit_matrix, historical_matrix_hash
from avm.modeling.models import build_historical_pipeline, model_config, positive_target
from avm.modeling.preprocessing import fit_transform_scope


SCHEMA = "avm.data-v2.full-dev-t00-deployment-bundle.v1"
GATE_SCHEMA = "avm.final-trusted-dev.full-fit-root-gate.v1"
EXPECTED_DATA_ANCHOR = "data_v2_closeout_7023_old_overlap_plus_new_proxy_v1"
SEVEN_UNKNOWN = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)
GEO_FIELDS = geo_features_v3.LOCATION_FIELDS + geo_features_v3.POI_FIELDS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"json_root_not_object:{path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"jsonl_row_not_object:{line_no}")
                rows.append(row)
    return rows


def _reference(gate: dict[str, Any], key: str, repo: Path) -> Path:
    value = gate.get(key)
    if not isinstance(value, dict) or not isinstance(value.get("path"), str):
        raise ValueError(f"root_gate_missing_{key}")
    if not isinstance(value.get("sha256"), str):
        raise ValueError(f"root_gate_missing_{key}_sha256")
    path = (repo / value["path"]).resolve()
    try:
        path.relative_to(repo.resolve())
    except ValueError as exc:
        raise ValueError(f"root_gate_path_escapes_repo:{key}") from exc
    if sha256(path) != value["sha256"]:
        raise ValueError(f"root_gate_pin_mismatch:{key}")
    return path


def validate_gate(gate_path: Path, repo: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    gate = read_json(gate_path)
    if gate.get("schema_version") != GATE_SCHEMA or gate.get("status") != "PASS":
        raise ValueError("deployment_root_gate_not_pass")
    if gate.get("authorization") != "ONE_FULL_DEV_7023_T00_DEPLOYMENT_FIT":
        raise ValueError("deployment_root_gate_authorization_mismatch")
    if gate.get("max_estimator_fits") != 1 or gate.get("max_preprocessor_fits") != 1:
        raise ValueError("deployment_root_gate_fit_count_mismatch")
    if gate.get("heldout_targets_authorized") is not False:
        raise ValueError("deployment_root_gate_heldout_flag_invalid")
    refs = {
        key: _reference(gate, key, repo)
        for key in (
            "cohort_manifest",
            "development_rows",
            "fold_assignments",
            "reviewed_oof_fit_manifest",
            "reviewed_oof_receipt",
            "full_fit_protocol",
            "source_runtime_manifest",
        )
    }
    manifest = read_json(refs["cohort_manifest"])
    if manifest.get("data_anchor_id") != EXPECTED_DATA_ANCHOR:
        raise ValueError("deployment_cohort_anchor_mismatch")
    counts = manifest.get("counts", {})
    groups = manifest.get("scope_decision", {}).get("counts", {})
    if counts.get("development_rows") != 7023 or groups.get("new_clean") != 1002:
        raise ValueError("deployment_cohort_scope_count_mismatch")
    fit_manifest = read_json(refs["reviewed_oof_fit_manifest"])
    oof_review = read_json(refs["reviewed_oof_receipt"])
    if fit_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE":
        raise ValueError("deployment_oof_fit_not_complete")
    if fit_manifest.get("oof_rows") != 7023 or fit_manifest.get("fit_count") != 5:
        raise ValueError("deployment_oof_fit_scope_mismatch")
    if oof_review.get("status") != "PASS":
        raise ValueError("deployment_oof_review_not_pass")
    protocol = read_json(refs["full_fit_protocol"])
    if protocol.get("schema_version") != "avm.final-trusted-dev.full-fit-protocol.v1":
        raise ValueError("deployment_protocol_schema_mismatch")
    if protocol.get("status") != "REVIEWED" or protocol.get("data_anchor_id") != EXPECTED_DATA_ANCHOR:
        raise ValueError("deployment_protocol_not_reviewed_or_wrong_scope")
    return gate, refs


def adapt_training_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply the pinned closeout `_feature_rows` mapping with no extra inputs."""

    output: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, row in enumerate(rows):
        identifier = str(row.get("observation_id") or "")
        if not identifier or identifier in ids:
            raise ValueError(f"deployment_training_observation_id_invalid:{index}")
        ids.add(identifier)
        if row.get("partition") not in (None, "train", "development"):
            raise ValueError(f"deployment_training_non_dev_partition:{index}")
        feature_row = {
            "observation_id": identifier,
            "source_listing_id": str(row["source_listing_id"]),
            "property_cluster_id": str(row["property_cluster_id"]),
            "area_m2": row.get("area_m2"),
            "bedrooms": row.get("bedrooms"),
            "bathrooms": row.get("bathrooms"),
            "city": row.get("city"),
            "district": row.get("district"),
            "project_id": row.get("project_id"),
            "_geo_values": {field: row.get(field) for field in GEO_FIELDS},
            "asking_price_vnd": row.get("asking_price_vnd"),
        }
        feature_row.update({field: None for field in SEVEN_UNKNOWN})
        output.append(feature_row)
    if len(output) != 7023:
        raise ValueError("deployment_training_row_count_not_7023")
    return output


def runtime_manifest() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": importlib.metadata.version("joblib"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-gate", required=True, type=Path)
    parser.add_argument("--cohort-dir", required=True, type=Path)
    parser.add_argument("--anchor", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    output = args.output_dir.resolve()
    try:
        output.relative_to(repo)
    except ValueError as exc:
        raise ValueError("deployment_output_must_be_inside_repo") from exc
    if output.exists():
        raise FileExistsError("deployment_output_dir_exists_no_overwrite")

    # Gate validation uses only metadata and hashes. The target-bearing DEV
    # rows are opened only after it succeeds.
    gate, refs = validate_gate(args.root_gate.resolve(), repo)
    expected_cohort = (repo / args.cohort_dir).resolve()
    if refs["cohort_manifest"] != expected_cohort / "cohort_manifest.json":
        raise ValueError("deployment_cohort_dir_root_gate_mismatch")
    if refs["development_rows"] != expected_cohort / "development_rows.jsonl":
        raise ValueError("deployment_development_rows_root_gate_mismatch")
    if refs["fold_assignments"] != expected_cohort / "fold_assignments.jsonl":
        raise ValueError("deployment_folds_root_gate_mismatch")
    anchor_path = (repo / args.anchor).resolve()
    anchor_payload = tomllib.loads(anchor_path.read_text(encoding="utf-8"))
    anchor = AnchorSpec(anchor_path, repo, anchor_payload)
    if len(feature_contract(anchor.payload).logical_order) != 34:
        raise ValueError("deployment_anchor_feature_count_not_34")

    output.mkdir(parents=True, exist_ok=False)
    event_path = output / "fit_events.jsonl"
    fit_count = 0
    preprocessor_fit_count = 0
    try:
        dev_source = read_jsonl(refs["development_rows"])
        rows = adapt_training_rows(dev_source)
        del dev_source
        matrices = build_fit_matrix(rows, feature_contract(anchor.payload))
        if matrices.matrix.shape != (7023, 34):
            raise ValueError("deployment_fit_matrix_shape_mismatch")
        pipeline = build_historical_pipeline(feature_contract(anchor.payload), anchor.payload)
        preprocess = pipeline.named_steps["preprocess"]
        fit_encoded = preprocess.fit_transform(matrices.matrix)
        preprocessor_fit_count += 1
        if preprocessor_fit_count != 1:
            raise ValueError("deployment_preprocessor_fit_count_mismatch")
        with event_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({"event": "preprocessor_fit_completed", "count": preprocessor_fit_count}) + "\n")
        target = positive_target(rows)
        pipeline.named_steps["model"].fit(fit_encoded, np.log(target))
        fit_count += 1
        if fit_count != 1:
            raise ValueError("deployment_estimator_fit_count_mismatch")
        manifest = {
            "schema_version": "avm.final-trusted-dev.full-fit-manifest.v1",
            "status": "FULL_DEV_7023_FIT_COMPLETE_RESEARCH_ONLY",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "authorization": {
                "root_gate_sha256": sha256(args.root_gate.resolve()),
                "root_gate_authorization": gate["authorization"],
                "heldout_targets_or_source_text_accessed": False,
            },
            "data_anchor_id": EXPECTED_DATA_ANCHOR,
            "cohort_manifest_sha256": sha256(refs["cohort_manifest"]),
            "development_rows_sha256": sha256(refs["development_rows"]),
            "fold_assignments_sha256": sha256(refs["fold_assignments"]),
            "reviewed_oof_fit_manifest_sha256": sha256(refs["reviewed_oof_fit_manifest"]),
            "reviewed_oof_receipt_sha256": sha256(refs["reviewed_oof_receipt"]),
            "full_fit_protocol_sha256": sha256(refs["full_fit_protocol"]),
            "runtime_manifest_sha256": sha256(refs["source_runtime_manifest"]),
            "anchor_path": str(anchor_path.relative_to(repo)),
            "anchor_sha256": sha256(anchor_path),
            "feature_contract": {
                "feature_set": feature_contract(anchor.payload).feature_set,
                "logical_order": list(feature_contract(anchor.payload).logical_order),
                "logical_count": 34,
            },
            "model_config": model_config(anchor.payload),
            "runtime": runtime_manifest(),
            "fit_count": fit_count,
            "preprocessor_fit_count": preprocessor_fit_count,
            "training_rows": len(rows),
            "fit_raw_matrix_sha256": historical_matrix_hash(matrices.matrix),
            "fit_encoded_shape": list(fit_encoded.shape),
            "encoded_feature_names_sha256": hashlib.sha256(
                json.dumps(
                    [str(v) for v in preprocess.get_feature_names_out()],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "reference_policy": "OOF five-fold grouped references for training features; full DEV target pool at inference with self/listing/cluster exclusion",
            "source_mapping": "scripts/run_data_v2_t00_closeout_7023_v1.py::_feature_rows field mapping; seven semantic slots locked UNKNOWN; GEO values from materialized row allowlist",
        }
        bundle = {
            "schema_version": SCHEMA,
            "manifest": manifest,
            "pipeline": pipeline,
            "anchor_payload": anchor_payload,
            "reference_rows": rows,
        }
        joblib.dump(bundle, output / "deployment_bundle.joblib", compress=3)
        (output / "deployment_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with event_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({"event": "deployment_bundle_written", "fit_count": fit_count, "preprocessor_fit_count": preprocessor_fit_count}) + "\n")
    except Exception as exc:
        with event_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({"event": "fit_aborted", "error_type": type(exc).__name__, "error": str(exc)}) + "\n")
        raise


if __name__ == "__main__":
    main()
