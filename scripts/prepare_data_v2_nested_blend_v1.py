"""No-fit preflight for a nested MR/M0 fixed arithmetic blend."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import sklearn

from avm.data.lineage import load_anchor
from avm.modeling.historical_t00 import historical_matrix_hash
from avm.modeling.m0_target_loader_v2 import read_fit_targets
from avm.modeling.nested_blend_v1 import (
    BLEND_WEIGHT_GRID_V1,
    build_nested_inner_matrices,
    grouped_inner_splits,
    identity_components,
)

COHORT_ROOT = Path("reports/avm/data_v2/run_20261012/candidate_attempt_004")
CONTROL_ROOT = Path(
    "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001"
)
GEO_ROOT = Path("reports/avm/round2_extension/run_20261012/geo_parity_attempt_001")
M0_ROOT = Path(
    "reports/avm/round2_extension/run_20261012/research_coordination_attempt_001/m0_noref_attempt_007"
)
ANCHOR_PATH = Path("configs/anchors/corrected_t00_20261010.toml")
DEV_FEATURE_ROWS = GEO_ROOT / "baseline_feature_rows.jsonl"
TARGET_KEY = "asking_price_vnd"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": joblib.__version__,
    }


def _verify_protocol(root: Path, protocol_path: Path) -> tuple[dict, dict[str, str]]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != "avm.round2-extension.nested-blend-protocol.v1":
        raise ValueError("blend_v1_protocol_schema_mismatch")
    if protocol.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("blend_v1_protocol_not_frozen")
    if protocol.get("runtime") != runtime_versions():
        raise ValueError("blend_v1_runtime_mismatch")
    for relative, expected in protocol.get("source_pins", {}).items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"blend_v1_source_pin_mismatch:{relative}")
    inputs = protocol.get("input_pins")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("blend_v1_input_pins_missing")
    for relative, expected in inputs.items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"blend_v1_input_pin_mismatch:{relative}")
    snapshot_path = root / protocol["source_snapshot_receipt_path"]
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot_sha = sha256(snapshot_path)
    snapshot_files = {item["path"]: item for item in snapshot.get("files", [])}
    if (
        snapshot.get("status") != "PASS"
        or snapshot.get("protocol_sha256") != sha256(protocol_path)
        or set(snapshot_files) != set(protocol["source_pins"])
    ):
        raise ValueError("blend_v1_source_snapshot_binding_mismatch")
    for relative, expected in protocol["source_pins"].items():
        item = snapshot_files[relative]
        copy = root / item["snapshot_path"]
        if (
            item.get("sha256") != expected
            or not copy.is_file()
            or sha256(copy) != expected
        ):
            raise ValueError(f"blend_v1_snapshot_copy_mismatch:{relative}")
    return protocol, {"protocol_sha256": sha256(protocol_path), "source_snapshot_receipt_sha256": snapshot_sha}


def _load_dev_feature_rows(root: Path, expected_ids: set[str]) -> list[dict[str, Any]]:
    path = root / DEV_FEATURE_ROWS
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = str(row.get("observation_id", ""))
            if identifier not in expected_ids:
                continue
            if identifier in seen:
                raise ValueError("blend_v1_duplicate_dev_feature_id")
            if TARGET_KEY in row:
                raise ValueError("blend_v1_covariate_source_contains_target")
            seen.add(identifier)
            rows.append(row)
    if seen != expected_ids:
        raise ValueError("blend_v1_dev_feature_id_set_mismatch")
    return rows


def _validate_target_free_identity_partition(rows: list[dict[str, Any]]) -> None:
    identity_components(rows)
    clusters_by_listing: dict[str, set[str]] = {}
    for row in rows:
        clusters_by_listing.setdefault(str(row["source_listing_id"]), set()).add(
            str(row["property_cluster_id"])
        )
    if any(len(clusters) > 1 for clusters in clusters_by_listing.values()):
        raise ValueError("blend_v1_listing_spans_multiple_clusters")


def _prediction_index(
    rows: list[dict[str, Any]], *, expected_ids: set[str], expected_folds: dict[str, int]
) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in rows:
        identifier = str(row["observation_id"])
        if identifier in values or identifier not in expected_ids:
            raise ValueError("blend_v1_prediction_id_duplicate_or_unexpected")
        if int(row["fold_id"]) != expected_folds[identifier]:
            raise ValueError("blend_v1_prediction_fold_mismatch")
        value = float(row["prediction_price_vnd"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("blend_v1_prediction_not_positive_finite")
        values[identifier] = value
    if set(values) != expected_ids:
        raise ValueError("blend_v1_prediction_id_coverage_mismatch")
    return values


def preflight(root: Path, protocol_path: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    protocol_path = (protocol_path if protocol_path.is_absolute() else root / protocol_path).resolve()
    output = (output if output.is_absolute() else root / output).resolve()
    if output.exists():
        raise FileExistsError("blend_v1_preflight_output_exists")
    protocol, bindings = _verify_protocol(root, protocol_path)
    cohort_rows_path = root / COHORT_ROOT / "development_rows.jsonl"
    fold_path = root / COHORT_ROOT / "fold_assignments.jsonl"
    target_source_path = cohort_rows_path
    folds = read_jsonl(fold_path)
    fold_by_id = {str(item["observation_id"]): int(item["fold_id"]) for item in folds}
    if len(fold_by_id) != 8035 or set(fold_by_id.values()) != set(range(5)):
        raise ValueError("blend_v1_frozen_fold_map_mismatch")
    feature_rows = _load_dev_feature_rows(root, set(fold_by_id))
    _validate_target_free_identity_partition(feature_rows)
    row_by_id = {str(row["observation_id"]): row for row in feature_rows}
    for fold_id in range(5):
        outer_query_ids = {identifier for identifier, value in fold_by_id.items() if value == fold_id}
        outer_fit_ids = set(fold_by_id) - outer_query_ids
        outer_fit = [row_by_id[identifier] for identifier in sorted(outer_fit_ids)]
        outer_query = [row_by_id[identifier] for identifier in sorted(outer_query_ids)]
        if {str(row["property_cluster_id"]) for row in outer_fit} & {
            str(row["property_cluster_id"]) for row in outer_query
        }:
            raise ValueError("blend_v1_outer_cluster_overlap")
        if {str(row["source_listing_id"]) for row in outer_fit} & {
            str(row["source_listing_id"]) for row in outer_query
        }:
            raise ValueError("blend_v1_outer_listing_overlap")

    baseline_manifest_path = root / CONTROL_ROOT / "fit_manifest.json"
    baseline_manifest = json.loads(baseline_manifest_path.read_text(encoding="utf-8"))
    baseline_predictions = read_jsonl(root / CONTROL_ROOT / "oof_predictions.jsonl")
    baseline_by_id = _prediction_index(
        baseline_predictions, expected_ids=set(fold_by_id), expected_folds=fold_by_id
    )
    m0_manifest_path = root / M0_ROOT / "candidate_attempt_001" / "fit_manifest.json"
    m0_manifest = json.loads(m0_manifest_path.read_text(encoding="utf-8"))
    m0_predictions = read_jsonl(
        root / M0_ROOT / "candidate_attempt_001" / "oof_predictions.jsonl"
    )
    m0_by_id = _prediction_index(
        m0_predictions, expected_ids=set(fold_by_id), expected_folds=fold_by_id
    )
    if (
        baseline_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE"
        or m0_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE"
        or baseline_manifest.get("cohort_rows") != 8035
        or m0_manifest.get("cohort_rows") != 8035
        or m0_manifest.get("raw_feature_count") != 30
        or m0_manifest.get("pipeline_fit_count") != 5
        or m0_manifest.get("preprocessor_fit_count") != 5
    ):
        raise ValueError("blend_v1_control_fit_manifest_mismatch")

    anchor = load_anchor(root / ANCHOR_PATH, repo_root=root)
    output.mkdir(parents=True)
    cache_dir = output / "inner_scope_cache"
    cache_dir.mkdir()
    details: list[dict[str, Any]] = []
    fit_target_decode_total = 0
    selection_target_decode_budget = 0
    for outer_fold in range(5):
        outer_query_ids = {identifier for identifier, value in fold_by_id.items() if value == outer_fold}
        outer_fit_ids = set(fold_by_id) - outer_query_ids
        outer_fit_covariates = [row_by_id[identifier] for identifier in sorted(outer_fit_ids)]
        inner_splits = grouped_inner_splits(outer_fit_covariates, n_splits=5, seed=42)
        seen_inner_query_ids: list[str] = []
        for inner_fold, (inner_fit_covariates, inner_query_covariates) in enumerate(inner_splits):
            fit_ids = {str(row["observation_id"]) for row in inner_fit_covariates}
            query_ids = {str(row["observation_id"]) for row in inner_query_covariates}
            if not fit_ids or not query_ids or (fit_ids | query_ids) != outer_fit_ids:
                raise ValueError("blend_v1_inner_scope_coverage_mismatch")
            if (fit_ids | query_ids) & outer_query_ids:
                raise ValueError("blend_v1_outer_query_entered_inner_scope")
            targets, target_stats = read_fit_targets(target_source_path, fit_ids)
            fit_rows = [
                {**row, TARGET_KEY: targets[str(row["observation_id"])]}
                for row in inner_fit_covariates
            ]
            query_rows = [dict(row) for row in inner_query_covariates]
            if any(TARGET_KEY in row for row in query_rows):
                raise ValueError("blend_v1_inner_query_target_present")
            fit_mr, query_mr, fit_m0, query_m0 = build_nested_inner_matrices(
                fit_rows, query_rows, anchor=anchor
            )
            if fit_mr.matrix.shape != (len(fit_ids), 34) or query_mr.matrix.shape != (
                len(query_ids),
                34,
            ):
                raise ValueError("blend_v1_inner_matrix_shape_mismatch")
            if fit_m0.shape != (len(fit_ids), 30) or query_m0.shape != (len(query_ids), 30):
                raise ValueError("blend_v1_inner_m0_shape_mismatch")
            if query_ids & outer_query_ids:
                raise ValueError("blend_v1_outer_query_in_inner_validation")
            seen_inner_query_ids.extend(sorted(query_ids))
            relative_cache = Path("inner_scope_cache") / f"outer_{outer_fold}_inner_{inner_fold}.joblib"
            cache_path = output / relative_cache
            cache_payload = {
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "fit_ids": sorted(fit_ids),
                "query_ids": sorted(query_ids),
                "fit_raw34": fit_mr.matrix,
                "query_raw34": query_mr.matrix,
                "fit_raw30": fit_m0,
                "query_raw30": query_m0,
                "fit_raw34_sha256": historical_matrix_hash(fit_mr.matrix),
                "query_raw34_sha256": historical_matrix_hash(query_mr.matrix),
                "fit_raw30_sha256": historical_matrix_hash(fit_m0),
                "query_raw30_sha256": historical_matrix_hash(query_m0),
                "fit_ids_sha256": json_sha(sorted(fit_ids)),
                "query_ids_sha256": json_sha(sorted(query_ids)),
                "fit_query_cluster_overlap_count": 0,
                "fit_query_listing_overlap_count": 0,
                "query_target_values_decoded": 0,
                "fit_target_values_decoded": len(targets),
                "fit_target_loader_stats": target_stats,
            }
            joblib.dump(cache_payload, cache_path, compress=0)
            details.append(
                {
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "fit_rows": len(fit_ids),
                    "query_rows": len(query_ids),
                    "fit_ids_sha256": cache_payload["fit_ids_sha256"],
                    "query_ids_sha256": cache_payload["query_ids_sha256"],
                    "fit_raw34_sha256": cache_payload["fit_raw34_sha256"],
                    "query_raw34_sha256": cache_payload["query_raw34_sha256"],
                    "fit_raw30_sha256": cache_payload["fit_raw30_sha256"],
                    "query_raw30_sha256": cache_payload["query_raw30_sha256"],
                    "cache_path": str(relative_cache).replace("\\", "/"),
                    "cache_sha256": sha256(cache_path),
                    "cache_bytes": cache_path.stat().st_size,
                    "fit_target_values_decoded": len(targets),
                    "query_target_values_decoded": 0,
                    "fit_query_cluster_overlap_count": 0,
                    "fit_query_listing_overlap_count": 0,
                    "inner_query_reference_pool": "this_scope_inner_fit_only",
                }
            )
            fit_target_decode_total += len(targets)
        if sorted(seen_inner_query_ids) != sorted(outer_fit_ids) or len(
            seen_inner_query_ids
        ) != len(set(seen_inner_query_ids)):
            raise ValueError("blend_v1_outer_fit_inner_query_coverage_mismatch")
        selection_target_decode_budget += len(outer_fit_ids)

    if len(details) != 25 or fit_target_decode_total != 128560 or selection_target_decode_budget != 32140:
        raise ValueError("blend_v1_scope_count_or_target_budget_mismatch")
    if baseline_by_id.keys() != m0_by_id.keys():
        raise ValueError("blend_v1_saved_outer_prediction_alignment_mismatch")
    evidence = {
        "schema_version": "avm.round2-extension.nested-blend-prefit.v1",
        "status": "PREFLIGHT_PASS_NO_FIT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_path": str(protocol_path.relative_to(root)).replace("\\", "/"),
        "protocol_sha256": bindings["protocol_sha256"],
        "source_snapshot_receipt_sha256": bindings["source_snapshot_receipt_sha256"],
        "input_pins": protocol["input_pins"],
        "cohort_manifest_sha256": protocol["input_pins"][str(COHORT_ROOT / "cohort_manifest.json").replace("\\", "/")],
        "geo_parity_receipt_sha256": protocol["input_pins"][str(GEO_ROOT / "parity_gate_receipt.json").replace("\\", "/")],
        "m0_fit_manifest_sha256": protocol["input_pins"][str(M0_ROOT / "candidate_attempt_001" / "fit_manifest.json").replace("\\", "/")],
        "t00_fit_manifest_sha256": protocol["input_pins"][str(CONTROL_ROOT / "fit_manifest.json").replace("\\", "/")],
        "rows": 8035,
        "outer_fold_count": 5,
        "inner_group_fold_count_per_outer_fit": 5,
        "inner_scope_count": len(details),
        "planned_estimator_fits": 50,
        "planned_preprocessor_fits": 50,
        "completed_dev_estimator_fits": 0,
        "completed_dev_preprocessor_fits": 0,
        "target_budget": {
            "distinct_dev_target_ids": 8035,
            "inner_validation_selection_target_row_scope_uses": selection_target_decode_budget,
            "inner_fit_target_values_decoded_for_nested_mr_references": fit_target_decode_total,
            "query_targets_decoded_in_prefit": 0,
            "outer_query_targets_decoded": 0,
            "heldout_targets_or_text_accessed": False,
        },
        "weight_grid": list(BLEND_WEIGHT_GRID_V1),
        "weight_selection": "inner pooled OOF MAPE; ties within 1e-12 choose greatest MR weight",
        "outer_predictions": "reuse sealed T00 and M0 outer OOF; no outer refit",
        "blend_unit": "VND arithmetic",
        "inner_scopes": details,
        "scope_cache_dir": str((output / "inner_scope_cache").relative_to(root)).replace("\\", "/"),
        "selection_or_prediction_computed": False,
        "metrics_or_scoring_computed": False,
        "heldout_targets_or_text_accessed": False,
        "input_pins_verified": True,
        "source_pins_verified": True,
    }
    evidence_path = output / "preflight_evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    preflight(args.root, args.protocol, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

