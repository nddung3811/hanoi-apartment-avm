"""Run TASK 12 comparable-v2 candidates on the pinned full-F2 fold contract."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from avm.modeling import reference_features, snapshot_features_v3, snapshot_protocol_v3
from avm.modeling.luna_12_comparable_v2 import (
    F2_FEATURE_SET,
    INNER_FOLDS,
    LIGHTGBM_CONFIG,
    RELIABILITY_NUMERIC_FIELDS,
    SEED,
    VARIANTS,
    ReferenceEngine,
    cluster_weighted_metrics,
    coordinate_map,
    cross_fitted_references,
    feature_order,
    fit_predict,
    metrics,
    paired_cluster_bootstrap,
    sha256_file,
    slice_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "run_20261009T153000Z"
OUT = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_12_comparable_v2" / RUN_ID

ADAPTED_PATH = ROOT / "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
GEO_OVERLAY_PATH = ROOT / "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/geo_overlay.json"
COHORT_PATH = ROOT / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
FOLD_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
BASELINE_MANIFEST_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/manifest.json"
BASELINE_SUMMARY_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/summary.json"
PROJECT_ALLOWLIST_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/08b_project_coordinate_offset_audit/run_20261008T124302Z_final/project_only_allowlist.json"
PROJECT_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/08b_project_coordinate_offset_audit/run_20261008T124302Z_final/handoff.json"
PROJECT_MANIFEST_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/08b_project_coordinate_offset_audit/run_20261008T124302Z_final/manifest.json"
WAVE_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave/handoff.json"
WAVE_RESULTS_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave/results_available.json"
WAVE_MANIFEST_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave/manifest.json"
AFTER10_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave/after_task10/handoff.json"
TASK10_MANIFEST_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_10_reference_diagnostics/run_20261009T044556Z/manifest.json"
TASK10_CONTRACT_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_10_reference_diagnostics/run_20261009T044556Z/fold_reference_contract.json"
INPUT_EXPORT_MAP_PATH = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"

EXPECTED = {
    "adapted_modeling_view": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "geo_overlay": "e780410857226cb09e2f6919efd27b6c42a4e93cd55ee89571e1d132fb0b195f",
    "cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "baseline_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "project_allowlist": "0b0e7ef2671417a8ae7aa9935dbf0b8c83a4da88bc9c86e8c8ae261c01eb647a",
    "project_handoff": "d261e169ceeb196bc0f5b2d8e5da68877c877d0fd7baf0e2119bd89bc1d20aad",
    "project_manifest": "23cb19cf5c7825111b90d57cf15afb3c828b54d7b88dec34cf13fd9132b36841",
    "wave_handoff": "60527ca1144712eddd462cc3807218a4af8ff14e0d38f0a56dea78bde1e0bcb3",
    "wave_results": "8425daf8053566229a8f5369988b5298bc66eb0c0011e0039d755c95e0345469",
    "wave_manifest": "bb4ca448301a86588e9623474d79903ecd2c2c1b9a32702024245b01c55756d4",
    "after10_handoff": "bc1a7ba178f9062c27d7529e1f9d9331a133c586f2db0087ff4b92a087e5237b",
    "task10_manifest": "fc02b24dbb4128d0f42bf7201c38fc485451a264c95c06a6c1b284cc74091418",
    "task10_contract": "c407a5ef7f5a1277269002b830eca0671a51515235dfe8caa75c938cd5d30b69",
}
EXPECTED_BASELINE_METRICS = {
    "validation_MAPE_pct": 10.585980416939343,
    "oof_MAPE_pct": 11.804843363940046,
}
LOCKED_CODE_HASHES = {
    "src/avm/modeling/geo_features_v3.py": "e9af4b2fc5c5019271c80f7567078f682b6333afd511e9ea4ef4e9ea2d3dfa69",
    "src/avm/modeling/reference_features.py": "cfd6eef916096b546cc8320d521e7fb82e78bdc52628d847bc786b0e865361c0",
    "src/avm/modeling/snapshot_features_v3.py": "2fbad64fa7dc049c7ab9c37d05a306a76cd6ada2fdd74b2cb5ed5e5cb9436561",
    "src/avm/modeling/snapshot_protocol_v3.py": "a01c35af59e8c19157f0cb3e5db40e233966a3eb9b2c15d7680bfbc2c114e313",
}
ANCHOR_CONFIG = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
}


def read_json(path: Path) -> Any:
    try:
        import orjson

        return orjson.loads(path.read_bytes())
    except ImportError:
        return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def verify_fixed_hashes() -> dict[str, Any]:
    paths = {
        "adapted_modeling_view": ADAPTED_PATH,
        "geo_overlay": GEO_OVERLAY_PATH,
        "cohort": COHORT_PATH,
        "fold_manifest": FOLD_PATH,
        "baseline_manifest": BASELINE_MANIFEST_PATH,
        "project_allowlist": PROJECT_ALLOWLIST_PATH,
        "project_handoff": PROJECT_HANDOFF_PATH,
        "project_manifest": PROJECT_MANIFEST_PATH,
        "wave_handoff": WAVE_HANDOFF_PATH,
        "wave_results": WAVE_RESULTS_PATH,
        "wave_manifest": WAVE_MANIFEST_PATH,
        "after10_handoff": AFTER10_HANDOFF_PATH,
        "task10_manifest": TASK10_MANIFEST_PATH,
        "task10_contract": TASK10_CONTRACT_PATH,
    }
    checks = {}
    for name, path in paths.items():
        observed = sha256_file(path)
        expected = EXPECTED[name]
        checks[name] = {"path": relative(path), "expected": expected, "observed": observed, "match": observed == expected}
        if observed != expected:
            raise ValueError(f"Pinned input/helper hash mismatch: {name}")
    return checks


def verify_handoff_artifacts() -> dict[str, Any]:
    handoff = read_json(WAVE_HANDOFF_PATH)
    results = read_json(WAVE_RESULTS_PATH)
    checks = []
    for item in handoff.get("source_pins", []) + handoff.get("verified_delivery_outputs", []):
        path = ROOT / str(item["path"])
        observed = sha256_file(path)
        checks.append({"path": relative(path), "expected": item["sha256"], "observed": observed, "match": observed == item["sha256"]})
        if observed != item["sha256"]:
            raise ValueError(f"Reference-wave handoff artifact hash mismatch: {item['path']}")
    if results.get("metrics", [{}])[0].get("variant") != "U0":
        raise ValueError("results_available anchor is not U0")
    return {"handoff_status": handoff.get("status"), "results_schema": results.get("schema_version"), "checked_count": len(checks), "all_match": True, "checks": checks}


def verify_export_map() -> dict[str, Any]:
    payload = read_json(INPUT_EXPORT_MAP_PATH)
    checks = []
    for source, item in sorted((payload.get("exports") or {}).items()):
        raw_path = Path(str(item["export_path"]))
        path = raw_path if raw_path.is_absolute() else ROOT / raw_path
        observed = sha256_file(path)
        expected = str(item["sha256"])
        checks.append({"source": source, "path": relative(path), "expected": expected, "observed": observed, "match": observed == expected})
        if observed != expected:
            raise ValueError(f"Pinned EPERM export mismatch: {source}")
    return {"path": relative(INPUT_EXPORT_MAP_PATH), "sha256": sha256_file(INPUT_EXPORT_MAP_PATH), "all_match": True, "checks": checks}


def verify_code_hashes() -> dict[str, Any]:
    checks = {}
    for relative_path, expected in LOCKED_CODE_HASHES.items():
        path = ROOT / relative_path
        observed = sha256_file(path)
        checks[relative_path] = {"expected": expected, "observed": observed, "match": observed == expected}
        if observed != expected:
            raise ValueError(f"Locked helper drift: {relative_path}")
    checks["src/avm/modeling/luna_12_comparable_v2.py"] = {"observed": sha256_file(ROOT / "src/avm/modeling/luna_12_comparable_v2.py"), "owned_new_module": True}
    checks["scripts/run_luna_12_comparable_v2.py"] = {"observed": sha256_file(Path(__file__).resolve()), "owned_new_cli": True}
    return checks


def load_rows_and_coordinates(
    fold_manifest: dict[str, Any], cohort: dict[str, Any], project_allowlist: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    adapted = read_json(ADAPTED_PATH)
    geo = read_json(GEO_OVERLAY_PATH)
    geo_records = {str(item["observation_id"]): item for item in geo["records"]}
    if len(geo_records) != len(geo["records"]):
        raise ValueError("GEO overlay observation IDs are not unique")
    train_ids = {str(item) for fold in fold_manifest["folds"] for item in fold["fit_ids"] + fold["oof_ids"]}
    validation_ids = {str(item) for item in cohort["partitions"]["validation"]["b_ids"]}
    allowed = train_ids | validation_ids
    rows = []
    project_by_id = {str(item["observation_id"]): item for item in project_allowlist.get("records", [])}
    listing_coord_count = 0
    project_coord_count = 0
    for raw in adapted["records"]:
        observation_id = str(raw["observation_id"])
        if observation_id not in allowed:
            continue
        if raw.get("partition") not in {"train", "validation"}:
            raise ValueError("A non-train/validation row entered model plane")
        row = dict(raw)
        overlay = geo_records.get(observation_id)
        if overlay is None or str(overlay.get("source_listing_id")) != str(row.get("source_listing_id")):
            raise ValueError(f"GEO join mismatch: {observation_id}")
        row["_geo_values"] = dict(overlay.get("geo_values") or {})
        row["_geo_coordinate"] = dict(overlay.get("geo_coordinate") or {})
        reference_coordinate = None
        coordinate_status = row["_geo_coordinate"].get("coordinate_resolution_status")
        if coordinate_status == "listing_valid":
            latitude = row["_geo_coordinate"].get("latitude")
            longitude = row["_geo_coordinate"].get("longitude")
            if latitude is not None and longitude is not None:
                reference_coordinate = {"latitude": float(latitude), "longitude": float(longitude), "scope": "listing_valid"}
                listing_coord_count += 1
        if reference_coordinate is None:
            project = project_by_id.get(observation_id)
            pin = (project or {}).get("project_evidence", {}).get("map_pin")
            if project and project.get("status") == "candidate_only_not_model_input" and isinstance(pin, dict) and pin.get("latitude") is not None and pin.get("longitude") is not None:
                reference_coordinate = {"latitude": float(pin["latitude"]), "longitude": float(pin["longitude"]), "scope": "project_allowlist"}
                project_coord_count += 1
        row["_reference_coordinate"] = reference_coordinate
        row["_reference_project_id"] = snapshot_features_v3._trusted_project_id(row)
        rows.append(row)
    by_id = {str(row["observation_id"]): row for row in rows}
    if len(by_id) != len(rows) or len(rows) != 5021:
        raise ValueError(f"Expected train+validation 5,021 rows, got {len(rows)}")
    return rows, {
        "rows": len(rows),
        "train_rows": sum(row.get("partition") == "train" for row in rows),
        "validation_rows": sum(row.get("partition") == "validation" for row in rows),
        "listing_valid_reference_coordinates": listing_coord_count,
        "project_allowlist_reference_coordinates": project_coord_count,
        "test_rows_loaded": 0,
        "test_targets_used": False,
        "project_allowlist_rows_used": project_coord_count,
    }


def baseline_references(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index = reference_features.ReferenceIndex(
        snapshot_features_v3.reference_rows_for_model(fit_rows), smoothing_strength=0.0
    )
    values = index.transform(snapshot_features_v3.reference_rows_for_model(query_rows))
    return {
        str(item["observation_id"]): {
            "reference_ppsqm_log": math_log(item.get("reference_ppsqm")),
            "fallback_level": item.get("fallback_level"),
            "support_clusters": int(item.get("support_cluster_count", 0)),
            "reference_support_clusters_log1p": item.get("log1p_support_cluster_count"),
            "baseline_total_price_vnd": item.get("baseline_total_price_vnd"),
            "area_times_reference_price_log": math_log(item.get("baseline_total_price_vnd")),
            "reference_variant": "U0",
        }
        for item in values
    }


def math_log(value: Any) -> float | None:
    return math.log(float(value)) if value is not None and float(value) > 0 else None


def metrics_for_variants(rows: list[dict[str, Any]], predictions: dict[str, np.ndarray]) -> dict[str, Any]:
    return {
        variant: {"row_weighted": metrics(rows, values), "cluster_weighted": cluster_weighted_metrics(rows, values)}
        for variant, values in predictions.items()
    }


def attach_prediction_records(
    rows: list[dict[str, Any]],
    predictions: dict[str, np.ndarray],
    refs: dict[str, dict[str, dict[str, Any]]],
    base_refs: dict[str, dict[str, Any]],
    *,
    fold: int | None,
    reference_fit_scope: dict[str, Any],
) -> list[dict[str, Any]]:
    output = []
    for index, row in enumerate(rows):
        observation_id = str(row["observation_id"])
        for variant, values in predictions.items():
            ref = refs[variant][observation_id]
            base = base_refs[observation_id]
            coordinate = row.get("_reference_coordinate") or {}
            output.append(
                {
                    "observation_id": observation_id,
                    "source_listing_id": row.get("source_listing_id"),
                    "property_cluster_id": row.get("property_cluster_id"),
                    "partition": row.get("partition"),
                    "fold": fold,
                    "variant": variant,
                    "asking_price_vnd": float(row["asking_price_vnd"]),
                    "prediction_vnd": float(values[index]),
                    "city": row.get("city"),
                    "project_id_seen": bool(row.get("_reference_project_id")),
                    "original_geo_scope": "GEO_present" if (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status") == "listing_valid" else "GEO_missing",
                    "reference_coordinate_scope": coordinate.get("scope"),
                    "original_reference_fallback_level": base.get("fallback_level"),
                    "original_reference_support_clusters": base.get("support_clusters", 0),
                    "reference_fallback_level": ref.get("fallback_level"),
                    "current_reference_level_v2": ref.get("reference_level_v2") if variant != "U0" else None,
                    "reference_support_clusters": ref.get("support_clusters", 0),
                    "reference_iqr_logppsqm": ref.get("iqr_logppsqm"),
                    "reference_mad_logppsqm": ref.get("mad_logppsqm"),
                    "reference_dispersion_logppsqm": ref.get("dispersion_logppsqm"),
                    "reference_shrinkage_weight": ref.get("shrinkage_weight"),
                    "structure_distance_missing_bed": ref.get("structure_distance_missing_bed", False),
                    "structure_candidate_count": ref.get("structure_candidate_count", 0),
                    "structure_selected_count": ref.get("structure_selected_count", 0),
                    "spatial_candidate_count_within_radius": ref.get("spatial_candidate_count_within_radius", 0),
                    "spatial_selected_count": ref.get("spatial_selected_count", 0),
                    "spatial_distance_max_m": ref.get("spatial_distance_max_m"),
                    "reference_provenance": {
                        **reference_fit_scope,
                        "variant": variant,
                        "query_target_used": False,
                        "query_cluster_excluded": True,
                        "same_listing_revisions_excluded": variant != "U0",
                        "reference_fit_scope_coordinate_sources": ["listing_valid", "project_allowlist"] if variant != "U0" else [],
                    },
                }
            )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def current_level_slices(rows: list[dict[str, Any]], prediction_records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for record in prediction_records:
        by_variant.setdefault(record["variant"], []).append(record)
    for variant, records in by_variant.items():
        groups: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            level = record.get("current_reference_level_v2") or "U0_locked"
            groups.setdefault(str(level), []).append(record)
        result[variant] = {}
        for level, group in sorted(groups.items()):
            group_rows = [next(row for row in rows if str(row["observation_id"]) == rec["observation_id"]) for rec in group]
            result[variant][level] = metrics(group_rows, np.asarray([rec["prediction_vnd"] for rec in group], dtype=float))
    return result


def main() -> None:
    started = time.time()
    if OUT.exists():
        raise FileExistsError(f"Output exists: {OUT}")
    fixed_checks = verify_fixed_hashes()
    handoff_checks = verify_handoff_artifacts()
    export_checks = verify_export_map()
    code_checks = verify_code_hashes()
    fold = read_json(FOLD_PATH)
    cohort = read_json(COHORT_PATH)
    contract = read_json(TASK10_CONTRACT_PATH)
    project_allowlist = read_json(PROJECT_ALLOWLIST_PATH)
    if contract.get("fold_manifest_sha256") != EXPECTED["fold_manifest"] or contract.get("baseline_manifest_sha256") != EXPECTED["baseline_manifest"]:
        raise ValueError("Task10 fold-reference contract does not point to pinned baseline/folds")
    if contract.get("test_partition_loaded") is not False or contract.get("test_targets_used") is not False:
        raise ValueError("Task10 contract violates test boundary")
    rows, load_audit = load_rows_and_coordinates(fold, cohort, project_allowlist)
    by_id = {str(row["observation_id"]): row for row in rows}
    train_rows = [row for row in rows if row.get("partition") == "train"]
    validation_rows = [row for row in rows if row.get("partition") == "validation"]
    train_ids = {str(row["observation_id"]) for row in train_rows}
    fold_audit = []
    for fold_info in fold["folds"]:
        fit_ids = {str(item) for item in fold_info["fit_ids"]}
        oof_ids = {str(item) for item in fold_info["oof_ids"]}
        if fit_ids | oof_ids != train_ids or fit_ids & oof_ids:
            raise ValueError(f"Fold ID contract failed for fold {fold_info['fold']}")
        fit_clusters = {str(by_id[item]["property_cluster_id"]) for item in fit_ids}
        oof_clusters = {str(by_id[item]["property_cluster_id"]) for item in oof_ids}
        fit_listings = {str(by_id[item].get("source_listing_id")) for item in fit_ids}
        oof_listings = {str(by_id[item].get("source_listing_id")) for item in oof_ids}
        fold_audit.append({"fold": int(fold_info["fold"]), "fit_rows": len(fit_ids), "oof_rows": len(oof_ids), "fit_clusters": len(fit_clusters), "oof_clusters": len(oof_clusters), "cluster_overlap_count": len(fit_clusters & oof_clusters), "listing_overlap_count": len(fit_listings & oof_listings), "fit_ids_sha256": hashlib.sha256("\n".join(sorted(fit_ids)).encode()).hexdigest(), "oof_ids_sha256": hashlib.sha256("\n".join(sorted(oof_ids)).encode()).hexdigest()})
        if fit_clusters & oof_clusters or fit_listings & oof_listings:
            raise ValueError(f"Fold isolation failed for fold {fold_info['fold']}")
    if len(train_rows) != 4072 or len(validation_rows) != 949:
        raise ValueError("Unexpected train/validation size")

    oof_predictions: dict[str, list[float]] = {variant: [] for variant in VARIANTS}
    validation_predictions: dict[str, np.ndarray] = {}
    oof_records: list[dict[str, Any]] = []
    all_oof_base_refs: dict[str, dict[str, Any]] = {}
    all_oof_variant_refs: dict[str, dict[str, dict[str, Any]]] = {variant: {} for variant in VARIANTS}
    inner_audits: dict[str, list[dict[str, Any]]] = {variant: [] for variant in VARIANTS if variant != "U0"}
    for fold_info in fold["folds"]:
        fit_rows = [by_id[str(item)] for item in fold_info["fit_ids"]]
        query_rows = [by_id[str(item)] for item in fold_info["oof_ids"]]
        locked_model = snapshot_protocol_v3.fit_snapshot_model_v3("lightgbm_log", F2_FEATURE_SET, fit_rows, seed=SEED, config=ANCHOR_CONFIG, reference_smoothing_strength=0.0)
        u0_prediction = locked_model.predict(query_rows)
        base_refs = baseline_references(fit_rows, query_rows)
        refs = {"U0": base_refs}
        predictions = {"U0": u0_prediction}
        for variant in ("C1", "C2", "C3"):
            refs_fit, inner = cross_fitted_references(fit_rows, variant=variant)
            refs_query = ReferenceEngine(fit_rows, coords=coordinate_map(fit_rows + query_rows)).transform(query_rows, variant)
            predictions[variant] = fit_predict(fit_rows, query_rows, refs_fit=refs_fit, refs_query=refs_query, include_reliability=True)
            refs[variant] = refs_query
            inner_audits[variant].append({"outer_fold": int(fold_info["fold"]), "inner_folds": inner, "fit_target_rows_used_for_inner_reference": len(fit_rows), "query_target_used": False})
            all_oof_variant_refs[variant].update(refs_query)
        all_oof_base_refs.update(base_refs)
        reference_scope = {"scope": "outer_fit", "outer_fold": int(fold_info["fold"]), "reference_fit_rows": len(fit_rows), "reference_fit_clusters": len({str(row['property_cluster_id']) for row in fit_rows}), "reference_fit_observation_ids_sha256": hashlib.sha256("\n".join(sorted(str(row['observation_id']) for row in fit_rows)).encode()).hexdigest(), "inner_oof_fit_reference": True}
        oof_records.extend(attach_prediction_records(query_rows, predictions, refs, base_refs, fold=int(fold_info["fold"]), reference_fit_scope=reference_scope))
        for variant, values in predictions.items():
            oof_predictions[variant].extend(values.tolist())

    train_inner_refs: dict[str, dict[str, Any]] = {}
    train_scope = {"scope": "train_fit", "outer_fold": None, "reference_fit_rows": len(train_rows), "reference_fit_clusters": len({str(row['property_cluster_id']) for row in train_rows}), "reference_fit_observation_ids_sha256": hashlib.sha256("\n".join(sorted(str(row['observation_id']) for row in train_rows)).encode()).hexdigest(), "inner_oof_fit_reference": True}
    val_refs_all: dict[str, dict[str, dict[str, Any]]] = {variant: {} for variant in VARIANTS}
    base_val_refs = baseline_references(train_rows, validation_rows)
    for variant in ("C1", "C2", "C3"):
        train_inner_refs[variant], inner_audit = cross_fitted_references(train_rows, variant=variant)
        val_refs_all[variant] = ReferenceEngine(train_rows, coords=coordinate_map(train_rows + validation_rows)).transform(validation_rows, variant)
        inner_audits[variant].append({"outer_fold": "validation", "inner_folds": inner_audit, "fit_target_rows_used_for_inner_reference": len(train_rows), "query_target_used": False})
    locked_validation_model = snapshot_protocol_v3.fit_snapshot_model_v3("lightgbm_log", F2_FEATURE_SET, train_rows, seed=SEED, config=ANCHOR_CONFIG, reference_smoothing_strength=0.0)
    validation_predictions["U0"] = locked_validation_model.predict(validation_rows)
    val_refs_all["U0"] = base_val_refs
    for variant in ("C1", "C2", "C3"):
        validation_predictions[variant] = fit_predict(train_rows, validation_rows, refs_fit=train_inner_refs[variant], refs_query=val_refs_all[variant], include_reliability=True)
    validation_records = attach_prediction_records(validation_rows, validation_predictions, val_refs_all, base_val_refs, fold=None, reference_fit_scope=train_scope)

    oof_pred_arrays = {variant: np.asarray(oof_predictions[variant], dtype=float) for variant in VARIANTS}
    if any(len(values) != 4072 for values in oof_pred_arrays.values()):
        raise ValueError("OOF prediction counts are not 4,072")
    def reference_level_counts(values: dict[str, dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ref in values.values():
            level = str(ref.get("fallback_level") or "unavailable")
            counts[level] = counts.get(level, 0) + 1
        return counts

    original_reference_counts = {
        "oof": reference_level_counts(all_oof_base_refs),
        "validation": reference_level_counts(base_val_refs),
    }
    if original_reference_counts["oof"].get("project") != 3496 or sum(
        count for level, count in original_reference_counts["oof"].items() if level != "project"
    ) != 576:
        raise ValueError(f"Unexpected pinned U0 OOF reference counts: {original_reference_counts}")
    validation_metrics = metrics_for_variants(validation_rows, validation_predictions)
    oof_rows_ordered = [by_id[str(item)] for fold_info in fold["folds"] for item in fold_info["oof_ids"]]
    oof_metrics = metrics_for_variants(oof_rows_ordered, oof_pred_arrays)
    expected_u0 = {"validation": validation_metrics["U0"]["row_weighted"]["MAPE_pct"], "oof": oof_metrics["U0"]["row_weighted"]["MAPE_pct"]}
    if abs(expected_u0["validation"] - EXPECTED_BASELINE_METRICS["validation_MAPE_pct"]) > 1e-8 or abs(expected_u0["oof"] - EXPECTED_BASELINE_METRICS["oof_MAPE_pct"]) > 1e-8:
        raise ValueError(f"U0 parity failed: {expected_u0}")

    bootstrap = {}
    for variant in ("C1", "C2", "C3"):
        bootstrap[variant] = {
            "oof": paired_cluster_bootstrap(oof_rows_ordered, oof_pred_arrays["U0"], oof_pred_arrays[variant]),
            "validation": paired_cluster_bootstrap(validation_rows, validation_predictions["U0"], validation_predictions[variant]),
        }
    leaderboard = []
    for variant in VARIANTS:
        row = {"variant": variant, "oof_MAPE_pct": oof_metrics[variant]["row_weighted"]["MAPE_pct"], "validation_MAPE_pct": validation_metrics[variant]["row_weighted"]["MAPE_pct"], "oof_p95_APE_pct": oof_metrics[variant]["row_weighted"]["p95_APE_pct"], "validation_p95_APE_pct": validation_metrics[variant]["row_weighted"]["p95_APE_pct"], "delta_oof_MAPE_vs_U0": oof_metrics[variant]["row_weighted"]["MAPE_pct"] - oof_metrics["U0"]["row_weighted"]["MAPE_pct"], "delta_validation_MAPE_vs_U0": validation_metrics[variant]["row_weighted"]["MAPE_pct"] - validation_metrics["U0"]["row_weighted"]["MAPE_pct"], "delta_validation_p95_vs_U0": validation_metrics[variant]["row_weighted"]["p95_APE_pct"] - validation_metrics["U0"]["row_weighted"]["p95_APE_pct"], "oof_cluster_weighted_MAPE_pct": oof_metrics[variant]["cluster_weighted"]["MAPE_pct"], "validation_cluster_weighted_MAPE_pct": validation_metrics[variant]["cluster_weighted"]["MAPE_pct"]}
        if variant == "U0":
            row.update({"decision": "anchor", "oof_ci_upper_delta_MAPE": None})
        else:
            ci_upper = bootstrap[variant]["oof"]["delta_ci_95"]["MAPE_pct"][1]
            city_pass = True
            city_deltas = {}
            for city in sorted({str(item.get("city") or "UNKNOWN") for item in validation_rows}):
                idx = [index for index, item in enumerate(validation_rows) if str(item.get("city") or "UNKNOWN") == city]
                if len(idx) >= 100:
                    delta = metrics([validation_rows[i] for i in idx], validation_predictions[variant][idx])["MAPE_pct"] - metrics([validation_rows[i] for i in idx], validation_predictions["U0"][idx])["MAPE_pct"]
                    city_deltas[city] = {"N": len(idx), "delta_MAPE_pct": delta}
                    city_pass = city_pass and delta <= 1.0
            pass_gate = row["delta_oof_MAPE_vs_U0"] <= -0.10 and ci_upper < 0 and row["delta_validation_MAPE_vs_U0"] <= 0 and row["delta_validation_p95_vs_U0"] <= 1.0 and city_pass
            row.update({"oof_ci_upper_delta_MAPE": ci_upper, "city_deltas_N_ge_100": city_deltas, "decision": "candidate_review_only" if pass_gate else ("inconclusive_ci" if bootstrap[variant]["oof"]["delta_ci_95"]["MAPE_pct"][0] <= 0 <= ci_upper else "HOLD")})
        leaderboard.append(row)

    all_rows = [*oof_rows_ordered, *validation_rows]
    slices = {"oof": slice_metrics(oof_rows_ordered, {variant: oof_pred_arrays[variant] for variant in VARIANTS}, base_refs=all_oof_base_refs), "validation": slice_metrics(validation_rows, validation_predictions, base_refs=base_val_refs), "current_reference_level_v2": {"oof": current_level_slices(oof_rows_ordered, [record for record in oof_records if record["variant"] != "U0"]), "validation": current_level_slices(validation_rows, [record for record in validation_records if record["variant"] != "U0"])}}

    OUT.mkdir(parents=True, exist_ok=False)
    feature_catalog = {"schema_version": "task12-feature-catalog-v1", "U0": feature_order(False), "C1_C2_C3": feature_order(True), "target": "asking_price_vnd", "target_type": "asking_price_not_transaction_price", "new_reliability_fields": list(RELIABILITY_NUMERIC_FIELDS), "feature_plane_excludes": ["own_price", "own_price_m2", "loan", "rent", "yield", "contact", "URL-price", "raw_numeric_IDs", "test_target"], "geo_input": "locked GEO15 only; C3 coordinates are reference-neighborhood provenance, not model X"}
    formulas = {"schema_version": "task12-formulas-v1", "C1": {"selection": "project -> city_district -> city -> global, unchanged hierarchy", "log_ppsqm": "median(log(asking_price_vnd / area_m2)) on fit-scope representative clusters", "shrinkage": "w=n/(n+5), estimate=w*cell_logmedian+(1-w)*parent_logmedian; global is not shrunk into itself", "reliability": "support=unique clusters; IQR/MAD/std of fit-scope log_ppsqm", "representative": "lexicographically smallest non-empty (source_listing_id, observation_id), never by target"}, "C2": {"selection": "same project, unique clusters, nearest 20 by abs(log(area_q/area_c))+0.25*abs(bed_q-bed_c) when both bedrooms observed", "missing_bed": "bedroom term omitted and flag retained", "fallback": "fewer than 3 comparables returns C1 hierarchy", "shrinkage": "matched-pool median shrunk toward C1 reference using w=n/(n+5)"}, "C3": {"selection": "C2 project fallback only; same-city accepted listing/project-scope coordinates within 2km; nearest 20 by distance_struct+distance_m/2000", "fallback": "fewer than 3 spatial clusters or missing accepted coordinate returns C2", "coordinates": "listing_valid GEO coordinate preferred; 08b project_only_allowlist map_pin allowed; no lat/lon imputation"}}
    registry = {"schema_version": "task12-preregistered-registry-v1", "variants": ["U0", "C1", "C2", "C3"], "max_variants": 3, "estimator": {"family": "lightgbm_log", "config": LIGHTGBM_CONFIG, "seed": SEED, "n_jobs": 1}, "folds": {"fold_manifest_sha256": EXPECTED["fold_manifest"], "group_field": "property_cluster_id", "outer_folds": 5, "inner_folds": INNER_FOLDS, "same_fold_ids": True}, "gates": {"oof_delta_MAPE_max": -0.10, "oof_ci95_upper_max": 0.0, "validation_delta_MAPE_max": 0.0, "validation_p95_delta_max": 1.0, "city_N_ge_100_delta_MAPE_max": 1.0}, "selection": "pre-registered comparison only; no validation cherry-pick; official adoption false"}
    write_json(OUT / "feature_catalog.json", feature_catalog)
    write_json(OUT / "formulas.json", formulas)
    write_json(OUT / "preregistered_registry.json", registry)
    write_json(OUT / "fold_reference_audit.json", {"schema_version": "task12-fold-reference-audit-v1", "outer_folds": fold_audit, "inner_audits": inner_audits, "original_reference_counts": original_reference_counts, "coordinate_audit": load_audit, "task10_contract_sha256": EXPECTED["task10_contract"], "fold_manifest_sha256": EXPECTED["fold_manifest"]})
    write_json(OUT / "oof_predictions.json", {"schema_version": "task12-oof-predictions-v1", "partition": "train", "target_included": True, "records": oof_records})
    write_json(OUT / "validation_predictions.json", {"schema_version": "task12-validation-predictions-v1", "partition": "validation", "target_included": True, "records": validation_records})
    write_json(OUT / "metrics.json", {"schema_version": "task12-metrics-v1", "oof": oof_metrics, "validation": validation_metrics, "same_id_population": {"rows": len(all_rows), "oof": len(oof_rows_ordered), "validation": len(validation_rows)}})
    write_csv(OUT / "leaderboard.csv", leaderboard)
    write_json(OUT / "paired_cluster_bootstrap.json", {"schema_version": "task12-paired-cluster-bootstrap-v1", "comparisons": bootstrap})
    write_json(OUT / "slices.json", {"schema_version": "task12-slices-v1", **slices})
    write_json(OUT / "rejected_features.json", {"schema_version": "task12-rejected-features-v1", "items": [{"feature": "GEO19", "status": "rejected_deferred", "reason": "TASK12 keeps strict GEO15 U0; no extra GEO/admin/project semantic block in experiment"}, {"feature": "admin_current_codes", "status": "rejected_deferred", "reason": "candidate-only proposed mappings not part of comparable-v2 reference engine"}, {"feature": "project_scale_year_floors", "status": "rejected_deferred", "reason": "explicit hold in contract"}, {"feature": "residual11_or_tuning", "status": "rejected_deferred", "reason": "direct U0 estimator only; task11 independent"}, {"feature": "calibration_blend", "status": "rejected_deferred", "reason": "not allowed in this wave"}]})
    write_json(OUT / "checks.json", {"schema_version": "task12-checks-v1", "fixed_input_hashes": fixed_checks, "reference_wave_handoff": handoff_checks, "input_export_map": export_checks, "code_hashes": code_checks, "fold_audit": fold_audit, "counts": {"train": len(train_rows), "validation": len(validation_rows), "oof_predictions_per_variant": {variant: len(values) for variant, values in oof_pred_arrays.items()}, "validation_predictions_per_variant": {variant: len(values) for variant, values in validation_predictions.items()}}, "original_reference_counts": original_reference_counts, "test_partition_loaded": False, "test_target_used": False, "test_predictions_created": False, "same_id_population_only_train_validation": True, "official_model_changed": False, "baseline_manifest_sha256": EXPECTED["baseline_manifest"], "fold_manifest_sha256": EXPECTED["fold_manifest"], "pass": True})
    write_json(OUT / "limitations.json", {"schema_version": "task12-limitations-v1", "items": ["C1/C2/C3 are research candidates; no official adoption.", "C3 project coordinates are reference-neighborhood inputs only and retain project scope/uncertainty; they are not GEO15 model features.", "Validation is reported after preregistration and was not used to select a configuration.", "Research notes are hypothesis sources and do not guarantee Vietnam effectiveness.", "Historical test artifacts and test targets were not loaded; deployment-relevant holdout remains future work.", "CI containing zero is inconclusive and is not evidence of equivalence."]})
    write_json(OUT / "changes.json", {"schema_version": "task12-changes-v1", "owned_code": ["src/avm/modeling/luna_12_comparable_v2.py", "scripts/run_luna_12_comparable_v2.py"], "locked_or_shared_files_modified": False, "official_model_changed": False, "variants_run": list(VARIANTS), "input_runs_reused_without_overwrite": ["06c_full_F2_upgrade", "08b_project_coordinate_offset_audit", "TASK_10_reference_diagnostics"]})
    write_json(OUT / "command.json", {"argv": sys.argv, "python": sys.version, "platform": platform.platform(), "started_at_utc": datetime.fromtimestamp(started, UTC).isoformat(), "finished_at_utc": datetime.now(UTC).isoformat(), "runtime_seconds": time.time() - started, "n_jobs": 1})
    handoff = {"schema_version": "task12-comparable-v2-handoff-v1", "task_id": "TASK_12_comparable_v2", "run_id": RUN_ID, "status": "candidate_review_only", "manifest_path": relative(OUT / "manifest.json"), "outputs": {name: relative(OUT / name) for name in ["feature_catalog.json", "formulas.json", "preregistered_registry.json", "fold_reference_audit.json", "oof_predictions.json", "validation_predictions.json", "metrics.json", "leaderboard.csv", "paired_cluster_bootstrap.json", "slices.json", "rejected_features.json", "checks.json", "limitations.json"]}, "official_model_changed": False, "adoption": "not performed", "next_consumer": "agent07/coordinator review; no shared pipeline edit"}
    write_json(OUT / "handoff.json", handoff)
    summary = {"schema_version": "task12-summary-v1", "task_id": "TASK_12_comparable_v2", "run_id": RUN_ID, "status": "candidate_review_only", "counts": {"train": len(train_rows), "validation": len(validation_rows), "oof_clusters": len({str(row['property_cluster_id']) for row in train_rows}), "validation_clusters": len({str(row['property_cluster_id']) for row in validation_rows})}, "baseline_u0": {"validation_MAPE_pct": validation_metrics["U0"]["row_weighted"]["MAPE_pct"], "oof_MAPE_pct": oof_metrics["U0"]["row_weighted"]["MAPE_pct"], "expected_validation_MAPE_pct": EXPECTED_BASELINE_METRICS["validation_MAPE_pct"], "expected_oof_MAPE_pct": EXPECTED_BASELINE_METRICS["oof_MAPE_pct"], "original_reference_counts": original_reference_counts}, "leaderboard": leaderboard, "c3": {"status": "executed", "listing_valid_reference_coordinates": load_audit["listing_valid_reference_coordinates"], "project_allowlist_reference_coordinates": load_audit["project_allowlist_reference_coordinates"]}, "official_model_changed": False, "test_target_used": False}
    write_json(OUT / "summary.json", summary)
    output_hashes = {}
    for path in sorted(OUT.iterdir()):
        if path.name != "manifest.json":
            output_hashes[path.name] = {"path": relative(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task12-comparable-v2-manifest-v1", "task_id": "TASK_12_comparable_v2", "run_id": RUN_ID, "created_at_utc": datetime.now(UTC).isoformat(), "status": "candidate_research_only", "input_hashes": fixed_checks, "reference_wave_handoff": handoff_checks, "input_export_map": export_checks, "code_hashes": code_checks, "fold_manifest_sha256": EXPECTED["fold_manifest"], "baseline_manifest_sha256": EXPECTED["baseline_manifest"], "task10_contract_sha256": EXPECTED["task10_contract"], "outputs": output_hashes, "provenance": {"baseline_validation_MAPE_pct": EXPECTED_BASELINE_METRICS["validation_MAPE_pct"], "baseline_oof_MAPE_pct": EXPECTED_BASELINE_METRICS["oof_MAPE_pct"], "test_partition_loaded": False, "test_targets_used": False, "official_model_changed": False}}
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps({"run_dir": relative(OUT), "summary": relative(OUT / "summary.json"), "leaderboard": leaderboard}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
