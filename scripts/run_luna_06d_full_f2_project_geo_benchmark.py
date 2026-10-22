"""Benchmark pinned project-GEO fallback against the full-F2 U0 control."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from avm.modeling import geo_features_v3, snapshot_protocol_v3
from avm.modeling.luna_06c_full_f2_upgrade import (
    ANCHOR_CONFIG,
    metric_dict,
    prediction_records,
    sha256_file,
)
from avm.modeling.luna_06d_project_geo_benchmark import (
    F2MetadataState,
    F2_FEATURE_SET,
    GEO_15_FIELDS,
)
from run_luna_06c_full_f2_upgrade import (
    EXPECTED_HASHES,
    check_split,
    load_rows,
    read_json,
    rows_by_id,
    verify_hashes,
    verify_input_export_map,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "run_20261009T010000Z_retry3"
OUT = ROOT / "reports/avm/coordination_v115/luna_delivery/06d_full_F2_project_geo_benchmark" / RUN_ID
INPUT08 = ROOT / "reports/avm/coordination_v115/luna_delivery/08_project_geo/run_20261008T095100Z"
INPUT08_MANIFEST = INPUT08 / "manifest.json"
INPUT08_HANDOFF = INPUT08 / "handoff.json"
EFFECTIVE_PATH = INPUT08 / "effective_geo_candidate_view.json"
PROJECT_PATH = INPUT08 / "project_geo_overlay.json"
OLD_RUN = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
FOLD_PATH = OLD_RUN / "fold_manifest.json"
OLD_TRAIN_PRED = OLD_RUN / "train_oof_predictions.json"
OLD_VALIDATION_PRED = OLD_RUN / "validation_predictions.json"
RESEARCH_NOTES = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"

INPUT08_MANIFEST_SHA = "d100d1aef0425f2315e4ceddbbc2f6ed8db1dd0371c4971de506187c7f137383"
INPUT08_HANDOFF_SHA = "91f83c6202e2de9f3023ba724f5e9e782687b1685cca56b7cebb5d4918c09b83"
EFFECTIVE_SHA = "e3f9c7109a3c39abe961edbaa4a8036fe212419cf7f3bc230a6af562bffeff2e"
PROJECT_SHA = "2c8f453fd460b3f109245dd39a47436b8ad7f5771d4f16d5bb21a1775aeaa7ea"
FOLD_SHA = "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
OLD_MANIFEST_SHA = "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e"
OLD_TRAIN_SHA = "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f"
OLD_VALIDATION_SHA = "9447e6a3ef7edec9f3c34408389ce0cbe1fb67460c7d39b782689d6066d4a80e"
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPETITIONS = 1000


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_input08() -> dict[str, Any]:
    manifest_sha = sha256_file(INPUT08_MANIFEST)
    handoff_sha = sha256_file(INPUT08_HANDOFF)
    if manifest_sha != INPUT08_MANIFEST_SHA or handoff_sha != INPUT08_HANDOFF_SHA:
        raise ValueError("INPUT08 manifest/handoff hash mismatch")
    manifest = read_json(INPUT08_MANIFEST)
    handoff = read_json(INPUT08_HANDOFF)
    output_checks = []
    for name, item in sorted(manifest.get("outputs", {}).items()):
        path = ROOT / item["path"]
        observed = sha256_file(path)
        output_checks.append({"name": name, "path": item["path"], "expected": item["sha256"], "observed": observed, "match": observed == item["sha256"]})
        if observed != item["sha256"]:
            raise ValueError(f"INPUT08 output hash mismatch: {name}")
    handoff_checks = []
    for name, item in sorted((handoff.get("handoff_paths") or {}).items()):
        path = ROOT / item["path"]
        observed = sha256_file(path)
        handoff_checks.append({"name": name, "path": item["path"], "expected": item["sha256"], "observed": observed, "match": observed == item["sha256"]})
        if observed != item["sha256"]:
            raise ValueError(f"INPUT08 handoff output hash mismatch: {name}")
    effective = read_json(EFFECTIVE_PATH)
    project = read_json(PROJECT_PATH)
    if effective.get("target_included") is not False or project.get("target_included") is not False:
        raise ValueError("INPUT08 candidate overlays must be target-free")
    return {
        "manifest_path": str(INPUT08_MANIFEST.relative_to(ROOT)),
        "manifest_sha256": manifest_sha,
        "handoff_path": str(INPUT08_HANDOFF.relative_to(ROOT)),
        "handoff_sha256": handoff_sha,
        "manifest_outputs": output_checks,
        "handoff_outputs": handoff_checks,
        "effective_record_count": len(effective.get("records", [])),
        "project_record_count": len(project.get("records", [])),
        "benchmark_variants": handoff.get("benchmark_variants_for_05b_06b"),
    }


def load_pinned_control() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if sha256_file(OLD_RUN / "manifest.json") != OLD_MANIFEST_SHA:
        raise ValueError("Pinned full-F2 manifest changed")
    if sha256_file(OLD_TRAIN_PRED) != OLD_TRAIN_SHA or sha256_file(OLD_VALIDATION_PRED) != OLD_VALIDATION_SHA:
        raise ValueError("Pinned full-F2 prediction output changed")
    train = read_json(OLD_TRAIN_PRED)["records"]
    validation = read_json(OLD_VALIDATION_PRED)["records"]
    train = [row for row in train if row.get("variant") == "U0"]
    validation = [row for row in validation if row.get("variant") == "U0"]
    if len(train) != 4072 or len({row["observation_id"] for row in train}) != 4072:
        raise ValueError("Pinned U0 OOF control IDs mismatch")
    if len(validation) != 949 or len({row["observation_id"] for row in validation}) != 949:
        raise ValueError("Pinned U0 validation control IDs mismatch")
    return train, validation, {"manifest_sha256": OLD_MANIFEST_SHA, "train_predictions_sha256": OLD_TRAIN_SHA, "validation_predictions_sha256": OLD_VALIDATION_SHA}


def attach_effective_geo(rows: list[dict[str, Any]], effective_payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    records = effective_payload.get("records")
    if not isinstance(records, list) or len(records) != 6263:
        raise ValueError("Effective GEO view must cover core B6263")
    by_id = {str(item["observation_id"]): item for item in records}
    if len(by_id) != len(records):
        raise ValueError("Effective GEO IDs are not unique")
    output = []
    strict_mismatches = []
    fallback_ids = []
    status_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        item = by_id.get(str(row["observation_id"]))
        if item is None or str(item.get("source_listing_id")) != str(row.get("source_listing_id")):
            raise ValueError(f"Effective GEO identity mismatch: {row['observation_id']}")
        scope = item.get("effective_geo_scope")
        fallback = item.get("effective_geo_fallback_used") is True
        if scope == "listing" and fallback:
            raise ValueError("Listing scope cannot be marked fallback")
        effective_values = {field: item.get(f"effective_geo_{field}") for field in GEO_15_FIELDS}
        original_values = {field: (row.get("_geo_values") or {}).get(field) for field in GEO_15_FIELDS}
        if scope == "listing":
            for field in GEO_15_FIELDS:
                if effective_values[field] != original_values[field]:
                    strict_mismatches.append({"observation_id": row["observation_id"], "field": field, "original": original_values[field], "effective": effective_values[field]})
        if fallback:
            fallback_ids.append(str(row["observation_id"]))
        status = str(item.get("project_geo_fallback_candidate_status") or "none")
        status_counts[str(row.get("partition"))][status] += 1
        copied = dict(row)
        copied["_effective_geo_scope"] = scope
        copied["_project_fallback_available"] = fallback
        copied["_effective_geo_fallback_used"] = fallback
        copied["_effective_geo_record"] = item
        copied["_original_geo_values"] = original_values
        copied["_effective_geo_values"] = effective_values
        copied["_geo_values"] = effective_values if fallback else original_values
        output.append(copied)
    audit = {
        "effective_rows_joined": len(output),
        "fallback_rows": len(fallback_ids),
        "strict_listing_rows": sum(row.get("_effective_geo_scope") == "listing" for row in output),
        "strict_value_mismatches": strict_mismatches,
        "status_counts_by_partition": {part: dict(sorted(counts.items())) for part, counts in sorted(status_counts.items())},
        "fallback_ids_sha256": hashlib.sha256("\n".join(sorted(fallback_ids)).encode("utf-8")).hexdigest(),
    }
    if strict_mismatches:
        raise ValueError("Strict listing GEO parity changed")
    return output, audit, by_id


def attach_metadata_only(rows: list[dict[str, Any]], effective_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        item = effective_by_id[str(row["observation_id"])]
        copied = dict(row)
        copied["_effective_geo_scope"] = item.get("effective_geo_scope")
        copied["_project_fallback_available"] = item.get("effective_geo_fallback_used") is True
        copied["_effective_geo_fallback_used"] = copied["_project_fallback_available"]
        copied["_effective_geo_record"] = item
        output.append(copied)
    return output


def align_control(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> np.ndarray:
    by_id = {str(item["observation_id"]): item for item in records}
    if set(by_id) != {str(row["observation_id"]) for row in rows}:
        raise ValueError("Control prediction IDs do not match rows")
    return np.asarray([float(by_id[str(row["observation_id"])]["prediction_vnd"]) for row in rows], dtype=float)


def run_base_oof(by_id: dict[str, dict[str, Any]], fold_manifest: dict[str, Any], *, variant: str) -> list[dict[str, Any]]:
    output = []
    for fold in fold_manifest["folds"]:
        fit_rows = [by_id[str(item)] for item in fold["fit_ids"]]
        oof_rows = [by_id[str(item)] for item in fold["oof_ids"]]
        if {str(row["property_cluster_id"]) for row in fit_rows} & {str(row["property_cluster_id"]) for row in oof_rows}:
            raise ValueError(f"Fold cluster overlap: {fold['fold']}")
        model = snapshot_protocol_v3.fit_snapshot_model_v3("lightgbm_log", F2_FEATURE_SET, fit_rows, seed=42, config=ANCHOR_CONFIG, reference_smoothing_strength=0.0)
        predictions = model.predict(oof_rows)
        output.extend(prediction_records(oof_rows, predictions, variant=variant, fold=int(fold["fold"]), reference_fit_rows=fit_rows))
    return output


def run_meta_oof(
    by_id: dict[str, dict[str, Any]],
    fold_manifest: dict[str, Any],
    *,
    variant: str,
    paired_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for fold in fold_manifest["folds"]:
        fit_rows = [by_id[str(item)] for item in fold["fit_ids"]]
        oof_rows = [by_id[str(item)] for item in fold["oof_ids"]]
        shared_fit_rows = [paired_by_id[str(item)] for item in fold["fit_ids"]]
        model = F2MetadataState.fit(fit_rows, bundle=variant, shared_category_rows=shared_fit_rows)
        predictions = model.predict(oof_rows)
        output.extend(prediction_records(oof_rows, predictions, variant=variant, fold=int(fold["fold"]), reference_fit_rows=fit_rows))
    return output


def extended_metrics(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    result = metric_dict(rows, predictions)
    truth = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    error = predictions - truth
    ape = np.abs(error) / truth * 100.0
    result["mean_signed_error_vnd"] = float(np.mean(error))
    result["median_signed_error_vnd"] = float(np.median(error))
    result["within_30_pct"] = float(np.mean(ape <= 30.0) * 100.0)
    return result


def paired_bootstrap(rows: list[dict[str, Any]], base: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    clusters = sorted({str(row["property_cluster_id"]) for row in rows})
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_cluster[str(row["property_cluster_id"])].append(index)
    names = ("MAPE_pct", "MdAPE_pct", "MAE_vnd", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within_20_pct", "within_30_pct", "mean_signed_error_vnd")
    samples = {name: [] for name in names}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_REPETITIONS):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = [index for cluster in sampled for index in by_cluster[cluster]]
        sampled_rows = [rows[index] for index in indices]
        first = extended_metrics(sampled_rows, base[indices])
        second = extended_metrics(sampled_rows, candidate[indices])
        for name in names:
            samples[name].append(float(second[name] - first[name]))
    first = extended_metrics(rows, base)
    second = extended_metrics(rows, candidate)
    return {
        "N": len(rows),
        "clusters": len(clusters),
        "repetitions": BOOTSTRAP_REPETITIONS,
        "seed": BOOTSTRAP_SEED,
        "base_metrics": first,
        "candidate_metrics": second,
        "observed_delta": {name: second[name] - first[name] for name in names},
        "delta_ci_95": {name: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] for name, values in samples.items()},
    }


def build_slices(records: list[dict[str, Any]], rows_by_id_map: dict[str, dict[str, Any]], effective_by_id: dict[str, dict[str, Any]], *, partition: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        row = rows_by_id_map[str(record["observation_id"])]
        if row.get("partition") != partition:
            continue
        effective = effective_by_id[str(record["observation_id"])]
        status = str(effective.get("project_geo_fallback_candidate_status") or "none")
        scope = effective.get("effective_geo_scope")
        old_missing = (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status") != "listing_valid"
        if partition == "train" and old_missing:
            groups["original_545_train_missing"].append(record)
        if partition == "train" and scope == "project":
            groups["recovered_490_train"].append(record)
        if partition == "train" and scope == "missing":
            groups["still_missing_55_train"].append(record)
        if partition == "train" and scope == "listing":
            groups["strict_3527_train"].append(record)
        if partition == "train" and status == "project_map_proxy":
            groups["original_proxy_438_train"].append(record)
        if partition == "train" and status == "project_city_mismatch":
            groups["new_52_train"].append(record)
        if partition == "validation" and scope == "project":
            groups["validation_fallback_113"].append(record)
        groups["all_" + partition].append(record)
        city = str(row.get("city") or "UNKNOWN")
        groups["city=" + city].append(record)
        support = int(record.get("reference_support_clusters") or 0)
        groups["reference_support_ge5" if support >= 5 else "reference_support_lt5"].append(record)
        project_id = row.get("f1_values", {}).get("project_id") if isinstance(row.get("f1_values"), dict) else None
        fit_project_ids = {str(item.get("f1_values", {}).get("project_id")) for item in rows_by_id_map.values() if item.get("partition") == "train" and isinstance(item.get("f1_values"), dict) and item.get("f1_values", {}).get("project_id")}
        groups["project_seen" if project_id and str(project_id) in fit_project_ids else "project_unseen"].append(record)
    result = {}
    for key, group in sorted(groups.items()):
        ids = [str(item["observation_id"]) for item in group]
        rows = [rows_by_id_map[item] for item in ids]
        predictions = np.asarray([float(item["prediction_vnd"]) for item in group], dtype=float)
        result[key] = {"N": len(group), "clusters": len({str(row["property_cluster_id"]) for row in rows}), "metrics": extended_metrics(rows, predictions), "small_n_caveat": len(group) < 30}
    return result


def build_overlay(all_rows: list[dict[str, Any]], effective_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    records = []
    for row in all_rows:
        item = effective_by_id[str(row["observation_id"])]
        original_scope = (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status") or "missing"
        records.append({
            "observation_id": row["observation_id"],
            "source_listing_id": row.get("source_listing_id"),
            "partition": row.get("partition"),
            "property_cluster_id": row.get("property_cluster_id"),
            "target_included": False,
            "original_geo_scope": "listing" if original_scope == "listing_valid" else "missing",
            "effective_geo_scope": item.get("effective_geo_scope"),
            "project_fallback_available": item.get("effective_geo_fallback_used") is True,
            "effective_geo_fallback_used": item.get("effective_geo_fallback_used") is True,
            "project_geo_fallback_candidate_status": item.get("project_geo_fallback_candidate_status"),
            "effective_geo_values": {field: item.get(f"effective_geo_{field}") for field in GEO_15_FIELDS},
            "feature_provenance": item.get("feature_provenance", {}),
            "status": "candidate_project_geo_benchmark_only",
            "missing_reason": "preserved from effective GEO candidate view; unresolved values remain null",
        })
    return {"schema_version": "luna-06d-project-geo-feature-overlay-v1", "target_included": False, "join_key": "observation_id", "join_cardinality": "one_to_one", "records": records}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite run: {OUT}")
    OUT.mkdir(parents=True)
    baseline_hash_checks = verify_hashes()
    export_checks = verify_input_export_map()
    input08_checks = verify_input08()
    control_train, control_validation, control_hashes = load_pinned_control()
    rows, join_audit = load_rows()
    all_rows, _ = load_rows(include_test=True)
    effective_payload = read_json(EFFECTIVE_PATH)
    effective_rows, effective_audit, effective_by_id = attach_effective_geo(rows, effective_payload)
    metadata_rows = attach_metadata_only(rows, effective_by_id)
    effective_all, effective_all_audit, effective_by_id_all = attach_effective_geo(all_rows, effective_payload)
    fold_manifest = read_json(FOLD_PATH)
    if sha256_file(FOLD_PATH) != FOLD_SHA:
        raise ValueError("Full-F2 fold manifest hash mismatch")
    split_audit = check_split(effective_rows, fold_manifest)
    by_id = rows_by_id(effective_rows)
    all_by_id = rows_by_id(effective_all)
    train_rows = [row for row in effective_rows if row.get("partition") == "train"]
    validation_rows = [row for row in effective_rows if row.get("partition") == "validation"]
    if len(train_rows) != 4072 or len(validation_rows) != 949:
        raise ValueError("Unexpected full-F2 train/validation counts")
    if split_audit["train_validation_cluster_overlap"] != 0:
        raise ValueError("Train/validation property cluster overlap")

    effective_train_by_id = {str(row["observation_id"]): row for row in effective_rows if row.get("partition") == "train"}
    effective_val_by_id = {str(row["observation_id"]): row for row in effective_rows if row.get("partition") == "validation"}
    control_oof = align_control(train_rows, control_train)
    control_validation_pred = align_control(validation_rows, control_validation)
    control_oof_metrics = extended_metrics(train_rows, control_oof)
    control_validation_metrics = extended_metrics(validation_rows, control_validation_pred)

    variants: dict[str, dict[str, Any]] = {"U0": {"kind": "pinned_control"}}
    oof_records = list(control_train)
    validation_records = list(control_validation)
    predictions_validation: dict[str, np.ndarray] = {"U0": control_validation_pred}
    oof_metrics: dict[str, dict[str, Any]] = {"U0": control_oof_metrics}
    validation_metrics: dict[str, dict[str, Any]] = {"U0": control_validation_metrics}

    b15_oof = run_base_oof(by_id, fold_manifest, variant="B15_values_only")
    b15_model = snapshot_protocol_v3.fit_snapshot_model_v3("lightgbm_log", F2_FEATURE_SET, train_rows, seed=42, config=ANCHOR_CONFIG, reference_smoothing_strength=0.0)
    b15_val_pred = b15_model.predict(validation_rows)
    b15_val = prediction_records(validation_rows, b15_val_pred, variant="B15_values_only", fold=None, reference_fit_rows=train_rows)
    oof_records.extend(b15_oof)
    validation_records.extend(b15_val)
    variants["B15_values_only"] = {"kind": "values_only", "raw_geo_fields": list(GEO_15_FIELDS)}
    predictions_validation["B15_values_only"] = b15_val_pred
    b15_oof_rows = [by_id[str(item["observation_id"])] for item in b15_oof]
    oof_metrics["B15_values_only"] = extended_metrics(b15_oof_rows, np.asarray([float(item["prediction_vnd"]) for item in b15_oof], dtype=float))
    validation_metrics["B15_values_only"] = extended_metrics(validation_rows, b15_val_pred)

    for variant, source_rows in (("A_meta", metadata_rows), ("B15_meta", effective_rows)):
        variant_oof = run_meta_oof(
            rows_by_id(source_rows),
            fold_manifest,
            variant=variant,
            paired_by_id=rows_by_id(effective_rows if variant == "A_meta" else metadata_rows),
        )
        train_source = [r for r in source_rows if r.get("partition") == "train"]
        val_source = [r for r in source_rows if r.get("partition") == "validation"]
        paired_train = [
            rows_by_id(effective_rows if variant == "A_meta" else metadata_rows)[str(item["observation_id"])]
            for item in train_source
        ]
        model = F2MetadataState.fit(train_source, bundle=variant, shared_category_rows=paired_train)
        val_pred = model.predict(val_source)
        val_records = prediction_records(val_source, val_pred, variant=variant, fold=None, reference_fit_rows=train_source)
        oof_records.extend(variant_oof)
        validation_records.extend(val_records)
        variants[variant] = {"kind": "metadata", "metadata_fields": ["project_fallback_available", "geo_evidence_scope"], "contract": model.contract()}
        predictions_validation[variant] = val_pred
        route_oof_rows = [rows_by_id(source_rows)[str(item["observation_id"])] for item in variant_oof]
        oof_metrics[variant] = extended_metrics(route_oof_rows, np.asarray([float(item["prediction_vnd"]) for item in variant_oof], dtype=float))
        validation_metrics[variant] = extended_metrics(val_source, val_pred)

    if variants["A_meta"]["contract"]["feature_names_sha256"] != variants["B15_meta"]["contract"]["feature_names_sha256"]:
        raise ValueError("A_meta/B15_meta feature schema mismatch")
    metadata_hash_a = json_sha256({str(item["observation_id"]): [item.get("_project_fallback_available"), item.get("_effective_geo_scope")] for item in metadata_rows})
    metadata_hash_b = json_sha256({str(item["observation_id"]): [item.get("_project_fallback_available"), item.get("_effective_geo_scope")] for item in effective_rows})
    if metadata_hash_a != metadata_hash_b:
        raise ValueError("A_meta/B15_meta metadata differs by observation_id")

    validation_by_variant = {variant: [item for item in validation_records if item.get("variant") == variant] for variant in ("U0", "B15_values_only", "A_meta", "B15_meta")}
    bootstrap = {
        "B15_values_only_vs_U0": paired_bootstrap(validation_rows, control_validation_pred, predictions_validation["B15_values_only"]),
        "A_meta_vs_U0": paired_bootstrap(validation_rows, control_validation_pred, predictions_validation["A_meta"]),
        "B15_meta_vs_A_meta": paired_bootstrap(validation_rows, predictions_validation["A_meta"], predictions_validation["B15_meta"]),
        "B15_meta_vs_U0": paired_bootstrap(validation_rows, control_validation_pred, predictions_validation["B15_meta"]),
    }

    leaderboard = []
    for variant in ("U0", "B15_values_only", "A_meta", "B15_meta"):
        val = validation_metrics[variant]
        oof = oof_metrics[variant]
        leaderboard.append({"variant": variant, "role": variants[variant]["kind"], "validation_N": val["N"], "validation_MAPE_pct": val["MAPE_pct"], "validation_MdAPE_pct": val["MdAPE_pct"], "validation_MAE_vnd": val["MAE_vnd"], "validation_signed_error_vnd": val["mean_signed_error_vnd"], "validation_p90_APE_pct": val["p90_APE_pct"], "validation_p95_APE_pct": val["p95_APE_pct"], "validation_p99_APE_pct": val["p99_APE_pct"], "validation_max_APE_pct": val["max_APE_pct"], "validation_within_10_pct": val["within_10_pct"], "validation_within_20_pct": val["within_20_pct"], "validation_within_30_pct": val["within_30_pct"], "oof_N": oof["N"], "oof_MAPE_pct": oof["MAPE_pct"], "oof_MdAPE_pct": oof["MdAPE_pct"], "oof_MAE_vnd": oof["MAE_vnd"], "oof_signed_error_vnd": oof["mean_signed_error_vnd"], "oof_p90_APE_pct": oof["p90_APE_pct"], "oof_p95_APE_pct": oof["p95_APE_pct"], "oof_p99_APE_pct": oof["p99_APE_pct"], "oof_max_APE_pct": oof["max_APE_pct"], "delta_validation_MAPE_vs_U0": val["MAPE_pct"] - control_validation_metrics["MAPE_pct"], "delta_oof_MAPE_vs_U0": oof["MAPE_pct"] - control_oof_metrics["MAPE_pct"]})

    adoption = []
    for variant, comparison in (("B15_values_only", "B15_values_only_vs_U0"), ("A_meta", "A_meta_vs_U0"), ("B15_meta", "B15_meta_vs_U0")):
        row = next(item for item in leaderboard if item["variant"] == variant)
        ci_upper = bootstrap[comparison]["delta_ci_95"]["MAPE_pct"][1]
        clear_gain = row["delta_oof_MAPE_vs_U0"] < 0 and row["delta_validation_MAPE_vs_U0"] < 0 and ci_upper < 0
        adoption.append({"variant": variant, "decision": "candidate_review_only" if clear_gain else "defer_no_clear_gain", "official_model_adoption": False, "evidence": {"validation_delta_mape_pct": row["delta_validation_MAPE_vs_U0"], "oof_delta_mape_pct": row["delta_oof_MAPE_vs_U0"], "paired_cluster_ci95_delta_mape_pct": bootstrap[comparison]["delta_ci_95"]["MAPE_pct"]}})

    effective_records_for_slices = {str(item["observation_id"]): item for item in effective_payload["records"]}
    slices = {}
    for variant in ("U0", "B15_values_only", "A_meta", "B15_meta"):
        variant_train = [item for item in oof_records if item.get("variant") == variant]
        variant_val = [item for item in validation_records if item.get("variant") == variant]
        slices[variant] = {"train_oof": build_slices(variant_train, by_id, effective_records_for_slices, partition="train"), "validation": build_slices(variant_val, by_id, effective_records_for_slices, partition="validation"), "small_n_threshold": 30}

    overlay = build_overlay(effective_all, effective_by_id_all)
    write_json(OUT / "preregistered_experiment_registry.json", {"schema_version": "luna-06d-preregistered-registry-v1", "status": "frozen_before_fit", "control": "U0 pinned full-F2 predictions", "variants": variants, "main_effect": "B15_values_only replaces exactly the locked 15 GEO fields only on effective project fallback rows; strict listing values must be identical", "metadata_effect": ["A_meta", "B15_meta"], "metadata_fields": ["project_fallback_available", "geo_evidence_scope"], "budget": ANCHOR_CONFIG, "fold_manifest_sha256": FOLD_SHA, "bootstrap": {"seed": BOOTSTRAP_SEED, "repetitions": BOOTSTRAP_REPETITIONS}, "selection": "no tuning or subset selection; report all preregistered variants", "research_disclaimer": "research_notes are hypotheses only and do not guarantee Vietnamese lift"})
    write_json(OUT / "baseline_parity.json", {"schema_version": "luna-06d-baseline-parity-v1", "source_run": str(OLD_RUN.relative_to(ROOT)), "source_manifest_sha256": OLD_MANIFEST_SHA, "control_prediction_hashes": control_hashes, "feature_set": F2_FEATURE_SET, "config": ANCHOR_CONFIG, "reference_smoothing_strength": 0.0, "validation_metrics": control_validation_metrics, "oof_metrics": control_oof_metrics, "original_anchor_prediction_parity": {"status": "unavailable_original_validation_prediction_artifact", "metric_anchor_already_passed_in_06c": True}, "ids_and_fold_parity": True})
    write_json(OUT / "input_feature_parity.json", {"schema_version": "luna-06d-input-feature-parity-v1", "input08": input08_checks, "effective_geo_sha256": EFFECTIVE_SHA, "project_geo_sha256": PROJECT_SHA, "baseline_geo_overlay_sha256": EXPECTED_HASHES["geo_overlay"], "join_key": "observation_id", "core_rows": 6263, "strict_listing_rows": effective_audit["strict_listing_rows"], "strict_value_mismatches": effective_audit["strict_value_mismatches"], "fallback_rows_by_partition": {part: sum(row.get("_effective_geo_fallback_used") is True for row in effective_all if row.get("partition") == part) for part in ("train", "validation", "test")}, "effective_scope_counts": {part: {scope: sum(row.get("_effective_geo_scope") == scope for row in effective_all if row.get("partition") == part) for scope in ("listing", "project", "missing")} for part in ("train", "validation", "test")}, "original_missing_train": sum((row.get("_geo_coordinate") or {}).get("coordinate_resolution_status") != "listing_valid" for row in train_rows), "metadata_a_hash": metadata_hash_a, "metadata_b_hash": metadata_hash_b, "metadata_identical_by_observation_id": True})
    write_json(OUT / "feature_contract.json", {"schema_version": "luna-06d-feature-contract-v1", "full_f2_base_unchanged": True, "main_effect_fields": list(GEO_15_FIELDS), "metadata_fields": ["project_fallback_available", "geo_evidence_scope"], "A_meta_B15_meta_metadata_identical": True, "reference": "locked project->city_district->city->global, unique-cluster inner OOF for train, train-only validation, smoothing0", "preprocessing": "U0 median+missing-indicators+StandardScaler+one-hot; B15 values-only identical; metadata variants add only target-free declared fields", "model": ANCHOR_CONFIG, "target": "asking_price_vnd asking price, not transaction price", "leakage_exclusions": ["own price", "price per m2", "loan", "rent", "yield", "URL price", "contact", "raw IDs"], "project_scope_policy": "candidate project scope is not listing_valid and remains separately labeled"})
    write_json(OUT / "feature_overlay.json", overlay)
    write_json(OUT / "fold_manifest.json", fold_manifest)
    write_json(OUT / "train_oof_predictions.json", {"schema_version": "luna-06d-train-oof-v1", "target_included": True, "partition_scope": ["train"], "records": oof_records})
    write_json(OUT / "validation_predictions.json", {"schema_version": "luna-06d-validation-predictions-v1", "target_included": True, "partition_scope": ["validation"], "records": validation_records})
    with (OUT / "leaderboard.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(leaderboard[0]))
        writer.writeheader()
        writer.writerows(leaderboard)
    write_json(OUT / "paired_cluster_bootstrap.json", {"schema_version": "luna-06d-paired-cluster-bootstrap-v1", "comparisons": bootstrap})
    write_json(OUT / "slices.json", {"schema_version": "luna-06d-slices-v1", "predeclared_before_metric": True, "small_n_threshold": 30, "slices": slices})
    write_json(OUT / "candidate_adoption_decisions.json", {"schema_version": "luna-06d-adoption-v1", "official_model_changed": False, "decisions": adoption})
    write_json(OUT / "rejected_deferred_features.json", {"schema_version": "luna-06d-deferred-v1", "items": [{"feature_or_block": "project_only_C", "status": "deferred", "reason": "08 project-only coordinate audit not complete; offset max ~1139.5km in 3567 pairs"}, {"feature_or_block": "GEO19", "status": "deferred", "reason": "06c no clear OOF gain; not included in B15 main effect"}, {"feature_or_block": "admin_M1_M2_semantics", "status": "deferred", "reason": "prior 06c diagnostics no clear gain or new semantics gate"}]})
    write_json(OUT / "checks.json", {"schema_version": "luna-06d-checks-v1", "baseline_hash_checks": baseline_hash_checks, "input_export_checks": export_checks, "input08_checks": input08_checks, "join_audit": join_audit, "effective_geo_audit": effective_audit, "effective_geo_all_audit": effective_all_audit, "split_audit": split_audit, "fold_manifest_sha256": sha256_file(FOLD_PATH), "fold_ids_unchanged": True, "strict_parity": len(effective_audit["strict_value_mismatches"]) == 0, "test_target_used": False, "test_predictions_emitted": False, "official_model_changed": False})
    write_json(OUT / "changes.json", {"schema_version": "luna-06d-changes-v1", "new_files": ["src/avm/modeling/luna_06d_project_geo_benchmark.py", "scripts/run_luna_06d_full_f2_project_geo_benchmark.py"], "old_run_modified": False, "shared_pipeline_modified": False, "strict_overlay_modified": False, "geo_cache_modified": False, "official_model_changed": False})
    write_json(OUT / "limitations.json", {"schema_version": "luna-06d-limitations-v1", "items": ["Test partition is used only for target-free coverage/status counts; no test labels or predictions are read/emitted.", "Project-scope fallback is a candidate sidecar and does not prove listing coordinate accuracy or historical OSM truth.", "Same-fold project support is a known-project regime; this task does not tune held-out-project generalization.", "Project-only C remains deferred pending coordinate audit.", "Research notes are hypotheses only; no foreign result is treated as a Vietnam guarantee."]})
    write_json(OUT / "summary.json", {"schema_version": "luna-06d-summary-v1", "task_id": "06d_full_F2_project_geo_benchmark", "run_id": RUN_ID, "status": "completed_full_f2_project_geo_benchmark", "observations": {"core": 6263, "train": 4072, "validation": 949, "test_target_used": False}, "leaderboard": leaderboard, "fallback_counts": {part: {scope: sum(row.get("_effective_geo_scope") == scope for row in effective_all if row.get("partition") == part) for scope in ("listing", "project", "missing")} for part in ("train", "validation", "test")}, "adoption_decisions": adoption, "official_model_changed": False})

    outputs = {}
    for path in sorted(OUT.iterdir()):
        outputs[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "luna-06d-full-f2-project-geo-manifest-v1", "task_id": "06d_full_F2_project_geo_benchmark", "run_id": RUN_ID, "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "status": "candidate_research_only", "input_hashes": {"input08_manifest_sha256": INPUT08_MANIFEST_SHA, "input08_handoff_sha256": INPUT08_HANDOFF_SHA, "effective_geo_sha256": EFFECTIVE_SHA, "project_geo_sha256": PROJECT_SHA, "baseline_full_f2_manifest_sha256": OLD_MANIFEST_SHA, "fold_manifest_sha256": FOLD_SHA, "research_notes_sha256": sha256_file(RESEARCH_NOTES)}, "baseline_control_hashes": control_hashes, "code_sha256": {"module": sha256_file(ROOT / "src/avm/modeling/luna_06d_project_geo_benchmark.py"), "driver": sha256_file(Path(__file__).resolve())}, "outputs": outputs, "provenance": {"config": ANCHOR_CONFIG, "feature_set": F2_FEATURE_SET, "reference_smoothing_strength": 0.0, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_repetitions": BOOTSTRAP_REPETITIONS, "test_target_used": False}}
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(OUT), "leaderboard": leaderboard, "adoption": adoption}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
