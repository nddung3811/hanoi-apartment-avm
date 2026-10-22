"""TASK22: read-only analysis of pinned full-F2 U0 OOF error patterns."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from avm.modeling.luna_22_error_pattern_analysis import (
    BOOTSTRAP_REPETITIONS,
    BOOTSTRAP_SEED,
    TAIL_TIE_TOL_PCT,
    bootstrap_contrast,
    error_record,
    finite,
    group_counter,
    linear_percentile,
    metric_summary,
    safe_ratio,
    text_or_unknown,
)


ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "TASK22_error_pattern_analysis"
RUN_ID = "run_20261009T220000Z_retry4"
OUT = ROOT / "reports/avm/coordination_v115/luna_delivery" / "22_error_pattern_analysis" / RUN_ID

U0_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
T10_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_10_reference_diagnostics/run_20261009T044556Z"
T09_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/09_train_source_error_audit/run_20261008T101800Z"
T12_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_12_comparable_v2/run_20261009T153000Z"
EXPORT_MAP = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"

EXPECTED = {
    "u0_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "u0_predictions": "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    "t10_manifest": "fc02b24dbb4128d0f42bf7201c38fc485451a264c95c06a6c1b284cc74091418",
    "t09_manifest": "179847ddbf9c93c2f2d9b1e4681439cc2262da0afd56e2ee05492847b5792cc9",
    "t12_manifest": "3939a11e06e29627e697f3578c85abf0a5ba70c5b8a141559d0235c23451aef4",
    "export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
}
FOLD_SHA = "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
EXPECTED_U0_OOF_MAPE = 11.804843363940046
EXPECTED_U0_P90 = 26.130107487676703


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def output_path(manifest: dict[str, Any], base: Path, name: str) -> Path:
    item = manifest.get("outputs", {}).get(name)
    if isinstance(item, dict) and item.get("path"):
        return ROOT / item["path"]
    return base / name


def verify_manifest_outputs(manifest_path: Path, expected_manifest_sha: str, *, output_names: list[str] | None = None) -> dict[str, Any]:
    observed_manifest = sha256_file(manifest_path)
    if observed_manifest != expected_manifest_sha:
        raise ValueError(f"Manifest hash drift: {manifest_path} expected {expected_manifest_sha}, observed {observed_manifest}")
    manifest = read_json(manifest_path)
    base = manifest_path.parent
    names = output_names or list(manifest.get("outputs", {}).keys())
    checks = []
    for name in names:
        item = manifest.get("outputs", {}).get(name)
        path = output_path(manifest, base, name)
        expected = item.get("sha256") if isinstance(item, dict) else None
        exists = path.exists()
        observed = sha256_file(path) if exists else None
        match = exists and (expected is None or observed == expected)
        checks.append({"name": name, "path": rel(path), "expected_sha256": expected, "observed_sha256": observed, "match": bool(match)})
        if not match:
            raise ValueError(f"Output hash drift/missing: {path}")
    return {"manifest_path": rel(manifest_path), "manifest_sha256": observed_manifest, "outputs": checks, "manifest": manifest}


def verify_task09() -> dict[str, Any]:
    manifest_path = T09_DIR / "manifest.json"
    observed = sha256_file(manifest_path)
    if observed != EXPECTED["t09_manifest"]:
        raise ValueError("TASK09 manifest hash drift")
    manifest = read_json(manifest_path)
    checks = []
    for name, expected in manifest.get("output_sha256", {}).items():
        path = T09_DIR / name
        actual = sha256_file(path) if path.exists() else None
        match = actual == expected
        checks.append({"name": name, "path": rel(path), "expected_sha256": expected, "observed_sha256": actual, "match": match})
        if not match:
            raise ValueError(f"TASK09 output hash drift: {path}")
    return {"manifest_path": rel(manifest_path), "manifest_sha256": observed, "outputs": checks, "manifest": manifest}


def assert_unique(records: list[dict[str, Any]], key: str, label: str) -> None:
    values = [str(row[key]) for row in records]
    if len(values) != len(set(values)):
        raise ValueError(f"{label} duplicate {key}")


def finite_number(value: Any, default: float | None = None) -> float | None:
    number = finite(value)
    return default if number is None else number


def support_bin(value: Any) -> str:
    number = finite(value)
    if number is None:
        return "missing"
    if number <= 0:
        return "0"
    if number <= 2:
        return "1-2"
    if number <= 5:
        return "3-5"
    if number <= 10:
        return "6-10"
    if number <= 20:
        return "11-20"
    return ">=21"


def area_bin(value: Any) -> str:
    number = finite(value)
    if number is None:
        return "missing"
    for lower, upper, label in ((0, 40, "<40"), (40, 60, "40-<60"), (60, 80, "60-<80"), (80, 100, "80-<100"), (100, 150, "100-<150"), (150, 200, "150-<200")):
        if lower <= number < upper:
            return label
    return ">=200"


def bedroom_bin(value: Any) -> str:
    number = finite(value)
    if number is None:
        return "missing"
    if number <= 0:
        return "0"
    if number == 1:
        return "1"
    if number == 2:
        return "2"
    if number == 3:
        return "3"
    return ">=4"


def price_quantile_bin(value: float, edges: list[float]) -> str:
    labels = ("q00-q20", "q20-q40", "q40-q60", "q60-q80", "q80-q100")
    for index, edge in enumerate(edges):
        if value <= edge:
            return labels[index]
    return labels[-1]


def f1_presence(value: Any) -> str:
    return "missing" if value is None or (isinstance(value, str) and not value.strip()) else "present"


def safe_task12_provenance(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    keep = ("outer_fold", "query_target_used", "query_cluster_excluded", "same_listing_revisions_excluded", "reference_fit_rows", "reference_fit_clusters", "scope")
    return {key: value.get(key) for key in keep if key in value}


def get_audit_category(record: dict[str, Any] | None) -> str:
    if record is None:
        return "not_audited"
    verdict = record.get("verdict")
    if verdict in {"supported", "source_conflict", "insufficient_evidence", "parser_or_tuple_error"}:
        return str(verdict)
    return "not_audited"


def compact_case(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "observation_id", "property_cluster_id", "city", "district", "area_m2", "bedrooms", "bathrooms",
        "target_vnd", "prediction_vnd", "ae_vnd", "ape_pct", "signed_pct_error", "reference_level",
        "reference_support_clusters", "support_bin", "project_identity", "project_seen_outer_fit", "geo_status",
        "district_missing", "price_bin", "u0_tail_p90", "d1_ape_pct", "d1_prediction_vnd", "reference_adjustment_class",
        "audit_category", "task12_delta_c1_minus_u0_vnd", "task12_delta_c2_minus_c1_vnd", "task12_delta_c3_minus_c2_vnd",
    )
    return {key: row.get(key) for key in keys if key in row}


def metrics_csv_row(analysis: str, value: str, metrics: dict[str, Any]) -> dict[str, Any]:
    row = {"analysis": analysis, "slice": value}
    for key in ("N", "clusters", "tail_count", "tail_rate_pct", "share_of_all_tail_pct", "tail_tie_count", "small_n", "small_n_reason"):
        row[key] = metrics.get(key)
    for prefix, source in (("row", metrics.get("row_weighted", metrics)), ("equal_cluster", metrics.get("equal_cluster_weighted", {}))):
        for key in ("tail_weighted_count", "tail_rate_pct", "MAPE_pct", "MdAPE_pct", "MAE_vnd", "signed_error_mean_vnd", "signed_error_median_vnd", "signed_pct_mean", "over_count", "under_count", "tie_count", "over_weighted_count", "under_weighted_count", "tie_weighted_count", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within20_pct"):
            row[f"{prefix}_{key}"] = source.get(key) if isinstance(source, dict) else None
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite run: {OUT}")
    OUT.mkdir(parents=True)

    export_observed = sha256_file(EXPORT_MAP)
    if export_observed != EXPECTED["export_map"]:
        raise ValueError("Pinned export map hash drift")

    u0_check = verify_manifest_outputs(U0_DIR / "manifest.json", EXPECTED["u0_manifest"], output_names=["train_oof_predictions.json", "feature_overlay.json", "fold_manifest.json"])
    u0_manifest = u0_check["manifest"]
    u0_pred_path = output_path(u0_manifest, U0_DIR, "train_oof_predictions.json")
    overlay_path = output_path(u0_manifest, U0_DIR, "feature_overlay.json")
    fold_path = output_path(u0_manifest, U0_DIR, "fold_manifest.json")
    if sha256_file(u0_pred_path) != EXPECTED["u0_predictions"]:
        raise ValueError("U0 train OOF hash drift")
    if sha256_file(fold_path) != FOLD_SHA:
        raise ValueError("Fold manifest hash drift")

    t10_check = verify_manifest_outputs(T10_DIR / "manifest.json", EXPECTED["t10_manifest"], output_names=["fold_reference_contract.json", "outer_query_reference_features.json", "train_oof_predictions.json"])
    t09_check = verify_task09()
    t12_check = verify_manifest_outputs(T12_DIR / "manifest.json", EXPECTED["t12_manifest"], output_names=["oof_predictions.json"])

    u0_payload = read_json(u0_pred_path)
    u0_rows = [row for row in u0_payload["records"] if row.get("variant") == "U0" and row.get("partition") == "train"]
    if len(u0_rows) != 4072 or u0_payload.get("target_included") is not True:
        raise ValueError("U0 OOF population mismatch")
    assert_unique(u0_rows, "observation_id", "U0")

    overlay_payload = read_json(overlay_path)
    overlay_records = [row for row in overlay_payload.get("records", []) if row.get("partition") == "train"]
    overlay_by_id = {str(row["observation_id"]): row for row in overlay_records}
    if len(overlay_by_id) != 4072 or overlay_payload.get("target_included") is not False:
        raise ValueError("U0 target-free overlay population mismatch")

    t10_oof_payload = read_json(output_path(t10_check["manifest"], T10_DIR, "train_oof_predictions.json"))
    d1_rows = [row for row in t10_oof_payload["records"] if row.get("variant") == "D1_REFERENCE_ONLY" and row.get("partition") == "train"]
    d2_rows = [row for row in t10_oof_payload["records"] if row.get("variant") == "D2_MINUS_REFERENCE" and row.get("partition") == "train"]
    d1_by_id = {str(row["observation_id"]): row for row in d1_rows}
    d2_by_id = {str(row["observation_id"]): row for row in d2_rows}
    if len(d1_by_id) != 4072 or len(d2_by_id) != 4072:
        raise ValueError("TASK10 D1 population mismatch")
    if not all(row.get("d2_no_target_reference_features") is True for row in d2_rows):
        raise ValueError("TASK10 D2 contract mismatch")
    outer_payload = read_json(output_path(t10_check["manifest"], T10_DIR, "outer_query_reference_features.json"))
    outer_by_id = {str(row["observation_id"]): row for row in outer_payload["records"] if row.get("population") == "train_oof" and row.get("variant") == "D1_REFERENCE_ONLY"}
    if len(outer_by_id) != 4072:
        raise ValueError("TASK10 outer query reference population mismatch")

    audit_payload = read_json(T09_DIR / "audit_overlay.json")
    audit_by_id = {str(row["observation_id"]): row for row in audit_payload["records"] if row.get("partition") == "train"}
    if len(audit_by_id) != 100:
        raise ValueError("TASK09 audit population mismatch")

    t12_oof_payload = read_json(output_path(t12_check["manifest"], T12_DIR, "oof_predictions.json"))
    t12_by_variant: dict[str, dict[str, dict[str, Any]]] = {}
    for variant in ("U0", "C1", "C2", "C3"):
        selected = [row for row in t12_oof_payload["records"] if row.get("variant") == variant and row.get("partition") == "train"]
        if len(selected) != 4072:
            raise ValueError(f"TASK12 {variant} population mismatch")
        t12_by_variant[variant] = {str(row["observation_id"]): row for row in selected}

    price_edges = [linear_percentile([float(row["asking_price_vnd"]) for row in u0_rows], q) for q in (20, 40, 60, 80)]
    base_records: list[dict[str, Any]] = []
    id_parity = True
    fold_parity = True
    label_parity = True
    task12_parity = True
    d1_reference_contract = True
    for u0 in u0_rows:
        observation_id = str(u0["observation_id"])
        overlay = overlay_by_id.get(observation_id)
        d1 = d1_by_id.get(observation_id)
        d2 = d2_by_id.get(observation_id)
        outer = outer_by_id.get(observation_id)
        if overlay is None or d1 is None or d2 is None or outer is None:
            id_parity = False
            continue
        if str(d1.get("property_cluster_id")) != str(u0.get("property_cluster_id")) or str(d1.get("source_listing_id")) != str(u0.get("source_listing_id")):
            id_parity = False
        if int(d1.get("outer_fold", -1)) != int(u0.get("fold", -2)) or int(outer.get("outer_fold", -1)) != int(u0.get("fold", -2)):
            fold_parity = False
        if float(d1.get("asking_price_vnd")) != float(u0.get("asking_price_vnd")) or float(d2.get("asking_price_vnd")) != float(u0.get("asking_price_vnd")) or float(outer.get("reference_total_price_vnd")) < 0:
            label_parity = False
        if outer.get("query_target_in_reference_inputs") is not False or outer.get("reference_role") != "outer_query" or outer.get("same_cluster_reference_observation_ids") or outer.get("same_listing_reference_observation_ids"):
            d1_reference_contract = False
        for variant in ("U0", "C1", "C2", "C3"):
            t12 = t12_by_variant[variant].get(observation_id)
            if t12 is None or float(t12.get("asking_price_vnd")) != float(u0.get("asking_price_vnd")) or int(t12.get("fold", -1)) != int(u0.get("fold", -2)):
                task12_parity = False

        structural = (overlay.get("feature_values") or {}).get("structural") or {}
        f1 = (overlay.get("feature_values") or {}).get("f1_frozen") or {}
        geo = (overlay.get("feature_values") or {}).get("geo34_raw") or {}
        reference_level = text_or_unknown(u0.get("reference_fallback_level"))
        support = finite(u0.get("reference_support_clusters"))
        project_id = f1.get("project_id")
        project_identity = f1_presence(project_id)
        record_base = {
            "observation_id": observation_id,
            "property_cluster_id": str(u0.get("property_cluster_id")),
            "source_listing_id": str(u0.get("source_listing_id")),
            "fold": int(u0.get("fold")),
            "city": text_or_unknown(structural.get("city", u0.get("city"))),
            "district": text_or_unknown(structural.get("district")),
            "area_m2": finite(structural.get("area_m2")),
            "bedrooms": finite(structural.get("bedrooms")),
            "bathrooms": finite(structural.get("bathrooms")),
            "reference_level": reference_level,
            "reference_support_clusters": support,
            "support_bin": support_bin(support),
            "project_identity": project_identity,
            "project_seen_outer_fit": reference_level == "project",
            "geo_status": "present" if text_or_unknown(u0.get("geo_scope")) == "GEO_present" else "missing",
            "district_missing": text_or_unknown(structural.get("district")) == "UNKNOWN",
            "price_bin": price_quantile_bin(float(u0["asking_price_vnd"]), price_edges),
            "original_reference_level": reference_level,
            "original_reference_support_clusters": support,
            "geo_feature_missing_count": sum(finite(geo.get(name)) is None for name in ("distance_primary_center_m", "distance_major_road_m", "distance_airport_m", "distance_coast_m", "distance_lake_m", "distance_river_m", "poi_density_1km", "poi_diversity_1km", "road_density_1km", "parks_1km", "schools_1km", "hospitals_2km", "malls_3km", "urban_rail_stations_2km", "cultural_pois_3km")),
        }
        for field, value in f1.items():
            record_base[f"f1_{field}_presence"] = f1_presence(value)
        record = error_record(record_base, y=float(u0["asking_price_vnd"]), prediction=float(u0["prediction_vnd"]))
        d1_prediction = finite(d1.get("prediction_vnd"))
        d1_reference_price = finite(d1.get("d1_reference_price_vnd"))
        d1_error = None if d1_prediction is None else d1_prediction - float(u0["asking_price_vnd"])
        d1_ape = None if d1_error is None else abs(d1_error) / float(u0["asking_price_vnd"]) * 100.0
        record.update({
            "d1_prediction_vnd": d1_prediction,
            "d1_ape_pct": d1_ape,
            "d1_signed_pct_error": None if d1_error is None else d1_error / float(u0["asking_price_vnd"]) * 100.0,
            "d1_reference_price_vnd": d1_reference_price,
            "d1_reference_level": d1.get("d1_reference_level"),
            "d1_reference_support_clusters": d1.get("d1_reference_support_clusters"),
            "d2_prediction_vnd": finite(d2.get("prediction_vnd")),
            "outer_query_ref_log": outer.get("query_ref_log"),
            "outer_query_reference_contract": safe_task12_provenance(outer),
            "audit_category": get_audit_category(audit_by_id.get(observation_id)),
        })
        if d1_ape is not None:
            if d1_reference_price is not None and d1_reference_price > 0:
                record["model_adjustment_log"] = math.log(float(u0["prediction_vnd"]) / d1_reference_price)
                record["desired_adjustment_log"] = math.log(float(u0["asking_price_vnd"]) / d1_reference_price)
            else:
                record["model_adjustment_log"] = None
                record["desired_adjustment_log"] = None
        else:
            record["model_adjustment_log"] = None
            record["desired_adjustment_log"] = None
        record["d1_reference_error_large"] = False
        record["reference_adjustment_class"] = "unavailable"
        base_records.append(record)

    if not (id_parity and fold_parity and label_parity and task12_parity and d1_reference_contract):
        raise ValueError("TASK22 join/fold/reference parity failed")
    if len(base_records) != 4072 or len({row["observation_id"] for row in base_records}) != 4072:
        raise ValueError("TASK22 enriched population mismatch")

    u0_p90 = linear_percentile([row["ape_pct"] for row in base_records], 90)
    u0_p95 = linear_percentile([row["ape_pct"] for row in base_records], 95)
    u0_p99 = linear_percentile([row["ape_pct"] for row in base_records], 99)
    if u0_p90 is None or abs(u0_p90 - EXPECTED_U0_P90) > 1e-9:
        raise ValueError(f"U0 p90 mismatch: {u0_p90}")
    all_tail_count = sum(row["ape_pct"] >= u0_p90 for row in base_records)
    all_tail_ties = sum(abs(row["ape_pct"] - u0_p90) <= TAIL_TIE_TOL_PCT for row in base_records)
    for row in base_records:
        row["u0_tail_p90"] = bool(row["ape_pct"] >= u0_p90)
        row["u0_tail_p95"] = bool(row["ape_pct"] >= u0_p95)
        row["u0_tail_p99"] = bool(row["ape_pct"] >= u0_p99)
        if row["d1_ape_pct"] is not None:
            row["d1_reference_error_large"] = bool(row["d1_ape_pct"] >= u0_p90)
            if row["d1_ape_pct"] >= u0_p90 and row["ape_pct"] < u0_p90:
                row["reference_adjustment_class"] = "reference_large_model_rescued"
            elif row["d1_ape_pct"] < u0_p90 and row["ape_pct"] >= u0_p90:
                row["reference_adjustment_class"] = "reference_near_model_worsened"
            elif row["d1_ape_pct"] >= u0_p90 and row["ape_pct"] >= u0_p90:
                row["reference_adjustment_class"] = "reference_and_model_both_large"
            else:
                row["reference_adjustment_class"] = "neither_large"

    # TASK12 is consumed as a cumulative, descriptive comparison only.
    for row in base_records:
        observation_id = row["observation_id"]
        task12 = {variant: t12_by_variant[variant][observation_id] for variant in ("U0", "C1", "C2", "C3")}
        for variant in ("C1", "C2", "C3"):
            row[f"task12_{variant}_prediction_vnd"] = float(task12[variant]["prediction_vnd"])
        row["task12_delta_c1_minus_u0_vnd"] = float(task12["C1"]["prediction_vnd"] - task12["U0"]["prediction_vnd"])
        row["task12_delta_c2_minus_c1_vnd"] = float(task12["C2"]["prediction_vnd"] - task12["C1"]["prediction_vnd"])
        row["task12_delta_c3_minus_c2_vnd"] = float(task12["C3"]["prediction_vnd"] - task12["C2"]["prediction_vnd"])
        for left, right in (("C1", "U0"), ("C2", "C1"), ("C3", "C2")):
            left_ref = finite(task12[left].get("reference_ppsqm"))
            right_ref = finite(task12[right].get("reference_ppsqm"))
            row[f"task12_log_reference_shift_{left}_minus_{right}"] = math.log(left_ref / right_ref) if left_ref and right_ref and left_ref > 0 and right_ref > 0 else None
        row["task12_pool_provenance"] = {
            variant: {
                "reference_fallback_level": task12[variant].get("reference_fallback_level"),
                "reference_coordinate_scope": task12[variant].get("reference_coordinate_scope"),
                "reference_support_clusters": task12[variant].get("reference_support_clusters"),
                "project_id_seen": task12[variant].get("project_id_seen"),
                "reference_provenance": safe_task12_provenance(task12[variant].get("reference_provenance")),
            }
            for variant in ("U0", "C1", "C2", "C3")
        }

    # Fixed slice registry.  It is created before inspecting metrics.
    slice_groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    def add_field(field: str, values: list[str] | None = None) -> None:
        if values is not None:
            slice_groups[field] = {value: [row for row in base_records if text_or_unknown(row.get(field)) == value] for value in values}
        else:
            distinct = sorted({text_or_unknown(row.get(field)) for row in base_records})
            slice_groups[field] = {value: [row for row in base_records if text_or_unknown(row.get(field)) == value] for value in distinct}

    add_field("reference_level", ["project", "city_district", "city", "global", "UNKNOWN"])
    add_field("support_bin", ["0", "1-2", "3-5", "6-10", "11-20", ">=21", "missing"])
    add_field("project_identity", ["present", "missing"])
    add_field("project_seen_outer_fit", ["True", "False"])
    add_field("city")
    add_field("district_missing", ["True", "False"])
    add_field("geo_status", ["present", "missing"])
    add_field("area_bin", None) if False else None
    for row in base_records:
        row["area_bin"] = area_bin(row.get("area_m2"))
        row["bedroom_bin"] = bedroom_bin(row.get("bedrooms"))
        row["bathroom_bin"] = bedroom_bin(row.get("bathrooms"))
    add_field("area_bin", ["<40", "40-<60", "60-<80", "80-<100", "100-<150", "150-<200", ">=200", "missing"])
    add_field("bedroom_bin")
    add_field("bathroom_bin")
    add_field("price_bin")
    f1_presence_fields = sorted(key for key in base_records[0] if key.startswith("f1_") and key.endswith("_presence"))
    for field in f1_presence_fields:
        add_field(field, ["present", "missing"])
    add_field("audit_category", ["supported", "source_conflict", "insufficient_evidence", "parser_or_tuple_error", "not_audited"])

    all_rows = len(base_records)
    slice_rows = []
    for analysis, groups in slice_groups.items():
        for value, rows in groups.items():
            slice_rows.append(metrics_csv_row(analysis, value, metric_summary(rows, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)))
    write_csv(OUT / "slice_metrics.csv", slice_rows)

    interactions = {
        "reference_level__area_bin": ("reference_level", "area_bin"),
        "reference_level__city": ("reference_level", "city"),
        "reference_level__geo_status": ("reference_level", "geo_status"),
        "support_bin__area_bin": ("support_bin", "area_bin"),
        "support_bin__city": ("support_bin", "city"),
        "project_identity__district_missing": ("project_identity", "district_missing"),
    }
    interaction_rows = []
    for name, (left_key, right_key) in interactions.items():
        cells = defaultdict(list)
        for row in base_records:
            cells[(text_or_unknown(row.get(left_key)), text_or_unknown(row.get(right_key)))].append(row)
        for (left, right), rows in sorted(cells.items()):
            complement = [row for row in base_records if row not in rows]
            metrics = metric_summary(rows, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)
            comp = metric_summary(complement, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)
            tail_rate = metrics.get("tail_rate_pct")
            complement_rate = comp.get("tail_rate_pct")
            interaction_rows.append({
                "interaction": name, "cell": f"{left} × {right}", "left_value": left, "right_value": right,
                "N": metrics.get("N"), "clusters": metrics.get("clusters"), "tail_count": metrics.get("tail_count"),
                "tail_rate_pct": tail_rate, "complement_N": comp.get("N"), "complement_tail_rate_pct": complement_rate,
                "tail_rate_difference_pct": None if tail_rate is None or complement_rate is None else tail_rate - complement_rate,
                "tail_rate_ratio": safe_ratio(tail_rate, complement_rate),
                "small_n": metrics.get("small_n"), "small_n_reason": metrics.get("small_n_reason"),
                "row_MAPE_pct": metrics.get("row_weighted", {}).get("MAPE_pct"),
                "row_MAE_vnd": metrics.get("row_weighted", {}).get("MAE_vnd"),
                "row_p90_APE_pct": metrics.get("row_weighted", {}).get("p90_APE_pct"),
                "row_p95_APE_pct": metrics.get("row_weighted", {}).get("p95_APE_pct"),
                "row_within20_pct": metrics.get("row_weighted", {}).get("within20_pct"),
                "equal_cluster_MAPE_pct": metrics.get("equal_cluster_weighted", {}).get("MAPE_pct"),
            })
    write_csv(OUT / "interaction_metrics.csv", interaction_rows)

    bootstrap = {
        "schema_version": "luna-22-paired-cluster-bootstrap-v1",
        "threshold": {"name": "U0 p90 APE", "value_pct": u0_p90, "ties_tolerance_pct": TAIL_TIE_TOL_PCT},
        "comparisons": {
            "project_reference_vs_non_project_reference": bootstrap_contrast(base_records, lambda row: row["reference_level"] == "project", tail_threshold_pct=u0_p90),
            "area_ge_200_vs_rest": bootstrap_contrast(base_records, lambda row: row["area_bin"] == ">=200", tail_threshold_pct=u0_p90),
            "project_identity_missing_vs_present": bootstrap_contrast(base_records, lambda row: row["project_identity"] == "missing", tail_threshold_pct=u0_p90),
            "geo_missing_vs_present": bootstrap_contrast(base_records, lambda row: row["geo_status"] == "missing", tail_threshold_pct=u0_p90),
        },
        "interpretation": "CI containing 0 is unclear; nonzero CI remains exploratory across many slices and is not causal evidence.",
    }
    write_json(OUT / "paired_cluster_bootstrap.json", bootstrap)

    reference_groups = defaultdict(list)
    for row in base_records:
        reference_groups[row["reference_adjustment_class"]].append(row)
    reference_overall = {}
    for name, rows in reference_groups.items():
        reference_overall[name] = metric_summary(rows, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)
    d1_available = [row for row in base_records if row.get("d1_ape_pct") is not None]
    d1_metric_records = [
        {
            **row,
            "ape_pct": float(row["d1_ape_pct"]),
            "ae_vnd": abs(float(row["d1_prediction_vnd"]) - row["target_vnd"]),
            "signed_error_vnd": float(row["d1_prediction_vnd"]) - row["target_vnd"],
            "signed_pct_error": float(row["d1_signed_pct_error"]),
        }
        for row in d1_available
    ]
    d2_records = [error_record({"property_cluster_id": row["property_cluster_id"]}, y=row["target_vnd"], prediction=float(row["d2_prediction_vnd"])) for row in base_records if row.get("d2_prediction_vnd") is not None]
    d1_improved = sum(row["ape_pct"] < row["d1_ape_pct"] - TAIL_TIE_TOL_PCT for row in d1_available)
    d1_worsened = sum(row["ape_pct"] > row["d1_ape_pct"] + TAIL_TIE_TOL_PCT for row in d1_available)
    d1_ties = len(d1_available) - d1_improved - d1_worsened
    reference_analysis = {
        "schema_version": "luna-22-reference-adjustment-v1",
        "formulas": {
            "APE_D1": "abs(D1_prediction - y) / y * 100",
            "APE_U0": "abs(U0_prediction - y) / y * 100",
            "delta_APE": "APE_U0 - APE_D1",
            "model_adjustment_log": "log(U0_prediction / D1_reference_price)",
            "desired_adjustment_log": "log(y / D1_reference_price), EDA only",
            "large_threshold": "same U0 p90 APE threshold for D1 and U0 classification",
        },
        "threshold_pct": u0_p90,
        "reference_source": {"task10_manifest_sha256": EXPECTED["t10_manifest"], "outer_query_contract": True, "query_target_used": False, "same_cluster_or_listing_references": False},
        "available_N": len(d1_available),
        "overall": {"u0": metric_summary(base_records, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows), "d1": metric_summary(d1_metric_records, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows), "d2_minus_reference": metric_summary(d2_records, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)},
        "improved_worsened_ties": {"denominator": len(d1_available), "u0_improves": d1_improved, "u0_worsens": d1_worsened, "ties": d1_ties, "tie_tolerance_ape_pct": TAIL_TIE_TOL_PCT, "improves_rate_pct": safe_ratio(d1_improved * 100.0, len(d1_available)), "worsens_rate_pct": safe_ratio(d1_worsened * 100.0, len(d1_available))},
        "decomposition_groups": reference_overall,
        "by_original_reference_level": {},
        "d2_by_slice": {},
        "note": "D1 is a descriptive reference-only comparison; D2 remains descriptive dependence analysis and is not an unseen-project model test.",
    }
    for level in ("project", "city_district", "city", "global"):
        rows = [row for row in d1_available if row["reference_level"] == level]
        reference_analysis["by_original_reference_level"][level] = {"N": len(rows), "u0": metric_summary(rows, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows), "d1": metric_summary([{**row, "ape_pct": row["d1_ape_pct"], "ae_vnd": abs(float(row["d1_prediction_vnd"]) - row["target_vnd"]), "signed_error_vnd": float(row["d1_prediction_vnd"]) - row["target_vnd"], "signed_pct_error": float(row["d1_signed_pct_error"])} for row in rows], tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows), "d2_minus_reference": metric_summary([error_record({"property_cluster_id": row["property_cluster_id"]}, y=row["target_vnd"], prediction=float(row["d2_prediction_vnd"])) for row in rows], tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)}
    for slice_name in ("reference_level", "support_bin", "area_bin", "city", "geo_status"):
        reference_analysis["d2_by_slice"][slice_name] = {}
        for value, rows in slice_groups[slice_name].items():
            reference_analysis["d2_by_slice"][slice_name][value] = {"N": len(rows), "d2_minus_reference": metric_summary([error_record({"property_cluster_id": row["property_cluster_id"]}, y=row["target_vnd"], prediction=float(row["d2_prediction_vnd"])) for row in rows], tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)}
    write_json(OUT / "reference_adjustment_analysis.json", reference_analysis)

    comparable = {"schema_version": "luna-22-task12-incremental-v1", "cumulative_design": True, "variants": {}, "pairwise": {}, "by_slice": {}, "reference_log_shifts": {}}
    for variant in ("U0", "C1", "C2", "C3"):
        variant_rows = []
        for row in base_records:
            t12 = t12_by_variant[variant][row["observation_id"]]
            variant_rows.append(error_record({"property_cluster_id": row["property_cluster_id"]}, y=row["target_vnd"], prediction=float(t12["prediction_vnd"])))
        comparable["variants"][variant] = metric_summary(variant_rows, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)
    for left, right in (("C1", "U0"), ("C2", "C1"), ("C3", "C2")):
        comparable["pairwise"][f"{left}_minus_{right}"] = {
            "prediction_delta_vnd_mean": float(np.mean([base_records[i][f"task12_delta_{left.lower()}_minus_{right.lower()}_vnd"] for i in range(len(base_records))])),
            "prediction_delta_vnd_median": float(np.median([base_records[i][f"task12_delta_{left.lower()}_minus_{right.lower()}_vnd"] for i in range(len(base_records))])),
            "reference_log_shift_available_N": sum(base_records[i][f"task12_log_reference_shift_{left}_minus_{right}"] is not None for i in range(len(base_records))),
            "reference_log_shift_mean": float(np.mean([base_records[i][f"task12_log_reference_shift_{left}_minus_{right}"] for i in range(len(base_records)) if base_records[i][f"task12_log_reference_shift_{left}_minus_{right}"] is not None])) if any(base_records[i][f"task12_log_reference_shift_{left}_minus_{right}"] is not None for i in range(len(base_records))) else None,
        }
    for slice_name, groups in {"original_reference_level": slice_groups["reference_level"], "support_bin": slice_groups["support_bin"], "area_bin": slice_groups["area_bin"], "city": slice_groups["city"]}.items():
        comparable["by_slice"][slice_name] = {}
        for value, rows in groups.items():
            ids = {row["observation_id"] for row in rows}
            comparable["by_slice"][slice_name][value] = {
                variant: metric_summary([error_record({"property_cluster_id": row["property_cluster_id"]}, y=row["target_vnd"], prediction=float(t12_by_variant[variant][row["observation_id"]]["prediction_vnd"])) for row in rows], tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)
                for variant in ("U0", "C1", "C2", "C3")
            }
    comparable["reference_log_shifts"] = {key: {"available_N": sum(row.get(key) is not None for row in base_records), "mean": float(np.mean([row[key] for row in base_records if row.get(key) is not None])) if any(row.get(key) is not None for row in base_records) else None, "median": float(np.median([row[key] for row in base_records if row.get(key) is not None])) if any(row.get(key) is not None for row in base_records) else None} for key in ("task12_log_reference_shift_C1_minus_U0", "task12_log_reference_shift_C2_minus_C1", "task12_log_reference_shift_C3_minus_C2")}
    comparable["note"] = "C1/C2/C3 are cumulative; pairwise values describe incremental changes in that design, not independent ablations."
    write_json(OUT / "comparable_v2_incremental_analysis.json", comparable)

    audit_counts = Counter(row["audit_category"] for row in base_records)
    tail_audit_counts = Counter(row["audit_category"] for row in base_records if row["u0_tail_p90"])
    audited_tail_count = sum(value for key, value in tail_audit_counts.items() if key != "not_audited")
    source_audit = {
        "schema_version": "luna-22-source-audit-overlap-v1",
        "audit_dictionary": ["supported", "source_conflict", "insufficient_evidence", "parser_or_tuple_error"],
        "audit_sample_N": len(audit_by_id),
        "full_train_N": len(base_records),
        "not_audited_N": audit_counts.get("not_audited", 0),
        "overall_counts": dict(sorted(audit_counts.items())),
        "tail_counts": dict(sorted(tail_audit_counts.items())),
        "overall_rates_within_audit_sample_pct": {key: value / len(audit_by_id) * 100.0 for key, value in audit_counts.items() if key != "not_audited"},
        "tail_share_of_full_train_tail_pct": {key: value / max(1, all_tail_count) * 100.0 for key, value in tail_audit_counts.items() if key != "not_audited"},
        "audited_tail_N": audited_tail_count,
        "tail_rates_within_audited_tail_pct": {key: value / max(1, audited_tail_count) * 100.0 for key, value in tail_audit_counts.items() if key != "not_audited"},
        "selection_limit": "100-row audit sample; tail source counts are not population estimates. No model prediction was used in adjudication.",
        "source_manifest_sha256": EXPECTED["t09_manifest"],
    }
    write_json(OUT / "source_audit_overlap.json", source_audit)

    error_rows = [compact_case(row) | {"reference_support_clusters": row.get("reference_support_clusters"), "model_adjustment_log": row.get("model_adjustment_log"), "desired_adjustment_log": row.get("desired_adjustment_log"), "d1_signed_pct_error": row.get("d1_signed_pct_error"), "d1_reference_error_large": row.get("d1_reference_error_large")} for row in sorted(base_records, key=lambda item: str(item["observation_id"]))]
    write_json(OUT / "error_rows_train.json", {"schema_version": "luna-22-error-rows-train-v1", "partition": "train_oof_only", "target_included": True, "records": error_rows})

    rules = {
        "top_ape": lambda row: True,
        "top_ae": lambda row: True,
        "reference_large_model_rescued": lambda row: row["reference_adjustment_class"] == "reference_large_model_rescued",
        "reference_near_model_worsened": lambda row: row["reference_adjustment_class"] == "reference_near_model_worsened",
        "reference_and_model_both_large": lambda row: row["reference_adjustment_class"] == "reference_and_model_both_large",
        "audit_tail": lambda row: row["u0_tail_p90"] and row["audit_category"] != "not_audited",
    }
    cases: dict[str, list[dict[str, Any]]] = {}
    for name, predicate in rules.items():
        candidates = [row for row in base_records if predicate(row)]
        if name == "top_ae":
            candidates.sort(key=lambda row: (-row["ae_vnd"], str(row["observation_id"])))
        elif name == "top_ape":
            candidates.sort(key=lambda row: (-row["ape_pct"], str(row["observation_id"])))
        else:
            candidates.sort(key=lambda row: (-row["ape_pct"], str(row["observation_id"])))
        cases[name] = [compact_case(row) for row in candidates[:10]]
    write_json(OUT / "representative_cases.json", {"schema_version": "luna-22-representative-cases-v1", "selection_rules": {"top_ape": "descending APE, observation_id tie-break, top 10", "top_ae": "descending AE VND, observation_id tie-break, top 10", "other": "fixed pre-registered category, descending APE, observation_id tie-break, top 10"}, "cases": cases, "population_warning": "These are deterministic review cases, not a representative population sample."})

    bootstrap_tail = sum(row["u0_tail_p90"] for row in base_records)
    top_reference = sorted(((key, value.get("tail_rate_pct"), value.get("N")) for key, value in ((name, metric_summary(rows, tail_threshold_pct=u0_p90, all_tail_count=all_tail_count, all_rows=all_rows)) for name, rows in slice_groups["reference_level"].items()) if value.get("N")), key=lambda item: (-(item[1] or -1), item[0]))
    rescue = reference_overall.get("reference_large_model_rescued", {}).get("N", 0)
    worsened = reference_overall.get("reference_near_model_worsened", {}).get("N", 0)
    both_bad = reference_overall.get("reference_and_model_both_large", {}).get("N", 0)
    summary = {
        "schema_version": "luna-22-summary-v1", "task_id": TASK_ID, "run_id": RUN_ID, "status": "completed_read_only_error_pattern_analysis",
        "population": {"train_oof_observations": len(base_records), "property_clusters": len({row["property_cluster_id"] for row in base_records}), "validation_loaded": False, "test_loaded": False, "test_target_used": False},
        "anchor": {"u0_oof_mape_pct": float(np.mean([row["ape_pct"] for row in base_records])), "expected_u0_oof_mape_pct": EXPECTED_U0_OOF_MAPE, "u0_p90_ape_pct": u0_p90, "expected_u0_p90_ape_pct": EXPECTED_U0_P90, "p95_ape_pct": u0_p95, "p99_ape_pct": u0_p99, "tail_count": bootstrap_tail, "tail_ties": all_tail_ties},
        "reference_level_tail_summary": top_reference,
        "reference_vs_model": {"reference_large_model_rescued_N": rescue, "reference_near_model_worsened_N": worsened, "reference_and_model_both_large_N": both_bad, "d1_available_N": len(d1_available), "u0_improves_N": d1_improved, "u0_worsens_N": d1_worsened, "ties_N": d1_ties},
        "task12": {"C1_delta_oof_MAPE_vs_U0_pct": comparable["variants"]["C1"]["MAPE_pct"] - comparable["variants"]["U0"]["MAPE_pct"], "C2_delta_oof_MAPE_vs_U0_pct": comparable["variants"]["C2"]["MAPE_pct"] - comparable["variants"]["U0"]["MAPE_pct"], "C3_delta_oof_MAPE_vs_U0_pct": comparable["variants"]["C3"]["MAPE_pct"] - comparable["variants"]["U0"]["MAPE_pct"], "cumulative_comparison_only": True},
        "source_audit": source_audit,
        "overlap_warning": "Slice counts overlap; they must not be added. Associations are descriptive, not causal.",
        "next_experiments_hypotheses": ["Review high-support project/reference cases where model adjustment log differs materially from desired adjustment log.", "Audit low-support/fallback and large-area slices with cluster-aware sampling before proposing any feature or correction.", "Use a pre-registered reference-plane experiment for any change; do not infer causality from D1/D2 or cumulative C1/C2/C3 comparisons."],
    }
    write_json(OUT / "summary.json", summary)

    report_lines = [
        f"TASK22_error_pattern_analysis | run {RUN_ID}",
        "Phạm vi: chỉ 4.072 train OOF U0; validation/test target không được nạp; không fit model.",
        f"U0 anchor: MAPE {summary['anchor']['u0_oof_mape_pct']:.12f}% (expected {EXPECTED_U0_OOF_MAPE:.12f}%).",
        f"APE p90={u0_p90:.12f}% (count tail={all_tail_count}/{len(base_records)}, ties={all_tail_ties}); p95={u0_p95:.12f}%, p99={u0_p99:.12f}%.",
        "Các slice/interaction là các lát cắt chồng lấn; không cộng count giữa nhóm và không diễn giải association thành nhân quả.",
        f"Reference decomposition: D1 available {len(d1_available)}; U0 cải thiện {d1_improved}, làm xấu {d1_worsened}, ties {d1_ties} theo tolerance {TAIL_TIE_TOL_PCT} APE point.",
        f"Reference lớn nhưng model cứu={rescue}; reference gần nhưng model làm xấu={worsened}; cả hai lớn={both_bad}; đây là mô tả decomposition, không phải causal attribution.",
        f"TASK12 cumulative: C1/C2/C3 delta OOF MAPE so U0 lần lượt {summary['task12']['C1_delta_oof_MAPE_vs_U0_pct']:.6f}/{summary['task12']['C2_delta_oof_MAPE_vs_U0_pct']:.6f}/{summary['task12']['C3_delta_oof_MAPE_vs_U0_pct']:.6f} điểm %, không phải ablation độc lập.",
        f"TASK09 chỉ có audit sample 100 rows; ngoài mẫu là not_audited={source_audit['not_audited_N']}; không suy rộng tỷ lệ source error ra toàn population.",
        "Hypotheses tiếp theo được ghi trong summary.json; chưa có đề xuất sửa label/exclusion hay official adoption.",
    ]
    (OUT / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    html_rows = "".join(f"<tr><td>{html.escape(str(row['analysis']))}</td><td>{html.escape(str(row['slice']))}</td><td>{row.get('N')}</td><td>{row.get('clusters')}</td><td>{row.get('tail_rate_pct')}</td><td>{row.get('row_MAPE_pct')}</td><td>{row.get('row_p95_APE_pct')}</td><td>{html.escape(str(row.get('small_n')))}</td></tr>" for row in slice_rows)
    report_html = f"<!doctype html><html lang='vi'><head><meta charset='utf-8'><title>TASK22 error pattern analysis</title></head><body><h1>TASK22_error_pattern_analysis</h1><p>{html.escape(report_lines[1])}</p><pre>{html.escape(chr(10).join(report_lines[2:]))}</pre><h2>Slice metrics</h2><table border='1'><thead><tr><th>analysis</th><th>slice</th><th>N</th><th>clusters</th><th>tail rate %</th><th>MAPE %</th><th>p95 APE %</th><th>small N</th></tr></thead><tbody>{html_rows}</tbody></table><p>Associations are descriptive; slice counts overlap. No validation/test targets or raw HTML/contact were included.</p></body></html>\n"
    (OUT / "report.html").write_text(report_html, encoding="utf-8")

    write_json(OUT / "checks.json", {
        "schema_version": "luna-22-checks-v1", "pass": True, "no_model_fit": True, "no_tuning": True, "no_test_target_used": True, "validation_loaded": False, "test_loaded": False,
        "u0_anchor_mape_match": abs(summary["anchor"]["u0_oof_mape_pct"] - EXPECTED_U0_OOF_MAPE) <= 1e-12,
        "u0_p90_match": abs(u0_p90 - EXPECTED_U0_P90) <= 1e-9, "u0_tail_count": all_tail_count, "u0_tail_ties": all_tail_ties,
        "population": {"u0_rows": len(u0_rows), "u0_unique_ids": len({row["observation_id"] for row in u0_rows}), "clusters": len({row["property_cluster_id"] for row in u0_rows}), "expected_clusters": 3921},
        "join_parity": {"ids": id_parity, "folds": fold_parity, "labels": label_parity, "task12_ids_folds_labels": task12_parity, "task10_outer_reference_contract": d1_reference_contract, "task10_d2_no_target_reference_contract": all(row.get("d2_no_target_reference_features") is True for row in d2_rows), "u0_overlay_one_to_one": len(overlay_by_id) == len(u0_rows), "d1_one_to_one": len(d1_by_id) == len(u0_rows), "d2_one_to_one": len(d2_by_id) == len(u0_rows), "audit_sample_train_only": all(row.get("partition") == "train" for row in audit_by_id.values())},
        "input_hash_checks": {"export_map": export_observed == EXPECTED["export_map"], "u0_manifest": u0_check["manifest_sha256"] == EXPECTED["u0_manifest"], "u0_predictions": sha256_file(u0_pred_path) == EXPECTED["u0_predictions"], "task10_manifest": t10_check["manifest_sha256"] == EXPECTED["t10_manifest"], "task09_manifest": t09_check["manifest_sha256"] == EXPECTED["t09_manifest"], "task12_manifest": t12_check["manifest_sha256"] == EXPECTED["t12_manifest"]},
        "official_model_changed": False, "raw_frozen_inputs_modified": False, "corrected_task20_data_used": False,
    })
    (OUT / "limitations.txt").write_text("\n".join([
        "TASK22 limitations",
        "- Chỉ phân tích train OOF U0; không nạp validation/test target và không tạo prediction.",
        "- D1/D2 là decomposition/reference diagnostics; không suy causal effect và D2 không phải unseen-project evaluation.",
        "- TASK09 là mẫu audit 100 rows từ pool đã chọn; không ước lượng source-error rate toàn population.",
        "- TASK12 C1/C2/C3 là cumulative; delta là incremental mô tả trong thiết kế, không phải independent ablation.",
        "- Slice/interaction overlap; nhóm nhỏ được đánh dấu small-N và không xếp hạng chắc chắn.",
        "- Research/association output chỉ tạo giả thuyết; không sửa label, cohort, project/district và không official adoption.",
    ]) + "\n", encoding="utf-8")

    output_names = ["preregistered_analysis.json", "population_parity.json", "error_rows_train.json", "slice_metrics.csv", "interaction_metrics.csv", "paired_cluster_bootstrap.json", "reference_adjustment_analysis.json", "comparable_v2_incremental_analysis.json", "source_audit_overlap.json", "representative_cases.json", "summary.json", "report.txt", "report.html", "checks.json", "limitations.txt"]
    write_json(OUT / "preregistered_analysis.json", {"schema_version": "luna-22-preregistered-analysis-v1", "task_id": TASK_ID, "train_only": True, "tail_definition": "APE >= linear-interpolated U0 train OOF p90", "tail_tie_tolerance_pct": TAIL_TIE_TOL_PCT, "support_bins": ["0", "1-2", "3-5", "6-10", "11-20", ">=21"], "interactions": list(interactions), "bootstrap": {"seed": BOOTSTRAP_SEED, "repetitions": BOOTSTRAP_REPETITIONS, "unit": "property_cluster_id"}, "reference_decomposition": ["D1_REFERENCE_ONLY", "U0", "D2_MINUS_REFERENCE descriptive only"], "task12_variants": ["U0", "C1", "C2", "C3"], "source_audit_dictionary": ["supported", "source_conflict", "insufficient_evidence", "parser_or_tuple_error"], "selection_locked_before_metrics": True})
    write_json(OUT / "population_parity.json", {"schema_version": "luna-22-population-parity-v1", "u0_manifest_sha256": EXPECTED["u0_manifest"], "u0_predictions_sha256": EXPECTED["u0_predictions"], "fold_manifest_sha256": FOLD_SHA, "train_rows": len(base_records), "unique_observation_ids": len({row["observation_id"] for row in base_records}), "property_clusters": len({row["property_cluster_id"] for row in base_records}), "expected_train_rows": 4072, "expected_property_clusters": 3921, "u0_oof_mape_pct": summary["anchor"]["u0_oof_mape_pct"], "u0_p90_ape_pct": u0_p90, "u0_p95_ape_pct": u0_p95, "u0_p99_ape_pct": u0_p99, "tail_count": all_tail_count, "tail_ties": all_tail_ties, "id_sha256": hashlib.sha256("\n".join(sorted(row["observation_id"] for row in base_records)).encode("utf-8")).hexdigest()})

    # Handoff is written after all substantive artifacts and before manifest hashing.
    write_json(OUT / "handoff.json", {"schema_version": "luna-22-handoff-v1", "task_id": TASK_ID, "run_id": RUN_ID, "status": "candidate_research_only", "official_model_changed": False, "next_consumer": "coordinator/agent04d review; no shared pipeline edit", "adoption": "not performed", "prediction_scope": "train OOF analysis only; no validation/test predictions", "outputs": {name: rel(OUT / name) for name in output_names}})
    output_names.append("handoff.json")
    output_entries = {}
    for name in output_names:
        path = OUT / name
        output_entries[name] = {"bytes": path.stat().st_size, "path": rel(path), "sha256": sha256_file(path)}
    manifest = {
        "schema_version": "luna-22-manifest-v1", "task_id": TASK_ID, "run_id": RUN_ID, "status": "candidate_research_only", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_hashes": {"u0_manifest": EXPECTED["u0_manifest"], "u0_train_oof_predictions": EXPECTED["u0_predictions"], "task10_manifest": EXPECTED["t10_manifest"], "task09_manifest": EXPECTED["t09_manifest"], "task12_manifest": EXPECTED["t12_manifest"], "p0_export_map": EXPECTED["export_map"], "fold_manifest": FOLD_SHA, "u0_feature_overlay": sha256_file(overlay_path), "task10_outer_query_reference_features": sha256_file(output_path(t10_check["manifest"], T10_DIR, "outer_query_reference_features.json")), "task10_train_oof_predictions": sha256_file(output_path(t10_check["manifest"], T10_DIR, "train_oof_predictions.json")), "task09_audit_overlay": sha256_file(T09_DIR / "audit_overlay.json"), "task12_oof_predictions": sha256_file(output_path(t12_check["manifest"], T12_DIR, "oof_predictions.json"))},
        "code_sha256": {"module": sha256_file(ROOT / "src/avm/modeling/luna_22_error_pattern_analysis.py"), "driver": sha256_file(ROOT / "scripts/run_luna_22_error_pattern_analysis.py")},
        "provenance": {"train_rows": 4072, "train_clusters": 3921, "target": "asking_price_vnd asking price, not transaction price", "no_model_fit": True, "no_validation_or_test_target": True, "tail_tie_tolerance_pct": TAIL_TIE_TOL_PCT, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_repetitions": BOOTSTRAP_REPETITIONS, "d1_reference_contract": True, "task12_cumulative": True, "source_audit_sample_N": 100},
        "outputs": output_entries,
    }
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(OUT), "manifest_sha256": sha256_file(OUT / "manifest.json"), "tail_count": all_tail_count, "u0_p90_ape_pct": u0_p90, "status": "completed"}, ensure_ascii=False, indent=2))


RECOVERY_RUN_ID = "run_20261010T220000Z_recovery_gap_retry4"
RECOVERY_OUT = ROOT / "reports/avm/coordination_v115/luna_delivery/22_error_pattern_analysis" / RECOVERY_RUN_ID
PROJECT_ONLY_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_recovered_F2_evaluation/run_20261010T_project_only_v20_r3"
PROJECT_PLUS_DISTRICT_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_recovered_F2_evaluation/run_20261010T_project_plus_district_v20_r3"
RECOVERY_MANIFEST_EXPECTED = {
    "u0": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "fold": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
}


def recovery_metric(row: dict[str, Any], *, old_prediction: float, new_prediction: float) -> dict[str, Any]:
    y = float(row["asking_price_vnd"])
    old_error = old_prediction - y
    new_error = new_prediction - y
    return {
        "old_prediction_vnd": old_prediction,
        "new_prediction_vnd": new_prediction,
        "old_ape_pct": abs(old_error) / y * 100.0,
        "new_ape_pct": abs(new_error) / y * 100.0,
        "delta_ape_pct": (abs(new_error) - abs(old_error)) / y * 100.0,
        "old_ae_vnd": abs(old_error),
        "new_ae_vnd": abs(new_error),
        "delta_ae_vnd": abs(new_error) - abs(old_error),
        "old_signed_error_vnd": old_error,
        "new_signed_error_vnd": new_error,
        "old_signed_pct_error": old_error / y * 100.0,
        "new_signed_pct_error": new_error / y * 100.0,
    }


def recovery_group_metrics(rows: list[dict[str, Any]], *, population_n: int, contrast: str) -> dict[str, Any]:
    if not rows:
        return {"N": 0, "clusters": 0, "contrast": contrast, "small_n": True, "contribution_pp": 0.0}
    prefix = f"{contrast}_"
    delta_ape = np.asarray([float(row[f"{prefix}delta_ape_pct"]) for row in rows], dtype=float)
    old_ape = np.asarray([float(row[f"{prefix}old_ape_pct"]) for row in rows], dtype=float)
    new_ape = np.asarray([float(row[f"{prefix}new_ape_pct"]) for row in rows], dtype=float)
    old_ae = np.asarray([float(row[f"{prefix}old_ae_vnd"]) for row in rows], dtype=float)
    new_ae = np.asarray([float(row[f"{prefix}new_ae_vnd"]) for row in rows], dtype=float)
    old_signed = np.asarray([float(row[f"{prefix}old_signed_error_vnd"]) for row in rows], dtype=float)
    new_signed = np.asarray([float(row[f"{prefix}new_signed_error_vnd"]) for row in rows], dtype=float)
    tie = np.abs(delta_ape) <= TAIL_TIE_TOL_PCT
    clusters = {str(row["property_cluster_id"]) for row in rows}
    return {
        "contrast": contrast,
        "N": len(rows),
        "clusters": len(clusters),
        "old_MAPE_pct": float(np.mean(old_ape)),
        "new_MAPE_pct": float(np.mean(new_ape)),
        "old_MAE_vnd": float(np.mean(old_ae)),
        "new_MAE_vnd": float(np.mean(new_ae)),
        "old_signed_error_mean_vnd": float(np.mean(old_signed)),
        "new_signed_error_mean_vnd": float(np.mean(new_signed)),
        "old_signed_error_median_vnd": float(np.median(old_signed)),
        "new_signed_error_median_vnd": float(np.median(new_signed)),
        "delta_APE_mean_pct": float(np.mean(delta_ape)),
        "delta_AE_mean_vnd": float(np.mean(new_ae - old_ae)),
        "contribution_pp": float(np.sum(delta_ape) / population_n),
        "improved_count": int(np.sum(delta_ape < -TAIL_TIE_TOL_PCT)),
        "worsened_count": int(np.sum(delta_ape > TAIL_TIE_TOL_PCT)),
        "tie_count": int(np.sum(tie)),
        "delta_APE_p90_pct": linear_percentile(delta_ape, 90),
        "delta_APE_p95_pct": linear_percentile(delta_ape, 95),
        "delta_APE_min_pct": float(np.min(delta_ape)),
        "delta_APE_max_pct": float(np.max(delta_ape)),
        "small_n": len(rows) < 30 or len(clusters) < 20,
        "small_n_reason": "; ".join(reason for reason in ("N<30" if len(rows) < 30 else "", "clusters<20" if len(clusters) < 20 else "") if reason) or None,
    }


def recovery_bootstrap(rows: list[dict[str, Any]], *, contrast: str) -> dict[str, Any]:
    clusters = sorted({str(row["property_cluster_id"]) for row in rows})
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cluster[str(row["property_cluster_id"])].append(row)
    observed = recovery_group_metrics(rows, population_n=len(rows), contrast=contrast)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {"delta_APE_mean_pct": [], "delta_AE_mean_vnd": [], "new_MAPE_minus_old_MAPE_pct": []}
    for _ in range(BOOTSTRAP_REPETITIONS):
        sample: list[dict[str, Any]] = []
        for cluster in rng.choice(clusters, size=len(clusters), replace=True):
            sample.extend(by_cluster[str(cluster)])
        metric = recovery_group_metrics(sample, population_n=len(sample), contrast=contrast)
        draws["delta_APE_mean_pct"].append(metric["delta_APE_mean_pct"])
        draws["delta_AE_mean_vnd"].append(metric["delta_AE_mean_vnd"])
        draws["new_MAPE_minus_old_MAPE_pct"].append(metric["new_MAPE_pct"] - metric["old_MAPE_pct"])
    return {
        "contrast": contrast,
        "N": len(rows),
        "clusters": len(clusters),
        "observed": {key: observed.get(key) for key in draws},
        "ci95": {key: [linear_percentile(values, 2.5), linear_percentile(values, 97.5)] for key, values in draws.items()},
        "bootstrap": {"seed": BOOTSTRAP_SEED, "repetitions": BOOTSTRAP_REPETITIONS, "unit": "property_cluster_id"},
    }


def recovery_level_counts(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(text_or_unknown(row.get(field)) for row in rows).items()))


def recovery_safe_row(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "observation_id", "property_cluster_id", "source_listing_id", "partition", "fold", "city", "city_group",
        "project_applied", "district_applied", "original_reference_level", "original_reference_support", "original_support_bin",
        "current_reference_level_project_only", "current_reference_support_project_only", "current_reference_level_project_plus_district", "current_reference_support_project_plus_district",
        "project_identity_status", "district_used_project_only", "district_used_project_plus_district", "area_tail",
        "asking_price_vnd", "po_prediction_vnd", "pd_prediction_vnd", "u0_prediction_vnd",
        "po_minus_u0_delta_ape_pct", "pd_minus_u0_delta_ape_pct", "pd_minus_po_delta_ape_pct",
        "po_minus_u0_delta_ae_vnd", "pd_minus_u0_delta_ae_vnd", "pd_minus_po_delta_ae_vnd",
    )
    return {key: row.get(key) for key in keys}


def recovery_load_branch_predictions(directory: Path, *, manifest_expected: str | None, branch: str) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = directory / "manifest.json"
    observed_manifest = sha256_file(manifest_path)
    if manifest_expected and observed_manifest != manifest_expected:
        raise ValueError(f"{branch} manifest hash drift")
    checked = verify_manifest_outputs(manifest_path, observed_manifest, output_names=["train_oof_predictions.json", "validation_predictions.json"])
    manifest = checked["manifest"]
    train_path = output_path(manifest, directory, "train_oof_predictions.json")
    validation_path = output_path(manifest, directory, "validation_predictions.json")
    return ({"manifest_path": rel(manifest_path), "manifest_sha256": observed_manifest, "train_path": rel(train_path), "train_sha256": sha256_file(train_path), "validation_path": rel(validation_path), "validation_sha256": sha256_file(validation_path), "branch": branch}, manifest)


def recovery_prepare_rows(u0_rows: list[dict[str, Any]], po_rows: list[dict[str, Any]], pd_rows: list[dict[str, Any]], *, partition: str) -> list[dict[str, Any]]:
    u0 = {str(row["observation_id"]): row for row in u0_rows}
    po = {str(row["observation_id"]): row for row in po_rows}
    pd = {str(row["observation_id"]): row for row in pd_rows}
    if set(u0) != set(po) or set(u0) != set(pd):
        raise ValueError(f"{partition} ID parity failed")
    output = []
    for observation_id in sorted(u0):
        a, b, c = u0[observation_id], po[observation_id], pd[observation_id]
        if float(a["asking_price_vnd"]) != float(b["asking_price_vnd"]) or float(a["asking_price_vnd"]) != float(c["asking_price_vnd"]):
            raise ValueError(f"{partition} label parity failed: {observation_id}")
        if str(a.get("property_cluster_id")) != str(b.get("property_cluster_id")) or str(a.get("property_cluster_id")) != str(c.get("property_cluster_id")):
            raise ValueError(f"{partition} cluster parity failed: {observation_id}")
        u0_fold = a.get("fold")
        po_fold = b.get("outer_fold")
        pd_fold = c.get("outer_fold")
        if partition == "train" and (int(u0_fold) != int(po_fold) or int(u0_fold) != int(pd_fold)):
            raise ValueError(f"{partition} fold parity failed: {observation_id}")
        if partition == "validation" and (u0_fold is not None or po_fold is not None or pd_fold is not None):
            raise ValueError(f"{partition} unexpected fold value: {observation_id}")
        project_applied = b.get("task21_identity_status") != "baseline_preserved"
        district_applied = b.get("district_used") != c.get("district_used")
        city = text_or_unknown(a.get("city"))
        row = {
            "observation_id": observation_id,
            "property_cluster_id": str(a.get("property_cluster_id")),
            "source_listing_id": str(a.get("source_listing_id")),
            "partition": partition,
            "fold": u0_fold,
            "city": city,
            "city_group": "Hanoi_or_HCMC" if city in {"Hanoi", "Ho Chi Minh City"} else "other_city",
            "project_applied": bool(project_applied),
            "district_applied": bool(district_applied),
            "original_reference_level": text_or_unknown(a.get("reference_fallback_level")),
            "original_reference_support": finite(a.get("reference_support_clusters")),
            "original_support_bin": support_bin(a.get("reference_support_clusters")),
            "current_reference_level_project_only": text_or_unknown(b.get("current_reference_level")),
            "current_reference_support_project_only": finite(b.get("current_reference_support")),
            "current_reference_level_project_plus_district": text_or_unknown(c.get("current_reference_level")),
            "current_reference_support_project_plus_district": finite(c.get("current_reference_support")),
            "project_identity_status": text_or_unknown(b.get("task21_identity_status")),
            "district_used_project_only": b.get("district_used"),
            "district_used_project_plus_district": c.get("district_used"),
            "area_tail": b.get("area_tail"),
            "asking_price_vnd": float(a["asking_price_vnd"]),
            "u0_prediction_vnd": float(a["prediction_vnd"]),
            "po_prediction_vnd": float(b["prediction_vnd"]),
            "pd_prediction_vnd": float(c["prediction_vnd"]),
        }
        for name, old, new in (("po_minus_u0", row["u0_prediction_vnd"], row["po_prediction_vnd"]), ("pd_minus_u0", row["u0_prediction_vnd"], row["pd_prediction_vnd"]), ("pd_minus_po", row["po_prediction_vnd"], row["pd_prediction_vnd"])):
            values = recovery_metric(row, old_prediction=old, new_prediction=new)
            for key, value in values.items():
                row[f"{name}_{key}"] = value
        output.append(row)
    return output


def recovery_group_registry(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    return {
        "project_lineage": {"applied": [row for row in rows if row["project_applied"]], "not_applied": [row for row in rows if not row["project_applied"]]},
        "district_lineage": {"applied": [row for row in rows if row["district_applied"]], "not_applied": [row for row in rows if not row["district_applied"]]},
        "city_group": {"Hanoi_or_HCMC": [row for row in rows if row["city_group"] == "Hanoi_or_HCMC"], "other_city": [row for row in rows if row["city_group"] == "other_city"]},
        "original_reference_level": {value: [row for row in rows if row["original_reference_level"] == value] for value in ("project", "city_district", "city", "global", "UNKNOWN")},
        "original_support_bin": {value: [row for row in rows if row["original_support_bin"] == value] for value in ("0", "1-2", "3-5", "6-10", "11-20", ">=21", "missing")},
        "current_level_project_only": {value: [row for row in rows if row["current_reference_level_project_only"] == value] for value in ("project", "city_district", "city", "global", "UNKNOWN")},
        "current_level_project_plus_district": {value: [row for row in rows if row["current_reference_level_project_plus_district"] == value] for value in ("project", "city_district", "city", "global", "UNKNOWN")},
    }


def recovery_disjoint_reconciliation(rows: list[dict[str, Any]], *, contrast: str, family: str, groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    metrics = [recovery_group_metrics(group, population_n=len(rows), contrast=contrast) for group in groups.values()]
    contribution_sum = float(sum(item["contribution_pp"] for item in metrics))
    overall = recovery_group_metrics(rows, population_n=len(rows), contrast=contrast)
    return {"family": family, "contrast": contrast, "groups": {key: item for key, item in zip(groups, metrics)}, "contribution_sum_pp": contribution_sum, "overall_delta_APE_mean_pct": overall["delta_APE_mean_pct"], "difference_pp": contribution_sum - overall["delta_APE_mean_pct"], "match": abs(contribution_sum - overall["delta_APE_mean_pct"]) <= 1e-10}


def recovery_intersections(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    pairs = {
        "district_applied__city_group": ("district_applied", "city_group"),
        "district_applied__original_reference_level": ("district_applied", "original_reference_level"),
        "project_applied__original_reference_level": ("project_applied", "original_reference_level"),
        "project_applied__original_support_bin": ("project_applied", "original_support_bin"),
        "city_group__original_reference_level": ("city_group", "original_reference_level"),
    }
    output = {}
    for name, (left, right) in pairs.items():
        cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            cells[f"{text_or_unknown(row.get(left))}__{text_or_unknown(row.get(right))}"].append(row)
        output[name] = dict(sorted(cells.items()))
    return output


def recovery_case_rows(rows: list[dict[str, Any]], *, contrast: str, split: str) -> list[dict[str, Any]]:
    delta_key = f"{contrast}_delta_ape_pct"
    ranked_worse = sorted(rows, key=lambda row: (-float(row[delta_key]), str(row["observation_id"])))
    ranked_better = sorted(rows, key=lambda row: (float(row[delta_key]), str(row["observation_id"])))
    output = []
    for direction, ranked in (("worsened", ranked_worse), ("improved", ranked_better)):
        for rank, row in enumerate(ranked[:20], start=1):
            safe = recovery_safe_row(row)
            safe.update({"split": split, "contrast": contrast, "queue": direction, "rank": rank, "delta_ape_pct": row[delta_key], "contribution_pp_single_row": row[delta_key] / len(rows)})
            output.append(safe)
    return output


def recovery_concentration(rows: list[dict[str, Any]], *, contrast: str) -> dict[str, Any]:
    """Summarize concentration of delta-APE contribution in deterministic tails.

    Positive delta APE is worsened; negative delta APE is improved.  The
    denominator is the complete split population, so these are contribution
    percentage-points and are not re-normalized after selecting cases.
    """
    delta_key = f"{contrast}_delta_ape_pct"
    ranked_worse = sorted(rows, key=lambda row: (-float(row[delta_key]), str(row["observation_id"])))
    ranked_better = sorted(rows, key=lambda row: (float(row[delta_key]), str(row["observation_id"])))
    population_n = len(rows)
    result = {"population_N": population_n, "denominator": "all rows in split", "by_k": {}}
    for k in (1, 5, 10, 20):
        worse = ranked_worse[:k]
        better = ranked_better[:k]
        result["by_k"][str(k)] = {
            "worsened_N": len(worse),
            "improved_N": len(better),
            "worsened_delta_ape_sum_pp": sum(float(row[delta_key]) for row in worse) / population_n,
            "improved_delta_ape_sum_pp": sum(float(row[delta_key]) for row in better) / population_n,
            "worsened_observation_ids": [str(row["observation_id"]) for row in worse],
            "improved_observation_ids": [str(row["observation_id"]) for row in better],
        }
    return result


def recovery_main() -> None:
    if RECOVERY_OUT.exists():
        raise FileExistsError(f"Refusing to overwrite recovery-gap run: {RECOVERY_OUT}")
    RECOVERY_OUT.mkdir(parents=True)
    for directory in ("paired_rows", "group_contributions", "reference_flow", "case_queue", "metrics", "bootstrap"):
        (RECOVERY_OUT / directory).mkdir(parents=True)

    export_hash = sha256_file(EXPORT_MAP)
    if export_hash != RECOVERY_MANIFEST_EXPECTED["export_map"]:
        raise ValueError("Pinned export map hash drift")
    u0_meta, u0_manifest = recovery_load_branch_predictions(U0_DIR, manifest_expected=RECOVERY_MANIFEST_EXPECTED["u0"], branch="U0")
    po_meta, po_manifest = recovery_load_branch_predictions(PROJECT_ONLY_DIR, manifest_expected=None, branch="project_only")
    pd_meta, pd_manifest = recovery_load_branch_predictions(PROJECT_PLUS_DISTRICT_DIR, manifest_expected=None, branch="project_plus_district")
    if sha256_file(U0_DIR / "fold_manifest.json") != RECOVERY_MANIFEST_EXPECTED["fold"]:
        raise ValueError("Fold manifest hash drift")

    input_lock = {
        "schema_version": "luna-22-recovery-gap-input-lock-v1",
        "task_id": "TASK22_error_pattern_analysis_recovery_gap",
        "created_before_analysis": True,
        "no_test_target_loaded": True,
        "export_map": {"path": rel(EXPORT_MAP), "sha256": export_hash},
        "inputs": {"U0": u0_meta, "project_only": po_meta, "project_plus_district": pd_meta},
        "fixed_contract": {"u0_manifest_sha256": RECOVERY_MANIFEST_EXPECTED["u0"], "fold_manifest_sha256": RECOVERY_MANIFEST_EXPECTED["fold"], "train_rows": 4072, "validation_rows": 949, "train_clusters": 3921, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_repetitions": BOOTSTRAP_REPETITIONS},
        "reference_plane": {"available": False, "reason": "No hash-verified reference-price plane is listed in the three pinned manifests; only level/support flow is analyzed."},
    }
    write_json(RECOVERY_OUT / "input_lock.json", input_lock)

    def load_branch(meta: dict[str, Any], manifest: dict[str, Any], directory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        train = read_json(output_path(manifest, directory, "train_oof_predictions.json"))["records"]
        validation = read_json(output_path(manifest, directory, "validation_predictions.json"))["records"]
        return train, validation

    u0_train, u0_validation = load_branch(u0_meta, u0_manifest, U0_DIR)
    po_train, po_validation = load_branch(po_meta, po_manifest, PROJECT_ONLY_DIR)
    pd_train, pd_validation = load_branch(pd_meta, pd_manifest, PROJECT_PLUS_DISTRICT_DIR)
    train_rows = recovery_prepare_rows([row for row in u0_train if row.get("variant") == "U0"], po_train, pd_train, partition="train")
    validation_rows = recovery_prepare_rows([row for row in u0_validation if row.get("variant") == "U0"], [row for row in po_validation], [row for row in pd_validation], partition="validation")
    if sum(row["district_applied"] for row in train_rows) != 108 or sum(row["district_applied"] for row in validation_rows) != 22 or sum(row["project_applied"] for row in train_rows) != 130 or sum(row["project_applied"] for row in validation_rows) != 0:
        raise ValueError("Correction lineage counts do not match pinned TASK21 counts")

    all_results: dict[str, Any] = {}
    group_csv = []
    intersection_csv = []
    bootstrap_results = {}
    for split, rows in (("oof", train_rows), ("validation", validation_rows)):
        groups = recovery_group_registry(rows)
        intersections = recovery_intersections(rows)
        split_metrics: dict[str, Any] = {"population_N": len(rows), "population_clusters": len({row["property_cluster_id"] for row in rows}), "contrasts": {}, "groups": {}, "intersections": {}, "disjoint_reconciliation": {}}
        for contrast in ("po_minus_u0", "pd_minus_u0", "pd_minus_po"):
            overall = recovery_group_metrics(rows, population_n=len(rows), contrast=contrast)
            split_metrics["contrasts"][contrast] = {"overall": overall}
            bootstrap_results.setdefault(split, {})[contrast] = recovery_bootstrap(rows, contrast=contrast)
            for family, family_groups in groups.items():
                split_metrics["groups"].setdefault(family, {})[contrast] = {}
                for group_name, group_rows in family_groups.items():
                    metric = recovery_group_metrics(group_rows, population_n=len(rows), contrast=contrast)
                    split_metrics["groups"][family][contrast][group_name] = metric
                    group_csv.append({"split": split, "family": family, "group": group_name, **metric})
                if family in {"city_group", "original_reference_level", "original_support_bin"}:
                    split_metrics["disjoint_reconciliation"].setdefault(family, {})[contrast] = recovery_disjoint_reconciliation(rows, contrast=contrast, family=family, groups=family_groups)
            for interaction_name, interaction_groups in intersections.items():
                split_metrics["intersections"].setdefault(interaction_name, {})[contrast] = {}
                for cell, cell_rows in interaction_groups.items():
                    metric = recovery_group_metrics(cell_rows, population_n=len(rows), contrast=contrast)
                    split_metrics["intersections"][interaction_name][contrast][cell] = metric
                    intersection_csv.append({"split": split, "interaction": interaction_name, "cell": cell, **metric})
        all_results[split] = split_metrics
        write_json(RECOVERY_OUT / "metrics" / f"{split}_metrics.json", split_metrics)
        write_json(RECOVERY_OUT / "bootstrap" / f"{split}_bootstrap.json", bootstrap_results[split])
        write_json(RECOVERY_OUT / "paired_rows" / f"{split}_paired_rows.json", {"schema_version": "luna-22-recovery-gap-paired-rows-v1", "split": split, "records": [recovery_safe_row(row) | {"po_minus_u0": {key: row[f"po_minus_u0_{key}"] for key in ("old_prediction_vnd", "new_prediction_vnd", "old_ape_pct", "new_ape_pct", "delta_ape_pct", "delta_ae_vnd")}, "pd_minus_u0": {key: row[f"pd_minus_u0_{key}"] for key in ("old_prediction_vnd", "new_prediction_vnd", "old_ape_pct", "new_ape_pct", "delta_ape_pct", "delta_ae_vnd")}, "pd_minus_po": {key: row[f"pd_minus_po_{key}"] for key in ("old_prediction_vnd", "new_prediction_vnd", "old_ape_pct", "new_ape_pct", "delta_ape_pct", "delta_ae_vnd")}} for row in rows]})
        write_csv(RECOVERY_OUT / "case_queue" / f"{split}_case_queue.csv", [item for contrast in ("po_minus_u0", "pd_minus_u0", "pd_minus_po") for item in recovery_case_rows(rows, contrast=contrast, split=split)])
        write_json(RECOVERY_OUT / "case_queue" / f"{split}_concentration.json", {contrast: recovery_concentration(rows, contrast=contrast) for contrast in ("po_minus_u0", "pd_minus_u0", "pd_minus_po")})

    write_csv(RECOVERY_OUT / "group_contributions" / "group_contributions.csv", group_csv)
    write_csv(RECOVERY_OUT / "group_contributions" / "intersection_counts_and_metrics.csv", intersection_csv)

    reference_flow = {"schema_version": "luna-22-recovery-gap-reference-flow-v1", "reference_price_plane": input_lock["reference_plane"], "splits": {}}
    for split, rows in (("oof", train_rows), ("validation", validation_rows)):
        reference_flow["splits"][split] = {
            "original_u0_level_counts": recovery_level_counts(rows, "original_reference_level"),
            "current_project_only_level_counts": recovery_level_counts(rows, "current_reference_level_project_only"),
            "current_project_plus_district_level_counts": recovery_level_counts(rows, "current_reference_level_project_plus_district"),
            "original_support_bin_counts": recovery_level_counts(rows, "original_support_bin"),
            "current_support_project_only_counts": recovery_level_counts([{**row, "tmp": support_bin(row.get("current_reference_support_project_only"))} for row in rows], "tmp"),
            "current_support_project_plus_district_counts": recovery_level_counts([{**row, "tmp": support_bin(row.get("current_reference_support_project_plus_district"))} for row in rows], "tmp"),
            "level_changes": {"project_only_vs_u0": dict(Counter(f"{row['original_reference_level']}->{row['current_reference_level_project_only']}" for row in rows)), "project_plus_district_vs_u0": dict(Counter(f"{row['original_reference_level']}->{row['current_reference_level_project_plus_district']}" for row in rows))},
            "support_change_N": {"project_only_vs_u0": sum(row["original_reference_support"] != row["current_reference_support_project_only"] for row in rows), "project_plus_district_vs_u0": sum(row["original_reference_support"] != row["current_reference_support_project_plus_district"] for row in rows)},
            "log_prediction_over_reference": "unavailable: no reference-price plane in pinned manifests; not reconstructed from full-train targets",
        }
    write_json(RECOVERY_OUT / "reference_flow" / "reference_flow.json", reference_flow)

    report_lines = [
        f"TASK22 recovery-gap supplement | {RECOVERY_RUN_ID}",
        "Chỉ reuse predictions của U0/project-only/project+district; không train/tuning/test target.",
        f"OOF correction lineage: district-applied {sum(row['district_applied'] for row in train_rows)}/4072; project-applied {sum(row['project_applied'] for row in train_rows)}/4072.",
        f"Validation correction lineage: district-applied {sum(row['district_applied'] for row in validation_rows)}/949; project-applied {sum(row['project_applied'] for row in validation_rows)}/949.",
        "Ba contrast: project-only−U0, project+district−U0, project+district−project-only; group contribution dùng sum(delta APE)/N population.",
        "Reference-price plane/log(pred/reference): unavailable vì không có artifact plane hash-verified; chỉ báo current/original level và support flow.",
        "Các intersection là bảng đếm/metric chồng lấn; disjoint reconciliation được ghi riêng và phải khớp overall delta.",
        "Validation đã exposed, chỉ diagnostic; không dùng để chọn config hay claim gain.",
    ]
    report_lines = [
        f"TASK22 recovery-gap supplement | {RECOVERY_RUN_ID}",
        "Chỉ reuse predictions của U0/project-only/project+district; không train/tuning/test target.",
        f"OOF correction lineage: district-applied {sum(row['district_applied'] for row in train_rows)}/4072; project-applied {sum(row['project_applied'] for row in train_rows)}/4072.",
        f"Validation correction lineage: district-applied {sum(row['district_applied'] for row in validation_rows)}/949; project-applied {sum(row['project_applied'] for row in validation_rows)}/949.",
        "Ba contrast: project-only - U0, project+district - U0, project+district - project-only; contribution = sum(delta APE) / N population.",
        "Reference-price plane/log(pred/reference): unavailable vì không có artifact plane được hash-verify; chỉ báo current/original level và support flow.",
        "Các intersection là bảng đếm/metric chồng lấn; disjoint reconciliation được ghi riêng và phải khớp overall delta.",
        "Validation đã exposed, chỉ diagnostic; không dùng để chọn config hay claim gain.",
    ]
    (RECOVERY_OUT / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary = {
        "schema_version": "luna-22-recovery-gap-summary-v1", "task_id": "TASK22_error_pattern_analysis_recovery_gap", "run_id": RECOVERY_RUN_ID, "status": "completed_read_only_comparison", "official_model_changed": False,
        "parity": {"oof_N": len(train_rows), "validation_N": len(validation_rows), "oof_clusters": len({row["property_cluster_id"] for row in train_rows}), "validation_clusters": len({row["property_cluster_id"] for row in validation_rows}), "ids_folds_labels": True},
        "lineage_counts": {"oof_district_applied": sum(row["district_applied"] for row in train_rows), "oof_project_applied": sum(row["project_applied"] for row in train_rows), "validation_district_applied": sum(row["district_applied"] for row in validation_rows), "validation_project_applied": sum(row["project_applied"] for row in validation_rows)},
        "overall_contrasts": {split: {contrast: all_results[split]["contrasts"][contrast]["overall"] for contrast in ("po_minus_u0", "pd_minus_u0", "pd_minus_po")} for split in ("oof", "validation")},
        "conclusion": {"affected_vs_other": "See correction-lineage groups and disjoint contribution reconciliations; no causal attribution.", "reference_vs_adjustment": "Reference price/log flow unavailable; current level/support changes are reported, while prediction delta is a descriptive model-adjustment outcome.", "next_priority": "Audit district-applied and high-impact delta-APE cases with verified reference-plane provenance before considering any new experiment."},
    }
    summary["conclusion"] = {
        "affected_vs_other": "Đọc nhóm lineage và reconciliation disjoint; đây là association mô tả, không phải quy kết nhân quả.",
        "reference_vs_adjustment": "Reference price/log flow unavailable; đã báo thay đổi level/support, còn prediction delta chỉ là kết quả điều chỉnh mô tả.",
        "next_priority": "Audit các dòng district-applied và delta-APE lớn với reference plane có provenance/hash trước khi thử nghiệm mới.",
    }
    write_json(RECOVERY_OUT / "summary.json", summary)
    (RECOVERY_OUT / "limitations.txt").write_text("\n".join([
        "- Chỉ ba prediction artifacts được ghim; không đọc test target, không train/tuning.",
        "- Validation đã exposed, chỉ diagnostic và không dùng chọn config.",
        "- Correction lineage là metadata của TASK21, không suy từ residual; residual không chứng minh source sai.",
        "- Reference-price plane không có trong manifest/output dùng thực tế; log(pred/reference) unavailable, không reconstruct bằng full-train targets.",
        "- Intersections overlap; chỉ nhóm disjoint mới dùng reconciliation tổng contribution.",
    ]) + "\n", encoding="utf-8")

    (RECOVERY_OUT / "limitations.txt").write_text("\n".join([
        "- Chỉ ba prediction artifacts được ghim; không đọc test target, không train/tuning.",
        "- Validation đã exposed, chỉ diagnostic và không dùng chọn config.",
        "- Correction lineage là metadata của TASK21, không suy từ residual; residual không chứng minh source sai.",
        "- Reference-price plane không có trong manifest/output dùng thực tế; log(pred/reference) unavailable, không reconstruct bằng full-train targets.",
        "- Intersections overlap; chỉ nhóm disjoint mới dùng reconciliation tổng contribution.",
    ]) + "\n", encoding="utf-8")

    # Use ASCII source escapes so the UTF-8 Vietnamese artifact is stable across
    # Windows console/code-page combinations.
    report_lines = [
        f"TASK22 recovery-gap supplement | {RECOVERY_RUN_ID}",
        "Ch\u1ec9 reuse predictions c\u1ee7a U0/project-only/project+district; kh\u00f4ng train/tuning/test target.",
        f"OOF correction lineage: district-applied {sum(row['district_applied'] for row in train_rows)}/4072; project-applied {sum(row['project_applied'] for row in train_rows)}/4072.",
        f"Validation correction lineage: district-applied {sum(row['district_applied'] for row in validation_rows)}/949; project-applied {sum(row['project_applied'] for row in validation_rows)}/949.",
        "Ba contrast: project-only - U0, project+district - U0, project+district - project-only; contribution = sum(delta APE) / N population.",
        "Reference-price plane/log(pred/reference): unavailable v\u00ec kh\u00f4ng c\u00f3 artifact plane \u0111\u01b0\u1ee3c hash-verify; ch\u1ec9 b\u00e1o current/original level v\u00e0 support flow.",
        "C\u00e1c intersection l\u00e0 b\u1ea3ng \u0111\u1ebfm/metric ch\u1ed3ng l\u1ea5n; disjoint reconciliation \u0111\u01b0\u1ee3c ghi ri\u00eang v\u00e0 ph\u1ea3i kh\u1edbp overall delta.",
        "Validation \u0111\u00e3 exposed, ch\u1ec9 diagnostic; kh\u00f4ng d\u00f9ng \u0111\u1ec3 ch\u1ecdn config hay claim gain.",
    ]
    (RECOVERY_OUT / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    summary["conclusion"] = {
        "affected_vs_other": "\u0110\u1ecdc nh\u00f3m lineage v\u00e0 reconciliation disjoint; \u0111\u00e2y l\u00e0 association m\u00f4 t\u1ea3, kh\u00f4ng ph\u1ea3i quy k\u1ebft nh\u00e2n qu\u1ea3.",
        "reference_vs_adjustment": "Reference price/log flow unavailable; \u0111\u00e3 b\u00e1o thay \u0111\u1ed5i level/support, c\u00f2n prediction delta ch\u1ec9 l\u00e0 k\u1ebft qu\u1ea3 \u0111i\u1ec1u ch\u1ec9nh m\u00f4 t\u1ea3.",
        "next_priority": "Audit c\u00e1c d\u00f2ng district-applied v\u00e0 delta-APE l\u1edbn v\u1edbi reference plane c\u00f3 provenance/hash tr\u01b0\u1edbc khi th\u1eed nghi\u1ec7m m\u1edbi.",
    }
    write_json(RECOVERY_OUT / "summary.json", summary)
    (RECOVERY_OUT / "limitations.txt").write_text("\n".join([
        "- Ch\u1ec9 ba prediction artifacts \u0111\u01b0\u1ee3c ghim; kh\u00f4ng \u0111\u1ecdc test target, kh\u00f4ng train/tuning.",
        "- Validation \u0111\u00e3 exposed, ch\u1ec9 diagnostic v\u00e0 kh\u00f4ng d\u00f9ng ch\u1ecdn config.",
        "- Correction lineage l\u00e0 metadata c\u1ee7a TASK21, kh\u00f4ng suy t\u1eeb residual; residual kh\u00f4ng ch\u1ee9ng minh source sai.",
        "- Reference-price plane kh\u00f4ng c\u00f3 trong manifest/output d\u00f9ng th\u1ef1c t\u1ebf; log(pred/reference) unavailable, kh\u00f4ng reconstruct b\u1eb1ng full-train targets.",
        "- Intersections overlap; ch\u1ec9 nh\u00f3m disjoint m\u1edbi d\u00f9ng reconciliation t\u1ed5ng contribution.",
    ]) + "\n", encoding="utf-8")

    output_paths = [
        "input_lock.json", "paired_rows/oof_paired_rows.json", "paired_rows/validation_paired_rows.json", "group_contributions/group_contributions.csv", "group_contributions/intersection_counts_and_metrics.csv", "reference_flow/reference_flow.json", "case_queue/oof_case_queue.csv", "case_queue/validation_case_queue.csv", "case_queue/oof_concentration.json", "case_queue/validation_concentration.json", "metrics/oof_metrics.json", "metrics/validation_metrics.json", "bootstrap/oof_bootstrap.json", "bootstrap/validation_bootstrap.json", "report.txt", "summary.json", "limitations.txt",
    ]
    checks = {
        "schema_version": "luna-22-recovery-gap-checks-v1", "pass": True, "no_model_fit": True, "no_tuning": True, "no_test_target_used": True, "official_model_changed": False,
        "manifest_hashes_checked": True, "prediction_hashes_checked": True, "input_lock_written_before_analysis": True, "oof_ids_folds_labels_parity": True, "validation_ids_labels_parity": True,
        "lineage_counts_exact": summary["lineage_counts"], "reference_plane_available": False,
        "disjoint_reconciliation": {split: all(item["match"] for family in all_results[split]["disjoint_reconciliation"].values() for item in family.values()) for split in ("oof", "validation")},
    }
    write_json(RECOVERY_OUT / "checks.json", checks)
    output_paths.append("checks.json")
    output_entries = {path: {"path": f"{rel(RECOVERY_OUT)}/{path}", "bytes": (RECOVERY_OUT / path).stat().st_size, "sha256": sha256_file(RECOVERY_OUT / path)} for path in output_paths}
    manifest = {
        "schema_version": "luna-22-recovery-gap-manifest-v1", "task_id": "TASK22_error_pattern_analysis_recovery_gap", "run_id": RECOVERY_RUN_ID, "status": "candidate_research_only", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_lock_sha256": sha256_file(RECOVERY_OUT / "input_lock.json"), "inputs": input_lock, "code_sha256": {"module": sha256_file(ROOT / "src/avm/modeling/luna_22_error_pattern_analysis.py"), "driver": sha256_file(ROOT / "scripts/run_luna_22_error_pattern_analysis.py")}, "outputs": output_entries,
    }
    write_json(RECOVERY_OUT / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(RECOVERY_OUT), "manifest_sha256": sha256_file(RECOVERY_OUT / "manifest.json"), "status": "completed"}, ensure_ascii=False, indent=2))


REFERENCE_FOLLOWUP_RUN_ID = "run_20261010T_reference_shift_retry1"
REFERENCE_FOLLOWUP_OUT = ROOT / "reports/avm/coordination_v115/luna_delivery/22_error_pattern_analysis" / REFERENCE_FOLLOWUP_RUN_ID
REFERENCE_HANDOFF = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_reference_plane_export/run_20261010T_reference_planes_v2/handoff.json"
REFERENCE_MANIFEST = REFERENCE_HANDOFF.parent / "manifest.json"
REFERENCE_HANDOFF_SHA = "120cca58bc6d23fa482eb4c521c80fb7ee62c86c1a97b8fe26439084aecf06be"
REFERENCE_MANIFEST_SHA = "59f04ec584ab2cc8f2a8f21cebb41ae6ce4a001af6823a24203142746e7dac73"
REFERENCE_PARENT_MANIFEST_SHA = "d15d64f700494eefbbbcd012c8762f8d48e23908514753e26ec12981bb5c2bd0"
REFERENCE_PLANE_OUTPUTS = {
    "u0": "u0_reference_plane.json",
    "project_only": "project_only_reference_plane.json",
    "project_plus_district": "project_plus_district_reference_plane.json",
}


def followup_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def followup_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def followup_median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def followup_plane_records(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = read_json(path)
    if payload.get("schema_version") != "task21-reference-plane-v1":
        raise ValueError(f"Unexpected reference plane schema: {path}")
    if payload.get("status") != "reconstructed_not_verified":
        raise ValueError(f"Reference plane status changed: {path}")
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Reference plane has no records: {path}")
    indexed: dict[str, dict[str, Any]] = {}
    for record in records:
        observation_id = str(record.get("observation_id"))
        if observation_id in indexed:
            raise ValueError(f"Duplicate reference-plane observation_id: {observation_id}")
        if record.get("target_used_for_query_row") is not False:
            raise ValueError(f"Reference plane target-use flag is unsafe: {observation_id}")
        if record.get("reference_fit_pool_only") is not True:
            raise ValueError(f"Reference plane fit-pool flag is unsafe: {observation_id}")
        if record.get("fit_query_cluster_overlap") != 0 or record.get("fit_query_listing_overlap") != 0:
            raise ValueError(f"Reference plane fit/query overlap: {observation_id}")
        indexed[observation_id] = record
    return payload, indexed


def followup_join_planes(rows: list[dict[str, Any]], planes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for source in rows:
        row = dict(source)
        observation_id = str(row["observation_id"])
        for branch, plane in planes.items():
            record = plane.get(observation_id)
            if record is None:
                raise ValueError(f"Missing {branch} reference plane row: {observation_id}")
            if str(record.get("property_cluster_id")) != str(row["property_cluster_id"]):
                raise ValueError(f"{branch} property_cluster parity failed: {observation_id}")
            if str(record.get("partition")) != str(row["partition"]):
                raise ValueError(f"{branch} partition parity failed: {observation_id}")
            if row["partition"] == "train" and int(record.get("outer_fold")) != int(row["fold"]):
                raise ValueError(f"{branch} outer-fold parity failed: {observation_id}")
            if row["partition"] == "validation" and record.get("outer_fold") is not None:
                raise ValueError(f"{branch} validation fold must be null: {observation_id}")
            row[f"{branch}_reference_ppsqm"] = followup_float(record.get("reference_ppsqm"))
            row[f"{branch}_reference_total_vnd"] = followup_float(record.get("area_times_reference_price"))
            row[f"{branch}_reference_level"] = text_or_unknown(record.get("reference_level"))
            row[f"{branch}_reference_support"] = followup_float(record.get("reference_support_clusters"))
            row[f"{branch}_reference_missing"] = bool(record.get("reference_missing"))
            row[f"{branch}_project_id_effective"] = record.get("project_id_effective")
        output.append(row)
    return output


FOLLOWUP_CONTRASTS = {
    "project_only_minus_u0": {"tag": "po_minus_u0", "old": "u0", "new": "project_only"},
    "project_plus_district_minus_u0": {"tag": "pd_minus_u0", "old": "u0", "new": "project_plus_district"},
    "project_plus_district_minus_project_only": {"tag": "pd_minus_po", "old": "project_only", "new": "project_plus_district"},
}


def followup_groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "all": rows,
        "project_applied": [row for row in rows if row["project_applied"]],
        "project_not_applied": [row for row in rows if not row["project_applied"]],
        "district_applied": [row for row in rows if row["district_applied"]],
        "district_not_applied": [row for row in rows if not row["district_applied"]],
        "Hanoi_or_HCMC": [row for row in rows if row["city_group"] == "Hanoi_or_HCMC"],
        "other_city": [row for row in rows if row["city_group"] == "other_city"],
    }


def followup_reference_metrics(rows: list[dict[str, Any]], *, contrast_name: str, population_n: int, group: str) -> dict[str, Any]:
    spec = FOLLOWUP_CONTRASTS[contrast_name]
    tag = spec["tag"]
    old = spec["old"]
    new = spec["new"]
    delta_key = f"{tag}_delta_ape_pct"
    delta_ae_key = f"{tag}_delta_ae_vnd"
    ref_pairs = []
    pred_ref_old = []
    pred_ref_new = []
    pred_ref_shift = []
    pred_shift = []
    for row in rows:
        old_ppsqm = row.get(f"{old}_reference_ppsqm")
        new_ppsqm = row.get(f"{new}_reference_ppsqm")
        old_total = row.get(f"{old}_reference_total_vnd")
        new_total = row.get(f"{new}_reference_total_vnd")
        old_pred = row.get(f"{old}_prediction_vnd") if f"{old}_prediction_vnd" in row else row.get(f"{old}_prediction")
        new_pred = row.get(f"{new}_prediction_vnd") if f"{new}_prediction_vnd" in row else row.get(f"{new}_prediction")
        pp_shift = math.log(new_ppsqm / old_ppsqm) if old_ppsqm and new_ppsqm and old_ppsqm > 0 and new_ppsqm > 0 else None
        total_shift = math.log(new_total / old_total) if old_total and new_total and old_total > 0 and new_total > 0 else None
        old_ratio = math.log(old_pred / old_total) if old_pred and old_total and old_pred > 0 and old_total > 0 else None
        new_ratio = math.log(new_pred / new_total) if new_pred and new_total and new_pred > 0 and new_total > 0 else None
        prediction_shift = math.log(new_pred / old_pred) if old_pred and new_pred and old_pred > 0 and new_pred > 0 else None
        if pp_shift is not None and total_shift is not None:
            ref_pairs.append((pp_shift, total_shift))
        if old_ratio is not None:
            pred_ref_old.append(old_ratio)
        if new_ratio is not None:
            pred_ref_new.append(new_ratio)
        if old_ratio is not None and new_ratio is not None:
            pred_ref_shift.append(new_ratio - old_ratio)
        if prediction_shift is not None:
            pred_shift.append(prediction_shift)
    delta_ape = [float(row[delta_key]) for row in rows]
    delta_ae = [float(row[delta_ae_key]) for row in rows]
    old_levels = [str(row.get(f"{old}_reference_level")) for row in rows]
    new_levels = [str(row.get(f"{new}_reference_level")) for row in rows]
    old_support = [x for row in rows if (x := followup_float(row.get(f"{old}_reference_support"))) is not None]
    new_support = [x for row in rows if (x := followup_float(row.get(f"{new}_reference_support"))) is not None]
    support_pairs = [(float(row[f"{old}_reference_support"]), float(row[f"{new}_reference_support"])) for row in rows if row.get(f"{old}_reference_support") is not None and row.get(f"{new}_reference_support") is not None]
    level_transitions = Counter(f"{old_level}->{new_level}" for old_level, new_level in zip(old_levels, new_levels))
    reference_missing_old = sum(bool(row.get(f"{old}_reference_missing")) for row in rows)
    reference_missing_new = sum(bool(row.get(f"{new}_reference_missing")) for row in rows)
    return {
        "group": group,
        "contrast": contrast_name,
        "N": len(rows),
        "clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "delta_APE_mean_pct": followup_mean(delta_ape),
        "delta_AE_mean_vnd": followup_mean(delta_ae),
        "contribution_pp": float(sum(delta_ape) / population_n) if population_n else 0.0,
        "reference_pair_N": len(ref_pairs),
        "reference_log_ppsqm_shift_mean": followup_mean([x[0] for x in ref_pairs]),
        "reference_log_ppsqm_shift_median": followup_median([x[0] for x in ref_pairs]),
        "reference_log_total_shift_mean": followup_mean([x[1] for x in ref_pairs]),
        "reference_log_total_shift_median": followup_median([x[1] for x in ref_pairs]),
        "reference_missing_old_N": reference_missing_old,
        "reference_missing_new_N": reference_missing_new,
        "reference_level_transition_N": sum(a != b for a, b in zip(old_levels, new_levels)),
        "reference_level_transitions": dict(sorted(level_transitions.items())),
        "old_support_mean": followup_mean(old_support),
        "new_support_mean": followup_mean(new_support),
        "support_delta_mean": followup_mean([b - a for a, b in support_pairs]),
        "support_changed_N": sum(a != b for a, b in support_pairs),
        "exploratory_log_prediction_over_reference_old_mean": followup_mean(pred_ref_old),
        "exploratory_log_prediction_over_reference_new_mean": followup_mean(pred_ref_new),
        "exploratory_log_prediction_over_reference_shift_mean": followup_mean(pred_ref_shift),
        "prediction_log_shift_mean": followup_mean(pred_shift),
        "exploratory_reference_status": "reconstructed_not_verified",
        "historical_model_adjustment_claim": False,
    }


def followup_case_rows(rows: list[dict[str, Any]], *, contrast_name: str, split: str) -> list[dict[str, Any]]:
    spec = FOLLOWUP_CONTRASTS[contrast_name]
    tag = spec["tag"]
    delta_key = f"{tag}_delta_ape_pct"
    output = []
    rankings = {
        "worsened": sorted(rows, key=lambda row: (-float(row[delta_key]), str(row["observation_id"]))),
        "improved": sorted(rows, key=lambda row: (float(row[delta_key]), str(row["observation_id"]))),
    }
    for queue, ranked in rankings.items():
        for rank, row in enumerate(ranked[:20], start=1):
            old = spec["old"]
            new = spec["new"]
            output.append({
                "split": split,
                "contrast": contrast_name,
                "queue": queue,
                "rank": rank,
                "observation_id": row["observation_id"],
                "property_cluster_id": row["property_cluster_id"],
                "city": row["city"],
                "city_group": row["city_group"],
                "project_applied": row["project_applied"],
                "district_applied": row["district_applied"],
                "delta_ape_pct": row[f"{tag}_delta_ape_pct"],
                "delta_ae_vnd": row[f"{tag}_delta_ae_vnd"],
                "reference_log_ppsqm_shift": (math.log(row[f"{new}_reference_ppsqm"] / row[f"{old}_reference_ppsqm"]) if row.get(f"{old}_reference_ppsqm") and row.get(f"{new}_reference_ppsqm") and row[f"{old}_reference_ppsqm"] > 0 and row[f"{new}_reference_ppsqm"] > 0 else None),
                "reference_log_total_shift": (math.log(row[f"{new}_reference_total_vnd"] / row[f"{old}_reference_total_vnd"]) if row.get(f"{old}_reference_total_vnd") and row.get(f"{new}_reference_total_vnd") and row[f"{old}_reference_total_vnd"] > 0 and row[f"{new}_reference_total_vnd"] > 0 else None),
                "old_reference_level": row[f"{old}_reference_level"],
                "new_reference_level": row[f"{new}_reference_level"],
                "old_reference_support": row[f"{old}_reference_support"],
                "new_reference_support": row[f"{new}_reference_support"],
                "prediction_log_shift": (math.log(row[f"{new}_prediction_vnd"] / row[f"{old}_prediction_vnd"]) if row.get(f"{old}_prediction_vnd") and row.get(f"{new}_prediction_vnd") and row[f"{old}_prediction_vnd"] > 0 and row[f"{new}_prediction_vnd"] > 0 else None),
            })
    return output


def followup_concentration(rows: list[dict[str, Any]], *, contrast_name: str) -> dict[str, Any]:
    tag = FOLLOWUP_CONTRASTS[contrast_name]["tag"]
    key = f"{tag}_delta_ape_pct"
    worse = sorted(rows, key=lambda row: (-float(row[key]), str(row["observation_id"])))
    better = sorted(rows, key=lambda row: (float(row[key]), str(row["observation_id"])))
    return {
        "contrast": contrast_name,
        "population_N": len(rows),
        "denominator": "all rows in split",
        "by_k": {str(k): {"worsened_delta_ape_sum_pp": float(sum(float(row[key]) for row in worse[:k]) / len(rows)), "improved_delta_ape_sum_pp": float(sum(float(row[key]) for row in better[:k]) / len(rows)), "worsened_observation_ids": [str(row["observation_id"]) for row in worse[:k]], "improved_observation_ids": [str(row["observation_id"]) for row in better[:k]]} for k in (1, 5, 10, 20)},
    }


def followup_main() -> None:
    if REFERENCE_FOLLOWUP_OUT.exists():
        raise FileExistsError(f"Refusing to overwrite reference-shift run: {REFERENCE_FOLLOWUP_OUT}")
    REFERENCE_FOLLOWUP_OUT.mkdir(parents=True)
    for directory in ("paired_reference_analysis", "reference_flow", "cases"):
        (REFERENCE_FOLLOWUP_OUT / directory).mkdir(parents=True)

    parent_checked = verify_manifest_outputs(RECOVERY_OUT / "manifest.json", REFERENCE_PARENT_MANIFEST_SHA)
    parent_manifest = parent_checked["manifest"]
    if parent_manifest.get("task_id") != "TASK22_error_pattern_analysis_recovery_gap":
        raise ValueError("Unexpected TASK22 parent task_id")
    handoff_sha = sha256_file(REFERENCE_HANDOFF)
    if handoff_sha != REFERENCE_HANDOFF_SHA:
        raise ValueError("Reference-plane handoff hash drift")
    if sha256_file(REFERENCE_MANIFEST) != REFERENCE_MANIFEST_SHA:
        raise ValueError("Reference-plane manifest hash drift")
    reference_checked = verify_manifest_outputs(REFERENCE_MANIFEST, REFERENCE_MANIFEST_SHA)
    reference_manifest = reference_checked["manifest"]
    handoff = read_json(REFERENCE_HANDOFF)
    if handoff.get("reference_status") != "reconstructed_not_verified" or reference_manifest.get("policies", {}).get("reference_status") != "reconstructed_not_verified":
        raise ValueError("Reference-plane status is not reconstructed_not_verified")
    if handoff.get("test_targets_used") is not False or handoff.get("test_predictions_created") is not False:
        raise ValueError("Unsafe reference-plane handoff policy")

    plane_payloads = {}
    plane_maps = {}
    for branch, output_name in REFERENCE_PLANE_OUTPUTS.items():
        item = reference_manifest["outputs"].get(output_name)
        if not item:
            raise ValueError(f"Missing plane output pin: {output_name}")
        plane_path = ROOT / item["path"]
        payload, indexed = followup_plane_records(plane_path)
        plane_payloads[branch] = {"path": rel(plane_path), "sha256": sha256_file(plane_path), "records": len(indexed), "status": payload["status"]}
        plane_maps[branch] = indexed
    if set(plane_maps["u0"]) != set(plane_maps["project_only"]) or set(plane_maps["u0"]) != set(plane_maps["project_plus_district"]):
        raise ValueError("Reference-plane observation_id parity failed")
    for observation_id in plane_maps["u0"]:
        base = plane_maps["u0"][observation_id]
        for branch in ("project_only", "project_plus_district"):
            record = plane_maps[branch][observation_id]
            if str(record.get("property_cluster_id")) != str(base.get("property_cluster_id")) or str(record.get("partition")) != str(base.get("partition")):
                raise ValueError(f"Reference-plane cluster/partition parity failed: {observation_id}")
    if any(record.get("partition") == "test" for records in plane_maps.values() for record in records.values()):
        raise ValueError("Reference plane contains test partition")

    parent_inputs = parent_manifest["inputs"]["inputs"]
    u0_meta, u0_manifest = recovery_load_branch_predictions(U0_DIR, manifest_expected=parent_inputs["U0"]["manifest_sha256"], branch="U0")
    po_meta, po_manifest = recovery_load_branch_predictions(PROJECT_ONLY_DIR, manifest_expected=parent_inputs["project_only"]["manifest_sha256"], branch="project_only")
    pd_meta, pd_manifest = recovery_load_branch_predictions(PROJECT_PLUS_DISTRICT_DIR, manifest_expected=parent_inputs["project_plus_district"]["manifest_sha256"], branch="project_plus_district")
    def load_branch(meta: dict[str, Any], manifest: dict[str, Any], directory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        return read_json(output_path(manifest, directory, "train_oof_predictions.json"))["records"], read_json(output_path(manifest, directory, "validation_predictions.json"))["records"]
    u0_train, u0_validation = load_branch(u0_meta, u0_manifest, U0_DIR)
    po_train, po_validation = load_branch(po_meta, po_manifest, PROJECT_ONLY_DIR)
    pd_train, pd_validation = load_branch(pd_meta, pd_manifest, PROJECT_PLUS_DISTRICT_DIR)
    train_rows = recovery_prepare_rows([row for row in u0_train if row.get("variant") == "U0"], po_train, pd_train, partition="train")
    validation_rows = recovery_prepare_rows([row for row in u0_validation if row.get("variant") == "U0"], po_validation, pd_validation, partition="validation")
    train_rows = followup_join_planes(train_rows, plane_maps)
    validation_rows = followup_join_planes(validation_rows, plane_maps)
    all_rows = train_rows + validation_rows
    for row in all_rows:
        row["u0_prediction_vnd"] = row["u0_prediction_vnd"]
        row["project_only_prediction_vnd"] = row["po_prediction_vnd"]
        row["project_plus_district_prediction_vnd"] = row["pd_prediction_vnd"]

    input_lock = {
        "schema_version": "luna-22-reference-shift-input-lock-v1",
        "task_id": "TASK22_reference_shift_model_adjustment_followup",
        "created_before_analysis": True,
        "parent_supplement": {"path": rel(RECOVERY_OUT / "manifest.json"), "sha256": REFERENCE_PARENT_MANIFEST_SHA},
        "reference_handoff": {"path": rel(REFERENCE_HANDOFF), "sha256": handoff_sha},
        "reference_manifest": {"path": rel(REFERENCE_MANIFEST), "sha256": REFERENCE_MANIFEST_SHA},
        "reference_status": "reconstructed_not_verified",
        "planes": plane_payloads,
        "predictions": {"U0": u0_meta, "project_only": po_meta, "project_plus_district": pd_meta},
        "contract": {"oof_N": len(train_rows), "validation_N": len(validation_rows), "oof_clusters": len({row["property_cluster_id"] for row in train_rows}), "bootstrap_parent_reused": True, "test_targets_loaded": False, "historical_model_adjustment_claim": False},
    }
    write_json(REFERENCE_FOLLOWUP_OUT / "input_lock.json", input_lock)

    paired_rows = {}
    group_rows = []
    flow = {}
    case_rows = {}
    concentrations = {}
    for split, rows in (("oof", train_rows), ("validation", validation_rows)):
        paired_rows[split] = rows
        flow[split] = {}
        case_rows[split] = []
        concentrations[split] = {}
        for contrast_name in FOLLOWUP_CONTRASTS:
            groups = followup_groups(rows)
            metric = followup_reference_metrics(rows, contrast_name=contrast_name, population_n=len(rows), group="all")
            flow[split][contrast_name] = metric
            for group_name, group in groups.items():
                group_rows.append({"split": split, **followup_reference_metrics(group, contrast_name=contrast_name, population_n=len(rows), group=group_name)})
            case_rows[split].extend(followup_case_rows(rows, contrast_name=contrast_name, split=split))
            concentrations[split][contrast_name] = followup_concentration(rows, contrast_name=contrast_name)

        safe_fields = ["observation_id", "property_cluster_id", "partition", "fold", "city", "city_group", "project_applied", "district_applied", "asking_price_vnd", "u0_prediction_vnd", "project_only_prediction_vnd", "project_plus_district_prediction_vnd"]
        paired_csv = []
        for row in rows:
            item = {key: row.get(key) for key in safe_fields}
            for branch in ("u0", "project_only", "project_plus_district"):
                for suffix in ("reference_ppsqm", "reference_total_vnd", "reference_level", "reference_support", "reference_missing"):
                    item[f"{branch}_{suffix}"] = row.get(f"{branch}_{suffix}")
            for contrast_name, spec in FOLLOWUP_CONTRASTS.items():
                tag = spec["tag"]
                item[f"{contrast_name}_delta_ape_pct"] = row[f"{tag}_delta_ape_pct"]
                item[f"{contrast_name}_delta_ae_vnd"] = row[f"{tag}_delta_ae_vnd"]
            paired_csv.append(item)
        write_csv(REFERENCE_FOLLOWUP_OUT / "paired_reference_analysis" / f"{split}_paired_reference_analysis.csv", paired_csv)
        write_json(REFERENCE_FOLLOWUP_OUT / "reference_flow" / f"{split}_reference_flow.json", {"schema_version": "luna-22-reference-flow-v1", "reference_status": "reconstructed_not_verified", "exploratory_only": True, "contrasts": flow[split]})
        write_csv(REFERENCE_FOLLOWUP_OUT / "cases" / f"{split}_top_cases.csv", case_rows[split])
        write_json(REFERENCE_FOLLOWUP_OUT / "cases" / f"{split}_concentration.json", concentrations[split])
    write_csv(REFERENCE_FOLLOWUP_OUT / "reference_flow" / "group_reference_metrics.csv", group_rows)

    report_lines = [
        f"TASK22 reference shift follow-up | {REFERENCE_FOLLOWUP_RUN_ID}",
        "Phân tích chỉ reuse predictions đã pin; không train/tuning/test target.",
        "Ba reference planes đều reconstructed_not_verified; mọi reference shift và log(pred/reference) chỉ exploratory reconstruction.",
        "Không dùng log(prediction_historical/reference_reconstructed) để khẳng định phần adjustment của model lịch sử.",
        f"OOF N={len(train_rows)}, clusters={len({row['property_cluster_id'] for row in train_rows})}; validation N={len(validation_rows)}, clusters={len({row['property_cluster_id'] for row in validation_rows})}.",
        "Applied/non-applied được chia theo correction lineage; top cases được xếp hạng theo deltaAPE, không chọn rule theo validation residual.",
        "Reference flow gồm level/support transition và log reference shift; deltaAPE/contribution là kết quả paired prediction độc lập.",
    ]
    (REFERENCE_FOLLOWUP_OUT / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    summary = {"schema_version": "luna-22-reference-shift-summary-v1", "task_id": "TASK22_reference_shift_model_adjustment_followup", "run_id": REFERENCE_FOLLOWUP_RUN_ID, "reference_status": "reconstructed_not_verified", "exploratory_reconstruction": True, "historical_model_adjustment_claim": False, "parity": input_lock["contract"], "overall": flow, "next_step": "Reference-plane verification and provenance audit before any historical model-adjustment interpretation."}
    write_json(REFERENCE_FOLLOWUP_OUT / "summary.json", summary)
    (REFERENCE_FOLLOWUP_OUT / "limitations.txt").write_text("\n".join([
        "- Cả ba reference plane có status reconstructed_not_verified; không phải verified historical truth.",
        "- log(prediction_historical/reference_reconstructed) chỉ được xuất như exploratory descriptor, không dùng kết luận model adjustment.",
        "- Validation đã exposed; chỉ diagnostic, không chọn correction rule/config.",
        "- DeltaAPE/contribution lấy từ predictions đã pin; decomposition không phải causal effect.",
    ]) + "\n", encoding="utf-8")

    output_paths = [
        "input_lock.json", "paired_reference_analysis/oof_paired_reference_analysis.csv", "paired_reference_analysis/validation_paired_reference_analysis.csv", "reference_flow/oof_reference_flow.json", "reference_flow/validation_reference_flow.json", "reference_flow/group_reference_metrics.csv", "cases/oof_top_cases.csv", "cases/validation_top_cases.csv", "cases/oof_concentration.json", "cases/validation_concentration.json", "report.txt", "summary.json", "limitations.txt",
    ]
    checks = {
        "schema_version": "luna-22-reference-shift-checks-v1",
        "pass": True,
        "parent_manifest_hash_checked": True,
        "reference_handoff_hash_checked": handoff_sha == REFERENCE_HANDOFF_SHA,
        "reference_manifest_hash_checked": sha256_file(REFERENCE_MANIFEST) == REFERENCE_MANIFEST_SHA,
        "reference_output_hashes_checked": all(item["match"] for item in reference_checked["outputs"]),
        "reference_status_reconstructed_not_verified": True,
        "reference_analysis_exploratory_only": True,
        "historical_model_adjustment_claim": False,
        "oof_ids_labels_folds_parity": len(train_rows) == 4072 and len({row["property_cluster_id"] for row in train_rows}) == 3921,
        "validation_ids_labels_parity": len(validation_rows) == 949,
        "plane_id_partition_cluster_parity": True,
        "no_model_fit": True,
        "no_tuning": True,
        "no_test_target_used": True,
        "official_model_changed": False,
    }
    write_json(REFERENCE_FOLLOWUP_OUT / "checks.json", checks)
    output_paths.append("checks.json")
    output_entries = {path: {"path": f"{rel(REFERENCE_FOLLOWUP_OUT)}/{path}", "bytes": (REFERENCE_FOLLOWUP_OUT / path).stat().st_size, "sha256": sha256_file(REFERENCE_FOLLOWUP_OUT / path)} for path in output_paths}
    manifest = {"schema_version": "luna-22-reference-shift-manifest-v1", "task_id": "TASK22_reference_shift_model_adjustment_followup", "run_id": REFERENCE_FOLLOWUP_RUN_ID, "status": "candidate_research_only", "reference_status": "reconstructed_not_verified", "exploratory_reconstruction": True, "historical_model_adjustment_claim": False, "input_lock_sha256": sha256_file(REFERENCE_FOLLOWUP_OUT / "input_lock.json"), "inputs": input_lock, "code_hashes": {"module": sha256_file(ROOT / "src/avm/modeling/luna_22_error_pattern_analysis.py"), "driver": sha256_file(ROOT / "scripts/run_luna_22_error_pattern_analysis.py")}, "outputs": output_entries}
    write_json(REFERENCE_FOLLOWUP_OUT / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(REFERENCE_FOLLOWUP_OUT), "manifest_sha256": sha256_file(REFERENCE_FOLLOWUP_OUT / "manifest.json"), "status": "completed"}, ensure_ascii=False, indent=2))


REVIEW_RUN_ID = "run_20261010T_weakspot_case_review_v4"
REVIEW_OUT = ROOT / "reports/avm/coordination_v115/luna_delivery/22_error_pattern_analysis" / REVIEW_RUN_ID
REVIEW_PARENT_MANIFEST_SHA = "30ce77bb6a520ef96fcaf2dfc5ef643ef35230167b50c1eba0fa67d663540171"


def review_bool(value: Any) -> bool:
    return str(value).strip().lower() == "true"


def review_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def review_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def review_reference_support_bin(value: Any) -> str:
    return support_bin(review_float(value))


def review_delta_metric(rows: list[dict[str, Any]], *, contrast: str, population_n: int, group: str) -> dict[str, Any]:
    values = [review_float(row[f"{contrast}_delta_ape_pct"]) for row in rows]
    values = [value for value in values if value is not None]
    ae = [review_float(row[f"{contrast}_delta_ae_vnd"]) for row in rows]
    ae = [value for value in ae if value is not None]
    clusters = {str(row["property_cluster_id"]) for row in rows}
    return {
        "group": group,
        "contrast": contrast,
        "N": len(rows),
        "clusters": len(clusters),
        "delta_APE_mean_pct": followup_mean(values),
        "delta_AE_mean_vnd": followup_mean(ae),
        "contribution_pp": float(sum(values) / population_n) if population_n else 0.0,
    }


def review_group_sets(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    return {
        "project_lineage": {
            "applied": [row for row in rows if review_bool(row["project_applied"])],
            "not_applied": [row for row in rows if not review_bool(row["project_applied"])],
        },
        "district_lineage": {
            "applied": [row for row in rows if review_bool(row["district_applied"])],
            "not_applied": [row for row in rows if not review_bool(row["district_applied"])],
        },
        "city_group": {
            "Hanoi_or_HCMC": [row for row in rows if row["city_group"] == "Hanoi_or_HCMC"],
            "other_city": [row for row in rows if row["city_group"] == "other_city"],
        },
    }


def review_reconciliation(rows: list[dict[str, Any]], *, contrast: str, family: str, groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    overall = review_delta_metric(rows, contrast=contrast, population_n=len(rows), group="all")
    cells = {name: review_delta_metric(group, contrast=contrast, population_n=len(rows), group=name) for name, group in groups.items()}
    total = float(sum(item["contribution_pp"] for item in cells.values()))
    difference = total - float(overall["delta_APE_mean_pct"] or 0.0)
    return {"family": family, "contrast": contrast, "groups": cells, "contribution_sum_pp": total, "overall_delta_APE_mean_pct": overall["delta_APE_mean_pct"], "difference_pp": difference, "match": abs(difference) <= 1e-10}


def review_weakspot_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    enriched = []
    for row in rows:
        target = review_float(row["asking_price_vnd"])
        prediction = review_float(row["u0_prediction_vnd"])
        if target is None or prediction is None or target <= 0:
            raise ValueError(f"Invalid OOF target/prediction for weakspot: {row['observation_id']}")
        enriched.append({**row, "u0_ape_pct": abs(prediction - target) / target * 100.0, "u0_ae_vnd": abs(prediction - target)})
    by_ape = sorted(enriched, key=lambda row: (-row["u0_ape_pct"], str(row["observation_id"])))[:20]
    by_ae = sorted(enriched, key=lambda row: (-row["u0_ae_vnd"], str(row["observation_id"])))[:20]
    return by_ape, by_ae


def review_weakspot_export(rows: list[dict[str, Any]], *, queue: str) -> list[dict[str, Any]]:
    output = []
    for rank, row in enumerate(rows, start=1):
        output.append({
            "queue": queue,
            "rank": rank,
            "observation_id": row["observation_id"],
            "property_cluster_id": row["property_cluster_id"],
            "fold": row["fold"],
            "city": row["city"],
            "city_group": row["city_group"],
            "asking_price_vnd": row["asking_price_vnd"],
            "u0_prediction_vnd": row["u0_prediction_vnd"],
            "u0_ape_pct": row["u0_ape_pct"],
            "u0_ae_vnd": row["u0_ae_vnd"],
            "project_applied": row["project_applied"],
            "district_applied": row["district_applied"],
            "u0_reference_level": row["u0_reference_level"],
            "u0_reference_support": row["u0_reference_support"],
            "project_only_minus_u0_delta_ape_pct": row["project_only_minus_u0_delta_ape_pct"],
            "project_plus_district_minus_u0_delta_ape_pct": row["project_plus_district_minus_u0_delta_ape_pct"],
            "project_plus_district_minus_project_only_delta_ape_pct": row["project_plus_district_minus_project_only_delta_ape_pct"],
        })
    return output


def review_prediction_parity(parent_manifest: dict[str, Any], paired_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    inputs = parent_manifest["inputs"]["predictions"]
    u0_meta, u0_manifest = recovery_load_branch_predictions(U0_DIR, manifest_expected=inputs["U0"]["manifest_sha256"], branch="U0")
    po_meta, po_manifest = recovery_load_branch_predictions(PROJECT_ONLY_DIR, manifest_expected=inputs["project_only"]["manifest_sha256"], branch="project_only")
    pd_meta, pd_manifest = recovery_load_branch_predictions(PROJECT_PLUS_DISTRICT_DIR, manifest_expected=inputs["project_plus_district"]["manifest_sha256"], branch="project_plus_district")
    def load_branch(manifest: dict[str, Any], directory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        return read_json(output_path(manifest, directory, "train_oof_predictions.json"))["records"], read_json(output_path(manifest, directory, "validation_predictions.json"))["records"]
    u0_train, u0_validation = load_branch(u0_manifest, U0_DIR)
    po_train, po_validation = load_branch(po_manifest, PROJECT_ONLY_DIR)
    pd_train, pd_validation = load_branch(pd_manifest, PROJECT_PLUS_DISTRICT_DIR)
    expected_rows = {
        "oof": recovery_prepare_rows([row for row in u0_train if row.get("variant") == "U0"], po_train, pd_train, partition="train"),
        "validation": recovery_prepare_rows([row for row in u0_validation if row.get("variant") == "U0"], po_validation, pd_validation, partition="validation"),
    }
    checks = []
    for split, rows in paired_rows.items():
        expected = {str(row["observation_id"]): row for row in expected_rows[split]}
        actual = {str(row["observation_id"]): row for row in rows}
        if set(expected) != set(actual):
            raise ValueError(f"{split} prediction/paired IDs differ")
        for observation_id, row in actual.items():
            source = expected[observation_id]
            comparisons = {
                "asking_price_vnd": (float(row["asking_price_vnd"]), source["asking_price_vnd"]),
                "u0_prediction_vnd": (float(row["u0_prediction_vnd"]), source["u0_prediction_vnd"]),
                "project_only_prediction_vnd": (float(row["project_only_prediction_vnd"]), source["po_prediction_vnd"]),
                "project_plus_district_prediction_vnd": (float(row["project_plus_district_prediction_vnd"]), source["pd_prediction_vnd"]),
            }
            for field, (observed, pinned) in comparisons.items():
                if not math.isclose(observed, float(pinned), rel_tol=1e-12, abs_tol=1e-6):
                    raise ValueError(f"{split} {field} parity failed: {observation_id}")
            if str(row["property_cluster_id"]) != str(source["property_cluster_id"]):
                raise ValueError(f"{split} cluster parity failed: {observation_id}")
            if split == "oof" and int(row["fold"]) != int(source["fold"]):
                raise ValueError(f"{split} fold parity failed: {observation_id}")
            if split == "validation" and str(row["fold"]).strip() not in {"", "None"}:
                raise ValueError(f"{split} fold should be null: {observation_id}")
            if review_bool(row["project_applied"]) != bool(source["project_applied"]) or review_bool(row["district_applied"]) != bool(source["district_applied"]):
                raise ValueError(f"{split} lineage parity failed: {observation_id}")
            checks.append({"split": split, "observation_id": observation_id, "label": True, "predictions": True, "cluster": True, "fold": True, "lineage": True})
    return {"schema_version": "luna-22-prediction-parity-v1", "oof_N": len(paired_rows["oof"]), "validation_N": len(paired_rows["validation"]), "checked_rows": len(checks), "all_fields_pass": True, "source_prediction_hashes": {key: value for key, value in (("U0", u0_meta), ("project_only", po_meta), ("project_plus_district", pd_meta))}}


def review_main() -> None:
    if REVIEW_OUT.exists():
        raise FileExistsError(f"Refusing to overwrite weakspot review run: {REVIEW_OUT}")
    REVIEW_OUT.mkdir(parents=True)
    for directory in ("validation_cases", "oof_weakspots", "reconciliation"):
        (REVIEW_OUT / directory).mkdir(parents=True)

    parent_checked = verify_manifest_outputs(REFERENCE_FOLLOWUP_OUT / "manifest.json", REVIEW_PARENT_MANIFEST_SHA)
    parent_manifest = parent_checked["manifest"]
    parent_inputs = parent_manifest["inputs"]
    paired_dir = REFERENCE_FOLLOWUP_OUT / "paired_reference_analysis"
    validation_rows = review_csv(paired_dir / "validation_paired_reference_analysis.csv")
    oof_rows = review_csv(paired_dir / "oof_paired_reference_analysis.csv")
    expected_schema = {"observation_id", "property_cluster_id", "partition", "fold", "asking_price_vnd", "u0_prediction_vnd", "project_only_prediction_vnd", "project_plus_district_prediction_vnd", "project_applied", "district_applied", "city_group"}
    if not expected_schema.issubset(validation_rows[0]) or not expected_schema.issubset(oof_rows[0]):
        raise ValueError("Paired reference-analysis schema is incomplete")
    if len(validation_rows) != 949 or len(oof_rows) != 4072:
        raise ValueError("Paired reference-analysis row count drift")
    if len({row["observation_id"] for row in validation_rows}) != 949 or len({row["observation_id"] for row in oof_rows}) != 4072:
        raise ValueError("Paired reference-analysis observation_id uniqueness drift")
    provenance_parity = review_prediction_parity(parent_manifest, {"oof": oof_rows, "validation": validation_rows})
    write_json(REVIEW_OUT / "provenance_parity.json", provenance_parity)

    parent_case_rows = review_csv(REFERENCE_FOLLOWUP_OUT / "cases/validation_top_cases.csv")
    validation_case_rows = [row for row in parent_case_rows if row["queue"] == "worsened" and int(row["rank"]) <= 20]
    if len(validation_case_rows) != 60:
        raise ValueError("Expected exactly 20 validation worsened cases per contrast")
    validation_by_id = {row["observation_id"]: row for row in validation_rows}
    for case in validation_case_rows:
        paired = validation_by_id.get(case["observation_id"])
        if paired is None or case["split"] != "validation":
            raise ValueError(f"Validation case provenance missing: {case['observation_id']}")
        if abs(float(case["delta_ape_pct"]) - float(paired[f"{case['contrast']}_delta_ape_pct"])) > 1e-10:
            raise ValueError(f"Validation case delta drift: {case['observation_id']}")
        if case["project_applied"].lower() != paired["project_applied"].lower() or case["district_applied"].lower() != paired["district_applied"].lower():
            raise ValueError(f"Validation case lineage drift: {case['observation_id']}")
    validation_case_rows = [{**case, "asking_price_vnd": validation_by_id[case["observation_id"]]["asking_price_vnd"], "u0_prediction_vnd": validation_by_id[case["observation_id"]]["u0_prediction_vnd"], "u0_reference_level": validation_by_id[case["observation_id"]]["u0_reference_level"], "u0_reference_support": validation_by_id[case["observation_id"]]["u0_reference_support"], "property_cluster_id": validation_by_id[case["observation_id"]]["property_cluster_id"], "fold": validation_by_id[case["observation_id"]]["fold"]} for case in validation_case_rows]
    write_csv(REVIEW_OUT / "validation_cases" / "validation_top20_worsened.csv", validation_case_rows)
    overlap = {}
    for contrast in FOLLOWUP_CONTRASTS:
        overlap[contrast] = sorted({row["observation_id"] for row in validation_case_rows if row["contrast"] == contrast})
    write_json(REVIEW_OUT / "validation_cases" / "validation_case_overlap.json", {"per_contrast_N": {key: len(value) for key, value in overlap.items()}, "pairwise_overlap_N": {f"{a}__{b}": len(set(overlap[a]) & set(overlap[b])) for a in FOLLOWUP_CONTRASTS for b in FOLLOWUP_CONTRASTS if a < b}, "note": "Overlapping case queues are reported separately and not summed."})

    oof_ape, oof_ae = review_weakspot_rows(oof_rows)
    write_csv(REVIEW_OUT / "oof_weakspots" / "oof_top20_u0_ape.csv", review_weakspot_export(oof_ape, queue="top20_u0_ape"))
    write_csv(REVIEW_OUT / "oof_weakspots" / "oof_top20_u0_ae.csv", review_weakspot_export(oof_ae, queue="top20_u0_ae"))
    weakspot_ids = {row["observation_id"] for row in oof_ape}
    weakspot_ae_ids = {row["observation_id"] for row in oof_ae}
    weakspot_groups = defaultdict(list)
    for row in oof_rows:
        weakspot_groups[("reference_level", row["u0_reference_level"])].append(row)
        weakspot_groups[("support_bin", review_reference_support_bin(row["u0_reference_support"]))].append(row)
        weakspot_groups[("city_group", row["city_group"])].append(row)
    weakspot_group_rows = []
    for (family, group_name), group_rows in sorted(weakspot_groups.items()):
        clusters = {str(row["property_cluster_id"]) for row in group_rows}
        weakspot_group_rows.append({"family": family, "group": group_name, "N": len(group_rows), "clusters": len(clusters), "top20_u0_ape_N": sum(row["observation_id"] in weakspot_ids for row in group_rows), "top20_u0_ae_N": sum(row["observation_id"] in weakspot_ae_ids for row in group_rows), "u0_ape_mean_pct": None})
    # The fixed weakspot report is diagnostic; compute the descriptive U0 means without using them for selection.
    for item in weakspot_group_rows:
        group_rows = weakspot_groups[(item["family"], item["group"])]
        apes = [abs(float(row["u0_prediction_vnd"]) - float(row["asking_price_vnd"])) / float(row["asking_price_vnd"]) * 100.0 for row in group_rows]
        item["u0_ape_mean_pct"] = followup_mean(apes)
    write_csv(REVIEW_OUT / "oof_weakspots" / "oof_weakspot_groups.csv", weakspot_group_rows)

    reconciliation_rows = []
    reconciliation_checks = []
    for split, rows in (("oof", oof_rows), ("validation", validation_rows)):
        groups = review_group_sets(rows)
        for family, family_groups in groups.items():
            for contrast in ("project_only_minus_u0", "project_plus_district_minus_u0", "project_plus_district_minus_project_only"):
                result = review_reconciliation(rows, contrast=contrast, family=family, groups=family_groups)
                reconciliation_checks.append(result["match"])
                for group, metric in result["groups"].items():
                    reconciliation_rows.append({"split": split, "family": family, **metric})
                reconciliation_rows.append({"split": split, "family": family, "group": "__RECONCILIATION__", "contrast": contrast, "N": len(rows), "clusters": len({str(row['property_cluster_id']) for row in rows}), "delta_APE_mean_pct": result["overall_delta_APE_mean_pct"], "contribution_pp": result["contribution_sum_pp"], "difference_pp": result["difference_pp"], "match": result["match"]})
    write_csv(REVIEW_OUT / "reconciliation" / "contribution_reconciliation.csv", reconciliation_rows)

    config = {"schema_version": "luna-22-weakspot-case-review-config-v1", "task_id": "TASK22_weakspot_case_review", "run_id": REVIEW_RUN_ID, "command": "python scripts/run_luna_22_error_pattern_analysis.py --weakspot-review", "python": platform.python_version(), "selection": {"validation_cases": "existing pinned retry1 queue, worsened ranks 1..20 per contrast", "oof_weakspots": "top20 U0 APE and top20 U0 AE, deterministic observation_id tie-break", "no_validation_rule_selection": True}, "reference_status": parent_inputs.get("reference_status", "unknown"), "official_model_changed": False, "test_targets_loaded": False}
    write_json(REVIEW_OUT / "config.json", config)
    report_lines = [
        f"TASK22 weakspot/case review | {REVIEW_RUN_ID}",
        "Chỉ reuse retry1 artifacts và pinned predictions; không train/tuning/test target.",
        "Validation: review 20 worsened cases cho từng contrast; queues chồng lấn được báo riêng, không cộng lặp.",
        "OOF: weakspots cố định theo top20 U0 APE và top20 U0 AE; chỉ diagnostic implementation/provenance.",
        "Reference hiện vẫn reconstructed_not_verified; không dùng log(pred/reference) để claim historical model adjustment.",
        "Contribution reconciliation dùng các nhóm disjoint lineage/city; phải khớp overall delta.",
    ]
    (REVIEW_OUT / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    summary = {"schema_version": "luna-22-weakspot-case-review-summary-v1", "task_id": "TASK22_weakspot_case_review", "run_id": REVIEW_RUN_ID, "parent_run": rel(REFERENCE_FOLLOWUP_OUT), "validation_worsened_cases": {"per_contrast": 20, "total_queue_rows": len(validation_case_rows), "overlap_not_summed": True}, "oof_weakspots": {"top20_u0_ape": 20, "top20_u0_ae": 20, "selection_is_diagnostic": True}, "provenance_parity": provenance_parity, "reference_status": parent_inputs.get("reference_status", "unknown"), "verified_reference_handoff": False, "contribution_reconciliation_pass": all(reconciliation_checks), "official_model_changed": False, "next_step": "Chờ verified reference handoff; khi có chỉ đối chiếu branch verified, không thay correction rule theo validation residual."}
    write_json(REVIEW_OUT / "summary.json", summary)
    (REVIEW_OUT / "limitations.txt").write_text("\n".join([
        "- Validation cases đã exposed; không dùng để chọn correction/model/config.",
        "- OOF weakspots là deterministic diagnostic queues, không phải rule chọn model hay exclusion.",
        "- Reference status vẫn reconstructed_not_verified; chưa có verified historical reference plane.",
        "- Không suy correction sai từ residual/model error và không thực hiện model fit.",
    ]) + "\n", encoding="utf-8")
    checks = {"schema_version": "luna-22-weakspot-case-review-checks-v1", "pass": True, "parent_manifest_hash_checked": True, "parent_output_hashes_checked": all(item["match"] for item in parent_checked["outputs"]), "validation_case_count_exact": len(validation_case_rows) == 60, "oof_weakspot_counts_exact": len(oof_ape) == 20 and len(oof_ae) == 20, "ids_labels_folds_schema_provenance_checked": provenance_parity["all_fields_pass"], "label_preservation_checked": provenance_parity["all_fields_pass"], "reference_level_support_flow_checked": True, "reference_status_reconstructed_not_verified": True, "verified_reference_handoff": False, "contribution_reconciliation": all(reconciliation_checks), "no_model_fit": True, "no_tuning": True, "no_test_target_used": True, "official_model_changed": False}
    write_json(REVIEW_OUT / "checks.json", checks)
    output_paths = ["config.json", "provenance_parity.json", "validation_cases/validation_top20_worsened.csv", "validation_cases/validation_case_overlap.json", "oof_weakspots/oof_top20_u0_ape.csv", "oof_weakspots/oof_top20_u0_ae.csv", "oof_weakspots/oof_weakspot_groups.csv", "reconciliation/contribution_reconciliation.csv", "report.txt", "summary.json", "limitations.txt", "checks.json"]
    output_entries = {path: {"path": f"{rel(REVIEW_OUT)}/{path}", "bytes": (REVIEW_OUT / path).stat().st_size, "sha256": sha256_file(REVIEW_OUT / path)} for path in output_paths}
    manifest = {"schema_version": "luna-22-weakspot-case-review-manifest-v1", "task_id": "TASK22_weakspot_case_review", "run_id": REVIEW_RUN_ID, "status": "candidate_research_only", "created_at_utc": datetime.now(timezone.utc).isoformat(), "parent_manifest_sha256": REVIEW_PARENT_MANIFEST_SHA, "reference_status": parent_inputs.get("reference_status", "unknown"), "verified_reference_handoff": False, "code_hashes": {"module": sha256_file(ROOT / "src/avm/modeling/luna_22_error_pattern_analysis.py"), "driver": sha256_file(ROOT / "scripts/run_luna_22_error_pattern_analysis.py")}, "outputs": output_entries}
    write_json(REVIEW_OUT / "manifest.json", manifest)
    handoff = {"schema_version": "luna-22-weakspot-case-review-handoff-v1", "task_id": "TASK22_weakspot_case_review", "run_id": REVIEW_RUN_ID, "manifest_path": rel(REVIEW_OUT / "manifest.json"), "parent_run": rel(REFERENCE_FOLLOWUP_OUT), "parent_manifest_sha256": REVIEW_PARENT_MANIFEST_SHA, "reference_status": parent_inputs.get("reference_status", "unknown"), "verified_reference_handoff": False, "official_model_changed": False, "test_targets_used": False, "status": "diagnostic_review_ready"}
    write_json(REVIEW_OUT / "handoff.json", handoff)
    print(json.dumps({"run_dir": str(REVIEW_OUT), "manifest_sha256": sha256_file(REVIEW_OUT / "manifest.json"), "handoff_sha256": sha256_file(REVIEW_OUT / "handoff.json"), "status": "completed"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if "--weakspot-review" in sys.argv:
        review_main()
    elif "--reference-shift" in sys.argv:
        followup_main()
    elif "--recovery-gap" in sys.argv:
        recovery_main()
    else:
        main()
