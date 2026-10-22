"""Run TASK 06c full-F2 anchor reproduction and same-contract add-one blocks.

The command writes only to a new Luna delivery run.  It does not alter the
locked protocol-v3 files, shared feature pipeline, or any input artifact.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from avm.modeling import geo_features_v3, snapshot_features_v3, snapshot_protocol_v3
from avm.modeling.luna_06c_full_f2_upgrade import (
    ADDITIONAL_GEO19_FIELDS,
    ADMIN_CATEGORICAL_FIELDS,
    ADMIN_NUMERIC_FIELDS,
    ANCHOR_CONFIG,
    ANCHOR_TOLERANCE,
    F2_FEATURE_SET,
    anchor_parity,
    attach_admin_candidate,
    cluster_bootstrap,
    fit_variant_model,
    metric_dict,
    prediction_records,
    reference_support,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "run_20261008T235959Z_retry5"
OUT = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade" / RUN_ID
ADAPTED_PATH = ROOT / "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
GEO_OVERLAY_PATH = ROOT / "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/geo_overlay.json"
ADMIN_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/01b_admin_handoff/run_20261008T161500Z/candidate_admin_allowlist.json"
FOLD_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
SELECTION_LOCK_PATH = ROOT / "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/selection_lock.json"
BASELINE_LEADERBOARD_PATH = ROOT / "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/validation_leaderboard.json"
BASELINE_MANIFEST_PATH = ROOT / "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/final_run_manifest.json"
RESEARCH_NOTES_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"
F2_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/f2_upgrade/handoff.json"
CONSUMER_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/consumer_handoff_after_05b/handoff.json"
INPUT_EXPORT_MAP_PATH = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
CORE_MODELING_PATH = ROOT / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json"
CORE_COHORT_PATH = ROOT / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
GEO_DATASET_PATH = ROOT / "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4/modeling_dataset.json"
GEO_REPORT_PATH = ROOT / "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4/report.json"
CANDIDATE_DATASET_PATH = ROOT / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
CANDIDATE_MANIFEST_PATH = ROOT / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json"


EXPECTED_HASHES = {
    "candidate_modeling_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "adapted_modeling_view": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "geo_dataset": "38c051ae6c5630986403f68749a4238ee390a86a0dc157ffec90f59614b17081",
    "geo_report": "d0b6778214548a71aa2989b70578af4a0ae75cbd74298d3d6e502cea6d183dde",
    "geo_overlay": "e780410857226cb09e2f6919efd27b6c42a4e93cd55ee89571e1d132fb0b195f",
    "selection_lock": "ea068eb5c11177ecb6e3749728f1c4398157439db9e992ddc8b9ca7811e95bc6",
    "baseline_manifest": "57e1adcee8c4c1e06e1097bf86aec0daab0e9b5b8be8f05f36d216ff9364e58a",
    "baseline_leaderboard": "623cdd42e0cc53b5452978386067d0cfb95978b0785f5cade349cd31f42527e7",
    "admin_allowlist": "c0948293b36d2b465d3c981befbcc751aeeab6699d20cd0655c6bea289b70af3",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "f2_handoff": "a2df637987f093b5bd86a9ebdf6245d10a53ddc95276bf69c9fdbfb30231dae7",
    "consumer_handoff": "0ab16d89867df69855825c93d3826f3c58f0e2c208f3222e5c073ac21429faf3",
    "research_notes": "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def json_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_hashes() -> dict[str, Any]:
    paths = {
        "candidate_modeling_dataset": CANDIDATE_DATASET_PATH,
        "candidate_manifest": CANDIDATE_MANIFEST_PATH,
        "cohort": CORE_COHORT_PATH,
        "adapted_modeling_view": ADAPTED_PATH,
        "geo_dataset": GEO_DATASET_PATH,
        "geo_report": GEO_REPORT_PATH,
        "geo_overlay": GEO_OVERLAY_PATH,
        "selection_lock": SELECTION_LOCK_PATH,
        "baseline_manifest": BASELINE_MANIFEST_PATH,
        "baseline_leaderboard": BASELINE_LEADERBOARD_PATH,
        "admin_allowlist": ADMIN_PATH,
        "fold_manifest": FOLD_PATH,
        "f2_handoff": F2_HANDOFF_PATH,
        "consumer_handoff": CONSUMER_HANDOFF_PATH,
        "research_notes": RESEARCH_NOTES_PATH,
    }
    checks = {}
    for key, path in paths.items():
        observed = sha256_file(path)
        expected = EXPECTED_HASHES[key]
        checks[key] = {"path": str(path.relative_to(ROOT)), "expected": expected, "observed": observed, "match": observed == expected}
        if observed != expected:
            raise ValueError(f"Pinned hash mismatch: {key}")
    return checks


def verify_input_export_map() -> dict[str, Any]:
    payload = read_json(INPUT_EXPORT_MAP_PATH)
    checks = []
    for source, item in sorted((payload.get("exports") or {}).items()):
        export_path = ROOT / str(item["export_path"])
        observed = sha256_file(export_path)
        expected = str(item["sha256"])
        checks.append({"source": source, "export_path": str(export_path.relative_to(ROOT)), "expected": expected, "observed": observed, "match": observed == expected})
        if observed != expected:
            raise ValueError(f"Pinned export hash mismatch: {source}")
    return {"path": str(INPUT_EXPORT_MAP_PATH.relative_to(ROOT)), "sha256": sha256_file(INPUT_EXPORT_MAP_PATH), "checks": checks, "all_match": True}


def code_fingerprint(lock: dict[str, Any]) -> dict[str, Any]:
    locked = lock.get("execution_code_fingerprint", {}).get("files", {})
    result = {"algorithm": "sha256", "locked_files": {}}
    mismatches = []
    for relative, expected in sorted(locked.items()):
        path = ROOT / relative
        observed = sha256_file(path)
        result["locked_files"][relative] = {"expected": expected, "observed": observed, "match": observed == expected}
        if observed != expected:
            mismatches.append(relative)
    result["locked_code_mismatches"] = mismatches
    result["new_module"] = {
        "src/avm/modeling/luna_06c_full_f2_upgrade.py": sha256_file(ROOT / "src/avm/modeling/luna_06c_full_f2_upgrade.py"),
        "scripts/run_luna_06c_full_f2_upgrade.py": sha256_file(Path(__file__).resolve()),
    }
    return result


def load_rows(*, include_test: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    adapted = read_json(ADAPTED_PATH)
    geo = read_json(GEO_OVERLAY_PATH)
    rows, geo_audit = geo_features_v3.join_geo_overlay(
        adapted["records"], geo, overlay_sha256=EXPECTED_HASHES["geo_overlay"]
    )
    geo_dataset = read_json(GEO_DATASET_PATH)
    geo_records = geo_dataset.get("records")
    if not isinstance(geo_records, list):
        raise ValueError("Pinned GEO modeling dataset must contain records")
    geo_by_id = {str(item["observation_id"]): item for item in geo_records}
    if len(geo_by_id) != len(geo_records):
        raise ValueError("Pinned GEO modeling dataset observation IDs are not unique")
    extra_fields = list(geo_features_v3.ALL_FIELDS) + [
        "commercial_land_share_3km", "distance_cultural_poi_m", "distance_hospital_m", "distance_industrial_zone_m", "distance_mall_m", "distance_operational_urban_rail_m", "distance_park_m", "distance_railway_station_m", "distance_school_m", "distance_tourist_attraction_m", "distance_university_m", "employment_poi_density_3km", "green_share_1km", "hotels_3km", "industrial_land_share_3km", "tourist_attractions_3km", "universities_3km", "urban_rail_available", "water_share_1km"
    ]
    if len(geo_records) != 11495:
        raise ValueError("Pinned GEO modeling dataset row count changed")
    geo_missing_ids = []
    for row in rows:
        item = geo_by_id.get(str(row["observation_id"]))
        if item is None or str(item.get("source_listing_id")) != str(row.get("source_listing_id")):
            geo_missing_ids.append(str(row["observation_id"]))
            row["_geo_extra_values"] = {}
        else:
            row["_geo_extra_values"] = {field: item.get(field) for field in extra_fields}
    admin = read_json(ADMIN_PATH)
    rows, admin_audit = attach_admin_candidate(rows, admin)
    # Make the explicit test boundary irreversible for model work.  The
    # optional target-free overlay may retain test IDs but never copies target.
    analysis_rows = []
    for row in rows:
        if include_test or row.get("partition") in {"train", "validation"}:
            if include_test and row.get("partition") == "test":
                row = dict(row)
                row.pop("asking_price_vnd", None)
            analysis_rows.append(row)
    return analysis_rows, {"geo_join": geo_audit, "geo_dataset_join": {"dataset_rows": len(geo_records), "analysis_rows": len(rows), "missing_or_mismatched_ids": geo_missing_ids, "extra_field_count": len(extra_fields)}, "admin_join": admin_audit, "total_analysis_rows": len(analysis_rows)}


def rows_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output = {}
    for row in rows:
        observation_id = str(row["observation_id"])
        if observation_id in output:
            raise ValueError(f"Duplicate observation_id: {observation_id}")
        output[observation_id] = row
    return output


def check_split(rows: list[dict[str, Any]], fold_manifest: dict[str, Any]) -> dict[str, Any]:
    by_id = rows_by_id(rows)
    train = [row for row in rows if row.get("partition") == "train"]
    validation = [row for row in rows if row.get("partition") == "validation"]
    train_ids = {str(row["observation_id"]) for row in train}
    validation_ids = {str(row["observation_id"]) for row in validation}
    oof_ids = {str(item) for fold in fold_manifest["folds"] for item in fold["oof_ids"]}
    fit_ids = {str(item) for fold in fold_manifest["folds"] for item in fold["fit_ids"]}
    if train_ids != oof_ids or train_ids != fit_ids:
        raise ValueError("Fold manifest does not exactly partition train IDs")
    if train_ids & validation_ids:
        raise ValueError("Train/validation ID overlap")
    clusters = {str(row["property_cluster_id"]) for row in train}
    validation_clusters = {str(row["property_cluster_id"]) for row in validation}
    return {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_clusters": len(clusters),
        "validation_clusters": len(validation_clusters),
        "train_validation_cluster_overlap": len(clusters & validation_clusters),
        "fold_count": len(fold_manifest["folds"]),
        "fold_manifest_train_rows": fold_manifest["train_rows"],
        "id_sets_equal": True,
        "property_cluster_grouped": fold_manifest["group_field"] == "property_cluster_id",
    }


def annotate_support(rows: list[dict[str, Any]], fit_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    support = reference_support(fit_rows, rows)
    annotated = []
    for row in rows:
        copy = dict(row)
        copy["_luna_reference_support"] = support.get(str(row["observation_id"]), {}).get("support_cluster_count", 0)
        annotated.append(copy)
    return annotated


def evaluate_slices(rows: list[dict[str, Any]], predictions: np.ndarray, fit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    annotated = annotate_support(rows, fit_rows)
    result = {}
    for field in ("city", "geo_scope", "support"):
        groups: dict[str, list[int]] = {}
        for index, row in enumerate(annotated):
            if field == "city":
                key = str(row.get("city") or "UNKNOWN")
            elif field == "geo_scope":
                status = (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status")
                key = "GEO_present" if status == "listing_valid" else "GEO_missing"
            else:
                key = "support_ge5" if float(row.get("_luna_reference_support", 0)) >= 5 else "support_lt5"
            groups.setdefault(key, []).append(index)
        result[field] = {
            key: metric_dict([annotated[i] for i in indices], predictions[indices])
            for key, indices in sorted(groups.items())
        }
    return result


def anchor_oof(rows_by_id_map: dict[str, dict[str, Any]], fold_manifest: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for fold in fold_manifest["folds"]:
        fit_rows = [rows_by_id_map[str(item)] for item in fold["fit_ids"]]
        oof_rows = [rows_by_id_map[str(item)] for item in fold["oof_ids"]]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
        oof_clusters = {str(row["property_cluster_id"]) for row in oof_rows}
        if fit_clusters & oof_clusters:
            raise ValueError(f"Fold cluster overlap: {fold['fold']}")
        model = snapshot_protocol_v3.fit_snapshot_model_v3(
            "lightgbm_log", F2_FEATURE_SET, fit_rows, seed=42, config=config, reference_smoothing_strength=0.0
        )
        predictions = model.predict(oof_rows)
        output.extend(prediction_records(oof_rows, predictions, variant="U0", fold=int(fold["fold"]), reference_fit_rows=fit_rows))
    return output


def variant_oof(rows_by_id_map: dict[str, dict[str, Any]], fold_manifest: dict[str, Any], bundle: str) -> list[dict[str, Any]]:
    output = []
    for fold in fold_manifest["folds"]:
        fit_rows = [rows_by_id_map[str(item)] for item in fold["fit_ids"]]
        oof_rows = [rows_by_id_map[str(item)] for item in fold["oof_ids"]]
        model = fit_variant_model(fit_rows, bundle)
        predictions = model.predict(oof_rows)
        output.extend(prediction_records(oof_rows, predictions, variant=bundle, fold=int(fold["fold"]), reference_fit_rows=fit_rows))
    return output


def records_to_predictions(records: list[dict[str, Any]], variant: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    selected = [item for item in records if item["variant"] == variant]
    return selected, np.asarray([item["prediction_vnd"] for item in selected], dtype=float)


def feature_contract(research_notes_sha: str, code: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    base_numeric, base_categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    all_geo = list(geo_features_v3.ALL_FIELDS) + list(ADDITIONAL_GEO19_FIELDS)

    def coverage(field: str) -> dict[str, Any]:
        if field in all_geo:
            values = []
            for row in rows:
                values.append((row.get("_geo_extra_values") or row.get("_geo_values") or {}).get(field))
            return {"analysis_rows": len(rows), "non_missing": sum(value is not None for value in values), "definition": "non-null in pinned GEO raw value"}
        if field in ADMIN_NUMERIC_FIELDS + ADMIN_CATEGORICAL_FIELDS:
            values = [(row.get("_luna_admin") or {}).get(field) for row in rows]
            return {"analysis_rows": len(rows), "non_missing": sum(value is not None for value in values), "definition": "non-null after evidence-backed candidate gate"}
        return {"analysis_rows": len(rows), "non_missing": None, "definition": "source/adapter field coverage retained in feature_overlay and locked F2 provenance"}

    catalog = []
    for field in tuple(base_numeric) + tuple(base_categorical):
        if field == "area_log":
            formula, unit, risk = "log(area_m2)", "log(m2)", "non-target transform; area validity gate"
        elif field == "project_cluster_count_log1p":
            formula, unit, risk = "log1p(unique property_cluster_id support per verified project in fit scope)", "log1p(cluster count)", "fit-scope support; no target used"
        elif field in {"reference_ppsqm_log", "reference_support_clusters_log1p", "reference_fallback_level", "area_times_reference_price_log"}:
            formula, unit, risk = "locked hierarchy reference feature; median asking_price/area on representative fit clusters; log where declared", "VND/m2 or log scale / category", "target-derived; inner OOF/leave-cluster-out for fit rows and train-only query index"
        elif field in all_geo:
            formula, unit, risk = "pinned GEO-v4 raw field", "field-specific GEO unit", "coordinate/OSM coverage bias; missing remains missing"
        else:
            formula, unit, risk = "frozen candidate/F1 source value; categorical fields use UNKNOWN when absent", "source-declared or category", "source missingness/process bias; no target leakage"
        source = "pinned locked F2 protocol and F1 adapter" if field not in all_geo else "pinned GEO-v4 modeling_dataset/overlay"
        citations = ["local locked F2 selection_lock.json"]
        hypothesis = "structural and accepted listing/project context is useful for asking-price estimation"
        if field in {"reference_ppsqm_log", "reference_support_clusters_log1p", "reference_fallback_level", "area_times_reference_price_log"}:
            citations = ["local reference_features.py contract", "R4: Tapia et al. (2025), real-estate AVM neighborhood/context hypothesis"]
            hypothesis = "nearby fit-pool asking-price references capture local market level with controlled support"
        if field in all_geo:
            citations = ["R3: Han et al. (2023), POI/road context hypothesis", "R4: Tapia et al. (2025), service distances/neighborhood variables"]
            hypothesis = "distance/count/land-use context adds local accessibility signal"
        catalog.append({"feature": field, "formula": formula, "unit": unit, "source": source, "scope": "listing observation; references/support are fit scoped", "coverage": coverage(field), "point_in_time": "frozen candidate/F1/GEO snapshot; OSM vietnam-260916 where GEO", "leakage_risk": risk, "citation": citations, "hypothesis": hypothesis})
    for field in ADMIN_NUMERIC_FIELDS + ADMIN_CATEGORICAL_FIELDS:
        catalog.append({"feature": field, "formula": "log1p(candidate_count) or resolved current code/status/confidence", "unit": "dimensionless / categorical code", "source": "01b candidate_admin_allowlist with raw legacy fields preserved", "scope": "evidence-backed RESOLVED_CANDIDATE only; split/conflict/ambiguity stays UNKNOWN", "coverage": coverage(field), "point_in_time": "proposed administrative epoch; not historical approval", "leakage_risk": "proposal/missingness process bias; not coordinate evidence; no target", "citation": ["A1: Quyết định 19/2025/QĐ-TTg", "local pinned administrative evidence"], "hypothesis": "dual legacy and candidate current categories may preserve administrative micro-location signal"})
    return {
        "schema_version": "luna-06c-feature-contract-v1",
        "status": "candidate_research_only",
        "target": "asking_price_vnd",
        "target_type": "asking_price_not_transaction_price",
        "base_bundle": {
            "id": "U0",
            "name": "full_F2_GEO_location_poi",
            "feature_set": F2_FEATURE_SET,
            "numeric_raw_columns": list(base_numeric),
            "categorical_raw_columns": list(base_categorical),
            "formula": "locked snapshot_features_v3 values; area is log(area_m2), references are fit-scoped, 15 GEO fields remain raw",
            "unit": "mixed declared source units; distances in m, counts/densities per locked GEO field",
            "scope": "listing observation; project support/reference fit pool only",
            "point_in_time": "frozen candidate/F1/GEO snapshot used by locked F2",
            "leakage_risk": "references target-derived; controlled by inner OOF for fit rows and train-only index for validation/query",
            "citation": ["local locked protocol-v3 selection_lock.json"],
            "hypothesis": "structural, accepted semantics, project/tower support, local references and accepted location/POI jointly explain asking-price heterogeneity",
        },
        "add_one_blocks": [
            {
                "id": "U0_GEO19",
                "fields": list(ADDITIONAL_GEO19_FIELDS),
                "formula": "append the 19 additional pinned GEO-v4 raw values; no synthetic radius conversion or count rescaling",
                "unit": "field-specific GEO-v4 units, predominantly m, counts or shares",
                "source": "pinned GEO-v4 overlay; availability does not establish accuracy",
                "scope": "listing_valid coordinate scope only; missing stays missing",
                "point_in_time": "OSM snapshot vietnam-260916; not a historical opening proof",
                "leakage_risk": "no target leakage; coordinate acceptance and current OSM coverage may cause selection/missingness bias",
                "citation": ["R3: Han et al. (2023), POI/road context hypothesis", "R4: Tapia et al. (2025), service distances/neighborhood variables"],
                "hypothesis": "additional land-use, service-distance and operational-rail context adds signal beyond the locked 15 GEO fields",
            },
            {
                "id": "U0_ADMIN",
                "fields": list(ADMIN_NUMERIC_FIELDS + ADMIN_CATEGORICAL_FIELDS),
                "formula": "evidence-backed candidate-only current province/ward codes plus mapping confidence/status; candidate_count is log1p",
                "unit": "codes/categories; candidate count dimensionless",
                "source": "01b candidate_admin_allowlist; raw legacy district/city fields remain unchanged",
                "scope": "resolved candidate rows with non-empty evidence, candidate_count=1, no split/conflict/ambiguity",
                "point_in_time": "proposed administrative reference epoch; not historical approval",
                "leakage_risk": "no target leakage; administrative proposal may encode source/missingness process and is not coordinate proof",
                "citation": ["A1: Quyết định 19/2025/QĐ-TTg; local pinned administrative evidence"],
                "hypothesis": "dual legacy plus evidence-backed current categorical representation may preserve micro-location signal across administrative change",
            },
        ],
        "feature_catalog": catalog,
        "shared_fit_rules": {
            "estimator": "LightGBM log target, locked 500/31/0.05/min_child10/lambda1/seed42",
            "preprocessing": "median numeric imputation with indicators, StandardScaler, UNKNOWN categorical imputation, one-hot handle_unknown=ignore",
            "reference": "project->city_district->city->global, smoothing=0, unique property clusters, inner OOF/leave-cluster-out for fit rows",
            "validation": "apply train-fit preprocessing/reference only",
            "missing": "native NaN M1/M2 is a separate deferred experiment, not mixed into feature increments",
        },
        "research_note_disclaimer": "Citations are hypothesis sources; foreign results do not guarantee predictive benefit in Vietnam.",
        "code_fingerprint": code,
        "research_notes_sha256": research_notes_sha,
    }


def build_feature_overlay(rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = []
    for row in rows:
        f1 = row.get("f1_values") or {}
        geo = dict(row.get("_geo_values") or {})
        geo.update(row.get("_geo_extra_values") or {})
        admin = row.get("_luna_admin") or {}
        records.append(
            {
                "observation_id": row["observation_id"],
                "source_listing_id": row.get("source_listing_id"),
                "partition": row.get("partition"),
                "feature_values": {
                    "structural": {name: row.get(name) for name in ("area_m2", "bedrooms", "bathrooms", "district", "city")},
                    "f1_frozen": {name: f1.get(name) for name in sorted(f1) if name != "train_project_cluster_support_log1p"},
                    "geo34_raw": {name: geo.get(name) for name in (list(geo_features_v3.LOCATION_FIELDS) + list(geo_features_v3.POI_FIELDS) + [
                        "commercial_land_share_3km", "distance_cultural_poi_m", "distance_hospital_m", "distance_industrial_zone_m", "distance_mall_m", "distance_operational_urban_rail_m", "distance_park_m", "distance_railway_station_m", "distance_school_m", "distance_tourist_attraction_m", "distance_university_m", "employment_poi_density_3km", "green_share_1km", "hotels_3km", "industrial_land_share_3km", "tourist_attractions_3km", "universities_3km", "urban_rail_available", "water_share_1km"
                    ])},
                    "admin_candidate": admin,
                },
                "target_included": False,
                "status": "candidate_feature_overlay",
                "confidence": "field-level provenance retained in source overlays; admin remains proposed",
                "missing_reason": "preserved in source GEO/admin provenance; unresolved values remain null",
            }
        )
    return {
        "schema_version": "luna-06c-feature-overlay-v1",
        "target_included": False,
        "join_key": "observation_id",
        "join_cardinality": "one_to_one",
        "records": records,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    hash_checks = verify_hashes()
    export_checks = verify_input_export_map()
    lock = read_json(SELECTION_LOCK_PATH)
    baseline_leaderboard = read_json(BASELINE_LEADERBOARD_PATH)
    f2_handoff = read_json(F2_HANDOFF_PATH)
    consumer_handoff = read_json(CONSUMER_HANDOFF_PATH)
    research_notes = read_json(RESEARCH_NOTES_PATH)
    fold_manifest = read_json(FOLD_PATH)
    if fold_manifest.get("manifest_sha256") == EXPECTED_HASHES["fold_manifest"]:
        raise ValueError("Fold internal field unexpectedly equals file SHA; check contract")
    rows, join_audit = load_rows()
    split_audit = check_split(rows, fold_manifest)
    by_id = rows_by_id(rows)
    train_rows = [row for row in rows if row.get("partition") == "train"]
    validation_rows = [row for row in rows if row.get("partition") == "validation"]
    if len(train_rows) != 4072 or len(validation_rows) != 949:
        raise ValueError("Unexpected train/validation counts")
    if split_audit["train_validation_cluster_overlap"] != 0:
        raise ValueError("Validation property clusters overlap train reference pool")

    fingerprints = code_fingerprint(lock)
    if fingerprints["locked_code_mismatches"]:
        raise ValueError("Locked protocol source fingerprint changed; anchor provenance is unsafe")

    original_expected = {
        "MAPE_pct": 10.585980416939343,
        "MdAPE_pct": 6.788708381826793,
        "MAE_vnd": 776901714.9585352,
        "p90_APE_pct": 22.182703786301825,
        "p95_APE_pct": 32.40527449149694,
    }
    anchor_model = snapshot_protocol_v3.fit_snapshot_model_v3(
        "lightgbm_log", F2_FEATURE_SET, train_rows, seed=42, config=ANCHOR_CONFIG, reference_smoothing_strength=0.0
    )
    anchor_validation_predictions = anchor_model.predict(validation_rows)
    anchor_validation_metrics = metric_dict(validation_rows, anchor_validation_predictions)
    anchor_parity_result = anchor_parity(anchor_validation_metrics, original_expected)
    if anchor_parity_result["status"] != "PASS":
        raise ValueError("F2 anchor metric parity failed")

    variants = {"U0": {"kind": "anchor"}, "U0_GEO19": {"kind": "add_one"}, "U0_ADMIN": {"kind": "add_one"}}
    validation_predictions: dict[str, list[dict[str, Any]]] = {
        "U0": prediction_records(validation_rows, anchor_validation_predictions, variant="U0", fold=None, reference_fit_rows=train_rows)
    }
    validation_metrics: dict[str, Any] = {"U0": anchor_validation_metrics}
    validation_slices: dict[str, Any] = {"U0": evaluate_slices(validation_rows, anchor_validation_predictions, train_rows)}
    variant_models = {}
    for bundle in ("U0_GEO19", "U0_ADMIN"):
        model = fit_variant_model(train_rows, bundle)
        variant_models[bundle] = model
        predictions = model.predict(validation_rows)
        validation_predictions[bundle] = prediction_records(validation_rows, predictions, variant=bundle, fold=None, reference_fit_rows=train_rows)
        validation_metrics[bundle] = metric_dict(validation_rows, predictions)
        validation_slices[bundle] = evaluate_slices(validation_rows, predictions, train_rows)

    anchor_oof_records = anchor_oof(by_id, fold_manifest, ANCHOR_CONFIG)
    geo_oof_records = variant_oof(by_id, fold_manifest, "U0_GEO19")
    admin_oof_records = variant_oof(by_id, fold_manifest, "U0_ADMIN")
    oof_records = anchor_oof_records + geo_oof_records + admin_oof_records
    oof_metrics = {}
    for variant in variants:
        selected = [item for item in oof_records if item["variant"] == variant]
        oof_rows = [by_id[item["observation_id"]] for item in selected]
        oof_pred = np.asarray([item["prediction_vnd"] for item in selected], dtype=float)
        oof_metrics[variant] = metric_dict(oof_rows, oof_pred)

    leaderboard_rows = []
    for variant in variants:
        leaderboard_rows.append(
            {
                "variant": variant,
                "role": "anchor" if variant == "U0" else "add_one_block",
                "validation_N": validation_metrics[variant]["N"],
                "validation_MAPE_pct": validation_metrics[variant]["MAPE_pct"],
                "validation_MdAPE_pct": validation_metrics[variant]["MdAPE_pct"],
                "validation_MAE_vnd": validation_metrics[variant]["MAE_vnd"],
                "validation_p90_APE_pct": validation_metrics[variant]["p90_APE_pct"],
                "validation_p95_APE_pct": validation_metrics[variant]["p95_APE_pct"],
                "validation_p99_APE_pct": validation_metrics[variant]["p99_APE_pct"],
                "validation_max_APE_pct": validation_metrics[variant]["max_APE_pct"],
                "oof_N": oof_metrics[variant]["N"],
                "oof_MAPE_pct": oof_metrics[variant]["MAPE_pct"],
                "oof_MdAPE_pct": oof_metrics[variant]["MdAPE_pct"],
                "oof_MAE_vnd": oof_metrics[variant]["MAE_vnd"],
                "oof_p90_APE_pct": oof_metrics[variant]["p90_APE_pct"],
                "oof_p95_APE_pct": oof_metrics[variant]["p95_APE_pct"],
                "delta_validation_MAPE_vs_U0": validation_metrics[variant]["MAPE_pct"] - validation_metrics["U0"]["MAPE_pct"],
                "delta_oof_MAPE_vs_U0": oof_metrics[variant]["MAPE_pct"] - oof_metrics["U0"]["MAPE_pct"],
                "delta_validation_MAE_vs_U0": validation_metrics[variant]["MAE_vnd"] - validation_metrics["U0"]["MAE_vnd"],
                "delta_oof_MAE_vs_U0": oof_metrics[variant]["MAE_vnd"] - oof_metrics["U0"]["MAE_vnd"],
            }
        )

    u0_val_pred = np.asarray([item["prediction_vnd"] for item in validation_predictions["U0"]], dtype=float)
    bootstrap = {}
    for bundle in ("U0_GEO19", "U0_ADMIN"):
        candidate_pred = np.asarray([item["prediction_vnd"] for item in validation_predictions[bundle]], dtype=float)
        bootstrap[bundle] = cluster_bootstrap(validation_rows, u0_val_pred, candidate_pred, seed=42, n_bootstrap=500)

    adoption_decisions = []
    for bundle in ("U0_GEO19", "U0_ADMIN"):
        row = next(item for item in leaderboard_rows if item["variant"] == bundle)
        ci = bootstrap[bundle]["delta_ci_95"]["MAPE_pct"]
        evidence_sufficient = row["delta_oof_MAPE_vs_U0"] < 0 and row["delta_validation_MAPE_vs_U0"] < 0 and ci[1] < 0
        adoption_decisions.append(
            {
                "bundle": bundle,
                "decision": "candidate_review_only" if evidence_sufficient else "defer_no_clear_gain",
                "official_model_adoption": False,
                "admin_approval_status": "proposed_candidate_only" if bundle == "U0_ADMIN" else None,
                "evidence": {
                    "validation_delta_mape_pct": row["delta_validation_MAPE_vs_U0"],
                    "oof_delta_mape_pct": row["delta_oof_MAPE_vs_U0"],
                    "paired_cluster_ci95_delta_mape_pct": ci,
                },
                "reason": "No historical proposal is promoted to approved; adoption requires coordinator/agent07 review and later stress validation.",
            }
        )

    all_rows_for_overlay, _ = load_rows(include_test=True)
    # Overlay covers all B IDs and intentionally contains no target field.
    write_json(OUT / "feature_overlay.json", build_feature_overlay(all_rows_for_overlay))
    write_json(OUT / "feature_contract.json", feature_contract(EXPECTED_HASHES["research_notes"], fingerprints, rows))
    shutil.copyfile(FOLD_PATH, OUT / "fold_manifest.json")
    write_json(OUT / "train_oof_predictions.json", {"schema_version": "luna-06c-oof-predictions-v1", "target_included": True, "partition_scope": ["train"], "records": oof_records})
    write_json(OUT / "validation_predictions.json", {"schema_version": "luna-06c-validation-predictions-v1", "target_included": True, "partition_scope": ["validation"], "records": [record for variant in validation_predictions.values() for record in variant]})

    with (OUT / "leaderboard.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(leaderboard_rows[0]))
        writer.writeheader()
        writer.writerows(leaderboard_rows)
    shutil.copyfile(OUT / "leaderboard.csv", OUT / "validation_leaderboard.csv")
    write_json(OUT / "paired_cluster_bootstrap.json", {"schema_version": "luna-06c-paired-cluster-bootstrap-v1", "comparisons": bootstrap})
    write_json(OUT / "validation_slices.json", {"schema_version": "luna-06c-validation-slices-v1", "partition": "validation", "slices": validation_slices})
    write_json(OUT / "adoption_decisions.json", {"schema_version": "luna-06c-adoption-decisions-v1", "official_model_changed": False, "decisions": adoption_decisions})
    write_json(OUT / "rejected_deferred_features.json", {
        "schema_version": "luna-06c-rejected-deferred-v1",
        "items": [
            {"feature_or_block": "U0_PROJECT_GEO_FALLBACK08", "status": "deferred", "reason": "08 handoff/manifest was not available in pinned consumer handoff; no fallback variant run"},
            {"feature_or_block": "semantics_03c_new_fields", "status": "deferred", "reason": "03c hold/gate policy; frozen F2 fields preserved, no new semantics enabled"},
            {"feature_or_block": "project_scale_year_floors", "status": "deferred", "reason": "explicit hold in task contract"},
            {"feature_or_block": "transforms_context06b_expansion", "status": "deferred", "reason": "06b transform/context did not establish a clear gain; not mixed into full-F2 anchor"},
            {"feature_or_block": "native_nan_M1_M2", "status": "deferred_after_anchor", "reason": "separate missing-strategy experiment; not mixed with feature increments in this first anchor+add-one delivery"},
        ],
    })
    write_json(OUT / "baseline_reproduction.json", {
        "schema_version": "luna-06c-baseline-reproduction-v1",
        "anchor": {"feature_set": F2_FEATURE_SET, "model_family": "lightgbm_log", "config": ANCHOR_CONFIG, "reference_smoothing_strength": 0.0, "fit_rows": len(train_rows), "validation_rows": len(validation_rows)},
        "locked_target_metrics": original_expected,
        "observed_validation_metrics": anchor_validation_metrics,
        "metric_parity": anchor_parity_result,
        "prediction_parity": {"status": "unavailable_no_original_validation_predictions_artifact", "original_validation_prediction_path": None},
        "tolerance_chosen_before_run": ANCHOR_TOLERANCE,
        "baseline_reference": {"leaderboard_sha256": EXPECTED_HASHES["baseline_leaderboard"], "manifest_sha256": EXPECTED_HASHES["baseline_manifest"], "overall_winner": baseline_leaderboard["overall_winner"]},
    })
    write_json(OUT / "checks.json", {
        "schema_version": "luna-06c-checks-v1",
        "hash_checks": hash_checks,
        "input_export_checks": export_checks,
        "join_audit": join_audit,
        "split_audit": split_audit,
        "fold_hash": EXPECTED_HASHES["fold_manifest"],
        "same_ids_as_fold_manifest": True,
        "test_target_read_for_selection": False,
        "test_target_used_for_metrics": False,
        "query_cluster_overlap_in_validation": split_audit["train_validation_cluster_overlap"],
        "locked_code_fingerprint": fingerprints,
    })
    write_json(OUT / "limitations.json", {
        "schema_version": "luna-06c-limitations-v1",
        "items": [
            "The existing test partition was exposed historically and is intentionally excluded from this run.",
            "The full-F2 anchor reproduces validation metrics but original validation prediction rows were not available for prediction-level parity.",
            "Admin fields are proposed candidate mappings, not approved historical recoding and not coordinate evidence.",
            "GEO19 availability is not proof of accuracy; current OSM data does not prove historical operational opening.",
            "No official model adoption, shared pipeline change, or deployment was performed.",
        ],
    })
    write_json(OUT / "changes.json", {
        "schema_version": "luna-06c-changes-v1",
        "scope": "new candidate research artifacts only",
        "added_files": [
            "src/avm/modeling/luna_06c_full_f2_upgrade.py",
            "scripts/run_luna_06c_full_f2_upgrade.py",
        ],
        "generated_outputs": "new run directory under reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade",
        "locked_or_shared_files_modified": False,
        "official_model_changed": False,
        "test_target_used": False,
        "notes": [
            "U0 reproduces the original full-F2-GEO-location-poi validation anchor exactly.",
            "U0_GEO19 reads the 19 additional fields from the pinned GEO modeling dataset, while U0 preserves the locked 15-field overlay semantics.",
            "U0_ADMIN uses only evidence-backed candidate rows and preserves proposed approval status.",
        ],
    })

    summary = {
        "schema_version": "luna-06c-summary-v1",
        "task_id": "06c_full_F2_upgrade",
        "run_id": RUN_ID,
        "status": "completed_anchor_and_two_add_one_blocks",
        "output_dir": str(OUT.relative_to(ROOT)),
        "observations": {"analysis_rows": len(rows), "train": len(train_rows), "validation": len(validation_rows), "clusters_train": split_audit["train_clusters"]},
        "anchor_metric_parity": anchor_parity_result,
        "leaderboard": leaderboard_rows,
        "adoption_decisions": adoption_decisions,
        "project_geo08": "deferred_missing_pinned_handoff",
        "official_model_changed": False,
        "test_target_used": False,
    }
    write_json(OUT / "summary.json", summary)

    manifest_files = {}
    for path in sorted(OUT.iterdir()):
        if path.name == "manifest.json":
            continue
        manifest_files[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {
        "schema_version": "luna-06c-full-f2-upgrade-manifest-v1",
        "task_id": "06c_full_F2_upgrade",
        "run_id": RUN_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "status": "candidate_research_only",
        "input_hashes": hash_checks,
        "fold_manifest_sha256": EXPECTED_HASHES["fold_manifest"],
        "research_notes_sha256": EXPECTED_HASHES["research_notes"],
        "code_fingerprint": fingerprints,
        "outputs": manifest_files,
        "provenance": {"f2_upgrade_handoff_sha256": EXPECTED_HASHES["f2_handoff"], "consumer_handoff_after_05b_sha256": EXPECTED_HASHES["consumer_handoff"], "research_scope": research_notes.get("scope")},
    }
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(OUT), "anchor": anchor_parity_result, "leaderboard": leaderboard_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
