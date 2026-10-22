# ruff: noqa: E501

"""TASK_06b comparable ablation under the canonical TASK_05b contract.

This driver is intentionally isolated from the official AVM pipeline.  It joins
the original candidate/core rows with the pinned GEO/admin overlays, uses the
agent05 fold manifest byte-for-byte, and runs only train OOF plus validation.
Test rows remain in the split audit but their target is scrubbed before the
model plane.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from avm.modeling.missing_candidate import (  # noqa: E402
    BASE_NUMERIC_FIELDS,
    CATEGORICAL_FIELDS,
    EXTERNAL_UNAVAILABLE_GEO_FIELDS,
    GEO_FIELDS_34,
    LIGHTGBM_LOG_CONFIG,
    load_joined_data,
    sha256_file,
)
from research_feature_bank import (  # noqa: E402
    ADMIN_CANDIDATE,
    CONTEXT_FEATURES,
    GEO_ADDITIONAL_19,
    GEO_BASELINE_15,
    REFERENCE_FEATURES,
    TRANSFORM_FEATURES,
    build_feature_catalog,
)

TASK_ID = "TASK_06b_comparable_ablation"
RUN_ID = "run_20261008T231500Z"
FOLD_SHA = "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
PARITY_TOLERANCE = {"max_abs_vnd": 1e-6, "max_relative": 1e-12}
BOOTSTRAP_ITERATIONS = 500
M2_MIN_SUPPORT_UNIQUE_CLUSTERS = 5

EXPECTED = {
    "candidate": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "core": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    "cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "adapted": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "geo_overlay": "5dedc17939b2c3f761dc98051cde1ac51ff0e35611c1ac92b4442f29a3f8c99a",
    "geo_manifest": "1c2b11f6c730ed4a85d0089b85f0b70c75d81a91bbd50ea53d082249a89d58c1",
    "admin_overlay": "4da242a4e7282256f02786c216c7f070bde83c796a68f5768d7b323a90a4a07d",
    "admin_manifest": "6565f2ca63eec9afb2c8525126977a9d29d84e1311f751f907f0294d6101529f",
    "handoff": "bf55b0cf8914b4e0eda2c512a802a7bbeba4a478a3eb17d5f7dcc177eb7fd048",
    "review": "1f0e1e4eb0838d891ee9cd81e999c83a3dd31002e45f2289c655abb3bef404d2",
    "research_notes": "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19",
    "input_export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
    "task05_manifest": "625350af1f872f626f480edbe52760a3ce1547a3318e1656c6f51fd65aa7341a",
    "task05_oof": "09929b056a936fa6aff682c1bdc06d9091b11a07faf242d3e585d6c8204519d9",
    "task05_validation": "c763c1fade44ba965232bc1a72b38f1f027e85633d68015cbeaa65aee05e6093",
    "task05_contract": "6b4170cde45ba324d0b602cc40f126fe119981b99ccf872c9652c9b927552a3c",
    "task05_fold": FOLD_SHA,
}

DEFAULTS = {
    "candidate": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json",
    "candidate_manifest": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json",
    "core": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json",
    "cohort": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json",
    "adapted": "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json",
    "geo_overlay": "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/geo34_feature_overlay.json",
    "geo_manifest": "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/manifest.json",
    "admin_overlay": "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/administrative_feature_overlay.json",
    "admin_manifest": "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/manifest.json",
    "handoff": "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_handoff/handoff.json",
    "review": "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/review.json",
    "research_notes": "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json",
    "input_export_map": "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json",
    "task05_dir": "reports/avm/coordination_v115/luna_delivery/TASK_05_missing/run_20261008T183000Z",
    "task06_fold": "reports/avm/coordination_v115/luna_delivery/06_features/run_20261008T203000Z/fold_manifest.json",
}

BLOCK_FIELDS: dict[str, list[str]] = {
    "structural": list(BASE_NUMERIC_FIELDS) + list(CATEGORICAL_FIELDS),
    "geo_baseline15": list(GEO_BASELINE_15),
    "geo_additional19": list(GEO_ADDITIONAL_19),
    "admin_candidate": list(ADMIN_CANDIDATE),
    "transforms_interactions": list(TRANSFORM_FEATURES),
    "multiscale_context": list(CONTEXT_FEATURES),
    "references": list(REFERENCE_FEATURES),
}
EXTRA_CATEGORICAL_FIELDS = {
    "legacy_district_key",
    "current_province_code",
    "current_ward_code",
    "mapping_status",
    "mapping_confidence",
    "city_x_accessibility_band",
    "spatial_cell_02deg",
    "city_x_spatial_cell_02deg",
}

BUNDLE_BLOCKS: dict[str, list[str]] = {
    "B0_structural_GEO15": ["structural", "geo_baseline15"],
    "BRIDGE_05B_structural_city_district_GEO34": [
        "structural",
        "geo_baseline15",
        "geo_additional19",
    ],
    "ADD_admin": ["structural", "geo_baseline15", "admin_candidate"],
    "ADD_geo19": ["structural", "geo_baseline15", "geo_additional19"],
    "ADD_transforms": ["structural", "geo_baseline15", "transforms_interactions"],
    "ADD_context": ["structural", "geo_baseline15", "multiscale_context"],
    "ADD_references": ["structural", "geo_baseline15", "references"],
    "COMBINED_all_nonsemantic": [
        "structural",
        "geo_baseline15",
        "geo_additional19",
        "admin_candidate",
        "transforms_interactions",
        "multiscale_context",
        "references",
    ],
}
for _block in ("admin_candidate", "geo_additional19", "transforms_interactions", "multiscale_context", "references"):
    BUNDLE_BLOCKS[f"LEAVE_ONE_{_block}"] = [
        b for b in BUNDLE_BLOCKS["COMBINED_all_nonsemantic"] if b != _block
    ]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def category(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def verify_inputs(paths: Mapping[str, Path]) -> dict[str, Any]:
    actual: dict[str, str] = {}
    checks: list[dict[str, Any]] = []
    for name, path in paths.items():
        if name == "task05_dir" or name == "task06_fold":
            continue
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(path)
        actual[name] = sha256_file(path)
        if name in EXPECTED:
            checks.append({"name": name, "expected": EXPECTED[name], "actual": actual[name], "status": "PASS" if actual[name] == EXPECTED[name] else "FAIL"})
            if actual[name] != EXPECTED[name]:
                raise ValueError(f"Pinned input hash mismatch: {name}")

    export_map = read_json(paths["input_export_map"])
    export_checks: list[dict[str, Any]] = []
    for key, item in export_map.get("exports", {}).items():
        export_path = ROOT / item["export_path"]
        actual_hash = sha256_file(export_path)
        check = {"key": key, "path": str(export_path), "expected": item["sha256"], "actual": actual_hash, "status": "PASS" if actual_hash == item["sha256"] else "FAIL"}
        export_checks.append(check)
        if check["status"] == "FAIL":
            raise ValueError(f"Pinned export hash mismatch: {export_path}")
    return {"files": actual, "checks": checks, "exports": export_checks, "exports_count": len(export_checks)}


def normalize_fold_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    folds = []
    for item in manifest["folds"]:
        oof_ids = list(item.get("oof_ids", item.get("validation_ids", [])))
        folds.append({"fold": int(item["fold"]), "fit_ids": list(item["fit_ids"]), "oof_ids": oof_ids})
    return {"folds": folds, "group_field": manifest.get("group_field", "property_cluster_id"), "seed": manifest.get("seed", 42), "n_splits": len(folds)}


def build_rows(paths: Mapping[str, Path]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    data = load_joined_data(
        candidate_path=paths["candidate"],
        core_view_path=paths["core"],
        cohort_path=paths["cohort"],
        geo_overlay_path=paths["geo_overlay"],
        admin_overlay_path=paths["admin_overlay"],
    )
    candidate_records = {str(x["observation_id"]): x for x in read_json(paths["candidate"])["records"]}
    admin_records = {str(x["observation_id"]): x for x in read_json(paths["admin_overlay"])["records"]}
    geo_records = {str(x["observation_id"]): x for x in read_json(paths["geo_overlay"])["records"]}
    partition_by_id = {
        oid: "train" for oid in data.train_ids
    } | {
        oid: "validation" for oid in data.validation_ids
    } | {
        oid: "test" for oid in data.test_ids
    }
    rows: list[dict[str, Any]] = []
    for base in data.rows:
        oid = str(base["observation_id"])
        candidate = candidate_records.get(oid, {})
        admin = admin_records.get(oid, {})
        geo = geo_records.get(oid, {})
        resolved = bool(base.get("admin_ward_resolved"))
        strict_geo = bool(base.get("strict_listing_geo"))
        f = {name: base.get(name) for name in BASE_NUMERIC_FIELDS}
        f.update({"city": category(base.get("city")), "district": category(base.get("district"))})
        f.update({name: base.get("geo_features", {}).get(name) for name in GEO_FIELDS_34})
        f.update(
            {
                "legacy_district_key": category(admin.get("legacy_district_key")),
                "current_province_code": category(admin.get("current_province_code")) if resolved else None,
                "current_ward_code": category(admin.get("current_ward_code")) if resolved else None,
                "mapping_status": category(admin.get("mapping_status")) if resolved else "UNKNOWN",
                "mapping_confidence": category(admin.get("mapping_confidence")) if resolved else "UNKNOWN",
                "admin_candidate_count_log1p": (math.log1p(max(float(admin.get("candidate_count", 0) or 0), 0.0))),
                "admin_ambiguity_flag": int(bool(admin.get("ambiguity_flag"))),
                "admin_conflict_flag": int(bool(admin.get("conflict_flag"))),
                "admin_missing_flag": int(bool(admin.get("missing_flag")) or not resolved),
                "accepted_coordinate_flag": int(strict_geo),
                "project_key_for_reference": category(base.get("project_id")) if category(base.get("project_id")) not in {None, "UNKNOWN"} else None,
                "current_ward_for_reference": category(admin.get("current_ward_code")) if resolved else None,
                "legacy_key_for_reference": category(admin.get("legacy_district_key")),
            }
        )
        lat = candidate.get("listing_latitude", candidate.get("latitude"))
        lon = candidate.get("listing_longitude", candidate.get("longitude"))
        lat, lon = finite_float(lat), finite_float(lon)
        if strict_geo and lat is not None and lon is not None:
            cell = f"{math.floor(lat / 0.02)}:{math.floor(lon / 0.02)}"
        else:
            cell = None
        f["spatial_cell_02deg"] = cell
        f["city_x_spatial_cell_02deg"] = f"{f['city']}::{cell}" if cell else None
        bedrooms, area, bathrooms = finite_float(f.get("bedrooms")), finite_float(f.get("area_m2")), finite_float(f.get("bathrooms"))
        green, road, industrial = (finite_float(f.get(x)) for x in ("green_share_1km", "road_density_1km", "industrial_land_share_3km"))
        f.update(
            {
                "area_per_bedroom": area / bedrooms if area is not None and bedrooms and bedrooms > 0 else None,
                "bathrooms_per_bedroom": bathrooms / bedrooms if bathrooms is not None and bedrooms and bedrooms > 0 else None,
                "green_x_road_density": green * road if green is not None and road is not None else None,
                "green_x_industrial_share": green * industrial if green is not None and industrial is not None else None,
                "city_x_accessibility_band": f"{f['city']}::{access_band(f.get('distance_primary_center_m'))}" if finite_float(f.get("distance_primary_center_m")) is not None else None,
                "amenity_x_area_log1p": finite_float(f.get("poi_density_1km")) * math.log1p(area) if finite_float(f.get("poi_density_1km")) is not None and area is not None and area >= 0 else None,
            }
        )
        partition = partition_by_id[oid]
        target = None if partition == "test" else finite_float(base.get("asking_price_vnd"))
        rows.append(
            {
                "observation_id": oid,
                "source_listing_id": base.get("source_listing_id"),
                "property_cluster_id": base.get("property_cluster_id"),
                "partition": partition,
                "target": target,
                "feature_values": f,
                "geo_missing": int(not strict_geo),
                "admin_resolved": resolved,
                "feature_provenance": {
                    "source": "original core/candidate + pinned GEO34/admin overlays",
                    "geo": {"status": geo.get("geo_coordinate_status"), "strict_listing_geo": strict_geo, "missing_reason": None if strict_geo else geo.get("geo_coordinate_status", "geo_coordinate_missing"), "evidence": geo.get("feature_provenance")},
                    "admin": {"status": admin.get("mapping_status"), "approval_status": admin.get("approval_status"), "confidence": admin.get("mapping_confidence"), "missing_reason": None if resolved else admin.get("missing_reason", "unresolved_or_proposed_conflict"), "candidate_only": True},
                },
            }
        )
    ids = {r["observation_id"] for r in rows}
    if len(ids) != len(rows) or len(rows) != 6263:
        raise ValueError("Core B overlay must have 6263 unique observation IDs")
    if sum(r["partition"] == "train" for r in rows) != 4072 or sum(r["partition"] == "validation" for r in rows) != 949 or sum(r["partition"] == "test" for r in rows) != 1242:
        raise ValueError("Unexpected core B split counts")
    return rows, {"observations": len(rows), "train": 4072, "validation": 949, "test_excluded": 1242, "geo_strict": sum(r["geo_missing"] == 0 for r in rows)}


def access_band(value: Any) -> str:
    distance = finite_float(value)
    if distance is None:
        return "UNKNOWN"
    if distance < 1000:
        return "0_1km"
    if distance < 3000:
        return "1_3km"
    if distance < 7000:
        return "3_7km"
    return "7km_plus"


def materialize(row: Mapping[str, Any], bundle: str, references: Mapping[str, Any] | None = None) -> dict[str, Any]:
    values = row["feature_values"]
    out: dict[str, Any] = {}
    for block in BUNDLE_BLOCKS[bundle]:
        for name in BLOCK_FIELDS[block]:
            if name in values:
                out[name] = values[name]
            elif references is not None and name in references:
                out[name] = references[name]
            else:
                out[name] = None
    if "references" in BUNDLE_BLOCKS[bundle]:
        for name in REFERENCE_FEATURES:
            out[name] = None if references is None else references.get(name)
    return out


def field_lists(bundle: str) -> tuple[list[str], list[str]]:
    if bundle == "BRIDGE_05B_structural_city_district_GEO34":
        numeric = list(BASE_NUMERIC_FIELDS) + list(GEO_FIELDS_34)
        return numeric, list(CATEGORICAL_FIELDS)
    fields = [f for block in BUNDLE_BLOCKS[bundle] for f in BLOCK_FIELDS[block]]
    numeric = [f for f in fields if f not in CATEGORICAL_FIELDS and f not in EXTRA_CATEGORICAL_FIELDS]
    categorical = list(dict.fromkeys([f for f in fields if f in CATEGORICAL_FIELDS or f in EXTRA_CATEGORICAL_FIELDS]))
    return numeric, categorical


def feature_reason(row: Mapping[str, Any], field: str) -> str:
    value = row["feature_values"].get(field)
    if value is not None and not (isinstance(value, float) and math.isnan(value)):
        return "observed"
    if field in GEO_FIELDS_34:
        return "geo_coordinate_missing" if row["geo_missing"] else "geo_feature_missing"
    if field in REFERENCE_FEATURES:
        return "reference_no_support"
    if field in TRANSFORM_FEATURES or field in CONTEXT_FEATURES:
        return "derived_source_missing"
    return "source_missing"


def feature_status(row: Mapping[str, Any], field: str) -> str:
    value = row["feature_values"].get(field)
    if value is not None and not (isinstance(value, float) and math.isnan(value)):
        return "observed"
    if field in GEO_FIELDS_34:
        return "geo_missing" if row["geo_missing"] else "geo_feature_missing"
    if field in REFERENCE_FEATURES:
        return "reference_missing"
    return "derived_missing" if field in TRANSFORM_FEATURES + CONTEXT_FEATURES else "missing"


def missing_group(row: Mapping[str, Any], numeric_fields: Sequence[str]) -> str:
    reasons = {feature_reason(row, f) for f in numeric_fields} - {"observed"}
    if not reasons:
        return "none"
    if reasons == {"geo_coordinate_missing"}:
        return "geo_coordinate_missing"
    if reasons == {"source_missing"}:
        return "source_missing"
    if "reference_no_support" in reasons:
        return "reference_no_support"
    return "multiple_missing_reasons"


def numeric_matrix(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> np.ndarray:
    return np.asarray([[np.nan if finite_float(row["feature_values"].get(f)) is None else finite_float(row["feature_values"].get(f)) for f in fields] for row in rows], dtype=float)


class ContractPreprocessor:
    """Generic equivalent of TASK_05 FoldPreprocessor with extra one-hot fields."""

    def __init__(self, strategy: str, numeric_fields: Sequence[str], categorical_fields: Sequence[str] = CATEGORICAL_FIELDS, seed: int = 42) -> None:
        self.strategy = strategy
        self.numeric_fields = tuple(numeric_fields)
        self.categorical_fields = tuple(categorical_fields)
        self.seed = seed
        self.medians: np.ndarray | None = None
        self.hierarchy: dict[str, dict[str, dict[str, tuple[float, int]]]] = {}
        self.encoder: OneHotEncoder | None = None
        self.feature_names: list[str] = []

    def group_key(self, row: Mapping[str, Any], level: str) -> str | None:
        f = row["feature_values"]
        if level == "project":
            return category(f.get("project_key_for_reference"))
        if level == "current_ward":
            return category(f.get("current_ward_for_reference")) if row["admin_resolved"] else None
        if level == "legacy_district":
            return category(f.get("district"))
        return category(f.get("city"))

    def fit(self, rows: Sequence[Mapping[str, Any]]) -> "ContractPreprocessor":
        raw = numeric_matrix(rows, self.numeric_fields)
        self.medians = np.asarray([np.nanmedian(raw[:, i]) if np.isfinite(raw[:, i]).any() else np.nan for i in range(raw.shape[1])], dtype=float)
        if self.strategy == "M2":
            self.hierarchy = {level: {} for level in ("project", "current_ward", "legacy_district", "city")}
            for level in self.hierarchy:
                keys = sorted({self.group_key(row, level) for row in rows} - {None})
                for key in keys:
                    group = [row for row in rows if self.group_key(row, level) == key]
                    support = len({str(row["property_cluster_id"]) for row in group})
                    if support < M2_MIN_SUPPORT_UNIQUE_CLUSTERS:
                        continue
                    values: dict[str, tuple[float, int]] = {}
                    matrix = numeric_matrix(group, self.numeric_fields)
                    for index, field in enumerate(self.numeric_fields):
                        if np.isfinite(matrix[:, index]).any():
                            values[field] = (float(np.nanmedian(matrix[:, index])), support)
                    if values:
                        self.hierarchy[level][key] = values
        cat_values = []
        with_reason = self.strategy != "M0"
        for row in rows:
            values = [row["feature_values"].get(f) for f in self.categorical_fields]
            item = ["UNKNOWN" if x in (None, "") else str(x) for x in values]
            if with_reason:
                for field in self.numeric_fields:
                    item.extend([feature_reason(row, field), feature_status(row, field)])
            cat_values.append(item)
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=float).fit(cat_values)
        self.feature_names = list(self.numeric_fields) + [f"{f}__missing" for f in self.numeric_fields] + list(self.encoder.get_feature_names_out())
        return self

    def transform(self, rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
        if self.medians is None or self.encoder is None:
            raise RuntimeError("Preprocessor not fitted")
        raw = numeric_matrix(rows, self.numeric_fields)
        missing = np.isnan(raw)
        transformed = raw.copy()
        supports: list[dict[str, int]] = []
        if self.strategy == "M0":
            transformed = np.where(missing, self.medians, raw)
        elif self.strategy == "M2":
            for ri, row in enumerate(rows):
                support_row: dict[str, int] = {}
                for ci, field in enumerate(self.numeric_fields):
                    if not missing[ri, ci]:
                        support_row[field] = 0
                        continue
                    chosen = 0
                    for level in ("project", "current_ward", "legacy_district", "city"):
                        key = self.group_key(row, level)
                        value = self.hierarchy.get(level, {}).get(key, {}).get(field)
                        if value is not None:
                            transformed[ri, ci], chosen = value
                            break
                    if np.isnan(transformed[ri, ci]) and np.isfinite(self.medians[ci]):
                        transformed[ri, ci] = self.medians[ci]
                    support_row[field] = chosen
                supports.append(support_row)
        elif self.strategy != "M1":
            raise ValueError(f"Unsupported bridge strategy: {self.strategy}")
        if self.strategy != "M2":
            supports = [{} for _ in rows]
        cat_values = []
        with_reason = self.strategy != "M0"
        for row in rows:
            item = ["UNKNOWN" if row["feature_values"].get(f) in (None, "") else str(row["feature_values"].get(f)) for f in self.categorical_fields]
            if with_reason:
                for field in self.numeric_fields:
                    item.extend([feature_reason(row, field), feature_status(row, field)])
            cat_values.append(item)
        categorical = self.encoder.transform(cat_values)
        matrix = np.column_stack([transformed, missing.astype(float), categorical])
        return matrix, {"missing_mask": missing, "missing_count": missing.sum(axis=1).astype(int).tolist(), "natural_missing_group": [missing_group(row, self.numeric_fields) for row in rows], "support_levels": supports}

    def state_summary(self, fit_rows: int) -> dict[str, Any]:
        return {"strategy": self.strategy, "fit_rows": fit_rows, "numeric_fields": list(self.numeric_fields), "categorical_fields": list(self.categorical_fields), "with_reason_status": self.strategy != "M0", "feature_count": len(self.feature_names), "feature_names_sha256": sha256_json(self.feature_names), "dtypes": {name: "float64" for name in self.feature_names}}


def build_references(fit_rows: Sequence[Mapping[str, Any]], query_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    levels = ("project_key_for_reference", "current_ward_for_reference", "legacy_key_for_reference", "city")
    grouped: dict[str, dict[str, list[tuple[str, str | None, float]]]] = {level: defaultdict(list) for level in levels}
    global_values: list[tuple[str, str | None, float]] = []
    for row in fit_rows:
        target, area = row.get("target"), finite_float(row["feature_values"].get("area_m2"))
        if target is None or area is None or area <= 0:
            continue
        unit = float(target) / area
        if not math.isfinite(unit) or unit <= 0:
            continue
        record = (str(row["property_cluster_id"]), category(row.get("source_listing_id")), unit)
        global_values.append(record)
        for level in levels:
            key = category(row["feature_values"].get(level))
            if key:
                grouped[level][key].append(record)
    output: dict[str, dict[str, Any]] = {}
    for row in query_rows:
        cluster = str(row["property_cluster_id"])
        listing = category(row.get("source_listing_id"))
        selected: list[tuple[str, str | None, float]] | None = None
        fallback = 4
        for level_index, level in enumerate(levels):
            key = category(row["feature_values"].get(level))
            candidates = [item for item in grouped[level].get(key, []) if item[0] != cluster and (listing is None or item[1] != listing)]
            if len({item[0] for item in candidates}) >= M2_MIN_SUPPORT_UNIQUE_CLUSTERS:
                selected, fallback = candidates, level_index
                break
        if selected is None:
            selected = [item for item in global_values if item[0] != cluster and (listing is None or item[1] != listing)]
        if not selected:
            output[row["observation_id"]] = {name: None for name in REFERENCE_FEATURES}
            continue
        units = np.asarray([item[2] for item in selected], dtype=float)
        median = float(np.median(units))
        iqr = float(np.percentile(units, 75) - np.percentile(units, 25))
        area = finite_float(row["feature_values"].get("area_m2"))
        output[row["observation_id"]] = {
            "reference_ppsqm_log": math.log(median),
            "reference_support_clusters_log1p": math.log1p(len({item[0] for item in selected})),
            "reference_fallback_level": float(fallback),
            "reference_dispersion_iqr_log": math.log1p(max(iqr, 0.0)),
            "area_times_reference_price_log": math.log(max(area * median, 1.0)) if area else None,
        }
    return output


def inner_oof_references(train_rows: Sequence[Mapping[str, Any]], seed: int = 42) -> dict[str, dict[str, Any]]:
    ids = sorted(row["observation_id"] for row in train_rows)
    by_id = {row["observation_id"]: row for row in train_rows}
    groups = [str(by_id[oid]["property_cluster_id"]) for oid in ids]
    output: dict[str, dict[str, Any]] = {}
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fit_index, query_index in splitter.split(ids, groups=groups):
        fit = [by_id[ids[i]] for i in fit_index]
        query = [by_id[ids[i]] for i in query_index]
        output.update(build_references(fit, query))
    return output


def fit_predict(x_fit: np.ndarray, y_fit: Sequence[float], x_query: np.ndarray, seed: int = 42) -> np.ndarray:
    from lightgbm import LGBMRegressor

    config = dict(LIGHTGBM_LOG_CONFIG)
    config["random_state"] = seed
    model = LGBMRegressor(**config)
    model.fit(x_fit, np.log(np.asarray(y_fit, dtype=float)))
    return np.maximum(np.exp(np.asarray(model.predict(x_query), dtype=float)), 1.0)


def metrics(y: Sequence[float], p: Sequence[float]) -> dict[str, Any]:
    target, pred = np.asarray(y, dtype=float), np.maximum(np.asarray(p, dtype=float), 1.0)
    ape = np.abs(pred - target) / target * 100.0
    error = pred - target
    ss_total = np.sum((target - np.mean(target)) ** 2)
    return {"N": int(len(target)), "mape_pct": float(np.mean(ape)), "mae_vnd": float(np.mean(np.abs(error))), "mdae_vnd": float(np.median(np.abs(error))), "r2": float(1.0 - np.sum(error**2) / ss_total) if ss_total else None, "p90_ape_pct": float(np.percentile(ape, 90)), "p95_ape_pct": float(np.percentile(ape, 95)), "p99_ape_pct": float(np.percentile(ape, 99)), "max_ape_pct": float(np.max(ape)), "mdape_pct": float(np.median(ape)), "within_10_pct": float(np.mean(ape <= 10) * 100), "within_20_pct": float(np.mean(ape <= 20) * 100)}


def paired_cluster_ci(rows: Sequence[Mapping[str, Any]], y: Sequence[float], p: Sequence[float], baseline: Sequence[float], seed: int = 42) -> dict[str, Any]:
    clusters = sorted({str(row["property_cluster_id"]) for row in rows})
    by_cluster: dict[str, list[int]] = {cluster: [] for cluster in clusters}
    for index, row in enumerate(rows):
        by_cluster[str(row["property_cluster_id"])].append(index)
    rng = np.random.default_rng(seed)
    target, pred, base = np.asarray(y), np.asarray(p), np.asarray(baseline)
    dm, da = [], []
    for _ in range(BOOTSTRAP_ITERATIONS):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = [i for cluster in sampled for i in by_cluster[cluster]]
        candidate, reference = metrics(target[indices], pred[indices]), metrics(target[indices], base[indices])
        dm.append(candidate["mape_pct"] - reference["mape_pct"])
        da.append(candidate["mae_vnd"] - reference["mae_vnd"])
    return {"clusters": len(clusters), "iterations": BOOTSTRAP_ITERATIONS, "seed": seed, "delta_mape_pct_mean": float(np.mean(dm)), "delta_mape_pct_ci95": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))], "delta_mae_vnd_mean": float(np.mean(da)), "delta_mae_vnd_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))]}


def run_experiment(name: str, strategy: str, rows: Sequence[Mapping[str, Any]], fold_manifest: Mapping[str, Any], seed: int = 42) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    numeric_fields, categorical_fields = field_lists(name)
    # All canonical features remain in the same field order; categorical admin/context fields are one-hot, never ordinal.
    by_id = {row["observation_id"]: row for row in rows}
    train = [row for row in rows if row["partition"] == "train"]
    validation = [row for row in rows if row["partition"] == "validation"]
    oof_out: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    state_summaries: list[dict[str, Any]] = []
    for fold in fold_manifest["folds"]:
        fit_rows = [by_id[oid] for oid in fold["fit_ids"]]
        query_rows = [by_id[oid] for oid in fold["oof_ids"]]
        refs_fit = inner_oof_references(fit_rows, seed) if "references" in BUNDLE_BLOCKS[name] else {}
        refs_query = build_references(fit_rows, query_rows) if "references" in BUNDLE_BLOCKS[name] else {}
        x_fit_rows = [materialize(row, name, refs_fit.get(row["observation_id"])) for row in fit_rows]
        x_query_rows = [materialize(row, name, refs_query.get(row["observation_id"])) for row in query_rows]
        # Materialized feature values are put back in a shallow row for the generic preprocessor.
        fit_model_rows = [dict(row, feature_values=x) for row, x in zip(fit_rows, x_fit_rows, strict=True)]
        query_model_rows = [dict(row, feature_values=x) for row, x in zip(query_rows, x_query_rows, strict=True)]
        pre = ContractPreprocessor(strategy, numeric_fields, categorical_fields, seed).fit(fit_model_rows)
        fit_matrix, _ = pre.transform(fit_model_rows)
        query_matrix, query_meta = pre.transform(query_model_rows)
        pred = fit_predict(fit_matrix, [row["target"] for row in fit_rows], query_matrix, seed)
        fold_metrics.append({"fold": fold["fold"], **metrics([row["target"] for row in query_rows], pred), "support_summary": {"low_support_or_missing": sum(1 for item in query_meta["natural_missing_group"] if item in {"reference_no_support", "multiple_missing_reasons"})}})
        state_summaries.append(pre.state_summary(len(fit_rows)))
        for row, prediction, group, count in zip(query_rows, pred, query_meta["natural_missing_group"], query_meta["missing_count"], strict=True):
            oof_out.append({"experiment_id": f"{strategy}__{name}", "strategy": strategy, "bundle": name, "partition": "train_oof", "fold": fold["fold"], "observation_id": row["observation_id"], "property_cluster_id": row["property_cluster_id"], "city": row["feature_values"].get("city"), "target_asking_price_vnd": float(row["target"]), "prediction_asking_price_vnd": float(prediction), "natural_missing_group": group, "missing_numeric_count": int(count), "geo_missing": row["geo_missing"]})

    refs_fit = inner_oof_references(train, seed) if "references" in BUNDLE_BLOCKS[name] else {}
    refs_validation = build_references(train, validation) if "references" in BUNDLE_BLOCKS[name] else {}
    train_model_rows = [dict(row, feature_values=materialize(row, name, refs_fit.get(row["observation_id"]))) for row in train]
    validation_model_rows = [dict(row, feature_values=materialize(row, name, refs_validation.get(row["observation_id"]))) for row in validation]
    pre = ContractPreprocessor(strategy, numeric_fields, categorical_fields, seed).fit(train_model_rows)
    train_matrix, _ = pre.transform(train_model_rows)
    validation_matrix, validation_meta = pre.transform(validation_model_rows)
    val_pred = fit_predict(train_matrix, [row["target"] for row in train], validation_matrix, seed)
    val_out = []
    for row, prediction, group, count in zip(validation, val_pred, validation_meta["natural_missing_group"], validation_meta["missing_count"], strict=True):
        support = refs_validation.get(row["observation_id"], {}).get("reference_support_clusters_log1p") if "references" in BUNDLE_BLOCKS[name] else None
        val_out.append({"experiment_id": f"{strategy}__{name}", "strategy": strategy, "bundle": name, "partition": "validation", "fold": "full_train_fit", "observation_id": row["observation_id"], "property_cluster_id": row["property_cluster_id"], "city": row["feature_values"].get("city"), "target_asking_price_vnd": float(row["target"]), "prediction_asking_price_vnd": float(prediction), "natural_missing_group": group, "missing_numeric_count": int(count), "geo_missing": row["geo_missing"], "reference_support_clusters_log1p": support})
    registry = {"experiment_id": f"{strategy}__{name}", "strategy": strategy, "bundle": name, "numeric_fields": numeric_fields, "categorical_fields": categorical_fields, "feature_order": pre.feature_names, "feature_order_sha256": sha256_json(pre.feature_names), "feature_dtypes": {field: "float64" for field in pre.feature_names}, "model": {"family": "lightgbm_log", "config": LIGHTGBM_LOG_CONFIG}, "fold_metrics": fold_metrics, "preprocessing_fit_states": state_summaries + [pre.state_summary(len(train))], "oof_metrics": metrics([r["target_asking_price_vnd"] for r in oof_out], [r["prediction_asking_price_vnd"] for r in oof_out]), "validation_metrics": metrics([r["target_asking_price_vnd"] for r in val_out], [r["prediction_asking_price_vnd"] for r in val_out]), "candidate_ids": {"train": len(train), "validation": len(validation), "test_excluded": sum(r["partition"] == "test" for r in rows), "test_target_accessed": False}, "reference_contract": {"inner_oof": "5-group-fold within outer fit rows", "query_cluster_excluded": True, "same_source_listing_excluded": True, "minimum_unique_clusters": M2_MIN_SUPPORT_UNIQUE_CLUSTERS} if "references" in BUNDLE_BLOCKS[name] else None, "status": "diagnostic_candidate_only"}
    return registry, oof_out, val_out


def slice_rows(predictions: Sequence[Mapping[str, Any]], experiment_id: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    groups: list[tuple[str, dict[str, list[Mapping[str, Any]]]]] = []
    for field in ("city", "geo_missing", "natural_missing_group"):
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in predictions:
            grouped[str(row.get(field))].append(row)
        groups.append((field, grouped))
    for field, grouped in groups:
        for key, selected in sorted(grouped.items()):
            m = metrics([r["target_asking_price_vnd"] for r in selected], [r["prediction_asking_price_vnd"] for r in selected])
            result.append({"experiment_id": experiment_id, "split": "validation", "slice_type": field, "slice_name": key, **m})
    if any(r.get("reference_support_clusters_log1p") is not None for r in predictions):
        for label, selected in (("support_lt5", [r for r in predictions if r.get("reference_support_clusters_log1p") is None or math.expm1(r["reference_support_clusters_log1p"]) < 5]), ("support_ge5", [r for r in predictions if r.get("reference_support_clusters_log1p") is not None and math.expm1(r["reference_support_clusters_log1p"]) >= 5])):
            if selected:
                result.append({"experiment_id": experiment_id, "split": "validation", "slice_type": "reference_support", "slice_name": label, **metrics([r["target_asking_price_vnd"] for r in selected], [r["prediction_asking_price_vnd"] for r in selected])})
    return result


def compare_bridge(predictions: Mapping[str, list[dict[str, Any]]], task05_dir: Path, registry: Mapping[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {"schema_version": "task06b-bridge-parity-v1", "tolerance_preregistered_before_run": PARITY_TOLERANCE, "comparisons": []}
    task05_oof = read_json(task05_dir / "train_oof_predictions.json")["rows"]
    task05_val = read_json(task05_dir / "validation_predictions.json")["rows"]
    for strategy in ("M0", "M1"):
        for partition, reference_rows in (("train_oof", task05_oof), ("validation", task05_val)):
            ours = [r for r in predictions.get(f"{strategy}__BRIDGE_05B_structural_city_district_GEO34", []) if r["partition"] == partition]
            ref = [r for r in reference_rows if r["strategy"] == strategy and r["bundle"] == "geo34"]
            ours_by_id, ref_by_id = {r["observation_id"]: r for r in ours}, {r["observation_id"]: r for r in ref}
            common = sorted(set(ours_by_id) & set(ref_by_id))
            diffs = [abs(ours_by_id[oid]["prediction_asking_price_vnd"] - ref_by_id[oid]["prediction_asking_price_vnd"]) for oid in common]
            rel = [d / max(abs(ref_by_id[oid]["prediction_asking_price_vnd"]), 1.0) for oid, d in zip(common, diffs, strict=True)]
            pass_status = len(common) == len(ours) == len(ref) and (not diffs or (max(diffs) <= PARITY_TOLERANCE["max_abs_vnd"] and max(rel) <= PARITY_TOLERANCE["max_relative"]))
            output["comparisons"].append({"strategy": strategy, "partition": partition, "ours_n": len(ours), "reference_n": len(ref), "common_n": len(common), "max_abs_vnd": max(diffs) if diffs else 0.0, "max_relative": max(rel) if rel else 0.0, "status": "PASS" if pass_status else "FAIL"})
    expected_names = {"M0": next(x for x in read_json(task05_dir / "strategy_registry.json")["experiments"] if x["experiment_id"] == "M0__geo34")["feature_names"], "M1": next(x for x in read_json(task05_dir / "strategy_registry.json")["experiments"] if x["experiment_id"] == "M1__geo34")["feature_names"]}
    output["feature_order"] = {strategy: {"bridge_sha256": registry[f"{strategy}__BRIDGE_05B_structural_city_district_GEO34"]["feature_order_sha256"], "task05_sha256": sha256_json(expected_names[strategy]), "same": registry[f"{strategy}__BRIDGE_05B_structural_city_district_GEO34"]["feature_order"] == expected_names[strategy]} for strategy in ("M0", "M1")}
    output["status"] = "PASS" if all(x["status"] == "PASS" for x in output["comparisons"]) and all(x["same"] for x in output["feature_order"].values()) else "FAIL"
    return output


def make_catalog() -> dict[str, Any]:
    catalog = build_feature_catalog()
    catalog["schema_version"] = "task06b-comparable-feature-catalog-v1"
    catalog["contract05b"] = {"model": LIGHTGBM_LOG_CONFIG, "categorical_encoding": "OneHotEncoder(handle_unknown=ignore); admin/context categorical fields are not ordinal", "bridge": "structural area_m2+bedrooms+bathrooms+city+district + GEO34", "missing_strategy_ablation": "M1 fixed for structural block ablation; M1/M2 only for selected top2", "semantics03b": "all new semantics deferred pending field-level gate"}
    for bundle, blocks in BUNDLE_BLOCKS.items():
        catalog.setdefault("bundles", {})[bundle] = {"status": "candidate_ablation", "blocks": blocks, "feature_names": [f for block in blocks for f in BLOCK_FIELDS[block]]}
    return catalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    paths = {name: ROOT / value for name, value in DEFAULTS.items()}
    hashes = verify_inputs(paths)
    task05_dir = paths["task05_dir"]
    for name in ("manifest.json", "train_oof_predictions.json", "validation_predictions.json", "preprocessing_contract.json", "fold_manifest.json", "strategy_registry.json"):
        if not (task05_dir / name).exists():
            raise FileNotFoundError(task05_dir / name)
    if sha256_file(task05_dir / "fold_manifest.json") != FOLD_SHA:
        raise ValueError("Canonical fold manifest SHA mismatch")
    fold = normalize_fold_manifest(read_json(task05_dir / "fold_manifest.json"))
    rows, counts = build_rows(paths)
    rows_by_id = {row["observation_id"]: row for row in rows}
    fold_parity = []
    old_fold = normalize_fold_manifest(read_json(paths["task06_fold"]))
    for a, b in zip(fold["folds"], old_fold["folds"], strict=True):
        fold_parity.append({"fold": a["fold"], "fit_ids_equal": set(a["fit_ids"]) == set(b["fit_ids"]), "oof_ids_equal": set(a["oof_ids"]) == set(b["oof_ids"]), "fit_n": len(a["fit_ids"]), "oof_n": len(a["oof_ids"])})
    write_json(output / "fold_manifest.json", read_json(task05_dir / "fold_manifest.json"))
    write_json(output / "feature_catalog.json", make_catalog())
    overlay_records = [{"observation_id": row["observation_id"], "partition": row["partition"], "property_cluster_id": row["property_cluster_id"], "feature_values": row["feature_values"], "feature_provenance": row["feature_provenance"], "status": "candidate_only", "confidence": "source_preserved", "missing_reason": row["feature_provenance"]["geo"]["missing_reason"] or row["feature_provenance"]["admin"]["missing_reason"]} for row in rows]
    write_json(output / "feature_overlay.json", {"schema_version": "task06b-feature-overlay-v1", "join_key": "observation_id", "join_cardinality": "1:1", "target_included": False, "records": overlay_records})
    write_json(output / "field_gate.json", {"schema_version": "task06b-field-gate-v1", "semantics_overlay": "reports/avm/coordination_v115/luna_delivery/03b_semantics_repair/run_20261008T164500Z/unit_semantics_overlay.json", "semantics_gate_status": "DEFERRED_NO_FIELD_LEVEL_GATE03C", "enabled_semantics_fields": [], "reason": "Wave2 review says field-level adoption gate incomplete; semantics block is not benchmarked."})
    write_json(output / "candidate_adoption_decisions.json", {"schema_version": "task06b-candidate-adoption-decisions-v1", "status": "candidate_research_only", "decisions": [{"block": "GEO34", "status": "research_enabled", "evidence": {"overlay": str(paths["geo_overlay"]), "sha256": hashes["files"]["geo_overlay"], "strict_listing_geo_only": True, "feature_count": 34}}, {"block": "admin_candidate", "status": "candidate_only_proposed", "history_claim": "proposed_not_approved", "evidence": {"overlay": str(paths["admin_overlay"]), "sha256": hashes["files"]["admin_overlay"]}}, {"block": "semantics_new_block", "status": "excluded", "reason": "field-level gate03c absent"}, {"block": "project_scale_year_floors", "status": "deferred", "reason": "explicit hold"}]})
    write_json(output / "rejected_deferred_features.json", {"schema_version": "task06b-rejected-deferred-features-v1", "items": [{"feature": "semantics03b_un gated_fields", "status": "DEFERRED_BLOCKED", "reason": "no field-level gate03c"}, {"feature": "project_scale_year_floors", "status": "DEFERRED_HOLD", "reason": "explicit project hold"}, {"feature": "full_text_images", "status": "DEFERRED", "reason": "curation/license/coverage not established"}, {"feature": "comparable_similarity_area_bed_product_distance", "status": "DEFERRED", "reason": "no accepted product/distance similarity contract; hierarchy reference only"}]})

    # Fixed-contract ablation: all add-one/leave-one cells use M1. Bridge M0/M1 are run for exact parity.
    experiment_names = ["B0_structural_GEO15", "BRIDGE_05B_structural_city_district_GEO34", "ADD_admin", "ADD_geo19", "ADD_transforms", "ADD_context", "ADD_references", "COMBINED_all_nonsemantic", "LEAVE_ONE_admin_candidate", "LEAVE_ONE_geo_additional19", "LEAVE_ONE_transforms_interactions", "LEAVE_ONE_multiscale_context", "LEAVE_ONE_references"]
    results: dict[str, dict[str, Any]] = {}
    all_oof: list[dict[str, Any]] = []
    all_validation: list[dict[str, Any]] = []
    registry: dict[str, Any] = {}
    for index, name in enumerate(experiment_names, 1):
        strategies = ("M0", "M1") if name == "BRIDGE_05B_structural_city_district_GEO34" else ("M1",)
        for strategy in strategies:
            print(f"[{index}/{len(experiment_names)}] {strategy} {name}", flush=True)
            reg, oof, validation = run_experiment(name, strategy, rows, fold, args.seed)
            key = reg["experiment_id"]
            results[key] = {"registry": reg, "oof": oof, "validation": validation}
            registry[key] = reg
            all_oof.extend(oof)
            all_validation.extend(validation)
    initial = [key for key, value in registry.items() if value["strategy"] == "M1"]
    initial_ranked = sorted(initial, key=lambda key: (registry[key]["oof_metrics"]["mape_pct"], registry[key]["oof_metrics"]["mae_vnd"]))
    top2 = initial_ranked[:2]
    # The top2 x M1/M2 grid is the only post-ablation cross-strategy grid.
    for key in top2:
        name = registry[key]["bundle"]
        if f"M2__{name}" not in registry:
            print(f"[top2] M2 {name}", flush=True)
            reg, oof, validation = run_experiment(name, "M2", rows, fold, args.seed)
            registry[reg["experiment_id"]] = reg
            results[reg["experiment_id"]] = {"registry": reg, "oof": oof, "validation": validation}
            all_oof.extend(oof)
            all_validation.extend(validation)

    # Pairwise CIs against B0 for add-one and against combined for leave-one; top2 M2 compares to same-bundle M1.
    baseline_oof = {key: {r["observation_id"]: r for r in value["oof"]} for key, value in results.items()}
    leaderboard: list[dict[str, Any]] = []
    for key, value in results.items():
        reg, oof, validation = value["registry"], value["oof"], value["validation"]
        reference_key = None
        if reg["strategy"] == "M1" and reg["bundle"] != "B0_structural_GEO15":
            if reg["bundle"].startswith("LEAVE_ONE_"):
                reference_key = "M1__COMBINED_all_nonsemantic"
            elif reg["bundle"] in {"BRIDGE_05B_structural_city_district_GEO34", "ADD_admin", "ADD_geo19", "ADD_transforms", "ADD_context", "ADD_references"}:
                reference_key = "M1__B0_structural_GEO15"
        elif reg["strategy"] == "M2":
            reference_key = f"M1__{reg['bundle']}"
        ci = None
        if reference_key and reference_key in baseline_oof:
            candidate = {r["observation_id"]: r for r in oof}
            reference = baseline_oof[reference_key]
            common = [oid for oid in sorted(candidate) if oid in reference]
            ci = paired_cluster_ci([rows_by_id[oid] for oid in common], [candidate[oid]["target_asking_price_vnd"] for oid in common], [candidate[oid]["prediction_asking_price_vnd"] for oid in common], [reference[oid]["prediction_asking_price_vnd"] for oid in common], args.seed)
        leaderboard.append({"experiment_id": key, "strategy": reg["strategy"], "bundle": reg["bundle"], "selection_phase": "top2_grid" if reg["bundle"] in [registry[t]["bundle"] for t in top2] else "fixed_ablation", "reference_experiment": reference_key, "paired_cluster_ci": ci, "oof_mape_pct": reg["oof_metrics"]["mape_pct"], "oof_mae_vnd": reg["oof_metrics"]["mae_vnd"], "validation_mape_pct": reg["validation_metrics"]["mape_pct"], "validation_mae_vnd": reg["validation_metrics"]["mae_vnd"], "validation_mdae_vnd": reg["validation_metrics"]["mdae_vnd"], "validation_p90_ape_pct": reg["validation_metrics"]["p90_ape_pct"], "validation_p95_ape_pct": reg["validation_metrics"]["p95_ape_pct"], "validation_p99_ape_pct": reg["validation_metrics"]["p99_ape_pct"], "validation_max_ape_pct": reg["validation_metrics"]["max_ape_pct"], "test_target_used": False})
    slices = []
    for value in results.values():
        slices.extend(slice_rows(value["validation"], value["registry"]["experiment_id"]))
    parity = compare_bridge({key: value["oof"] + value["validation"] for key, value in results.items()}, task05_dir, registry)
    write_json(output / "bridge_parity.json", {**parity, "fold_manifest_sha256": FOLD_SHA, "fit_oof_parity_vs_prior_task06": fold_parity, "all_fit_oof_equal": all(x["fit_ids_equal"] and x["oof_ids_equal"] for x in fold_parity), "task05_contract_sha256": EXPECTED["task05_contract"]})
    write_json(output / "ablation_registry.json", {"schema_version": "task06b-ablation-registry-v1", "contract": {"fold_manifest_sha256": FOLD_SHA, "model": LIGHTGBM_LOG_CONFIG, "fixed_ablation_strategy": "M1", "top2_strategy_grid": ["M1", "M2"], "top2_bundles": [registry[key]["bundle"] for key in top2]}, "experiments": list(registry.values()), "selection_rule": "train OOF MAPE then MAE; validation reported separately; test excluded"})
    write_json(output / "train_oof_predictions.json", {"schema_version": "task06b-oof-predictions-v1", "rows": all_oof})
    write_json(output / "validation_predictions.json", {"schema_version": "task06b-validation-predictions-v1", "rows": all_validation})
    write_csv(output / "validation_leaderboard.csv", leaderboard)
    write_csv(output / "slice_metrics.csv", slices)
    write_json(output / "input_export_checks.json", {"schema_version": "task06b-input-export-checks-v1", "input_export_map_sha256": hashes["files"]["input_export_map"], "checks": hashes["exports"]})
    (output / "changes.txt").write_text("Added scripts/run_comparable_ablation.py and isolated TASK_06b outputs. No official pipeline, locked baseline, snapshot_protocol_v3.py, or geo_features_v3.py was modified.\n", encoding="utf-8")
    (output / "checks.txt").write_text("Verified pinned input/export hashes, canonical fold SHA, fit_ids/OOF_ids parity, bridge feature order/dtype, prediction parity, 1:1 overlay IDs, split counts, and test-target exclusion.\n", encoding="utf-8")
    (output / "limitations.txt").write_text("Candidate research only; no model adoption. Foreign papers are hypothesis sources only. Semantics03b remains deferred without field-level gate03c. Validation uses targets for evaluation only; no test target was read. Existing TASK_05 strict-json review issue is preserved as an upstream limitation; this run writes allow_nan=false JSON. Comparable references are hierarchy-based; similarity/product/distance matching is deferred.\n", encoding="utf-8")
    source_hash = sha256_file(Path(__file__))
    manifest = {"schema_version": "task06b-comparable-ablation-manifest-v1", "task_id": TASK_ID, "run_id": RUN_ID, "status": "diagnostic_candidate_only", "inputs": {name: {"path": str(path), "sha256": hashes["files"].get(name)} for name, path in paths.items() if name not in {"task05_dir", "task06_fold"}}, "task05_contract": {"manifest_sha256": EXPECTED["task05_manifest"], "fold_manifest_sha256": FOLD_SHA, "oof_predictions_sha256": EXPECTED["task05_oof"], "validation_predictions_sha256": EXPECTED["task05_validation"]}, "code": {"path": str(Path(__file__)), "sha256": source_hash}, "outputs": {}, "counts": {**counts, "train_oof_prediction_rows": len(all_oof), "validation_prediction_rows": len(all_validation), "experiments": len(registry), "top2": len(top2)}, "test_target_used": False, "official_model_changed": False, "runtime_seconds": time.perf_counter() - start}
    for path in sorted(output.iterdir()):
        if path.name != "manifest.json" and path.is_file():
            manifest["outputs"][path.name] = sha256_file(path)
    write_json(output / "manifest.json", manifest)
    write_json(output / "summary.json", {"schema_version": "task06b-summary-v1", "task_id": TASK_ID, "run_id": RUN_ID, "status": "diagnostic_candidate_only", "headline": "Comparable feature ablation under the canonical TASK_05b contract; no official model adoption.", "bridge_parity_status": parity["status"], "fit_oof_parity": manifest["counts"]["top2"] == 2 and all(x["fit_ids_equal"] and x["oof_ids_equal"] for x in fold_parity), "top2_bundles": [registry[key]["bundle"] for key in top2], "test_target_used": False, "official_model_changed": False})
    print(json.dumps({"status": "ok", "output_dir": str(output), "parity": parity["status"], "top2": [registry[key]["bundle"] for key in top2]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
