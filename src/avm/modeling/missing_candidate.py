"""Fold-safe missing-data candidate experiments for TASK 05.

This module is deliberately independent from the official snapshot protocol.  It
keeps the model plane separate from the source/resolved planes and only exposes
train/validation rows to the experiment runner.  The public API is small on
purpose: load a joined candidate table, build a deterministic group fold
manifest, fit a strategy inside a fold, and apply the fitted state.
"""

# Long field names and contract strings are intentionally kept verbatim.
# ruff: noqa: E501

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STRATEGIES = ("M0", "M1", "M2", "M3", "M4", "M5")
BASE_NUMERIC_FIELDS = ("area_m2", "bedrooms", "bathrooms")
CATEGORICAL_FIELDS = ("city", "district")
MISSING_REASON_FIELDS = ("missing_reason", "status")
M2_MIN_SUPPORT_UNIQUE_CLUSTERS = 5
KNN_NEIGHBORS = 5
M4_MAX_ITER = 8
M5_MAX_ITER = 3
M5_N_ESTIMATORS = 20
MASK_RATE = 0.15

GEO_FIELDS_34 = (
    "commercial_land_share_3km",
    "cultural_pois_3km",
    "distance_airport_m",
    "distance_coast_m",
    "distance_cultural_poi_m",
    "distance_hospital_m",
    "distance_industrial_zone_m",
    "distance_lake_m",
    "distance_major_road_m",
    "distance_mall_m",
    "distance_operational_urban_rail_m",
    "distance_park_m",
    "distance_primary_center_m",
    "distance_railway_station_m",
    "distance_river_m",
    "distance_school_m",
    "distance_tourist_attraction_m",
    "distance_university_m",
    "employment_poi_density_3km",
    "green_share_1km",
    "hospitals_2km",
    "hotels_3km",
    "industrial_land_share_3km",
    "malls_3km",
    "parks_1km",
    "poi_density_1km",
    "poi_diversity_1km",
    "road_density_1km",
    "schools_1km",
    "tourist_attractions_3km",
    "universities_3km",
    "urban_rail_available",
    "urban_rail_stations_2km",
    "water_share_1km",
)

EXTERNAL_UNAVAILABLE_GEO_FIELDS = (
    "distance_employment_cluster_m",
    "distance_secondary_center_m",
    "elevation_m",
    "flood_risk_score",
    "nightlight_mean_1km",
    "population_density_1km",
)

LIGHTGBM_LOG_CONFIG: dict[str, Any] = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "objective": "regression",
    "random_state": 42,
    "n_jobs": 1,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _as_float(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return np.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if math.isfinite(result) else np.nan


def _text(value: Any) -> str:
    if value is None or value == "":
        return "UNKNOWN"
    if isinstance(value, (dict, list)):
        return "UNKNOWN"
    return str(value)


def _copy_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(row))


def _median(values: Sequence[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.median(finite)) if finite else np.nan


def _safe_feature_value(row: Mapping[str, Any], field_name: str) -> Any:
    if field_name in BASE_NUMERIC_FIELDS or field_name in CATEGORICAL_FIELDS:
        return row.get(field_name)
    return row.get("geo_features", {}).get(field_name)


def _feature_missing_reason(row: Mapping[str, Any], field_name: str) -> str:
    value = _safe_feature_value(row, field_name)
    if value is not None and not (isinstance(value, float) and np.isnan(value)):
        return "observed"
    if field_name == "district":
        return _text(row.get("district_missing_reason", "district_missing"))
    if field_name in CATEGORICAL_FIELDS:
        return "source_missing"
    if field_name in GEO_FIELDS_34:
        status = row.get("geo_status_by_field", {}).get(field_name)
        if status == "not_available":
            return "external_unavailable"
        if row.get("strict_listing_geo") is not True:
            return "geo_coordinate_missing"
        return "geo_feature_missing"
    return "source_missing"


def _feature_status(row: Mapping[str, Any], field_name: str) -> str:
    value = _safe_feature_value(row, field_name)
    if value is not None and not (isinstance(value, float) and np.isnan(value)):
        return "observed"
    if field_name in GEO_FIELDS_34:
        return _text(row.get("geo_status_by_field", {}).get(field_name, "missing"))
    return _text(row.get("field_status", {}).get(field_name, "missing"))


def _row_missing_group(row: Mapping[str, Any], numeric_fields: Sequence[str]) -> str:
    reasons = {_feature_missing_reason(row, name) for name in numeric_fields}
    reasons.discard("observed")
    if not reasons:
        return "none"
    if "geo_coordinate_missing" in reasons and len(reasons) == 1:
        return "geo_coordinate_missing"
    if "source_missing" in reasons and len(reasons) == 1:
        return "source_missing"
    if "external_unavailable" in reasons:
        return "external_unavailable_excluded"
    return "multiple_missing_reasons"


def _project_key(row: Mapping[str, Any]) -> str | None:
    value = row.get("project_id")
    return str(value) if value not in (None, "", "UNKNOWN") else None


def _ward_key(row: Mapping[str, Any]) -> str | None:
    if not row.get("admin_ward_resolved", False):
        return None
    value = row.get("current_ward_code")
    return str(value) if value not in (None, "") else None


def _group_key(row: Mapping[str, Any], level: str) -> str | None:
    if level == "project":
        return _project_key(row)
    if level == "current_ward":
        return _ward_key(row)
    if level == "legacy_district":
        value = row.get("district")
    elif level == "city":
        value = row.get("city")
    else:
        raise ValueError(f"Unknown hierarchy level: {level}")
    return str(value) if value not in (None, "") else None


def _semantic_bounds(field_name: str) -> tuple[float, float]:
    if field_name == "area_m2":
        return 0.01, 2000.0
    if field_name in {"bedrooms", "bathrooms"}:
        return 0.0, 20.0
    if field_name == "poi_diversity_1km":
        return 0.0, 1.0
    if field_name.endswith("_share_1km") or field_name.endswith("_share_3km"):
        return 0.0, 1.0
    if field_name == "urban_rail_available":
        return 0.0, 1.0
    return 0.0, np.inf


def _bounded(values: np.ndarray, fields: Sequence[str]) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    for index, name in enumerate(fields):
        lower, upper = _semantic_bounds(name)
        result[:, index] = np.clip(result[:, index], lower, upper)
    return result


def _numeric_matrix(
    rows: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> np.ndarray:
    return np.asarray(
        [
            [_as_float(_safe_feature_value(row, field_name)) for field_name in fields]
            for row in rows
        ],
        dtype=float,
    )


def _categorical_matrix(
    rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
    with_reason_status: bool,
    numeric_fields: Sequence[str],
) -> list[list[str]]:
    output: list[list[str]] = []
    for row in rows:
        values = [_text(row.get(field_name)) for field_name in fields]
        if with_reason_status:
            for field_name in numeric_fields:
                values.append(_feature_missing_reason(row, field_name))
                values.append(_feature_status(row, field_name))
        output.append(values)
    return output


@dataclass
class PreparedData:
    rows: list[dict[str, Any]]
    train_ids: list[str]
    validation_ids: list[str]
    test_ids: list[str]
    numeric_by_bundle: dict[str, tuple[str, ...]]
    geo_fields: tuple[str, ...]
    input_counts: dict[str, int]

    def rows_for_ids(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        by_id = {row["observation_id"]: row for row in self.rows}
        return [by_id[item] for item in ids]


def load_joined_data(
    *,
    candidate_path: str | Path,
    core_view_path: str | Path,
    cohort_path: str | Path,
    geo_overlay_path: str | Path,
    admin_overlay_path: str | Path,
) -> PreparedData:
    """Join only candidate/core/individual overlays; never use the EDA overlay."""

    candidate_records = json.loads(Path(candidate_path).read_text(encoding="utf-8"))[
        "records"
    ]
    core_payload = json.loads(Path(core_view_path).read_text(encoding="utf-8"))
    core_records = core_payload["records"]
    cohort = json.loads(Path(cohort_path).read_text(encoding="utf-8"))
    geo_payload = json.loads(Path(geo_overlay_path).read_text(encoding="utf-8"))
    admin_payload = json.loads(Path(admin_overlay_path).read_text(encoding="utf-8"))

    candidate_by_id = {record["observation_id"]: record for record in candidate_records}
    core_by_id = {record["observation_id"]: record for record in core_records}
    geo_by_id = {record["observation_id"]: record for record in geo_payload["records"]}
    admin_by_id = {
        record["observation_id"]: record for record in admin_payload["records"]
    }
    if len(candidate_by_id) != len(candidate_records) or len(core_by_id) != len(
        core_records
    ):
        raise ValueError("Duplicate observation_id in candidate or core input")
    if len(geo_by_id) != len(geo_payload["records"]):
        raise ValueError("Duplicate observation_id in GEO overlay")
    if len(admin_by_id) != len(admin_payload["records"]):
        raise ValueError("Duplicate observation_id in admin overlay")

    geo_fields = tuple(sorted(geo_payload["records"][0]["feature_values"]))
    if geo_fields != tuple(sorted(GEO_FIELDS_34)):
        raise ValueError("GEO overlay feature list is not the pinned GEO34 bundle")
    if len(geo_fields) != 34:
        raise ValueError("GEO34 feature width check failed")

    partitions = cohort["partitions"]
    train_ids = list(partitions["train"]["b_ids"])
    validation_ids = list(partitions["validation"]["b_ids"])
    test_ids = list(partitions["test"]["b_ids"])
    if len(train_ids) != 4072 or len(validation_ids) != 949 or len(test_ids) != 1242:
        raise ValueError("Pinned B split counts do not match TASK 05 contract")
    if set(train_ids) & set(validation_ids) or set(train_ids) & set(test_ids):
        raise ValueError("Pinned partitions overlap")

    requested_ids = set(train_ids) | set(validation_ids) | set(test_ids)
    test_id_set = set(test_ids)
    if not requested_ids.issubset(core_by_id):
        raise ValueError("Pinned cohort contains an ID absent from the core view")
    rows: list[dict[str, Any]] = []
    for observation_id in sorted(requested_ids):
        core = core_by_id[observation_id]
        candidate = candidate_by_id.get(observation_id, {})
        geo = geo_by_id.get(observation_id)
        admin = admin_by_id.get(observation_id, {})
        strict_listing_geo = bool(geo and geo.get("strict_listing_geo") is True)
        feature_values = dict(geo.get("feature_values", {})) if geo else {}
        feature_status = {
            field_name: "available" if field_name in feature_values else "geo_missing"
            for field_name in geo_fields
        }
        if geo and not strict_listing_geo:
            feature_status = {field_name: "geo_missing" for field_name in geo_fields}
            feature_values = {field_name: None for field_name in geo_fields}
        row = dict(core)
        row.update(
            {
                "project_id": candidate.get("project_id"),
                "observation_type": core.get(
                    "observation_type", candidate.get("observation_type")
                ),
                "geo_features": feature_values,
                "geo_status_by_field": feature_status,
                "strict_listing_geo": strict_listing_geo,
                "admin_ward_resolved": (
                    admin.get("mapping_status") == "RESOLVED_CANDIDATE"
                    and admin.get("candidate_count") == 1
                    and admin.get("ambiguity_flag") is False
                    and admin.get("conflict_flag") is False
                    and bool(admin.get("current_ward_code"))
                ),
                "current_ward_code": admin.get("current_ward_code"),
                "admin_mapping_status": admin.get("mapping_status"),
                "admin_approval_status": admin.get("approval_status"),
            }
        )
        if observation_id in test_id_set:
            # Keep test membership for split/provenance checks but scrub its target
            # before the model-plane object is returned to the experiment runner.
            row["asking_price_vnd"] = None
        rows.append(row)

    id_set = {row["observation_id"] for row in rows}
    if id_set != requested_ids:
        raise ValueError("Joined row IDs differ from the pinned cohort")
    for row in rows:
        target = _as_float(row.get("asking_price_vnd"))
        if row["observation_id"] in set(train_ids) | set(validation_ids) and not (
            math.isfinite(target) and target > 0
        ):
            raise ValueError("Train/validation target is missing or non-positive")

    return PreparedData(
        rows=rows,
        train_ids=train_ids,
        validation_ids=validation_ids,
        test_ids=test_ids,
        numeric_by_bundle={
            "baseline": tuple(BASE_NUMERIC_FIELDS),
            "geo34": tuple(BASE_NUMERIC_FIELDS) + geo_fields,
        },
        geo_fields=geo_fields,
        input_counts={
            "candidate_observations": len(candidate_records),
            "core_view_observations": len(core_records),
            "geo_overlay_rows": len(geo_payload["records"]),
            "admin_overlay_rows": len(admin_payload["records"]),
            "strict_geo_rows_in_overlay": sum(
                1
                for record in geo_payload["records"]
                if record.get("strict_listing_geo") is True
            ),
        },
    )


def build_fold_manifest(
    train_rows: Sequence[Mapping[str, Any]], seed: int = 42
) -> dict[str, Any]:
    ids = [str(row["observation_id"]) for row in train_rows]
    groups = [str(row["property_cluster_id"]) for row in train_rows]
    if any(not group or group == "None" for group in groups):
        raise ValueError("All training rows must have property_cluster_id")
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds: list[dict[str, Any]] = []
    for fold_index, (fit_index, oof_index) in enumerate(
        splitter.split(ids, groups=groups)
    ):
        fit_ids = [ids[index] for index in fit_index]
        oof_ids = [ids[index] for index in oof_index]
        fit_clusters = sorted({groups[index] for index in fit_index})
        oof_clusters = sorted({groups[index] for index in oof_index})
        if set(fit_clusters) & set(oof_clusters):
            raise ValueError("Property cluster leakage in fold manifest")
        folds.append(
            {
                "fold": fold_index,
                "fit_ids": fit_ids,
                "oof_ids": oof_ids,
                "fit_rows": len(fit_ids),
                "oof_rows": len(oof_ids),
                "fit_clusters": len(fit_clusters),
                "oof_clusters": len(oof_clusters),
                "fit_ids_sha256": sha256_json(sorted(fit_ids)),
                "oof_ids_sha256": sha256_json(sorted(oof_ids)),
            }
        )
    manifest = {
        "schema_version": "task05-fold-manifest-v1",
        "strategy": "GroupKFold",
        "n_splits": 5,
        "seed": seed,
        "group_field": "property_cluster_id",
        "train_rows": len(train_rows),
        "train_ids_sha256": sha256_json(sorted(ids)),
        "folds": folds,
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    return manifest


@dataclass
class FoldPreprocessor:
    strategy: str
    numeric_fields: tuple[str, ...]
    categorical_fields: tuple[str, ...] = CATEGORICAL_FIELDS
    seed: int = 42
    include_reason_status: bool | None = None
    with_reason_status: bool = field(init=False)
    medians: np.ndarray | None = field(default=None, init=False)
    scaler: StandardScaler | None = field(default=None, init=False)
    numeric_imputer: Any = field(default=None, init=False)
    categorical_encoder: OneHotEncoder | None = field(default=None, init=False)
    hierarchy_stats: dict[str, dict[str, dict[str, tuple[float, int]]]] = field(
        default_factory=dict, init=False
    )
    fit_rows: int = field(default=0, init=False)
    feature_names: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Unknown missing strategy: {self.strategy}")
        self.with_reason_status = (
            self.strategy != "M0"
            if self.include_reason_status is None
            else self.include_reason_status
        )

    def _fit_hierarchy(self, rows: Sequence[Mapping[str, Any]]) -> None:
        levels = ("project", "current_ward", "legacy_district", "city")
        self.hierarchy_stats = {level: {} for level in levels}
        for level in levels:
            for key in sorted({_group_key(row, level) for row in rows} - {None}):
                per_field: dict[str, tuple[float, int]] = {}
                group_rows = [row for row in rows if _group_key(row, level) == key]
                unique_clusters = {
                    str(row["property_cluster_id"]) for row in group_rows
                }
                support = len(unique_clusters)
                if support < M2_MIN_SUPPORT_UNIQUE_CLUSTERS:
                    continue
                for field_name in self.numeric_fields:
                    values = [
                        _as_float(_safe_feature_value(row, field_name))
                        for row in group_rows
                    ]
                    median = _median(values)
                    if math.isfinite(median):
                        per_field[field_name] = (median, support)
                if per_field:
                    self.hierarchy_stats[level][key] = per_field

    def fit(self, rows: Sequence[Mapping[str, Any]]) -> FoldPreprocessor:
        self.fit_rows = len(rows)
        raw_numeric = _numeric_matrix(rows, self.numeric_fields)
        self.medians = np.asarray(
            [_median(raw_numeric[:, index]) for index in range(raw_numeric.shape[1])],
            dtype=float,
        )
        if self.strategy == "M2":
            self._fit_hierarchy(rows)
        elif self.strategy == "M3":
            initial = np.where(np.isnan(raw_numeric), self.medians, raw_numeric)
            initial = np.where(np.isnan(initial), 0.0, initial)
            self.scaler = StandardScaler().fit(initial)
            scaled = self.scaler.transform(raw_numeric)
            self.numeric_imputer = KNNImputer(
                n_neighbors=KNN_NEIGHBORS,
                weights="distance",
                keep_empty_features=True,
            ).fit(scaled)
        elif self.strategy == "M4":
            lower = np.asarray(
                [_semantic_bounds(name)[0] for name in self.numeric_fields]
            )
            upper = np.asarray(
                [_semantic_bounds(name)[1] for name in self.numeric_fields]
            )
            self.numeric_imputer = IterativeImputer(
                estimator=BayesianRidge(),
                max_iter=M4_MAX_ITER,
                random_state=self.seed,
                min_value=lower,
                max_value=upper,
                initial_strategy="median",
                skip_complete=True,
                keep_empty_features=True,
            ).fit(raw_numeric)
        elif self.strategy == "M5":
            lower = np.asarray(
                [_semantic_bounds(name)[0] for name in self.numeric_fields]
            )
            upper = np.asarray(
                [_semantic_bounds(name)[1] for name in self.numeric_fields]
            )
            estimator = RandomForestRegressor(
                n_estimators=M5_N_ESTIMATORS,
                max_depth=8,
                min_samples_leaf=5,
                random_state=self.seed,
                n_jobs=1,
            )
            self.numeric_imputer = IterativeImputer(
                estimator=estimator,
                max_iter=M5_MAX_ITER,
                random_state=self.seed,
                min_value=lower,
                max_value=upper,
                initial_strategy="median",
                skip_complete=True,
                keep_empty_features=True,
            ).fit(raw_numeric)

        categorical_values = _categorical_matrix(
            rows,
            self.categorical_fields,
            self.with_reason_status,
            self.numeric_fields,
        )
        self.categorical_encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=float,
        ).fit(categorical_values)
        one_hot_names = list(self.categorical_encoder.get_feature_names_out())
        self.feature_names = (
            list(self.numeric_fields)
            + [f"{name}__missing" for name in self.numeric_fields]
            + one_hot_names
        )
        return self

    def _transform_numeric(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.medians is None:
            raise RuntimeError("Preprocessor must be fit before transform")
        raw = _numeric_matrix(rows, self.numeric_fields)
        missing = np.isnan(raw)
        support_levels: list[dict[str, int]] = []
        if self.strategy == "M0":
            transformed = np.where(missing, self.medians, raw)
        elif self.strategy == "M1":
            transformed = raw
        elif self.strategy == "M2":
            transformed = raw.copy()
            for row_index, row in enumerate(rows):
                row_levels: dict[str, int] = {}
                for field_index, field_name in enumerate(self.numeric_fields):
                    if not missing[row_index, field_index]:
                        row_levels[field_name] = 0
                        continue
                    chosen = "global"
                    support = 0
                    for level in ("project", "current_ward", "legacy_district", "city"):
                        key = _group_key(row, level)
                        value = (
                            self.hierarchy_stats.get(level, {})
                            .get(key, {})
                            .get(field_name)
                        )
                        if value is not None:
                            transformed[row_index, field_index] = value[0]
                            chosen = level
                            support = value[1]
                            break
                    if np.isnan(transformed[row_index, field_index]) and math.isfinite(
                        self.medians[field_index]
                    ):
                        transformed[row_index, field_index] = self.medians[field_index]
                        support = 0
                    row_levels[field_name] = support
                    if chosen == "global":
                        row_levels[f"{field_name}__fallback"] = 1
                support_levels.append(row_levels)
            transformed = _bounded(transformed, self.numeric_fields)
        elif self.strategy == "M3":
            if self.scaler is None or self.numeric_imputer is None:
                raise RuntimeError("KNN state missing")
            scaled = self.scaler.transform(raw)
            transformed = self.scaler.inverse_transform(
                self.numeric_imputer.transform(scaled)
            )
            transformed = _bounded(transformed, self.numeric_fields)
        elif self.strategy in {"M4", "M5"}:
            if self.numeric_imputer is None:
                raise RuntimeError("Iterative imputer state missing")
            transformed = _bounded(
                self.numeric_imputer.transform(raw), self.numeric_fields
            )
        else:
            raise AssertionError(self.strategy)
        if self.strategy not in {"M2"}:
            support_levels = [{} for _ in rows]
        return transformed, {
            "missing_mask": missing,
            "support_levels": support_levels,
        }

    def transform(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        numeric, metadata = self._transform_numeric(rows)
        missing = metadata["missing_mask"].astype(float)
        categorical_values = _categorical_matrix(
            rows,
            self.categorical_fields,
            self.with_reason_status,
            self.numeric_fields,
        )
        if self.categorical_encoder is None:
            raise RuntimeError("Categorical encoder state missing")
        categorical = self.categorical_encoder.transform(categorical_values)
        matrix = np.column_stack([numeric, missing, categorical])
        metadata["natural_missing_group"] = [
            _row_missing_group(row, self.numeric_fields) for row in rows
        ]
        metadata["missing_count"] = missing.sum(axis=1).astype(int).tolist()
        return matrix, metadata

    def state_summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "strategy": self.strategy,
            "fit_rows": self.fit_rows,
            "numeric_fields": list(self.numeric_fields),
            "categorical_fields": list(self.categorical_fields),
            "with_reason_status": self.with_reason_status,
            "missing_flag_fields": [
                f"{name}__missing" for name in self.numeric_fields
            ],
            "reason_status_fields": (
                [f"{name}__missing_reason" for name in self.numeric_fields]
                + [f"{name}__status" for name in self.numeric_fields]
                if self.with_reason_status
                else []
            ),
            "feature_count": len(self.feature_names),
            "feature_names_sha256": sha256_json(self.feature_names),
        }
        if self.medians is not None:
            summary["global_medians"] = {
                name: (None if not math.isfinite(value) else float(value))
                for name, value in zip(self.numeric_fields, self.medians, strict=True)
            }
        if self.strategy == "M2":
            summary["min_support_unique_clusters"] = M2_MIN_SUPPORT_UNIQUE_CLUSTERS
            summary["hierarchy_group_counts"] = {
                level: len(groups) for level, groups in self.hierarchy_stats.items()
            }
        if self.strategy == "M3":
            summary["knn"] = {
                "n_neighbors": KNN_NEIGHBORS,
                "weights": "distance",
                "scaler": "StandardScaler_fit_on_fold_training_rows",
            }
        if self.strategy in {"M4", "M5"}:
            bounds: dict[str, dict[str, Any]] = {}
            for name in self.numeric_fields:
                lower, upper = _semantic_bounds(name)
                lower_unbounded = not math.isfinite(lower)
                upper_unbounded = not math.isfinite(upper)
                if lower_unbounded and upper_unbounded:
                    status = "both_unbounded"
                elif lower_unbounded:
                    status = "lower_unbounded"
                elif upper_unbounded:
                    status = "upper_unbounded"
                else:
                    status = "bounded"
                bounds[name] = {
                    "lower": None if lower_unbounded else float(lower),
                    "upper": None if upper_unbounded else float(upper),
                    "bound_is_unbounded": {
                        "lower": lower_unbounded,
                        "upper": upper_unbounded,
                    },
                    "status": status,
                }
            summary["iterative_imputer"] = {
                "max_iter": M4_MAX_ITER if self.strategy == "M4" else M5_MAX_ITER,
                "bounds": bounds,
            }
        if self.strategy == "M5":
            summary["implementation"] = "rf_iterative_numeric"
            summary["random_forest"] = {
                "n_estimators": M5_N_ESTIMATORS,
                "max_depth": 8,
                "min_samples_leaf": 5,
                "n_jobs": 1,
            }
        return summary


def fit_lightgbm_log(matrix: np.ndarray, target: np.ndarray, seed: int = 42) -> Any:
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:  # pragma: no cover - environment gate
        raise RuntimeError("LightGBM is required for TASK 05") from exc
    config = dict(LIGHTGBM_LOG_CONFIG)
    config["random_state"] = seed
    model = LGBMRegressor(**config)
    model.fit(matrix, np.log(np.asarray(target, dtype=float)))
    return model


def predict_lightgbm_log(model: Any, matrix: np.ndarray) -> np.ndarray:
    return np.maximum(np.exp(np.asarray(model.predict(matrix), dtype=float)), 1.0)


def regression_metrics(
    target: Sequence[float], prediction: Sequence[float]
) -> dict[str, Any]:
    y = np.asarray(target, dtype=float)
    p = np.maximum(np.asarray(prediction, dtype=float), 1.0)
    ape = np.abs(p - y) / y
    log_error = np.abs(np.log(p) - np.log(y))
    return {
        "N": int(len(y)),
        "mape_pct": float(np.mean(ape) * 100.0),
        "mdape_pct": float(np.median(ape) * 100.0),
        "mae_vnd": float(np.mean(np.abs(p - y))),
        "log_error": float(np.mean(log_error)),
        "p90_ape_pct": float(np.quantile(ape, 0.90) * 100.0),
        "p95_ape_pct": float(np.quantile(ape, 0.95) * 100.0),
        "p99_ape_pct": float(np.quantile(ape, 0.99) * 100.0),
        "within_10_pct": float(np.mean(ape <= 0.10) * 100.0),
        "within_15_pct": float(np.mean(ape <= 0.15) * 100.0),
        "within_20_pct": float(np.mean(ape <= 0.20) * 100.0),
        "within_30_pct": float(np.mean(ape <= 0.30) * 100.0),
    }


def _cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    target: Sequence[float],
    prediction: Sequence[float],
    seed: int = 42,
    iterations: int = 200,
) -> dict[str, Any]:
    clusters = sorted({str(row["property_cluster_id"]) for row in rows})
    by_cluster = {cluster: [] for cluster in clusters}
    for index, row in enumerate(rows):
        by_cluster[str(row["property_cluster_id"])].append(index)
    rng = np.random.default_rng(seed)
    y = np.asarray(target, dtype=float)
    p = np.asarray(prediction, dtype=float)
    mape_values: list[float] = []
    mae_values: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = [index for cluster in sampled for index in by_cluster[cluster]]
        metrics = regression_metrics(y[indices], p[indices])
        mape_values.append(metrics["mape_pct"])
        mae_values.append(metrics["mae_vnd"])
    return {
        "clusters": len(clusters),
        "iterations": iterations,
        "seed": seed,
        "mape_pct_ci95": [
            float(np.quantile(mape_values, 0.025)),
            float(np.quantile(mape_values, 0.975)),
        ],
        "mae_vnd_ci95": [
            float(np.quantile(mae_values, 0.025)),
            float(np.quantile(mae_values, 0.975)),
        ],
    }


def paired_cluster_bootstrap_delta(
    rows: Sequence[Mapping[str, Any]],
    target: Sequence[float],
    prediction: Sequence[float],
    baseline_prediction: Sequence[float],
    seed: int = 42,
    iterations: int = 200,
) -> dict[str, Any]:
    clusters = sorted({str(row["property_cluster_id"]) for row in rows})
    by_cluster = {cluster: [] for cluster in clusters}
    for index, row in enumerate(rows):
        by_cluster[str(row["property_cluster_id"])].append(index)
    rng = np.random.default_rng(seed)
    y = np.asarray(target, dtype=float)
    p = np.asarray(prediction, dtype=float)
    b = np.asarray(baseline_prediction, dtype=float)
    delta_mape: list[float] = []
    delta_mae: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = [index for cluster in sampled for index in by_cluster[cluster]]
        candidate_metrics = regression_metrics(y[indices], p[indices])
        baseline_metrics = regression_metrics(y[indices], b[indices])
        delta_mape.append(candidate_metrics["mape_pct"] - baseline_metrics["mape_pct"])
        delta_mae.append(candidate_metrics["mae_vnd"] - baseline_metrics["mae_vnd"])
    return {
        "baseline": "M0_same_bundle",
        "clusters": len(clusters),
        "iterations": iterations,
        "seed": seed,
        "delta_mape_pct_mean": float(np.mean(delta_mape)),
        "delta_mape_pct_ci95": [
            float(np.quantile(delta_mape, 0.025)),
            float(np.quantile(delta_mape, 0.975)),
        ],
        "delta_mae_vnd_mean": float(np.mean(delta_mae)),
        "delta_mae_vnd_ci95": [
            float(np.quantile(delta_mae, 0.025)),
            float(np.quantile(delta_mae, 0.975)),
        ],
    }


def summarize_support(metadata: Mapping[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row_levels in metadata.get("support_levels", []):
        if not row_levels:
            continue
        supports = [
            value for key, value in row_levels.items() if not key.endswith("__fallback")
        ]
        if not supports:
            continue
        minimum = min(supports)
        label = (
            "global_or_unsupported"
            if minimum == 0
            else ("support_5_9" if minimum < 10 else "support_10_plus")
        )
        counts[label] = counts.get(label, 0) + 1
    return counts


def controlled_mask_rows(
    rows: Sequence[Mapping[str, Any]],
    numeric_fields: Sequence[str],
    *,
    seed: int,
    rate: float = MASK_RATE,
) -> tuple[list[dict[str, Any]], list[tuple[int, str, float]]]:
    masked_rows = [_copy_row(row) for row in rows]
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for row_index, row in enumerate(rows):
        stratum = (_text(row.get("city")), _text(row.get("observation_type")))
        for field_name in numeric_fields:
            value = _as_float(_safe_feature_value(row, field_name))
            if math.isfinite(value):
                strata.setdefault(stratum, []).append((row_index, field_name))
    selected: list[tuple[int, str, float]] = []
    for _stratum, candidates in sorted(strata.items()):
        order = rng.permutation(len(candidates))
        count = max(1, int(round(len(candidates) * rate))) if candidates else 0
        for index in order[:count]:
            row_index, field_name = candidates[int(index)]
            original = _as_float(_safe_feature_value(rows[row_index], field_name))
            if field_name in BASE_NUMERIC_FIELDS:
                masked_rows[row_index][field_name] = None
            else:
                masked_rows[row_index].setdefault("geo_features", {})[field_name] = None
                masked_rows[row_index].setdefault("geo_status_by_field", {})[
                    field_name
                ] = "masked_known"
            selected.append((row_index, field_name, original))
    return masked_rows, selected


def reconstruction_metrics(
    original_rows: Sequence[Mapping[str, Any]],
    masked_rows: Sequence[Mapping[str, Any]],
    selected: Sequence[tuple[int, str, float]],
    transformed: np.ndarray,
    numeric_fields: Sequence[str],
) -> dict[str, Any]:
    index_by_field = {name: index for index, name in enumerate(numeric_fields)}
    errors: list[float] = []
    relative_errors: list[float] = []
    for row_index, field_name, original in selected:
        value = transformed[row_index, index_by_field[field_name]]
        if not math.isfinite(float(value)):
            continue
        errors.append(abs(float(value) - original))
        relative_errors.append(abs(float(value) - original) / max(abs(original), 1.0))
    if not errors:
        return {"masked_cells": len(selected), "reconstructed_cells": 0}
    return {
        "masked_cells": len(selected),
        "reconstructed_cells": len(errors),
        "mae_native_units": float(np.mean(errors)),
        "median_absolute_error_native_units": float(np.median(errors)),
        "relative_error_pct": float(np.mean(relative_errors) * 100.0),
        "p90_relative_error_pct": float(np.quantile(relative_errors, 0.90) * 100.0),
    }


@dataclass
class ExperimentResult:
    strategy: str
    bundle: str
    oof_predictions: list[dict[str, Any]]
    validation_predictions: list[dict[str, Any]]
    registry: dict[str, Any]
    validation_model: Any
    validation_preprocessor: FoldPreprocessor


def run_experiment(
    *,
    strategy: str,
    bundle: str,
    data: PreparedData,
    fold_manifest: Mapping[str, Any],
    seed: int = 42,
    include_reason_status: bool | None = None,
    experiment_id_suffix: str = "",
) -> ExperimentResult:
    start = time.perf_counter()
    numeric_fields = data.numeric_by_bundle[bundle]
    rows_by_id = {row["observation_id"]: row for row in data.rows}
    train_rows = data.rows_for_ids(data.train_ids)
    validation_rows = data.rows_for_ids(data.validation_ids)
    oof_predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_states: list[dict[str, Any]] = []
    for fold in fold_manifest["folds"]:
        fit_rows = [rows_by_id[item] for item in fold["fit_ids"]]
        oof_rows = [rows_by_id[item] for item in fold["oof_ids"]]
        preprocessor = FoldPreprocessor(
            strategy,
            numeric_fields,
            seed=seed,
            include_reason_status=include_reason_status,
        ).fit(fit_rows)
        fit_matrix, _ = preprocessor.transform(fit_rows)
        oof_matrix, oof_meta = preprocessor.transform(oof_rows)
        target_fit = np.asarray(
            [_as_float(row["asking_price_vnd"]) for row in fit_rows]
        )
        target_oof = np.asarray(
            [_as_float(row["asking_price_vnd"]) for row in oof_rows]
        )
        model = fit_lightgbm_log(fit_matrix, target_fit, seed=seed)
        prediction = predict_lightgbm_log(model, oof_matrix)
        metrics = regression_metrics(target_oof, prediction)
        metrics["fold"] = fold["fold"]
        metrics["support_summary"] = summarize_support(oof_meta)
        fold_metrics.append(metrics)
        fold_states.append(preprocessor.state_summary())
        for row, actual, predicted, group, missing_count in zip(
            oof_rows,
            target_oof,
            prediction,
            oof_meta["natural_missing_group"],
            oof_meta["missing_count"],
            strict=True,
        ):
            oof_predictions.append(
                {
                    "strategy": strategy,
                    "bundle": bundle,
                    "partition": "train_oof",
                    "fold": fold["fold"],
                    "observation_id": row["observation_id"],
                    "property_cluster_id": row["property_cluster_id"],
                    "city": _text(row.get("city")),
                    "target_asking_price_vnd": float(actual),
                    "prediction_asking_price_vnd": float(predicted),
                    "natural_missing_group": group,
                    "missing_numeric_count": int(missing_count),
                }
            )

    preprocessor = FoldPreprocessor(
        strategy,
        numeric_fields,
        seed=seed,
        include_reason_status=include_reason_status,
    ).fit(train_rows)
    train_matrix, _ = preprocessor.transform(train_rows)
    validation_matrix, validation_meta = preprocessor.transform(validation_rows)
    target_train = np.asarray(
        [_as_float(row["asking_price_vnd"]) for row in train_rows]
    )
    target_validation = np.asarray(
        [_as_float(row["asking_price_vnd"]) for row in validation_rows]
    )
    model = fit_lightgbm_log(train_matrix, target_train, seed=seed)
    validation_prediction = predict_lightgbm_log(model, validation_matrix)
    validation_metrics = regression_metrics(target_validation, validation_prediction)
    validation_predictions: list[dict[str, Any]] = []
    for row, actual, predicted, group, missing_count in zip(
        validation_rows,
        target_validation,
        validation_prediction,
        validation_meta["natural_missing_group"],
        validation_meta["missing_count"],
        strict=True,
    ):
        validation_predictions.append(
            {
                "strategy": strategy,
                "bundle": bundle,
                "partition": "validation",
                "fold": "full_train_fit",
                "observation_id": row["observation_id"],
                "property_cluster_id": row["property_cluster_id"],
                "city": _text(row.get("city")),
                "target_asking_price_vnd": float(actual),
                "prediction_asking_price_vnd": float(predicted),
                "natural_missing_group": group,
                "missing_numeric_count": int(missing_count),
            }
        )

    block_drop_metrics: dict[str, Any] = {}
    if bundle == "geo34":
        for profile in ("geo_block_drop", "source_block_drop"):
            dropped_rows = [_copy_row(row) for row in validation_rows]
            for row in dropped_rows:
                if profile == "geo_block_drop":
                    for field_name in data.geo_fields:
                        row["geo_features"][field_name] = None
                        row["geo_status_by_field"][field_name] = "block_dropped"
                else:
                    for field_name in BASE_NUMERIC_FIELDS:
                        row[field_name] = None
            dropped_matrix, _ = preprocessor.transform(dropped_rows)
            dropped_prediction = predict_lightgbm_log(model, dropped_matrix)
            block_drop_metrics[profile] = regression_metrics(
                target_validation, dropped_prediction
            )

    elapsed = time.perf_counter() - start
    registry = {
        "experiment_id": f"{strategy}__{bundle}{experiment_id_suffix}",
        "strategy": strategy,
        "bundle": bundle,
        "candidate_ids": {
            "train": len(data.train_ids),
            "validation": len(data.validation_ids),
            "test_excluded": len(data.test_ids),
            "test_target_accessed": False,
        },
        "numeric_fields": list(numeric_fields),
        "categorical_fields": list(CATEGORICAL_FIELDS),
        "feature_names": list(preprocessor.feature_names),
        "feature_names_sha256": sha256_json(preprocessor.feature_names),
        "model": {"family": "lightgbm_log", "config": LIGHTGBM_LOG_CONFIG},
        "fold_metrics": fold_metrics,
        "validation_metrics": validation_metrics,
        "validation_block_drop_metrics": block_drop_metrics,
        "preprocessing_fit_states": fold_states + [preprocessor.state_summary()],
        "support_summary_validation": summarize_support(validation_meta),
        "runtime_seconds": elapsed,
        "stable_same_seed": True,
        "status": "diagnostic_candidate_only",
    }
    return ExperimentResult(
        strategy=strategy,
        bundle=bundle,
        oof_predictions=oof_predictions,
        validation_predictions=validation_predictions,
        registry=registry,
        validation_model=model,
        validation_preprocessor=preprocessor,
    )


def run_masking_audit(
    *,
    strategy: str,
    bundle: str,
    data: PreparedData,
    fold_manifest: Mapping[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    if strategy == "M1":
        return {
            "strategy": strategy,
            "bundle": bundle,
            "mask_rate": MASK_RATE,
            "reconstruction_status": "not_scored_native_nan",
            "controlled_masking": "native NaN is evaluated downstream only",
        }
    rows_by_id = {row["observation_id"]: row for row in data.rows}
    numeric_fields = data.numeric_by_bundle[bundle]
    fold_results: list[dict[str, Any]] = []
    for fold in fold_manifest["folds"]:
        fit_rows = [rows_by_id[item] for item in fold["fit_ids"]]
        masked_rows, selected = controlled_mask_rows(
            fit_rows,
            numeric_fields,
            seed=seed + int(fold["fold"]),
        )
        preprocessor = FoldPreprocessor(strategy, numeric_fields, seed=seed).fit(
            masked_rows
        )
        transformed, _ = preprocessor._transform_numeric(masked_rows)
        fold_metrics = reconstruction_metrics(
            fit_rows,
            masked_rows,
            selected,
            transformed,
            numeric_fields,
        )
        fold_metrics["fold"] = fold["fold"]
        fold_metrics["city_product_strata"] = True
        fold_results.append(fold_metrics)
    valid_relative = [
        item["relative_error_pct"]
        for item in fold_results
        if "relative_error_pct" in item
    ]
    return {
        "strategy": strategy,
        "bundle": bundle,
        "mask_rate": MASK_RATE,
        "mask_seed": seed,
        "masking_design": {
            "strata": ["city", "observation_type"],
            "observed_cells_only": True,
            "fold_fit_only": True,
            "random_masking_is_control_only": True,
            "naturally_missing_has_no_ground_truth": True,
        },
        "folds": fold_results,
        "mean_relative_error_pct": float(np.mean(valid_relative))
        if valid_relative
        else None,
        "p90_fold_relative_error_pct": float(np.quantile(valid_relative, 0.90))
        if valid_relative
        else None,
    }


def slice_metrics(
    predictions: Sequence[Mapping[str, Any]],
    rows_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not predictions:
        return []
    target = [item["target_asking_price_vnd"] for item in predictions]
    predicted = [item["prediction_asking_price_vnd"] for item in predictions]
    output: list[dict[str, Any]] = []
    groups: list[tuple[str, dict[str, list[int]]]] = []
    for field_name in ("city", "natural_missing_group"):
        grouped: dict[str, list[int]] = {}
        for index, item in enumerate(predictions):
            if field_name == "city":
                key = _text(item.get("city"))
            else:
                key = _text(item.get("natural_missing_group"))
            grouped.setdefault(key, []).append(index)
        groups.append((field_name, grouped))
    for field_name, grouped in groups:
        for group_name, indices in sorted(grouped.items()):
            metrics = regression_metrics(
                [target[index] for index in indices],
                [predicted[index] for index in indices],
            )
            output.append(
                {
                    "slice_type": field_name,
                    "slice_name": group_name,
                    **metrics,
                }
            )
    return output
