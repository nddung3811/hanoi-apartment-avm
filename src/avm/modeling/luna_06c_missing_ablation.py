"""Full-F2 missing-route ablation for TASK 06c after_06c.

Only the numeric missing route changes between M1 and M2.  The raw full-F2
matrix, inner-OOF/reference state, categorical one-hot schema, missing flags,
scaler policy, LightGBM budget and log target remain fixed.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling import snapshot_features_v3


F2_FEATURE_SET = "F2-GEO-location-poi"
M2_MIN_SUPPORT_UNIQUE_CLUSTERS = 5


def _group_key(row: dict[str, Any], level: str) -> str | None:
    if level == "project":
        value = snapshot_features_v3._trusted_project_id(row)
    elif level == "current_ward":
        admin = row.get("_luna_admin") or {}
        value = (
            admin.get("admin_current_ward_code")
            if admin.get("admin_mapping_status") == "RESOLVED_CANDIDATE"
            else None
        )
    elif level == "legacy_district":
        value = row.get("district")
    elif level == "city":
        value = row.get("city")
    else:
        raise ValueError(level)
    if value in (None, "", "UNKNOWN"):
        return None
    return str(value)


@dataclass
class HierarchyNumericRoute:
    numeric_fields: tuple[str, ...]
    min_support_unique_clusters: int = M2_MIN_SUPPORT_UNIQUE_CLUSTERS
    global_medians: np.ndarray | None = field(default=None, init=False)
    stats: dict[str, dict[str, dict[str, tuple[float, int]]]] = field(
        default_factory=dict, init=False
    )

    def fit(self, rows: list[dict[str, Any]], raw_numeric: np.ndarray) -> "HierarchyNumericRoute":
        if len(rows) != len(raw_numeric):
            raise ValueError("Hierarchy rows/matrix length mismatch")
        self.global_medians = np.asarray(
            [
                float(np.nanmedian(raw_numeric[:, index]))
                if np.isfinite(raw_numeric[:, index]).any()
                else math.nan
                for index in range(raw_numeric.shape[1])
            ],
            dtype=float,
        )
        self.stats = {level: {} for level in ("project", "current_ward", "legacy_district", "city")}
        for level in self.stats:
            grouped: dict[str, list[int]] = defaultdict(list)
            for index, row in enumerate(rows):
                key = _group_key(row, level)
                if key is not None:
                    grouped[key].append(index)
            for key, indices in sorted(grouped.items()):
                support = len({str(rows[index].get("property_cluster_id")) for index in indices})
                if support < self.min_support_unique_clusters:
                    continue
                per_field: dict[str, tuple[float, int]] = {}
                for field_index, field_name in enumerate(self.numeric_fields):
                    values = raw_numeric[indices, field_index]
                    finite = values[np.isfinite(values)]
                    if len(finite):
                        per_field[field_name] = (float(np.median(finite)), support)
                if per_field:
                    self.stats[level][key] = per_field
        return self

    def transform(
        self, rows: list[dict[str, Any]], raw_numeric: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        if self.global_medians is None:
            raise RuntimeError("Hierarchy route must be fit first")
        transformed = raw_numeric.copy()
        route_metadata: list[dict[str, Any]] = []
        levels = ("project", "current_ward", "legacy_district", "city")
        for row_index, row in enumerate(rows):
            row_meta: dict[str, Any] = {}
            for field_index, field_name in enumerate(self.numeric_fields):
                if math.isfinite(transformed[row_index, field_index]):
                    row_meta[field_name] = {"level": "observed", "support_unique_clusters": 0}
                    continue
                selected_level = "global"
                selected_support = 0
                for level in levels:
                    key = _group_key(row, level)
                    value = self.stats.get(level, {}).get(key, {}).get(field_name) if key else None
                    if value is not None:
                        transformed[row_index, field_index] = value[0]
                        selected_level = level
                        selected_support = value[1]
                        break
                if not math.isfinite(transformed[row_index, field_index]):
                    fallback = self.global_medians[field_index]
                    if math.isfinite(fallback):
                        transformed[row_index, field_index] = fallback
                row_meta[field_name] = {
                    "level": selected_level,
                    "support_unique_clusters": selected_support,
                }
            route_metadata.append(row_meta)
        return transformed, route_metadata


@dataclass
class MissingRouteModel:
    route: str
    base_state: Any
    numeric_fields: tuple[str, ...]
    categorical_fields: tuple[str, ...]
    scaler: StandardScaler
    encoder: OneHotEncoder
    estimator: Any
    hierarchy: HierarchyNumericRoute | None = None

    @classmethod
    def fit(cls, rows: list[dict[str, Any]], route: str) -> "MissingRouteModel":
        if route not in {"M1", "M2"}:
            raise ValueError(route)
        base_state = snapshot_features_v3.SnapshotFeatureStateV3.fit(
            rows, F2_FEATURE_SET, smoothing_strength=0.0, seed=42
        )
        numeric_fields, categorical_fields = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
        train_raw = base_state.matrix(rows, training_features=True)
        n_numeric = len(numeric_fields)
        raw_numeric = np.asarray(train_raw[:, :n_numeric], dtype=float)
        categories = np.asarray(train_raw[:, n_numeric + 1 :], dtype=object)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=float).fit(categories)
        hierarchy = None
        if route == "M2":
            hierarchy = HierarchyNumericRoute(tuple(numeric_fields)).fit(rows, raw_numeric)
            numeric_fit, _ = hierarchy.transform(rows, raw_numeric)
        else:
            numeric_fit = raw_numeric
        scaler = StandardScaler().fit(numeric_fit)
        estimator = LGBMRegressor(
            n_estimators=500,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=10,
            reg_lambda=1.0,
            subsample=1.0,
            colsample_bytree=1.0,
            objective="regression",
            random_state=42,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model = cls(route, base_state, tuple(numeric_fields), tuple(categorical_fields), scaler, encoder, estimator, hierarchy)
        matrix, _ = model._matrix(rows, training_features=True)
        target = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
        if not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError("Missing-route fit target must be finite and positive")
        estimator.fit(matrix, np.log(target))
        return model

    def _matrix(
        self, rows: list[dict[str, Any]], *, training_features: bool
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        raw = self.base_state.matrix(rows, training_features=training_features)
        n_numeric = len(self.numeric_fields)
        raw_numeric = np.asarray(raw[:, :n_numeric], dtype=float)
        missing_flags = np.isnan(raw_numeric).astype(float)
        if self.route == "M1":
            numeric_source = raw_numeric
            metadata = [
                {field: {"level": "native_nan", "support_unique_clusters": 0} for field in self.numeric_fields if missing_flags[index, field_index]}
                for index in range(len(rows))
                for field_index, field in enumerate(self.numeric_fields)
            ]
            # Keep one metadata object per row; only diagnostic, never model input.
            metadata = [
                {
                    field: {"level": "native_nan", "support_unique_clusters": 0}
                    for field_index, field in enumerate(self.numeric_fields)
                    if missing_flags[index, field_index]
                }
                for index in range(len(rows))
            ]
        else:
            if self.hierarchy is None:
                raise RuntimeError("M2 hierarchy state missing")
            numeric_source, metadata = self.hierarchy.transform(rows, raw_numeric)
        numeric = self.scaler.transform(numeric_source)
        categories = np.asarray(raw[:, n_numeric + 1 :], dtype=object)
        categorical = self.encoder.transform(categories)
        matrix = np.column_stack(
            [numeric, missing_flags, raw[:, n_numeric : n_numeric + 1], categorical]
        )
        return matrix, metadata

    def predict(self, rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
        matrix, metadata = self._matrix(rows, training_features=False)
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = np.exp(self.estimator.predict(matrix))
        return np.asarray(predictions, dtype=float), metadata

    def contract_summary(self) -> dict[str, Any]:
        one_hot = list(self.encoder.get_feature_names_out())
        names = (
            list(self.numeric_fields)
            + [f"{field}__missing" for field in self.numeric_fields]
            + ["district__missing"]
            + one_hot
        )
        return {
            "route": self.route,
            "numeric_fields": list(self.numeric_fields),
            "categorical_fields": list(self.categorical_fields),
            "feature_names": names,
            "feature_names_sha256": __import__("hashlib").sha256(
                "\n".join(names).encode("utf-8")
            ).hexdigest(),
            "numeric_missing_flags": [f"{field}__missing" for field in self.numeric_fields],
            "district_missing_flag": "district__missing",
            "categorical_encoder": "OneHotEncoder(handle_unknown=ignore, fit inside fold)",
            "route_only_difference": "M1 native NaN; M2 outer-training hierarchy median then global median fallback",
            "reference_smoothing_strength": 0.0,
            "hierarchy_min_support_unique_clusters": M2_MIN_SUPPORT_UNIQUE_CLUSTERS if self.route == "M2" else None,
        }

