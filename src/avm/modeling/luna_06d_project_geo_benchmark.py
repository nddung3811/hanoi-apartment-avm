"""Private full-F2 project-GEO benchmark helpers for TASK 06d."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling import snapshot_features_v3


F2_FEATURE_SET = "F2-GEO-location-poi"
GEO_15_FIELDS = tuple(
    snapshot_features_v3.geo_features_v3.LOCATION_FIELDS
    + snapshot_features_v3.geo_features_v3.POI_FIELDS
)


def _finite_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def metadata_values(row: dict[str, Any]) -> tuple[list[float], list[str]]:
    available = row.get("_project_fallback_available") is True
    scope = row.get("_effective_geo_scope")
    return [1.0 if available else 0.0], [str(scope) if scope else "UNKNOWN"]


@dataclass
class F2MetadataState:
    base_state: Any
    bundle: str
    numeric_fields: tuple[str, ...]
    categorical_fields: tuple[str, ...]
    pipeline: Pipeline

    @classmethod
    def fit(
        cls,
        rows: list[dict[str, Any]],
        *,
        bundle: str,
        shared_category_rows: list[dict[str, Any]] | None = None,
    ) -> "F2MetadataState":
        base_state = snapshot_features_v3.SnapshotFeatureStateV3.fit(
            rows, F2_FEATURE_SET, smoothing_strength=0.0, seed=42
        )
        base_numeric, base_categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
        numeric_fields = tuple(list(base_numeric) + ["project_fallback_available"])
        categorical_fields = tuple(list(base_categorical) + ["geo_evidence_scope"])
        category_rows = list(rows) + list(shared_category_rows or [])
        provisional = cls(
            base_state,
            bundle,
            numeric_fields,
            categorical_fields,
            _pipeline(len(numeric_fields), len(categorical_fields)),
        )
        categories = _categorical_vocab(
            provisional.matrix(category_rows, training_features=False),
            n_numeric=len(numeric_fields),
        )
        state = cls(
            base_state,
            bundle,
            numeric_fields,
            categorical_fields,
            _pipeline(len(numeric_fields), len(categorical_fields), categories=categories),
        )
        matrix = state.matrix(rows, training_features=True)
        target = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
        if not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError("Project GEO metadata model requires positive train targets")
        state.pipeline.fit(matrix, np.log(target))
        return state

    def matrix(self, rows: list[dict[str, Any]], *, training_features: bool) -> np.ndarray:
        base = self.base_state.matrix(rows, training_features=training_features)
        base_numeric, base_categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
        n_base_numeric = len(base_numeric)
        numeric = base[:, :n_base_numeric]
        district_missing = base[:, n_base_numeric : n_base_numeric + 1]
        categorical = base[:, n_base_numeric + 1 :]
        extra_numeric = []
        extra_categorical = []
        for row in rows:
            numbers, categories = metadata_values(row)
            extra_numeric.append(numbers)
            extra_categorical.append(categories)
        return np.concatenate(
            [
                numeric,
                np.asarray(extra_numeric, dtype=float),
                district_missing,
                categorical,
                np.asarray(extra_categorical, dtype=object),
            ],
            axis=1,
        )

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        matrix = self.matrix(rows, training_features=False)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(np.exp(self.pipeline.predict(matrix)), dtype=float)

    def contract(self) -> dict[str, Any]:
        numeric, categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
        names = list(numeric) + ["project_fallback_available"]
        names += [f"{name}__missing" for name in names]
        names += ["district__missing"]
        names += list(self.pipeline.named_steps["preprocess"].named_transformers_["categorical"].named_steps["one_hot"].get_feature_names_out())
        return {
            "bundle": self.bundle,
            "numeric_fields": list(self.numeric_fields),
            "categorical_fields": list(self.categorical_fields),
            "feature_names_sha256": hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest(),
            "feature_count": len(names),
            "metadata_fields": ["project_fallback_available", "geo_evidence_scope"],
            "metadata_source": "effective GEO evidence scope/availability; target-free",
            "same_reference_and_smoothing": True,
        }


def _categorical_vocab(matrix: np.ndarray, *, n_numeric: int) -> list[list[str]]:
    categorical = matrix[:, n_numeric + 1 :]
    vocab: list[list[str]] = []
    for column in categorical.T:
        values = {"UNKNOWN"}
        for value in column:
            if value is None:
                continue
            text = str(value)
            if text and text.lower() != "nan":
                values.add(text)
        vocab.append(sorted(values))
    return vocab


def _pipeline(n_numeric: int, n_categorical: int, *, categories: list[list[str]] | None = None) -> Pipeline:
    numeric_indices = list(range(n_numeric))
    categorical_indices = list(range(n_numeric + 1, n_numeric + 1 + n_categorical))
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    categories=categories if categories is not None else "auto",
                ),
            ),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, numeric_indices),
            ("numeric_missing", MissingIndicator(features="all"), numeric_indices),
            ("district_missing", "passthrough", [n_numeric]),
            ("categorical", categorical, categorical_indices),
        ],
        sparse_threshold=0,
    )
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
    return Pipeline([("preprocess", preprocess), ("model", estimator)])
