"""Price-free structural engineering and explicitly unit-priced prediction."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOM_FEATURES = (
    "area_per_bedroom",
    "bedrooms_per_100sqm",
    "bathrooms_per_100sqm",
    "bathrooms_per_bedroom",
    "studio_zero_observed",
)
FLOOR_FEATURES = (
    "floor_exact",
    "floor_per_100sqm",
    "floor_x_log_area",
    "floor_x_log_lake_distance",
)
CONTEXT_FEATURES = ("area_vs_context_median_log", "area_context_support_log1p")


class UnitPriceFeatureBuilder(TransformerMixin, BaseEstimator):
    """Only covariates are accepted. Group medians use areas, never prices."""

    def __init__(self, logical_order, arm="U0_base"):
        self.logical_order = logical_order
        self.arm = arm

    def _validate(self, X):
        if not isinstance(X, pd.DataFrame) or tuple(X.columns) != tuple(
            self.logical_order
        ):
            raise ValueError(
                "unit_price_input_feature_order_or_target_column_violation"
            )
        if not np.isfinite(X.area_log.astype(float)).all():
            raise ValueError("area_log_required_finite")

    def _keys(self, row):
        p, city, district = (str(row[f]) for f in ["project_id", "city", "district"])
        keys = []
        if p not in {"UNKNOWN", "RARE_PROJECT"}:
            keys.append(("project", p))
        if city != "UNKNOWN" and district != "UNKNOWN":
            keys.append(("city_district", city, district))
        if city != "UNKNOWN":
            keys.append(("city", city))
        return [*keys, ("global",)]

    def fit(self, X, y=None, *, cluster_ids=None):
        self._validate(X)
        if self.arm not in {
            "U0_base",
            "U1_rooms_attributes",
            "U2_floor_interactions",
            "U3_area_context",
        }:
            raise ValueError("unknown_feature_arm")
        self.context_ = {}
        if self.arm == "U3_area_context":
            if cluster_ids is None or len(cluster_ids) != len(X):
                raise ValueError("fit_cluster_ids_required")
            buckets = defaultdict(list)
            seen = set()
            for (_, row), cluster in zip(X.iterrows(), cluster_ids, strict=True):
                if cluster in seen:
                    continue
                seen.add(cluster)
                for key in self._keys(row):
                    buckets[key].append(float(row.area_log))
            minimum = {"project": 20, "city_district": 30, "city": 50, "global": 1}
            for key, v in buckets.items():
                if len(v) >= minimum[key[0]]:
                    self.context_[key] = (float(np.median(v)), len(v))
        return self

    def get_feature_names_out(self, input_features=None):
        extra = []
        if self.arm != "U0_base":
            extra.extend(ROOM_FEATURES)
        if self.arm in {"U2_floor_interactions", "U3_area_context"}:
            extra.extend(FLOOR_FEATURES)
        if self.arm == "U3_area_context":
            extra.extend([*CONTEXT_FEATURES, "area_context_level"])
        return np.array([*self.logical_order, *extra], dtype=object)

    def transform(self, X):
        self._validate(X)
        out = X.copy()
        if self.arm == "U0_base":
            return out
        area = np.exp(out.area_log.astype(float))
        beds = pd.to_numeric(out.bedrooms, errors="coerce")
        baths = pd.to_numeric(out.bathrooms, errors="coerce")
        positive = beds.where(beds > 0)
        out["area_per_bedroom"] = area / positive
        out["bedrooms_per_100sqm"] = beds / area * 100
        out["bathrooms_per_100sqm"] = baths / area * 100
        out["bathrooms_per_bedroom"] = baths / positive
        out["studio_zero_observed"] = (beds == 0).astype(float)
        if self.arm in {"U2_floor_interactions", "U3_area_context"}:

            def exact(v):
                m = re.fullmatch(r"exact_(\d{1,2})", str(v))
                return float(m[1]) if m and 1 <= int(m[1]) <= 90 else np.nan

            floor = out.listing_floor.map(exact)
            out["floor_exact"] = floor
            out["floor_per_100sqm"] = floor / area * 100
            out["floor_x_log_area"] = floor * out.area_log.astype(float)
            out["floor_x_log_lake_distance"] = floor * np.log1p(
                pd.to_numeric(out.distance_lake_m, errors="coerce")
            )
        if self.arm == "U3_area_context":
            medians = []
            support = []
            levels = []
            for _, row in out.iterrows():
                key = next(k for k in self._keys(row) if k in self.context_)
                value, n = self.context_[key]
                medians.append(value)
                support.append(n)
                levels.append(key[0])
            out["area_vs_context_median_log"] = out.area_log.astype(float) - medians
            out["area_context_support_log1p"] = np.log1p(support)
            out["area_context_level"] = levels
        return out


class UnitPricePredictor(BaseEstimator):
    """Saved public predict returns VND/m²; total price is explicit separately."""

    def __init__(self, pipeline, logical_order):
        self.pipeline = pipeline
        self.logical_order = logical_order
        self.prediction_unit_ = "VND/m2"

    def predict_log_ppsqm(self, X):
        return np.asarray(self.pipeline.predict(X), dtype=float)

    def predict(self, X):
        prediction = np.exp(self.predict_log_ppsqm(X))
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError("invalid_unit_price_prediction")
        return prediction

    def predict_total_price(self, X):
        return self.predict(X) * np.exp(X.area_log.astype(float).to_numpy())
