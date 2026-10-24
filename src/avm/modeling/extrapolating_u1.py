"""Regularized hedonic log-unit-price models with covariate-only extrapolation."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling.high_value_u1 import mix_units

NUMERIC = (
    "area_log",
    "bedrooms",
    "bathrooms",
    "distance_primary_center_m",
    "distance_major_road_m",
    "distance_airport_m",
    "distance_coast_m",
    "distance_lake_m",
    "distance_river_m",
    "poi_density_1km",
    "poi_diversity_1km",
    "road_density_1km",
    "parks_1km",
    "schools_1km",
    "hospitals_2km",
    "malls_3km",
    "urban_rail_stations_2km",
    "cultural_pois_3km",
)
CATEGORICAL = (
    "city",
    "district",
    "project_id",
    "listing_furniture",
    "listing_legal_status_claim",
    "area_basis",
)


class HedonicUnitPredictor:
    def __init__(self, input_columns, minimum_price, alpha):
        self.input_columns = tuple(input_columns)
        self.minimum_price, self.alpha = minimum_price, alpha

    def frame(self, features):
        if tuple(features.columns) != self.input_columns:
            raise ValueError("Hedonic input order or target column violation")
        frame = features.loc[:, list(NUMERIC + CATEGORICAL)].copy()
        for column in NUMERIC:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if column.startswith("distance_") or column not in {
                "area_log",
                "bedrooms",
                "bathrooms",
            }:
                frame[column] = np.log1p(frame[column].where(frame[column] >= 0))
        if not np.isfinite(frame.area_log.to_numpy(dtype=float)).all():
            raise ValueError("Finite query area is required")
        for column in CATEGORICAL:
            frame[column] = frame[column].fillna("UNKNOWN").astype(str)
        return frame

    def fit(self, features, rows):
        frame = self.frame(features)
        price = np.array([r["asking_price_vnd"] for r in rows], dtype=float)
        area = np.array([r["area_m2"] for r in rows], dtype=float)
        if (
            len(price) != len(frame)
            or not np.isfinite(price).all()
            or not np.isfinite(area).all()
            or (price <= 0).any()
            or (area <= 0).any()
            or not np.allclose(np.exp(frame.area_log.astype(float)), area, rtol=1e-12)
        ):
            raise ValueError("Hedonic fit target/area alignment violation")
        eligible = price >= self.minimum_price
        if eligible.sum() < 20:
            raise ValueError("At least 20 eligible fit observations are required")
        self.model = Pipeline(
            [
                (
                    "features",
                    ColumnTransformer(
                        [
                            (
                                "numeric",
                                Pipeline(
                                    [
                                        (
                                            "imputer",
                                            SimpleImputer(
                                                strategy="median",
                                                add_indicator=True,
                                                keep_empty_features=True,
                                            ),
                                        ),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                                list(NUMERIC),
                            ),
                            (
                                "categorical",
                                OneHotEncoder(handle_unknown="ignore", min_frequency=3),
                                list(CATEGORICAL),
                            ),
                        ]
                    ),
                ),
                (
                    "regressor",
                    Ridge(alpha=self.alpha, solver="lsqr", tol=1e-8, max_iter=5000),
                ),
            ]
        )
        self.model.fit(frame.loc[eligible], np.log(price[eligible] / area[eligible]))
        self.fit_n = int(eligible.sum())
        scale = (
            self.model.named_steps["features"]
            .named_transformers_["numeric"]
            .named_steps["scale"]
            .scale_[0]
        )
        self.total_area_elasticity = float(
            1 + self.model.named_steps["regressor"].coef_[0] / scale
        )
        return self

    def predict(self, features):
        unit_price = np.exp(self.model.predict(self.frame(features)))
        if not np.isfinite(unit_price).all() or (unit_price <= 0).any():
            raise ValueError("Invalid extrapolating unit price")
        return unit_price


class RoutedHedonicPredictor:
    def __init__(self, base, expert, strength):
        self.base, self.expert, self.strength = base, expert, strength

    def predict(self, features):
        base = self.base.predict(features)
        return mix_units(
            base,
            self.expert.predict(features),
            np.zeros(len(features)),
            np.exp(features.area_log.to_numpy(dtype=float)),
            "base20",
            self.strength,
        )
