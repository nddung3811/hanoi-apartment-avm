"""Reference-anchored models and native categorical features for snapshot AVM."""

import numpy as np
import pandas as pd

from avm.modeling.unit_price_features import UnitPriceFeatureBuilder
from scripts.run_ppsqm_feature_models import build_pipeline, fit_predictor

BASE_CONFIG = {
    "params": {"n_estimators": 320, "min_samples_leaf": 3, "max_features": 0.8}
}
CANDIDATES = (
    "u1_baseline",
    "reference_only",
    "extra_reference_residual",
    "cat_absolute_total",
    "cat_weighted_reference_residual",
    "lgb_weighted_reference_residual",
)


class NativeU1Features:
    """Learn categorical vocabulary only from fit rows and retain missingness."""

    def __init__(self, contract):
        self.contract = contract
        self.builder = UnitPriceFeatureBuilder(
            contract.logical_order, "U1_rooms_attributes"
        )

    def frame(self, features):
        frame = self.builder.transform(features).copy()
        frame["city_district"] = (
            frame.city.astype(str) + " / " + frame.district.astype(str)
        )
        frame["room_missing_count"] = (
            frame[["bedrooms", "bathrooms"]].isna().sum(axis=1)
        )
        frame["project_reference_available"] = (
            frame.reference_fallback_level == "project"
        ).astype(int)
        for name in self.contract.numeric_columns:
            frame[name] = pd.to_numeric(frame[name], errors="raise")
            if name.startswith("distance_"):
                frame[name] = np.log1p(frame[name].where(frame[name] >= 0))
        for name in (*self.contract.categorical_columns, "city_district"):
            frame[name] = frame[name].fillna("UNKNOWN").astype(str)
        for name in frame.columns.difference(
            [*self.contract.categorical_columns, "city_district"]
        ):
            frame[name] = pd.to_numeric(frame[name], errors="raise")
        return frame

    def fit(self, features, cluster_ids):
        self.builder.fit(features, cluster_ids=cluster_ids)
        frame = self.frame(features)
        self.categorical = [*self.contract.categorical_columns, "city_district"]
        self.categories = {
            name: sorted(frame[name].unique()) for name in self.categorical
        }
        self.columns = list(frame.columns)
        return self

    def transform(self, features, *, category_dtype=False):
        frame = self.frame(features).loc[:, self.columns]
        if category_dtype:
            for name in self.categorical:
                frame[name] = pd.Categorical(
                    frame[name].where(frame[name].isin(self.categories[name])),
                    categories=self.categories[name],
                )
        return frame


class StructuralU1Predictor:
    def __init__(self, model, feature_builder, target, category_dtype=False):
        self.model = model
        self.feature_builder = feature_builder
        self.target = target
        self.category_dtype = category_dtype

    def predict(self, features):
        if self.target == "reference":
            prediction = np.exp(features.reference_ppsqm_log.to_numpy(dtype=float))
        else:
            transformed = (
                self.feature_builder.transform(
                    features, category_dtype=self.category_dtype
                )
                if self.feature_builder is not None
                else features
            )
            values = np.asarray(self.model.predict(transformed), dtype=float)
            if self.target == "total":
                prediction = (
                    values * 1e9 / np.exp(features.area_log.to_numpy(dtype=float))
                )
            else:
                prediction = np.exp(
                    values + features.reference_ppsqm_log.to_numpy(dtype=float)
                )
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError("Structural U1 produced invalid unit prices")
        return prediction


def fit_structural(name, contract, features, rows):
    if name not in CANDIDATES:
        raise ValueError("Unknown structural candidate")
    if name == "u1_baseline":
        return fit_predictor(
            "ExtraTreesRegressor",
            BASE_CONFIG,
            contract,
            "U1_rooms_attributes",
            42,
            features,
            rows,
        )
    if name == "reference_only":
        return StructuralU1Predictor(None, None, "reference")
    price = np.asarray([row["asking_price_vnd"] for row in rows], dtype=float)
    area = np.asarray([row["area_m2"] for row in rows], dtype=float)
    residual = np.log(price / area) - features.reference_ppsqm_log.to_numpy(dtype=float)
    clusters = [row["property_cluster_id"] for row in rows]
    if name == "extra_reference_residual":
        model = build_pipeline(
            "ExtraTreesRegressor", BASE_CONFIG, contract, "U1_rooms_attributes", 42
        )
        model.fit(features, residual, features__cluster_ids=clusters)
        return StructuralU1Predictor(model, None, "residual")
    builder = NativeU1Features(contract).fit(features, clusters)
    reference_total = np.exp(features.reference_ppsqm_log.to_numpy(dtype=float)) * area
    weights = reference_total / np.median(reference_total)
    if name.startswith("cat_"):
        from catboost import CatBoostRegressor

        model = CatBoostRegressor(
            iterations=600,
            depth=6,
            learning_rate=0.04,
            loss_function="MAE",
            l2_leaf_reg=5,
            random_seed=42,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        total_target = name == "cat_absolute_total"
        model.fit(
            builder.transform(features),
            price / 1e9 if total_target else residual,
            cat_features=builder.categorical,
            sample_weight=None if total_target else weights,
        )
        return StructuralU1Predictor(
            model, builder, "total" if total_target else "residual"
        )
    from lightgbm import LGBMRegressor

    model = LGBMRegressor(
        n_estimators=500,
        num_leaves=15,
        learning_rate=0.035,
        min_child_samples=20,
        reg_lambda=2,
        objective="regression_l1",
        random_state=42,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(
        builder.transform(features, category_dtype=True),
        residual,
        sample_weight=weights,
        categorical_feature=builder.categorical,
    )
    return StructuralU1Predictor(model, builder, "residual", category_dtype=True)
