"""Alternative targets and losses on the frozen U1 feature pipeline."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts.run_ppsqm_feature_models import build_pipeline, fit_predictor

CONFIG = {"params": {"n_estimators": 320, "min_samples_leaf": 3, "max_features": 0.8}}
CANDIDATES = ("log_ppsqm", "total_price", "area_weighted_ppsqm", "absolute_total_price")


def mae_multiplier(truth, prediction):
    """Select a bounded global multiplier by validation absolute error."""
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if (
        truth.size == 0
        or truth.shape != prediction.shape
        or not np.isfinite(truth).all()
        or not np.isfinite(prediction).all()
        or (truth <= 0).any()
        or (prediction <= 0).any()
    ):
        raise ValueError("Calibration requires matching positive finite arrays")
    ratios = truth / prediction
    order = np.argsort(ratios)
    middle = np.searchsorted(np.cumsum(prediction[order]), prediction.sum() / 2)
    return float(np.clip(ratios[order][middle], 0.95, 1.05))


class ScaledU1Predictor:
    def __init__(self, model, multiplier):
        self.model = model
        self.multiplier = multiplier

    def predict(self, features):
        return self.model.predict(features) * self.multiplier


class AlternativeU1Predictor:
    """Expose VND/m² predictions consistently across target representations."""

    def __init__(self, pipeline, target):
        self.pipeline = pipeline
        self.target = target

    def predict(self, features):
        prediction = np.asarray(self.pipeline.predict(features), dtype=float)
        if self.target in {"total_price", "absolute_total_price"}:
            prediction = (
                prediction * 1e9 / np.exp(features.area_log.to_numpy(dtype=float))
            )
        else:
            prediction = prediction * 1e6
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError("Alternative U1 produced invalid unit-price predictions")
        return prediction


def fit_alternative(name, contract, features, rows):
    if name not in CANDIDATES:
        raise ValueError("Unknown U1 learning candidate")
    if name == "log_ppsqm":
        return fit_predictor(
            "ExtraTreesRegressor",
            CONFIG,
            contract,
            "U1_rooms_attributes",
            42,
            features,
            rows,
        )
    pipeline = build_pipeline(
        "ExtraTreesRegressor", CONFIG, contract, "U1_rooms_attributes", 42
    )
    price = np.asarray([row["asking_price_vnd"] for row in rows], dtype=float)
    area = np.asarray([row["area_m2"] for row in rows], dtype=float)
    fit_params = {"features__cluster_ids": [row["property_cluster_id"] for row in rows]}
    if name == "area_weighted_ppsqm":
        target = price / area / 1e6
        fit_params["regressor__sample_weight"] = area / area.mean()
    else:
        target = price / 1e9
    if name == "absolute_total_price":
        pipeline.set_params(
            regressor=HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=200,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42,
            )
        )
    pipeline.fit(features, target, **fit_params)
    return AlternativeU1Predictor(pipeline, name)
