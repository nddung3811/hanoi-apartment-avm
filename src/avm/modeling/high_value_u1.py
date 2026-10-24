"""High-value specialists with routing that never reads query target prices."""

import numpy as np

from avm.modeling.structural_u1 import (
    NativeU1Features,
    StructuralU1Predictor,
    fit_structural,
)

THRESHOLD = 20e9
EXPERTS = ("extra_log_unit", "cat_total_mae")
ROUTES = ("base20", "probability")
STRENGTHS = (0.5, 1.0)


def high_value_mask(rows, size):
    prices = np.asarray([r["asking_price_vnd"] for r in rows], dtype=float)
    if len(prices) != size or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Fit targets must align with features and be positive finite")
    return prices >= THRESHOLD


class HighValueGate:
    """Train a classifier on fit labels; infer membership from covariates only."""

    def __init__(self, feature_contract):
        self.feature_contract = feature_contract

    def fit(self, features, rows):
        from catboost import CatBoostClassifier

        mask = high_value_mask(rows, len(features))
        if not mask.any() or mask.all():
            raise ValueError("Gate requires both fit classes")
        self.builder = NativeU1Features(self.feature_contract).fit(
            features, [r["property_cluster_id"] for r in rows]
        )
        self.model = CatBoostClassifier(
            iterations=300,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=10,
            loss_function="Logloss",
            random_seed=42,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        self.model.fit(
            self.builder.transform(features),
            mask.astype(int),
            cat_features=self.builder.categorical,
        )
        return self

    def predict_probability(self, features):
        probability = np.asarray(
            self.model.predict_proba(self.builder.transform(features))
        )[:, 1]
        if (
            not np.isfinite(probability).all()
            or ((probability < 0) | (probability > 1)).any()
        ):
            raise ValueError("Gate produced invalid probabilities")
        return probability


def fit_experts(feature_contract, features, rows):
    """Use high-value fit rows only; references were constructed on permitted fit."""
    from catboost import CatBoostRegressor

    mask = high_value_mask(rows, len(features))
    if mask.sum() < 20:
        raise ValueError("Specialists require at least 20 high-value fit observations")
    high_rows = [row for row, keep in zip(rows, mask, strict=True) if keep]
    high_x = features.loc[mask]
    extra = fit_structural("u1_baseline", feature_contract, high_x, high_rows)
    builder = NativeU1Features(feature_contract).fit(
        high_x, [row["property_cluster_id"] for row in high_rows]
    )
    model = CatBoostRegressor(
        iterations=400,
        depth=4,
        learning_rate=0.04,
        l2_leaf_reg=10,
        loss_function="MAE",
        random_seed=42,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        builder.transform(high_x),
        np.array([r["asking_price_vnd"] for r in high_rows]) / 1e9,
        cat_features=builder.categorical,
    )
    return {
        "extra_log_unit": extra,
        "cat_total_mae": StructuralU1Predictor(model, builder, "total"),
    }


def route_weight(base_unit, probability, area, route, strength):
    base, probability, area = (
        np.asarray(v, dtype=float) for v in (base_unit, probability, area)
    )
    if (
        route not in ROUTES
        or strength not in STRENGTHS
        or base.ndim != 1
        or base.shape != probability.shape
        or base.shape != area.shape
        or not all(np.isfinite(v).all() for v in (base, probability, area))
        or (base <= 0).any()
        or (area <= 0).any()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Invalid routing inputs")
    gate = (
        (base * area >= THRESHOLD).astype(float) if route == "base20" else probability
    )
    return strength * gate


def mix_units(base_unit, specialist_unit, probability, area, route, strength):
    weight = route_weight(base_unit, probability, area, route, strength)
    specialist = np.asarray(specialist_unit, dtype=float)
    if (
        specialist.shape != weight.shape
        or not np.isfinite(specialist).all()
        or (specialist <= 0).any()
    ):
        raise ValueError("Invalid specialist predictions")
    return (1 - weight) * np.asarray(base_unit) + weight * specialist


class HighValueU1Predictor:
    def __init__(self, base, expert, gate, route, strength):
        self.base, self.expert, self.gate = base, expert, gate
        self.route, self.strength = route, strength

    def predict(self, features):
        return mix_units(
            self.base.predict(features),
            self.expert.predict(features),
            self.gate.predict_probability(features),
            np.exp(features.area_log.to_numpy(dtype=float)),
            self.route,
            self.strength,
        )
