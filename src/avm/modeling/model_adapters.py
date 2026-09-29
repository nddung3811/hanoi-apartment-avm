"""Small CPU-only model adapters for the gated offline AVM workbench."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

from avm.modeling.baselines import ModelRow

BASELINE_NAMES = (
    "B0_global_median_unit_price",
    "B1_district_median_unit_price",
)
LEARNED_MODELS = {
    "B2_ridge_log_price": "sklearn",
    "B3_hist_gradient_boosting": "sklearn",
    "B4_random_forest": "sklearn",
    "B5_xgboost": "xgboost",
    "B6_lightgbm": "lightgbm",
    "B7_catboost": "catboost",
    "B8_sklearn_mlp": "sklearn",
    "B9_pytorch_mlp": "torch",
}
MODEL_NAMES = (*BASELINE_NAMES, *LEARNED_MODELS)


def model_availability(names: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Report missing extras before fitting; do not silently drop models."""

    status: dict[str, dict[str, str]] = {}
    for name in names:
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        dependency = LEARNED_MODELS.get(name)
        if dependency is None or importlib.util.find_spec(dependency) is not None:
            status[name] = {"status": "available"}
        else:
            status[name] = {
                "status": "unavailable",
                "reason": f"Optional package {dependency} is not installed",
            }
    return status


def predict_learned(
    name: str,
    train: tuple[ModelRow, ...],
    holdout: tuple[ModelRow, ...],
    *,
    seed: int,
) -> list[float]:
    """Fit one named model on train-only core features and predict log-price."""

    if name not in LEARNED_MODELS:
        raise ValueError(f"Unknown learned model: {name}")
    if not train or not holdout:
        raise ValueError("Train and holdout must be non-empty")
    if name == "B9_pytorch_mlp":
        return _predict_torch_mlp(train, holdout, seed=seed)

    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import (
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    x_train = _matrix(train)
    x_holdout = _matrix(holdout)
    y_train = np.log([row.asking_price_vnd for row in train])
    scaled = name in {"B2_ridge_log_price", "B8_sklearn_mlp"}
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler() if scaled else "passthrough", [0, 1, 2]),
            (
                "district",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [3],
            ),
        ],
        sparse_threshold=0,
    )
    estimator: Any
    if name == "B2_ridge_log_price":
        estimator = Ridge(alpha=10.0)
    elif name == "B3_hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=seed,
        )
    elif name == "B4_random_forest":
        estimator = RandomForestRegressor(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=seed,
        )
    elif name == "B5_xgboost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
    elif name == "B6_lightgbm":
        from lightgbm import LGBMRegressor

        estimator = LGBMRegressor(
            n_estimators=160,
            num_leaves=15,
            min_child_samples=5,
            learning_rate=0.05,
            n_jobs=1,
            random_state=seed,
            verbosity=-1,
        )
    elif name == "B7_catboost":
        from catboost import CatBoostRegressor

        estimator = CatBoostRegressor(
            iterations=160,
            depth=5,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        estimator = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            max_iter=200,
            random_state=seed,
        )
    pipeline = Pipeline([("preprocess", preprocess), ("model", estimator)])
    if name == "B8_sklearn_mlp":
        target_center = float(y_train.mean())
        target_scale = max(float(y_train.std()), 1.0)
        pipeline.fit(x_train, (y_train - target_center) / target_scale)
        return _from_log_prices(
            pipeline.predict(x_holdout) * target_scale + target_center
        )
    pipeline.fit(x_train, y_train)
    return _from_log_prices(pipeline.predict(x_holdout))


def _predict_torch_mlp(
    train: tuple[ModelRow, ...], holdout: tuple[ModelRow, ...], *, seed: int
) -> list[float]:
    import numpy as np
    import torch
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), [0, 1, 2]),
            (
                "district",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [3],
            ),
        ],
        sparse_threshold=0,
    )
    x_train = np.asarray(preprocess.fit_transform(_matrix(train)), dtype="float32")
    x_holdout = np.asarray(preprocess.transform(_matrix(holdout)), dtype="float32")
    y_train = np.log([row.asking_price_vnd for row in train]).astype("float32")
    target_center = float(y_train.mean())
    target_scale = max(float(y_train.std()), 1.0)
    y_train = (y_train - target_center) / target_scale
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = torch.nn.MSELoss()
    features = torch.from_numpy(x_train)
    target = torch.from_numpy(y_train).reshape(-1, 1)
    model.train()
    for _ in range(120):
        optimizer.zero_grad()
        loss = loss_fn(model(features), target)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(x_holdout)).reshape(-1).tolist()
    return _from_log_prices(
        [value * target_scale + target_center for value in predictions]
    )


def _matrix(rows: tuple[ModelRow, ...]) -> list[list[Any]]:
    return [[row.area_m2, row.bedrooms, row.bathrooms, row.district] for row in rows]


def _from_log_prices(values: Any) -> list[float]:
    predictions = [math.exp(float(value)) for value in values]
    if any(not math.isfinite(value) or value <= 0 for value in predictions):
        raise ValueError("Model produced a non-finite or non-positive prediction")
    return predictions
