"""Leakage-aware diagnostic baselines for canonical asking-price data."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


@dataclass(frozen=True, slots=True)
class ModelRow:
    """Minimum feature and target view used by MVP baselines."""

    source_listing_id: str
    district: str
    area_m2: float
    bedrooms: int
    bathrooms: int
    asking_price_vnd: int
    quality_flags: tuple[str, ...] = ()


def load_model_rows(path: Path | str) -> tuple[ModelRow, ...]:
    """Load only included canonical rows; no target-derived feature is read."""

    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT source_listing_id, district, area_m2, bedrooms, bathrooms,
                   asking_price_vnd, quality_flags
            FROM read_parquet(?)
            WHERE asking_price_vnd IS NOT NULL
              AND area_m2 IS NOT NULL
              AND bedrooms IS NOT NULL
              AND bathrooms IS NOT NULL
              AND district IS NOT NULL
            ORDER BY source_listing_id
            """,
            [str(path)],
        ).fetchall()
    return tuple(
        ModelRow(
            source_listing_id=str(row[0]),
            district=str(row[1]),
            area_m2=float(row[2]),
            bedrooms=int(row[3]),
            bathrooms=int(row[4]),
            asking_price_vnd=int(row[5]),
            quality_flags=_json_tuple(row[6]),
        )
        for row in rows
    )


def split_rows(
    rows: tuple[ModelRow, ...], *, test_size: float = 0.2, seed: int = 42
) -> tuple[tuple[ModelRow, ...], tuple[ModelRow, ...]]:
    """Create a deterministic district-stratified diagnostic holdout."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    ids = [row.source_listing_id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate source_listing_id across canonical split")
    groups: dict[str, list[ModelRow]] = defaultdict(list)
    for row in rows:
        groups[row.district].append(row)
    train: list[ModelRow] = []
    test: list[ModelRow] = []
    for district in sorted(groups):
        group = list(groups[district])
        random.Random(f"{seed}:{district}").shuffle(group)
        test_count = max(1, round(len(group) * test_size)) if len(group) >= 2 else 0
        test.extend(group[:test_count])
        train.extend(group[test_count:])
    if not train or not test:
        raise ValueError("split must produce non-empty train and test sets")
    return tuple(sorted(train, key=lambda row: row.source_listing_id)), tuple(
        sorted(test, key=lambda row: row.source_listing_id)
    )


def global_median_unit_price(train: tuple[ModelRow, ...]) -> float:
    """Compute the global unit-price median from train rows only."""

    return _median(row.asking_price_vnd / row.area_m2 for row in train)


def district_median_unit_prices(train: tuple[ModelRow, ...]) -> dict[str, float]:
    """Compute district unit-price medians from train rows only."""

    values: dict[str, list[float]] = defaultdict(list)
    for row in train:
        values[row.district].append(row.asking_price_vnd / row.area_m2)
    return {district: _median(items) for district, items in values.items()}


def predict_unit_price_baseline(
    rows: tuple[ModelRow, ...], *, unit_price: float
) -> list[float]:
    """Predict total asking price as train-derived unit price times area."""

    return [unit_price * row.area_m2 for row in rows]


def predict_district_median(
    rows: tuple[ModelRow, ...],
    *,
    district_medians: dict[str, float],
    global_median: float,
) -> list[float]:
    """Predict with district medians and a global fallback."""

    return [
        district_medians.get(row.district, global_median) * row.area_m2 for row in rows
    ]


def evaluate_predictions(
    rows: tuple[ModelRow, ...], predictions: list[float]
) -> dict[str, float]:
    """Calculate price-scale and log-scale metrics on one fixed holdout."""

    actual = [float(row.asking_price_vnd) for row in rows]
    safe_predictions = [max(1.0, value) for value in predictions]
    errors = [
        prediction - truth
        for prediction, truth in zip(safe_predictions, actual, strict=True)
    ]
    absolute = [abs(error) for error in errors]
    squared = [error * error for error in errors]
    log_errors = [
        math.log(prediction) - math.log(truth)
        for prediction, truth in zip(safe_predictions, actual, strict=True)
    ]
    actual_mean = sum(actual) / len(actual)
    total_variance = sum((truth - actual_mean) ** 2 for truth in actual)
    residual_variance = sum(error * error for error in errors)
    return {
        "mae_vnd": sum(absolute) / len(absolute),
        "mae_ty_vnd": sum(absolute) / len(absolute) / 1_000_000_000,
        "rmse_vnd": math.sqrt(sum(squared) / len(squared)),
        "rmsle": math.sqrt(
            sum(error * error for error in log_errors) / len(log_errors)
        ),
        "mdape": _median(
            abs(prediction - truth) / truth
            for prediction, truth in zip(safe_predictions, actual, strict=True)
        ),
        "r2": 1 - residual_variance / total_variance if total_variance else 0.0,
    }


def transform_target(price_vnd: int | float) -> float:
    """Transform a positive asking price to natural-log space."""

    if price_vnd <= 0:
        raise ValueError("asking price must be positive")
    return math.log(price_vnd)


def inverse_transform_target(log_price: float) -> float:
    """Return a positive VND prediction from natural-log space."""

    return math.exp(log_price)


def run_baseline_suite(
    rows: tuple[ModelRow, ...], *, seed: int = 42, test_size: float = 0.2
) -> dict[str, Any]:
    """Run B0/B1, Ridge, and HistGradientBoosting on one fixed split."""

    train, test = split_rows(rows, test_size=test_size, seed=seed)
    global_median = global_median_unit_price(train)
    district_medians = district_median_unit_prices(train)
    predictions: dict[str, list[float]] = {
        "B0_global_median_unit_price": predict_unit_price_baseline(
            test, unit_price=global_median
        ),
        "B1_district_median_unit_price": predict_district_median(
            test, district_medians=district_medians, global_median=global_median
        ),
    }
    predictions.update(_fit_sklearn_models(train, test, seed=seed))
    metrics = {
        name: evaluate_predictions(test, values) for name, values in predictions.items()
    }
    best_name = min(metrics, key=lambda name: metrics[name]["mae_vnd"])
    simple_names = tuple(predictions)[:2]
    strongest_simple = min(simple_names, key=lambda name: metrics[name]["mae_vnd"])
    best_predictions = predictions[best_name]
    report = {
        "seed": seed,
        "test_size": test_size,
        "split_strategy": (
            "deterministic district-stratified holdout; unique source IDs; "
            "MVP diagnostic split, not temporal validation"
        ),
        "train_size": len(train),
        "test_size_rows": len(test),
        "train_district_counts": dict(
            sorted(Counter(row.district for row in train).items())
        ),
        "test_district_counts": dict(
            sorted(Counter(row.district for row in test).items())
        ),
        "train_global_median_unit_price_vnd": global_median,
        "train_district_median_unit_price_vnd": dict(sorted(district_medians.items())),
        "models": metrics,
        "best_model": best_name,
        "strongest_simple_baseline": strongest_simple,
        "improvement_vs_strongest_simple_mae_rate": (
            (metrics[strongest_simple]["mae_vnd"] - metrics[best_name]["mae_vnd"])
            / metrics[strongest_simple]["mae_vnd"]
            if metrics[strongest_simple]["mae_vnd"]
            else 0.0
        ),
        "best_model_errors": _error_rows(test, best_predictions),
        "interpretation": {
            "target": (
                "total Hanoi apartment asking price, not transaction price or "
                "fair market value"
            ),
            "features": ["area_m2", "bedrooms", "bathrooms", "district"],
            "aggregate_target_leakage_control": (
                "B0/B1 medians are computed from train only"
            ),
            "limitations": [
                "The sample is small and from a short acquisition window.",
                (
                    "Random district-stratified results may be optimistic versus "
                    "future temporal/property-disjoint validation."
                ),
                "No causal feature interpretation is made.",
            ],
        },
    }
    return report


def _fit_sklearn_models(
    train: tuple[ModelRow, ...], test: tuple[ModelRow, ...], *, seed: int
) -> dict[str, list[float]]:
    """Fit deliberately small regularized and boosting diagnostics."""

    try:
        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as error:  # pragma: no cover - exercised by CLI environment
        raise RuntimeError(
            "Baseline ML requires the optional dependency: pip install -e '.[dev,ml]'"
        ) from error

    x_train = _feature_matrix(train)
    x_test = _feature_matrix(test)
    y_train = np.array([transform_target(row.asking_price_vnd) for row in train])
    encoder_kwargs = {"handle_unknown": "ignore"}
    try:
        encoder = OneHotEncoder(sparse_output=False, **encoder_kwargs)
    except TypeError:  # pragma: no cover - compatibility with older sklearn
        encoder = OneHotEncoder(sparse=False, **encoder_kwargs)
    preprocess = ColumnTransformer(
        [("numeric", StandardScaler(), [0, 1, 2]), ("district", encoder, [3])],
        sparse_threshold=0,
    )
    ridge = Pipeline([("preprocess", preprocess), ("model", Ridge(alpha=10.0))])
    ridge.fit(x_train, y_train)
    ridge_predictions = [
        inverse_transform_target(value) for value in ridge.predict(x_test)
    ]

    tree_encoder = OneHotEncoder(
        sparse_output=False if "sparse_output" in encoder.get_params() else True,
        handle_unknown="ignore",
    )
    tree_preprocess = ColumnTransformer(
        [("numeric", "passthrough", [0, 1, 2]), ("district", tree_encoder, [3])],
        sparse_threshold=0,
    )
    tree = Pipeline(
        [
            ("preprocess", tree_preprocess),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=100,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    tree.fit(x_train, y_train)
    tree_predictions = [
        inverse_transform_target(value) for value in tree.predict(x_test)
    ]
    return {
        "B2_ridge_log_price": ridge_predictions,
        "B3_hist_gradient_boosting": tree_predictions,
    }


def _feature_matrix(rows: tuple[ModelRow, ...]) -> list[list[Any]]:
    return [[row.area_m2, row.bedrooms, row.bathrooms, row.district] for row in rows]


def _error_rows(
    rows: tuple[ModelRow, ...], predictions: list[float]
) -> dict[str, list[dict[str, Any]]]:
    values = []
    for row, prediction in zip(rows, predictions, strict=True):
        actual = row.asking_price_vnd
        absolute = abs(prediction - actual)
        values.append(
            {
                "source_listing_id": row.source_listing_id,
                "district": row.district,
                "area_m2": row.area_m2,
                "bedrooms": row.bedrooms,
                "bathrooms": row.bathrooms,
                "actual_asking_price_vnd": actual,
                "predicted_asking_price_vnd": round(prediction, 2),
                "absolute_error_vnd": round(absolute, 2),
                "percentage_error": absolute / actual if actual else None,
                "quality_flags": list(row.quality_flags),
            }
        )
    worst = sorted(values, key=lambda item: item["absolute_error_vnd"], reverse=True)
    best = sorted(values, key=lambda item: item["absolute_error_vnd"])
    return {"top_10_worst": worst[:10], "top_10_best_or_median": best[:10]}


def _json_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return ("quality_flag_parse_error",)
    return tuple(str(item) for item in parsed) if isinstance(parsed, list) else ()


def _median(values: Any) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("median requires at least one value")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2
