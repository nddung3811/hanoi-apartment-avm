"""Metrics copied into reusable evaluation primitives with historical definitions."""

from __future__ import annotations

import math
import random
from typing import Any


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile_empty")
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return (
        ordered[lower]
        if lower == upper
        else ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    )


def compute_metrics(y_true: list[float], predictions: list[float]) -> dict[str, Any]:
    if len(y_true) != len(predictions) or not y_true:
        raise ValueError("metric_length_or_empty")
    errors = [
        float(pred) - float(actual)
        for actual, pred in zip(y_true, predictions, strict=True)
    ]
    absolute = [abs(error) for error in errors]
    nonzero = [
        (float(actual), error)
        for actual, error in zip(y_true, errors, strict=True)
        if float(actual) != 0.0
    ]
    ape = [abs(error) / abs(actual) for actual, error in nonzero]
    mean_actual = sum(float(actual) for actual in y_true) / len(y_true)
    total = sum((float(actual) - mean_actual) ** 2 for actual in y_true)
    residual = sum(error * error for error in errors)
    ordered_ape = sorted(ape)

    def quantile(q: float) -> float | None:
        return _quantile(ordered_ape, q) if ordered_ape else None

    return {
        "n": len(y_true),
        "mae": sum(absolute) / len(absolute),
        "rmse": math.sqrt(residual / len(errors)),
        "mape": sum(ape) / len(ape) if ape else None,
        "mdape": quantile(0.5),
        "r2": 1.0 - residual / total if total else None,
        "ape_quantiles": {
            "p50": quantile(0.5),
            "p90": quantile(0.9),
            "p95": quantile(0.95),
        },
        "within_20pct": sum(value <= 0.2 for value in ape) / len(ape) if ape else None,
        "ape_n_nonzero_target": len(ape),
    }


def cluster_bootstrap(
    rows: list[dict[str, Any]],
    labels: list[float],
    predictions: list[float],
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    if not (len(rows) == len(labels) == len(predictions)):
        raise ValueError("bootstrap_length_mismatch")
    clusters: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if row.get("property_cluster_id") is None:
            raise ValueError("bootstrap_missing_property_cluster_id")
        clusters.setdefault(str(row["property_cluster_id"]), []).append(index)
    keys = sorted(clusters)
    if not keys:
        raise ValueError("bootstrap_empty")
    rng = random.Random(seed)
    samples = []
    for _ in range(n_bootstrap):
        chosen = [rng.choice(keys) for _ in keys]
        indexes = [index for key in chosen for index in clusters[key]]
        samples.append(
            compute_metrics(
                [labels[i] for i in indexes], [predictions[i] for i in indexes]
            )
        )
    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "cluster_count": len(keys),
        "mae": {
            "p05": _quantile([item["mae"] for item in samples], 0.05),
            "p50": _quantile([item["mae"] for item in samples], 0.5),
            "p95": _quantile([item["mae"] for item in samples], 0.95),
        },
    }
