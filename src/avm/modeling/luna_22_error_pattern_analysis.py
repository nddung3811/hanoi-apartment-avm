"""Read-only error-pattern analysis helpers for TASK22.

This module deliberately contains no estimator, fit, or feature-building code.  It
operates on already materialized OOF predictions and target-free overlays.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

import numpy as np


TAIL_TIE_TOL_PCT = 1e-9
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPETITIONS = 1000


def finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def text_or_unknown(value: Any) -> str:
    if value is None:
        return "UNKNOWN"
    text = str(value).strip()
    return text if text else "UNKNOWN"


def linear_percentile(values: Iterable[float], q: float) -> float | None:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return None
    return float(np.percentile(array, q, method="linear"))


def weighted_percentile(values: Iterable[float], weights: Iterable[float], q: float) -> float | None:
    pairs = sorted((float(v), float(w)) for v, w in zip(values, weights) if math.isfinite(float(v)) and float(w) > 0)
    if not pairs:
        return None
    x = np.asarray([item[0] for item in pairs], dtype=float)
    w = np.asarray([item[1] for item in pairs], dtype=float)
    cumulative = np.cumsum(w)
    target = float(q) / 100.0 * float(cumulative[-1])
    return float(np.interp(target, cumulative, x))


def safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator / denominator)


def error_record(base: Mapping[str, Any], *, y: float, prediction: float) -> dict[str, Any]:
    if not math.isfinite(y) or y <= 0 or not math.isfinite(prediction):
        raise ValueError("TASK22 requires finite positive target and prediction")
    error = float(prediction - y)
    ape = abs(error) / y * 100.0
    return {
        **dict(base),
        "target_vnd": float(y),
        "prediction_vnd": float(prediction),
        "ae_vnd": abs(error),
        "signed_error_vnd": error,
        "ape_pct": ape,
        "signed_pct_error": error / y * 100.0,
    }


def cluster_weights(records: list[Mapping[str, Any]]) -> list[float]:
    counts = Counter(text_or_unknown(row.get("property_cluster_id")) for row in records)
    return [1.0 / counts[text_or_unknown(row.get("property_cluster_id"))] for row in records]


def _metric_values(records: list[Mapping[str, Any]], field: str) -> list[float]:
    return [float(row[field]) for row in records]


def metric_summary(
    records: list[Mapping[str, Any]],
    *,
    tail_threshold_pct: float,
    all_tail_count: int,
    all_rows: int,
    tail_tie_tolerance_pct: float = TAIL_TIE_TOL_PCT,
) -> dict[str, Any]:
    n = len(records)
    clusters = {text_or_unknown(row.get("property_cluster_id")) for row in records}
    if n == 0:
        return {
            "N": 0,
            "clusters": 0,
            "tail_count": 0,
            "tail_rate_pct": None,
            "share_of_all_tail_pct": None,
            "small_n": True,
            "small_n_reason": "no rows",
        }
    ape = _metric_values(records, "ape_pct")
    ae = _metric_values(records, "ae_vnd")
    signed = _metric_values(records, "signed_error_vnd")
    signed_pct = _metric_values(records, "signed_pct_error")
    tail = [value >= tail_threshold_pct for value in ape]
    row = {
        "N": n,
        "clusters": len(clusters),
        "tail_count": int(sum(tail)),
        "tail_rate_pct": float(sum(tail) / n * 100.0),
        "share_of_all_tail_pct": safe_ratio(sum(tail) * 100.0, all_tail_count),
        "tail_tie_count": int(sum(abs(value - tail_threshold_pct) <= tail_tie_tolerance_pct for value in ape)),
        "MAPE_pct": float(np.mean(ape)),
        "MdAPE_pct": float(np.median(ape)),
        "MAE_vnd": float(np.mean(ae)),
        "signed_error_mean_vnd": float(np.mean(signed)),
        "signed_error_median_vnd": float(np.median(signed)),
        "signed_pct_mean": float(np.mean(signed_pct)),
        "over_count": int(sum(value > tail_tie_tolerance_pct for value in signed_pct)),
        "under_count": int(sum(value < -tail_tie_tolerance_pct for value in signed_pct)),
        "tie_count": int(sum(abs(value) <= tail_tie_tolerance_pct for value in signed_pct)),
        "p90_APE_pct": linear_percentile(ape, 90),
        "p95_APE_pct": linear_percentile(ape, 95),
        "p99_APE_pct": linear_percentile(ape, 99),
        "max_APE_pct": float(np.max(ape)),
        "within20_pct": float(np.mean(np.asarray(ape) <= 20.0) * 100.0),
    }
    weights = cluster_weights(records)
    equal = {
        "tail_weighted_count": float(np.sum(np.asarray(tail, dtype=float) * np.asarray(weights, dtype=float))),
        "tail_rate_pct": float(np.average(np.asarray(tail, dtype=float), weights=weights) * 100.0),
        "over_weighted_count": float(np.sum(np.asarray([value > tail_tie_tolerance_pct for value in signed_pct], dtype=float) * np.asarray(weights, dtype=float))),
        "under_weighted_count": float(np.sum(np.asarray([value < -tail_tie_tolerance_pct for value in signed_pct], dtype=float) * np.asarray(weights, dtype=float))),
        "tie_weighted_count": float(np.sum(np.asarray([abs(value) <= tail_tie_tolerance_pct for value in signed_pct], dtype=float) * np.asarray(weights, dtype=float))),
        "MAPE_pct": float(np.average(ape, weights=weights)),
        "MdAPE_pct": weighted_percentile(ape, weights, 50),
        "MAE_vnd": float(np.average(ae, weights=weights)),
        "signed_error_mean_vnd": float(np.average(signed, weights=weights)),
        "signed_error_median_vnd": weighted_percentile(signed, weights, 50),
        "signed_pct_mean": float(np.average(signed_pct, weights=weights)),
        "over_count": float(np.sum(np.asarray([value > tail_tie_tolerance_pct for value in signed_pct], dtype=float) * np.asarray(weights, dtype=float))),
        "under_count": float(np.sum(np.asarray([value < -tail_tie_tolerance_pct for value in signed_pct], dtype=float) * np.asarray(weights, dtype=float))),
        "tie_count": float(np.sum(np.asarray([abs(value) <= tail_tie_tolerance_pct for value in signed_pct], dtype=float) * np.asarray(weights, dtype=float))),
        "p90_APE_pct": weighted_percentile(ape, weights, 90),
        "p95_APE_pct": weighted_percentile(ape, weights, 95),
        "p99_APE_pct": weighted_percentile(ape, weights, 99),
        "max_APE_pct": float(np.max(ape)),
        "within20_pct": float(np.average(np.asarray(ape) <= 20.0, weights=weights) * 100.0),
    }
    row["row_weighted"] = row.copy()
    row["equal_cluster_weighted"] = equal
    row["small_n"] = n < 30 or len(clusters) < 20
    row["small_n_reason"] = "; ".join(reason for reason in ("N<30" if n < 30 else "", "clusters<20" if len(clusters) < 20 else "") if reason) or None
    return row


def add_tail_flags(records: list[dict[str, Any]], threshold: float) -> None:
    for row in records:
        row["u0_tail_p90"] = bool(row["ape_pct"] >= threshold)
        row["u0_tail_p95"] = bool(row["ape_pct"] >= row.get("p95_threshold_pct", float("inf")))
        row["u0_tail_p99"] = bool(row["ape_pct"] >= row.get("p99_threshold_pct", float("inf")))


def bootstrap_contrast(
    records: list[Mapping[str, Any]],
    predicate,
    *,
    tail_threshold_pct: float,
    repetitions: int = BOOTSTRAP_REPETITIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    clusters = sorted({text_or_unknown(row.get("property_cluster_id")) for row in records})
    by_cluster: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_cluster[text_or_unknown(row.get("property_cluster_id"))].append(row)
    selected = [row for row in records if predicate(row)]
    complement = [row for row in records if not predicate(row)]

    def observed_delta(sample: list[Mapping[str, Any]]) -> dict[str, float | None]:
        left = [row for row in sample if predicate(row)]
        right = [row for row in sample if not predicate(row)]
        left_metrics = metric_summary(left, tail_threshold_pct=tail_threshold_pct, all_tail_count=sum(r["u0_tail_p90"] for r in sample), all_rows=len(sample))
        right_metrics = metric_summary(right, tail_threshold_pct=tail_threshold_pct, all_tail_count=sum(r["u0_tail_p90"] for r in sample), all_rows=len(sample))
        return {
            "MAPE_pct": (left_metrics.get("MAPE_pct") or 0.0) - (right_metrics.get("MAPE_pct") or 0.0),
            "tail_rate_pct": (left_metrics.get("tail_rate_pct") or 0.0) - (right_metrics.get("tail_rate_pct") or 0.0),
            "MAE_vnd": (left_metrics.get("MAE_vnd") or 0.0) - (right_metrics.get("MAE_vnd") or 0.0),
        }

    observed = observed_delta(records)
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in observed}
    for _ in range(repetitions):
        sampled_clusters = rng.choice(clusters, size=len(clusters), replace=True)
        sample: list[Mapping[str, Any]] = []
        for cluster in sampled_clusters:
            sample.extend(by_cluster[str(cluster)])
        delta = observed_delta(sample)
        for name, value in delta.items():
            draws[name].append(float(value))
    ci = {name: [linear_percentile(values, 2.5), linear_percentile(values, 97.5)] for name, values in draws.items()}
    return {
        "selected_N": len(selected),
        "selected_clusters": len({text_or_unknown(row.get("property_cluster_id")) for row in selected}),
        "complement_N": len(complement),
        "complement_clusters": len({text_or_unknown(row.get("property_cluster_id")) for row in complement}),
        "observed_delta_selected_minus_complement": observed,
        "ci95": ci,
        "bootstrap": {"seed": seed, "repetitions": repetitions, "cluster_unit": "property_cluster_id"},
        "small_n": len(selected) < 30 or len({text_or_unknown(row.get("property_cluster_id")) for row in selected}) < 20,
    }


def group_counter(records: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(text_or_unknown(row.get(key)) for row in records).items()))
