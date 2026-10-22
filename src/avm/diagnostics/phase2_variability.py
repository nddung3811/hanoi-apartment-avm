"""Describe fixed corrected-T00 Group-OOF variability without fitting models."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable
from typing import Any


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile_empty")
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _positive_finite(record: dict[str, Any], field: str) -> float:
    value = float(record[field])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field}_must_be_finite_positive")
    return value


def _metrics(records: list[dict[str, Any]]) -> dict[str, float | int]:
    if not records:
        raise ValueError("empty_metric_scope")
    absolute_errors: list[float] = []
    ape: list[float] = []
    for record in records:
        target = _positive_finite(record, "target_vnd")
        prediction = _positive_finite(record, "prediction_vnd")
        absolute_errors.append(abs(prediction - target))
        ape.append(abs(prediction - target) / target)
    return {
        "n_observations": len(records),
        "mae_vnd": sum(absolute_errors) / len(absolute_errors),
        "mape_fraction": sum(ape) / len(ape),
        "mdape_fraction": _quantile(ape, 0.5),
        "p95_ape_fraction": _quantile(ape, 0.95),
    }


def _composition(
    records: list[dict[str, Any]], field: str
) -> dict[str, dict[str, float | int]]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        value = record.get(field)
        label = str(value).strip() if value is not None else "UNKNOWN"
        counts[label or "UNKNOWN"] += 1
    size = len(records)
    return {
        label: {"n": count, "share": count / size}
        for label, count in sorted(counts.items())
    }


def _validate_oof_records(
    records: list[dict[str, Any]], *, expected_observations: int
) -> dict[str, list[dict[str, Any]]]:
    if len(records) != expected_observations:
        raise ValueError(
            "oof_row_count_mismatch: "
            f"expected={expected_observations}; actual={len(records)}"
        )
    ids = [str(row.get("observation_id") or "") for row in records]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("oof_observation_ids_missing_or_duplicate")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cluster_folds: dict[str, set[str]] = defaultdict(set)
    for row in records:
        cluster = str(row.get("property_cluster_id") or "").strip()
        fold_value = row.get("fold")
        fold = str(fold_value).strip() if fold_value is not None else ""
        if not cluster or not fold:
            raise ValueError("oof_cluster_or_fold_missing")
        if row.get("query_cluster_excluded") is not True:
            raise ValueError("oof_query_cluster_exclusion_not_proven")
        if int(row.get("donor_overlap_count", -1)) != 0:
            raise ValueError("oof_reference_donor_overlap")
        _positive_finite(row, "target_vnd")
        _positive_finite(row, "prediction_vnd")
        grouped[fold].append(row)
        cluster_folds[cluster].add(fold)
    cross_fold = sorted(
        cluster for cluster, folds in cluster_folds.items() if len(folds) > 1
    )
    if cross_fold:
        raise ValueError(f"property_clusters_span_oof_folds: {cross_fold[:5]}")
    if len(grouped) != 5:
        raise ValueError(f"expected_five_oof_folds: actual={len(grouped)}")
    return grouped


def _cluster_bootstrap(
    records: list[dict[str, Any]], *, n_resamples: int, seed: int
) -> dict[str, Any]:
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_cluster[str(record["property_cluster_id"])].append(record)
    clusters = sorted(by_cluster)
    if len(clusters) < 2:
        raise ValueError("cluster_bootstrap_requires_multiple_clusters")
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {
        "mae_vnd": [],
        "mape_fraction": [],
        "mdape_fraction": [],
        "p95_ape_fraction": [],
    }
    for _ in range(n_resamples):
        drawn_clusters = [rng.choice(clusters) for _ in clusters]
        sampled = [row for cluster in drawn_clusters for row in by_cluster[cluster]]
        measured = _metrics(sampled)
        for metric in samples:
            samples[metric].append(float(measured[metric]))
    return {
        "method": "property-cluster bootstrap with shared draws across metrics",
        "interval_method": "percentile",
        "confidence_level": 0.95,
        "n_clusters": len(clusters),
        "n_observations": len(records),
        "n_resamples": n_resamples,
        "seed": seed,
        "row_weighting": (
            "all rows of each drawn cluster retained; repeated draws repeat rows"
        ),
        "metrics": {
            metric: {
                "p2_5": _quantile(values, 0.025),
                "median": _quantile(values, 0.5),
                "p97_5": _quantile(values, 0.975),
            }
            for metric, values in samples.items()
        },
        "limitations": [
            (
                "Percentile intervals assume property clusters are exchangeable "
                "sampling units."
            ),
            (
                "Spatial or project dependence across clusters can make intervals "
                "too narrow."
            ),
            (
                "Five fixed folds are descriptive partitions, not five independent "
                "experiments."
            ),
        ],
    }


def analyze_oof_variability(
    records: Iterable[dict[str, Any]],
    *,
    expected_observations: int = 4072,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize the already-generated fixed OOF predictions; never fit or resplit."""
    materialized = list(records)
    if n_resamples <= 0:
        raise ValueError("n_resamples_must_be_positive")
    folds = _validate_oof_records(
        materialized, expected_observations=expected_observations
    )
    ordered_folds = sorted(folds)
    return {
        "schema_version": "avm.phase2-oof-variability.v1",
        "scope": "corrected T00 fixed five-fold Group-OOF; train observations only",
        "expected_observations": expected_observations,
        "actual_observations": len(materialized),
        "overall": _metrics(materialized),
        "folds": {
            fold: {
                "n_property_clusters": len(
                    {str(row["property_cluster_id"]) for row in fold_rows}
                ),
                **_metrics(fold_rows),
                "city_composition": _composition(fold_rows, "city"),
                "reference_fallback_composition": _composition(
                    fold_rows, "fallback_level"
                ),
            }
            for fold, fold_rows in sorted(folds.items())
        },
        "fold_variability_interpretation": {
            "fold_order": ordered_folds,
            "status": "descriptive_fixed_folds_only",
            "not_independent_experiments": True,
        },
        "property_cluster_bootstrap": _cluster_bootstrap(
            materialized, n_resamples=n_resamples, seed=seed
        ),
    }


def assess_frozen_model_determinism(model_config: dict[str, Any]) -> dict[str, Any]:
    """Classify expected stochasticity from the sealed T00 config, not reruns."""
    expected = {
        "random_state": 42,
        "n_jobs": 1,
        "deterministic": True,
        "force_col_wise": True,
        "subsample": 1.0,
        "subsample_freq": 0,
        "colsample_bytree": 1.0,
    }
    actual = {key: model_config.get(key) for key in expected}
    if actual != expected:
        raise ValueError(
            f"model_config_differs_from_frozen_determinism_contract: {actual}"
        )
    return {
        "status": "deterministic_by_frozen_configuration",
        "config": actual,
        "empirical_seed_variability": "not_estimated; no redundant seed fits",
        "interpretation": (
            "Engineering determinism expectation, not a measured zero-SD claim."
        ),
    }
