"""Generic train-OOF paired analysis for frozen Round 2 candidates.

This module computes metrics and paired property-cluster bootstrap intervals. It
does not fit models, choose features, or read data; callers supply paired OOF rows.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from avm.diagnostics.phase3a_furniture_analysis import _metrics, _quantile

METRIC_KEYS = (
    "mape_fraction",
    "mdape_fraction",
    "mae_vnd",
    "rmse_vnd",
    "p90_ape_fraction",
    "p95_ape_fraction",
    "within_10_fraction",
    "within_20_fraction",
    "signed_percentage_bias",
    "r2",
)


def _index(rows: Iterable[Mapping[str, Any]], arm: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        observation_id = str(row.get("observation_id") or "").strip()
        if not observation_id or observation_id in result:
            raise ValueError(f"paired_oof_{arm}_id_missing_or_duplicate")
        result[observation_id] = row
    return result


def _validate_pairs(
    control: Iterable[Mapping[str, Any]],
    candidate: Iterable[Mapping[str, Any]],
    *,
    control_prediction_field: str,
    candidate_prediction_field: str,
    expected_rows: int | None,
) -> list[dict[str, Any]]:
    base, trial = _index(control, "control"), _index(candidate, "candidate")
    if expected_rows is not None and (
        len(base) != expected_rows or len(trial) != expected_rows
    ):
        raise ValueError("paired_oof_expected_row_count_mismatch")
    if base.keys() != trial.keys():
        raise ValueError("paired_oof_id_set_mismatch")
    result = []
    cluster_folds: dict[str, set[str]] = defaultdict(set)
    for observation_id in sorted(base):
        left, right = base[observation_id], trial[observation_id]
        for key in ("property_cluster_id", "fold", "target_vnd"):
            if key not in left or key not in right or left[key] != right[key]:
                raise ValueError(f"paired_oof_scope_mismatch:{key}:{observation_id}")
        for key in set(left).intersection(right) - {
            "prediction_vnd",
            "candidate_prediction_vnd",
            "control_prediction_vnd",
            "relative_donor_iqr",
            "iqr_donor_count",
            "iqr_donor_cluster_ids_sha256",
            "iqr_donor_observation_ids_sha256",
            "iqr_selected_fallback_level",
            "iqr_q25_ppsqm",
            "iqr_q75_ppsqm",
            "iqr_median_ppsqm",
            "iqr_reference_ppsqm",
            "iqr_reference_support_cluster_count",
            "iqr_query_cluster_excluded",
            "iqr_donor_overlap_count",
            "query_cluster_excluded",
            "donor_overlap_count",
        }:
            # Shared scope/context fields must be byte/value-identical. Candidate
            # feature additions are intentionally excluded above.
            if left[key] != right[key]:
                raise ValueError(f"paired_oof_context_mismatch:{key}:{observation_id}")
        target = float(left["target_vnd"])
        control_prediction = float(left[control_prediction_field])
        candidate_prediction = float(right[candidate_prediction_field])
        values = (target, control_prediction, candidate_prediction)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError(
                f"paired_oof_nonpositive_or_nonfinite_value:{observation_id}"
            )
        cluster = str(left["property_cluster_id"])
        cluster_folds[cluster].add(str(left["fold"]))
        result.append(
            {
                **left,
                "control_prediction_vnd": control_prediction,
                "candidate_prediction_vnd": candidate_prediction,
            }
        )
    if any(len(folds) != 1 for folds in cluster_folds.values()):
        raise ValueError("paired_oof_cluster_spans_folds")
    return result


def _comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("paired_oof_empty_group")
    control_raw = _metrics(rows, "control_prediction_vnd")
    candidate_raw = _metrics(rows, "candidate_prediction_vnd")
    control = {
        key: float(value) if math.isfinite(float(value)) else None
        for key, value in control_raw.items()
    }
    candidate = {
        key: float(value) if math.isfinite(float(value)) else None
        for key, value in candidate_raw.items()
    }
    delta = {}
    for key in METRIC_KEYS:
        left, right = control[key], candidate[key]
        delta[key] = None if left is None or right is None else right - left
    reported = {
        key: None if delta[key] is None else _reported_unit(key)[0] * delta[key]
        for key in METRIC_KEYS
    }
    return {
        "n_observations": len(rows),
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "control": control,
        "candidate": candidate,
        "delta_candidate_minus_control_raw": delta,
        "delta_candidate_minus_control_reported": reported,
        "reported_units": {key: _reported_unit(key)[1] for key in METRIC_KEYS},
    }


def _bootstrap(
    rows: list[dict[str, Any]], *, n_resamples: int, seed: int
) -> dict[str, Any]:
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cluster[str(row["property_cluster_id"])].append(row)
    clusters = sorted(by_cluster)
    if len(clusters) < 2:
        raise ValueError("paired_oof_bootstrap_requires_multiple_clusters")
    draws: dict[str, list[float]] = {key: [] for key in METRIC_KEYS}
    rng = random.Random(seed)
    for _ in range(n_resamples):
        draw = [rng.choice(clusters) for _ in clusters]
        sample = [row for cluster in draw for row in by_cluster[cluster]]
        control = _metrics(sample, "control_prediction_vnd")
        candidate = _metrics(sample, "candidate_prediction_vnd")
        for key in METRIC_KEYS:
            value = float(candidate[key]) - float(control[key])
            if math.isfinite(value):
                draws[key].append(value)
    results = {}
    for key, values in draws.items():
        multiplier, unit = _reported_unit(key)
        if not values:
            results[key] = {
                "mean_delta_raw": None,
                "median_delta_raw": None,
                "ci95_percentile_raw": None,
                "mean_delta_reported": None,
                "median_delta_reported": None,
                "ci95_percentile_reported": None,
                "reported_unit": unit,
                "finite_resamples": 0,
            }
            continue
        results[key] = {
            "mean_delta_raw": sum(values) / len(values),
            "median_delta_raw": _quantile(values, 0.5),
            "ci95_percentile_raw": [_quantile(values, 0.025), _quantile(values, 0.975)],
            "mean_delta_reported": multiplier * sum(values) / len(values),
            "median_delta_reported": multiplier * _quantile(values, 0.5),
            "ci95_percentile_reported": [
                multiplier * _quantile(values, 0.025),
                multiplier * _quantile(values, 0.975),
            ],
            "reported_unit": unit,
            "finite_resamples": len(values),
        }
    return {
        "method": (
            "paired property-cluster bootstrap; sorted cluster IDs; shared draws; "
            "retain all rows and multiplicity"
        ),
        "interval": "percentile 95%, linear quantile endpoints",
        "n_resamples": n_resamples,
        "seed": seed,
        "n_property_clusters": len(clusters),
        "metrics": results,
        "interpretation_limit": (
            "Descriptive cluster-resampling uncertainty; no promotion threshold."
        ),
    }


def _reported_unit(metric: str) -> tuple[float, str]:
    if metric in {"mae_vnd", "rmse_vnd"}:
        return 1.0, "VND"
    if metric == "signed_percentage_bias":
        # _metrics already reports bias on percentage-point scale.
        return 1.0, "percentage_points"
    if metric == "r2":
        return 1.0, "r2_units"
    return 100.0, "percentage_points"


def _context_summaries(
    rows: list[dict[str, Any]], context_fields: Iterable[str]
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for field in context_fields:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            value = row.get(field)
            label = "UNKNOWN" if value is None or not str(value).strip() else str(value)
            groups[label].append(row)
        output[field] = {}
        for label, members in sorted(groups.items()):
            summary = _comparison(members)
            summary["small_support_descriptive"] = summary["n_property_clusters"] < 30
            delta_ape = []
            improved = worsened = tied = 0
            abs_error_delta = 0.0
            for row in members:
                target = float(row["target_vnd"])
                c = float(row["control_prediction_vnd"])
                t = float(row["candidate_prediction_vnd"])
                ape_delta = abs(t - target) / target - abs(c - target) / target
                delta_ape.append(ape_delta)
                abs_error_delta += abs(t - target) - abs(c - target)
                if ape_delta < -1e-12:
                    improved += 1
                elif ape_delta > 1e-12:
                    worsened += 1
                else:
                    tied += 1
            summary["error_contribution"] = {
                "candidate_minus_control_absolute_error_sum_vnd": abs_error_delta,
                "candidate_minus_control_ape_sum": sum(delta_ape),
                "ape_improved_rows": improved,
                "ape_worsened_rows": worsened,
                "ape_tied_rows": tied,
            }
            output[field][label] = summary
    return output


def analyze_paired_oof(
    control: Iterable[Mapping[str, Any]],
    candidate: Iterable[Mapping[str, Any]],
    *,
    control_prediction_field: str = "prediction_vnd",
    candidate_prediction_field: str = "prediction_vnd",
    expected_rows: int | None = 4072,
    n_resamples: int = 2000,
    seed: int = 42,
    context_fields: Iterable[str] = (),
) -> dict[str, Any]:
    """Summarize exact paired OOF rows, with optional train-only contexts."""
    if n_resamples <= 0:
        raise ValueError("paired_oof_bootstrap_resamples_must_be_positive")
    rows = _validate_pairs(
        control,
        candidate,
        control_prediction_field=control_prediction_field,
        candidate_prediction_field=candidate_prediction_field,
        expected_rows=expected_rows,
    )
    cluster_count = len({str(row["property_cluster_id"]) for row in rows})
    output = {
        "schema_version": "avm.round2-paired-oof-analysis.v1",
        "scope": (
            "Caller-supplied paired OOF; no model fitting or data loading."
        ),
        "n_observations": len(rows),
        "n_property_clusters": cluster_count,
        "overall": _comparison(rows),
        "paired_cluster_bootstrap": _bootstrap(
            rows, n_resamples=n_resamples, seed=seed
        ),
        "context_groups": _context_summaries(rows, context_fields),
        "residual_diagnostics": _residual_diagnostics(rows),
        "fit_count": 0,
        "validation_or_test_targets_opened": False,
    }
    return output


def _residual_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    delta = []
    improved = worsened = tied = 0
    for row in rows:
        target = float(row["target_vnd"])
        c = abs(float(row["control_prediction_vnd"]) - target) / target
        t = abs(float(row["candidate_prediction_vnd"]) - target) / target
        value = t - c
        delta.append(value)
        if value < -1e-12:
            improved += 1
        elif value > 1e-12:
            worsened += 1
        else:
            tied += 1
    ordered = sorted(
        rows,
        key=lambda row: (
            abs(float(row["control_prediction_vnd"]) - float(row["target_vnd"]))
            / float(row["target_vnd"]),
            str(row["observation_id"]),
        ),
    )
    tail_groups = {}
    n = len(ordered)
    for label, lower, upper in (
        ("control_ape_bottom_50pct", 0.0, 0.50),
        ("control_ape_50_to_90pct", 0.50, 0.90),
        ("control_ape_90_to_95pct", 0.90, 0.95),
        ("control_ape_95_to_99pct", 0.95, 0.99),
        ("control_ape_top_1pct", 0.99, 1.0),
    ):
        members = ordered[int(lower * n) : int(upper * n)]
        if not members:
            tail_groups[label] = {"n_observations": 0, "n_property_clusters": 0}
            continue
        summary = _comparison(members)
        summary["ape_improved_rows"] = sum(
            abs(float(row["candidate_prediction_vnd"]) - float(row["target_vnd"]))
            < abs(float(row["control_prediction_vnd"]) - float(row["target_vnd"]))
            for row in members
        )
        summary["candidate_minus_control_absolute_error_sum_vnd"] = sum(
            abs(float(row["candidate_prediction_vnd"]) - float(row["target_vnd"]))
            - abs(float(row["control_prediction_vnd"]) - float(row["target_vnd"]))
            for row in members
        )
        tail_groups[label] = summary
    return {
        "definition": "candidate APE minus control APE; negative favors candidate",
        "improved_rows": improved,
        "worsened_rows": worsened,
        "tied_rows": tied,
        "ape_delta_quantiles": {
            f"q{int(q * 100):02d}": _quantile(delta, q)
            for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
        },
        "control_ape_rank_groups": tail_groups,
    }
