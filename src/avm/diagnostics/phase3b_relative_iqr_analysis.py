"""Paired train-OOF analysis for the one-field relative donor-IQR study."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from avm.diagnostics.phase3a_furniture_analysis import (
    _metrics,
    _paired_bootstrap,
    _quantile,
)

EXPECTED_ROWS = 4072
SUPPORT_BINS = (
    ("1", 1, 1),
    ("2", 2, 2),
    ("3-5", 3, 5),
    ("6-10", 6, 10),
    (">10", 11, math.inf),
)


def _index(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        obs_id = str(row.get("observation_id") or "").strip()
        if not obs_id or obs_id in result:
            raise ValueError(f"{label}_oof_id_missing_or_duplicate")
        result[obs_id] = row
    return result


def _number(row: dict[str, Any], key: str, *, positive: bool = False) -> float:
    value = float(row[key])
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"relative_iqr_invalid_{key}")
    return value


def validate_relative_iqr_oof(
    control: Iterable[dict[str, Any]],
    candidate: Iterable[dict[str, Any]],
    *,
    expected_rows: int = EXPECTED_ROWS,
) -> list[dict[str, Any]]:
    """Fail closed unless only the audited IQR input/prediction differs."""
    base_rows, trial_rows = list(control), list(candidate)
    if len(base_rows) != expected_rows or len(trial_rows) != expected_rows:
        raise ValueError("relative_iqr_paired_row_count_mismatch")
    base, trial = _index(base_rows, "control"), _index(trial_rows, "candidate")
    if base.keys() != trial.keys():
        raise ValueError("relative_iqr_paired_id_set_mismatch")

    paired: list[dict[str, Any]] = []
    cluster_folds: dict[str, set[str]] = defaultdict(set)
    paired_fields = (
        "property_cluster_id",
        "fold",
        "target_vnd",
        "city",
        "district",
        "project_id",
        "area_m2",
        "bedrooms",
        "reference_ppsqm",
        "R_vnd",
        "fallback_level",
        "support_cluster_count",
        "allowed_donor_cluster_count",
        "reference_donor_cluster_ids_sha256",
    )
    for obs_id in sorted(base):
        left, right = base[obs_id], trial[obs_id]
        for key in paired_fields:
            if key not in left or key not in right:
                raise ValueError(f"relative_iqr_pair_field_missing:{key}")
            if left[key] != right[key]:
                raise ValueError(f"relative_iqr_pair_field_mismatch:{key}:{obs_id}")
        for arm, row in (("control", left), ("candidate", right)):
            if row.get("query_cluster_excluded") is not True:
                raise ValueError(f"{arm}_query_cluster_exclusion_unproven")
            if int(row.get("donor_overlap_count", -1)) != 0:
                raise ValueError(f"{arm}_reference_donor_overlap")

        feature = _number(right, "relative_donor_iqr")
        if feature < 0:
            raise ValueError("relative_iqr_feature_negative")
        q25 = _number(right, "iqr_q25_ppsqm")
        q75 = _number(right, "iqr_q75_ppsqm")
        median = _number(right, "iqr_median_ppsqm", positive=True)
        if q25 < 0 or q75 < q25:
            raise ValueError("relative_iqr_quantile_order_invalid")
        expected_feature = (q75 - q25) / median
        if not math.isclose(feature, expected_feature, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"relative_iqr_formula_mismatch:{obs_id}")
        donor_count = int(right.get("iqr_donor_count", -1))
        if donor_count <= 0 or donor_count != int(left["support_cluster_count"]):
            raise ValueError(f"relative_iqr_donor_count_mismatch:{obs_id}")
        if right.get("iqr_selected_fallback_level") != left["fallback_level"]:
            raise ValueError(f"relative_iqr_fallback_mismatch:{obs_id}")
        if not math.isclose(
            _number(right, "iqr_reference_ppsqm", positive=True),
            _number(left, "reference_ppsqm", positive=True),
            rel_tol=1e-12,
            abs_tol=1e-8,
        ):
            raise ValueError(f"relative_iqr_reference_median_mismatch:{obs_id}")
        if int(right.get("iqr_reference_support_cluster_count", -1)) != int(
            left["support_cluster_count"]
        ):
            raise ValueError(f"relative_iqr_reference_support_mismatch:{obs_id}")
        if (
            right.get("iqr_query_cluster_excluded") is not True
            or int(right.get("iqr_donor_overlap_count", -1)) != 0
        ):
            raise ValueError(f"relative_iqr_donor_isolation_unproven:{obs_id}")
        if (
            right.get("iqr_donor_cluster_ids_sha256")
            != left["reference_donor_cluster_ids_sha256"]
        ):
            raise ValueError(f"relative_iqr_outer_donor_hash_mismatch:{obs_id}")

        cluster = str(left["property_cluster_id"])
        cluster_folds[cluster].add(str(left["fold"]))
        paired.append(
            {
                **left,
                "control_prediction_vnd": _number(
                    left, "prediction_vnd", positive=True
                ),
                "candidate_prediction_vnd": _number(
                    right, "prediction_vnd", positive=True
                ),
                "relative_donor_iqr": feature,
            }
        )
    if any(len(folds) != 1 for folds in cluster_folds.values()):
        raise ValueError("relative_iqr_property_cluster_spans_folds")
    if expected_rows == EXPECTED_ROWS and len(cluster_folds) != 3921:
        raise ValueError("relative_iqr_expected_3921_clusters")
    if len({str(row["fold"]) for row in paired}) != 5:
        raise ValueError("relative_iqr_expected_five_outer_folds")
    return paired


def _comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    control = _metrics(rows, "control_prediction_vnd")
    candidate = _metrics(rows, "candidate_prediction_vnd")
    return {
        "n_observations": len(rows),
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "control": control,
        "candidate": candidate,
        "delta_candidate_minus_control": {
            key: float(candidate[key]) - float(control[key])
            for key in control
            if key not in {"n_observations", "n_property_clusters"}
        },
    }


def _bins(values: list[float], cuts: list[float], prefix: str) -> list[str]:
    labels = []
    for value in values:
        index = int(np.searchsorted(cuts, value, side="left"))
        labels.append(f"{prefix}_{index + 1}")
    return labels


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    result = float(spearmanr(left, right).statistic)
    return result if math.isfinite(result) else None


def _grouped(rows: list[dict[str, Any]], groups: dict[str, str]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[groups[str(row["observation_id"])]].append(row)
    return {label: _comparison(group) for label, group in sorted(buckets.items())}


def _residual_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    deltas: list[float] = []
    improved = worsened = tied = 0
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        target = _number(row, "target_vnd", positive=True)
        control_ape = abs(row["control_prediction_vnd"] - target) / target
        candidate_ape = abs(row["candidate_prediction_vnd"] - target) / target
        delta = candidate_ape - control_ape
        deltas.append(delta)
        if delta < -1e-12:
            improved += 1
        elif delta > 1e-12:
            worsened += 1
        else:
            tied += 1
        grouped[
            (str(row.get("city") or "UNKNOWN"), str(row.get("project_id") or "UNKNOWN"))
        ].append(
            {"property_cluster_id": str(row["property_cluster_id"]), "ape_delta": delta}
        )
    projects = []
    for (city, project), members in grouped.items():
        projects.append(
            {
                "city": city,
                "project_id": project,
                "n_observations": len(members),
                "n_property_clusters": len({x["property_cluster_id"] for x in members}),
                "mean_ape_delta": sum(x["ape_delta"] for x in members) / len(members),
            }
        )
    projects.sort(key=lambda item: item["mean_ape_delta"])
    return {
        "definition": "candidate APE minus control APE; negative favors candidate",
        "improved_rows": improved,
        "worsened_rows": worsened,
        "tied_rows": tied,
        "ape_delta_quantiles": {
            f"q{int(q * 100):02d}": _quantile(deltas, q)
            for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
        },
        "best_mean_groups": projects[:10],
        "worst_mean_groups": list(reversed(projects[-10:])),
    }


def analyze_relative_iqr_oof(
    control: Iterable[dict[str, Any]],
    candidate: Iterable[dict[str, Any]],
    *,
    complexity_evidence: dict[str, Any],
    n_resamples: int = 2000,
    seed: int = 42,
    expected_rows: int = EXPECTED_ROWS,
) -> dict[str, Any]:
    """Produce predeclared paired metrics/context; fits and changes no model."""
    if n_resamples <= 0:
        raise ValueError("relative_iqr_bootstrap_resamples_must_be_positive")
    rows = validate_relative_iqr_oof(control, candidate, expected_rows=expected_rows)
    overall = _comparison(rows)
    folds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        folds[str(row["fold"])].append(row)
    by_fold = {fold: _comparison(group) for fold, group in sorted(folds.items())}

    iqr = [float(row["relative_donor_iqr"]) for row in rows]
    cuts_iqr = [float(np.quantile(iqr, q, method="linear")) for q in (0.25, 0.5, 0.75)]
    groups: dict[str, dict[str, str]] = {}
    groups["relative_iqr_quartile"] = {
        str(row["observation_id"]): label
        for row, label in zip(rows, _bins(iqr, cuts_iqr, "iqr_q"), strict=True)
    }
    support_labels: dict[str, str] = {}
    for row in rows:
        count = int(row["support_cluster_count"])
        support_labels[str(row["observation_id"])] = next(
            label for label, low, high in SUPPORT_BINS if low <= count <= high
        )
    groups["support_cluster_count_phase2b_bins"] = support_labels
    groups["fallback_level"] = {
        str(row["observation_id"]): str(row["fallback_level"]) for row in rows
    }

    reference_ape = [
        abs(
            _number(row, "R_vnd", positive=True)
            - _number(row, "target_vnd", positive=True)
        )
        / _number(row, "target_vnd", positive=True)
        for row in rows
    ]
    reference_labels = []
    for value in reference_ape:
        if value < 0.05:
            reference_labels.append("reference_ape_<5%")
        elif value < 0.10:
            reference_labels.append("reference_ape_5-10%")
        elif value < 0.20:
            reference_labels.append("reference_ape_10-20%")
        elif value < 0.30:
            reference_labels.append("reference_ape_20-30%")
        else:
            reference_labels.append("reference_ape_>=30%")
    groups["reference_quality_bins_phase2b"] = {
        str(row["observation_id"]): label
        for row, label in zip(rows, reference_labels, strict=True)
    }

    targets = [_number(row, "target_vnd", positive=True) for row in rows]
    target_cuts = [
        float(np.quantile(targets, q, method="linear")) for q in (0.2, 0.4, 0.6, 0.8)
    ]
    groups["train_price_quintile"] = {
        str(row["observation_id"]): label
        for row, label in zip(rows, _bins(targets, target_cuts, "price_q"), strict=True)
    }
    areas = [_number(row, "area_m2", positive=True) for row in rows]
    area_cuts = [
        float(np.quantile(areas, q, method="linear")) for q in (0.25, 0.5, 0.75)
    ]
    groups["area_quartile"] = {
        str(row["observation_id"]): label
        for row, label in zip(rows, _bins(areas, area_cuts, "area_q"), strict=True)
    }
    groups["city"] = {
        str(row["observation_id"]): str(row.get("city") or "UNKNOWN") for row in rows
    }

    feature_by_support: dict[str, list[float]] = defaultdict(list)
    feature_by_fallback: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        feature_by_support[support_labels[str(row["observation_id"])]].append(
            float(row["relative_donor_iqr"])
        )
        feature_by_fallback[str(row["fallback_level"])].append(
            float(row["relative_donor_iqr"])
        )
    grouped_metrics = {name: _grouped(rows, labels) for name, labels in groups.items()}
    return {
        "schema_version": "avm.round2-relative-donor-iqr-paired-analysis.v1",
        "scope": (
            "corrected T00 train-only fixed five-fold Group-OOF; "
            "no validation/test targets"
        ),
        "n_observations": len(rows),
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "overall": overall,
        "mape_delta_percentage_points": 100.0
        * overall["delta_candidate_minus_control"]["mape_fraction"],
        "paired_cluster_bootstrap": _paired_bootstrap(
            rows, n_resamples=n_resamples, seed=seed
        ),
        "bootstrap_vs_empirical_note": (
            "Empirical point deltas above are computed once from paired OOF rows; "
            "bootstrap mean/median and percentile intervals are separately labeled "
            "resampling summaries."
        ),
        "folds": by_fold,
        "fold_direction_consistency": {
            "status": (
                "descriptive only; five fixed folds are not independent experiments"
            ),
            "mape_better": sum(
                v["delta_candidate_minus_control"]["mape_fraction"] < 0
                for v in by_fold.values()
            ),
            "mape_worse": sum(
                v["delta_candidate_minus_control"]["mape_fraction"] > 0
                for v in by_fold.values()
            ),
            "mape_tied": sum(
                v["delta_candidate_minus_control"]["mape_fraction"] == 0
                for v in by_fold.values()
            ),
        },
        "relative_iqr_distribution": {
            "min": min(iqr),
            "q25": cuts_iqr[0],
            "median": cuts_iqr[1],
            "q75": cuts_iqr[2],
            "max": max(iqr),
            "finite_coverage": len(iqr),
            "nonfinite_count": 0,
            "spearman_rho_vs_support_cluster_count": _spearman(
                iqr, [float(row["support_cluster_count"]) for row in rows]
            ),
            "by_phase2b_support_bin": {
                label: {"n": len(values), "median": float(np.median(values))}
                for label, values in sorted(feature_by_support.items())
            },
            "by_fallback_level": {
                label: {
                    "n": len(values),
                    "median": float(np.median(values)),
                    "q75": float(np.quantile(values, 0.75, method="linear")),
                }
                for label, values in sorted(feature_by_fallback.items())
            },
        },
        "context_groups": grouped_metrics,
        "residual_diagnostics": _residual_summary(rows),
        "complexity_evidence": complexity_evidence,
        "interpretation_limits": [
            "Subgroup findings are descriptive and noncausal.",
            (
                "Subgroups share rows and are not independent tests; small groups "
                "remain descriptive."
            ),
            (
                "Reference quality bins use train-only target-derived reference APE "
                "and are retrospective diagnostics."
            ),
            (
                "Metric deltas are empirical paired OOF summaries; bootstrap intervals "
                "describe cluster-resampling uncertainty, not promotion thresholds."
            ),
        ],
        "statistical_significance_claim": "not made",
        "automatic_promotion_rule": "none",
    }
