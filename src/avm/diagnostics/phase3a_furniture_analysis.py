"""Paired train-only OOF analysis for the frozen furniture recovery study."""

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


def _positive_finite(row: dict[str, Any], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key}_must_be_finite_positive")
    return value


def _metrics(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, float | int]:
    if not rows:
        raise ValueError("empty_metric_scope")
    targets = [_positive_finite(row, "target_vnd") for row in rows]
    predictions = [_positive_finite(row, prediction_key) for row in rows]
    errors = [
        prediction - target
        for prediction, target in zip(predictions, targets, strict=True)
    ]
    absolute_errors = [abs(error) for error in errors]
    ape = [
        absolute / target
        for absolute, target in zip(absolute_errors, targets, strict=True)
    ]
    mean_target = sum(targets) / len(targets)
    total_ss = sum((target - mean_target) ** 2 for target in targets)
    residual_ss = sum(error**2 for error in errors)
    return {
        "n_observations": len(rows),
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "mape_fraction": sum(ape) / len(ape),
        "mdape_fraction": _quantile(ape, 0.5),
        "mae_vnd": sum(absolute_errors) / len(absolute_errors),
        "rmse_vnd": math.sqrt(sum(error**2 for error in errors) / len(errors)),
        "p90_ape_fraction": _quantile(ape, 0.90),
        "p95_ape_fraction": _quantile(ape, 0.95),
        "within_10_fraction": sum(value <= 0.10 for value in ape) / len(ape),
        "within_20_fraction": sum(value <= 0.20 for value in ape) / len(ape),
        "signed_percentage_bias": (
            100.0
            * sum(error / target for error, target in zip(errors, targets, strict=True))
            / len(errors)
        ),
        "r2": 1.0 - residual_ss / total_ss if total_ss > 0 else float("nan"),
    }


def _furniture_label(row: dict[str, Any]) -> str:
    if "listing_furniture" not in row:
        raise ValueError("candidate_furniture_field_missing")
    value = row.get("listing_furniture")
    if (
        value is None
        or not str(value).strip()
        or str(value).strip().upper() == "UNKNOWN"
    ):
        return "UNKNOWN"
    label = str(value).strip()
    allowed = {
        "fully_furnished",
        "basic_furnishing",
        "unfurnished",
        "furnished_unspecified",
    }
    if label not in allowed:
        raise ValueError(f"unadjudicated_furniture_category:{label}")
    return label


def _group_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clusters = {str(row["property_cluster_id"]) for row in rows}
    control = _metrics(rows, "control_prediction_vnd")
    candidate = _metrics(rows, "candidate_prediction_vnd")
    return {
        "n_observations": len(rows),
        "n_property_clusters": len(clusters),
        "small_support_descriptive": len(clusters) < 30,
        "control": control,
        "candidate": candidate,
        "delta_candidate_minus_control": {
            key: float(candidate[key]) - float(control[key])
            for key in control
            if key not in {"n_observations", "n_property_clusters"}
        },
    }


def _quantile_band(value: float, cutpoints: list[float], prefix: str) -> str:
    for index, cutpoint in enumerate(cutpoints, start=1):
        if value <= cutpoint:
            return f"{prefix}_{index}"
    return f"{prefix}_{len(cutpoints) + 1}"


def _composition_by_group(
    rows: list[dict[str, Any]], grouping: dict[str, str | None]
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = grouping[str(row["observation_id"])]
        if key is not None:
            groups[key].append(row)
    result: dict[str, Any] = {}
    for label, group_rows in sorted(groups.items()):
        counts: dict[str, int] = defaultdict(int)
        for row in group_rows:
            counts[_furniture_label(row)] += 1
        result[label] = {
            "n_observations": len(group_rows),
            "n_property_clusters": len(
                {str(row["property_cluster_id"]) for row in group_rows}
            ),
            "furniture_counts": dict(sorted(counts.items())),
            "furniture_share": {
                key: value / len(group_rows) for key, value in sorted(counts.items())
            },
        }
    return result


def _subgroups_and_composition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_furniture: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_furniture[_furniture_label(row)].append(row)
    subgroup_results: dict[str, Any] = {}
    for label in [
        "observed",
        "UNKNOWN",
        "fully_furnished",
        "basic_furnishing",
        "unfurnished",
        "furnished_unspecified",
    ]:
        group_rows = (
            [
                row
                for value, value_rows in by_furniture.items()
                if value != "UNKNOWN"
                for row in value_rows
            ]
            if label == "observed"
            else by_furniture.get(label, [])
        )
        subgroup_results[label] = (
            _group_comparison(group_rows) if group_rows else {"n_observations": 0}
        )

    ids = [str(row["observation_id"]) for row in rows]
    city_groups = {
        observation_id: str(row.get("city") or "UNKNOWN")
        for observation_id, row in zip(ids, rows, strict=True)
    }

    project_groups: dict[str, str | None] = {}
    for row in rows:
        observation_id = str(row["observation_id"])
        raw = row.get("project_cluster_count_log1p")
        if raw is None:
            project_groups[observation_id] = None
            continue
        count = int(round(math.expm1(float(raw))))
        if count < 0:
            raise ValueError("project_cluster_count_log1p_invalid")
        if count == 0:
            label = "0"
        elif count <= 2:
            label = "1-2"
        elif count <= 5:
            label = "3-5"
        else:
            label = "6+"
        project_groups[observation_id] = label

    targets = [_positive_finite(row, "target_vnd") for row in rows]
    prices = sorted(targets)
    price_cutpoints = [_quantile(prices, q) for q in (0.2, 0.4, 0.6, 0.8)]
    price_groups: dict[str, str] = {}
    for row in rows:
        price_groups[str(row["observation_id"])] = _quantile_band(
            float(row["target_vnd"]), price_cutpoints, "train_price_q"
        )

    area_values: dict[str, float] = {}
    for row in rows:
        value = _positive_finite(row, "area_m2")
        area_values[str(row["observation_id"])] = value
    area_cutpoints = [
        _quantile(sorted(area_values.values()), q) for q in (0.25, 0.5, 0.75)
    ]
    area_groups = {
        observation_id: _quantile_band(value, area_cutpoints, "train_area_q")
        for observation_id, value in area_values.items()
    }

    composition = {
        "city": _composition_by_group(rows, city_groups),
        "project_support_from_T00_project_cluster_count": (
            _composition_by_group(rows, project_groups)
            if any(value is not None for value in project_groups.values())
            else {"status": "unavailable; do not substitute reference donor support"}
        ),
        "price_bands_from_train_targets_only": {
            "training_rows": len(rows),
            "cutpoints_vnd": price_cutpoints,
            "groups": _composition_by_group(rows, price_groups),
            "role": "retrospective composition diagnostic only",
        },
        "area_bands_from_train_covariates": {
            "cutpoints_m2": area_cutpoints,
            "groups": _composition_by_group(rows, area_groups),
        },
    }
    if any(row.get("source") is not None for row in rows):
        source_groups = {
            str(row["observation_id"]): str(row.get("source") or "UNKNOWN")
            for row in rows
        }
        source_composition = _composition_by_group(rows, source_groups)
        source_composition["between_source_comparison_estimable"] = (
            len(set(source_groups.values())) > 1
        )
        composition["source"] = source_composition
    else:
        composition["source"] = {
            "status": "unavailable; source field absent from paired OOF artifact"
        }
    return {"furniture_subgroups": subgroup_results, "composition": composition}


def _residual_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    city_project: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    residual_deltas: list[float] = []
    improved = worsened = tied = 0
    for row in rows:
        target = float(row["target_vnd"])
        control_ape = abs(float(row["control_prediction_vnd"]) - target) / target
        candidate_ape = abs(float(row["candidate_prediction_vnd"]) - target) / target
        delta = candidate_ape - control_ape
        residual_deltas.append(delta)
        if delta < -1e-12:
            improved += 1
        elif delta > 1e-12:
            worsened += 1
        else:
            tied += 1
        city_project[
            (str(row.get("city") or "UNKNOWN"), str(row.get("project_id") or "UNKNOWN"))
        ].append(
            {"property_cluster_id": row["property_cluster_id"], "ape_delta": delta}
        )
    group_rows = []
    for (city, project), observations in city_project.items():
        clusters = {str(row["property_cluster_id"]) for row in observations}
        mean_delta = sum(row["ape_delta"] for row in observations) / len(observations)
        group_rows.append(
            {
                "city": city,
                "project_id": project,
                "n_observations": len(observations),
                "n_property_clusters": len(clusters),
                "mean_ape_delta": mean_delta,
                "small_support_descriptive": len(clusters) < 30,
            }
        )
    group_rows.sort(key=lambda item: item["mean_ape_delta"])
    quantiles = {
        f"q{int(q * 100):02d}": _quantile(residual_deltas, q)
        for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
    }
    return {
        "definition": "candidate APE minus control APE; lower is better",
        "improved_rows": improved,
        "worsened_rows": worsened,
        "tied_rows": tied,
        "fractions": {
            "improved": improved / len(rows),
            "worsened": worsened / len(rows),
            "tied": tied / len(rows),
        },
        "ape_delta_quantiles": quantiles,
        "largest_improvement_city_project_groups": group_rows[:10],
        "largest_regression_city_project_groups": list(reversed(group_rows[-10:])),
    }


def validate_paired_oof(
    control: Iterable[dict[str, Any]],
    candidate: Iterable[dict[str, Any]],
    *,
    expected_observations: int = 4072,
) -> list[dict[str, Any]]:
    """Require exact row/fold/cluster/target identity before scoring either arm."""
    control_rows = list(control)
    candidate_rows = list(candidate)
    if (
        len(control_rows) != expected_observations
        or len(candidate_rows) != expected_observations
    ):
        raise ValueError(
            "paired_oof_row_count_mismatch: "
            f"expected={expected_observations}; control={len(control_rows)}; "
            f"candidate={len(candidate_rows)}"
        )

    def index(rows: list[dict[str, Any]], arm: str) -> dict[str, dict[str, Any]]:
        output: dict[str, dict[str, Any]] = {}
        for row in rows:
            observation_id = str(row.get("observation_id") or "").strip()
            cluster_id = str(row.get("property_cluster_id") or "").strip()
            if not observation_id or not cluster_id or row.get("fold") is None:
                raise ValueError(f"{arm}_oof_identity_missing")
            if observation_id in output:
                raise ValueError(f"{arm}_oof_duplicate_observation_id")
            _positive_finite(row, "target_vnd")
            _positive_finite(row, "prediction_vnd")
            output[observation_id] = row
        return output

    control_by_id = index(control_rows, "control")
    candidate_by_id = index(candidate_rows, "candidate")
    if control_by_id.keys() != candidate_by_id.keys():
        raise ValueError("paired_oof_observation_id_set_mismatch")

    paired: list[dict[str, Any]] = []
    cluster_folds: dict[str, set[str]] = defaultdict(set)
    for observation_id in sorted(control_by_id):
        base = control_by_id[observation_id]
        trial = candidate_by_id[observation_id]
        for key in (
            "property_cluster_id",
            "fold",
            "target_vnd",
            "city",
            "district",
            "project_id",
            "area_m2",
            "reference_ppsqm",
            "allowed_donor_cluster_count",
            "reference_donor_cluster_ids_sha256",
        ):
            if key not in base or key not in trial:
                raise ValueError(f"paired_oof_scope_field_missing:{key}")
            if base[key] != trial[key]:
                raise ValueError(f"paired_oof_{key}_mismatch:{observation_id}")
        control_support = base.get(
            "support_cluster_count", base.get("reference_support_cluster_count")
        )
        candidate_support = trial.get(
            "reference_support_cluster_count", trial.get("support_cluster_count")
        )
        if control_support is None or candidate_support is None:
            raise ValueError("paired_oof_scope_field_missing:reference_support_count")
        if control_support != candidate_support:
            raise ValueError(
                f"paired_oof_reference_support_count_mismatch:{observation_id}"
            )
        for arm, row in (("control", base), ("candidate", trial)):
            if row.get("query_cluster_excluded") is not True:
                raise ValueError(f"{arm}_query_cluster_exclusion_not_proven")
            if int(row.get("donor_overlap_count", -1)) != 0:
                raise ValueError(f"{arm}_reference_donor_overlap")
        cluster = str(base["property_cluster_id"])
        cluster_folds[cluster].add(str(base["fold"]))
        paired.append(
            {
                **base,
                "control_prediction_vnd": float(base["prediction_vnd"]),
                "candidate_prediction_vnd": float(trial["prediction_vnd"]),
                "listing_furniture": trial.get("listing_furniture", "UNKNOWN"),
                "project_cluster_count_log1p": trial.get("project_cluster_count_log1p"),
                "source": trial.get("source"),
            }
        )
    spanning = sorted(
        cluster for cluster, folds in cluster_folds.items() if len(folds) != 1
    )
    if spanning:
        raise ValueError(f"property_clusters_span_oof_folds:{spanning[:5]}")
    if len({str(row["fold"]) for row in paired}) != 5:
        raise ValueError("paired_oof_expected_five_folds")
    return paired


def _paired_bootstrap(
    rows: list[dict[str, Any]], *, n_resamples: int, seed: int
) -> dict[str, Any]:
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cluster[str(row["property_cluster_id"])].append(row)
    clusters = sorted(by_cluster)
    if len(clusters) < 2:
        raise ValueError("cluster_bootstrap_requires_multiple_clusters")
    rng = random.Random(seed)
    keys = ("mape_fraction", "mdape_fraction", "mae_vnd", "p95_ape_fraction")
    deltas: dict[str, list[float]] = {key: [] for key in keys}
    for _ in range(n_resamples):
        draw = [rng.choice(clusters) for _ in clusters]
        sampled = [row for cluster in draw for row in by_cluster[cluster]]
        control = _metrics(sampled, "control_prediction_vnd")
        candidate = _metrics(sampled, "candidate_prediction_vnd")
        for key in keys:
            deltas[key].append(float(candidate[key]) - float(control[key]))

    ci: dict[str, Any] = {}
    for key, values in deltas.items():
        lower = _quantile(values, 0.025)
        upper = _quantile(values, 0.975)
        median = _quantile(values, 0.5)
        unit = "VND" if key == "mae_vnd" else "percentage_points"
        multiplier = 1.0 if key == "mae_vnd" else 100.0
        ci[key] = {
            "delta_candidate_minus_control": multiplier * (sum(values) / len(values)),
            "ci95_percentile": [multiplier * lower, multiplier * upper],
            "bootstrap_median_delta": multiplier * median,
            "reported_unit": unit,
        }
    return {
        "method": (
            "paired property-cluster bootstrap; shared cluster draws for both arms"
        ),
        "interval_method": "percentile",
        "confidence_level": 0.95,
        "n_resamples": n_resamples,
        "seed": seed,
        "n_property_clusters": len(clusters),
        "row_weighting": (
            "retain all rows per drawn cluster; repeated cluster draws repeat rows"
        ),
        "delta_definition": (
            "candidate loss minus control loss; negative favors candidate"
        ),
        "metrics": ci,
        "interpretation_limit": (
            "Descriptive uncertainty interval; not a statistical-significance "
            "or promotion rule."
        ),
    }


def analyze_paired_furniture_oof(
    control: Iterable[dict[str, Any]],
    candidate: Iterable[dict[str, Any]],
    *,
    expected_observations: int = 4072,
    n_resamples: int = 2000,
    seed: int = 42,
    candidate_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare exact paired train OOF records; does not fit, split, or tune."""
    if n_resamples <= 0:
        raise ValueError("n_resamples_must_be_positive")
    rows = validate_paired_oof(
        control, candidate, expected_observations=expected_observations
    )
    control_metrics = _metrics(rows, "control_prediction_vnd")
    candidate_metrics = _metrics(rows, "candidate_prediction_vnd")
    lower_better = {
        "mape_fraction",
        "mdape_fraction",
        "mae_vnd",
        "rmse_vnd",
        "p90_ape_fraction",
        "p95_ape_fraction",
        "signed_percentage_bias",
    }
    deltas = {
        key: float(candidate_metrics[key]) - float(control_metrics[key])
        for key in control_metrics
        if key not in {"n_observations", "n_property_clusters"}
    }
    by_fold: dict[str, dict[str, Any]] = {}
    for fold in sorted({str(row["fold"]) for row in rows}):
        fold_rows = [row for row in rows if str(row["fold"]) == fold]
        fold_control = _metrics(fold_rows, "control_prediction_vnd")
        fold_candidate = _metrics(fold_rows, "candidate_prediction_vnd")
        by_fold[fold] = {
            "n_observations": len(fold_rows),
            "n_property_clusters": len(
                {str(row["property_cluster_id"]) for row in fold_rows}
            ),
            "control": fold_control,
            "candidate": fold_candidate,
            "delta_candidate_minus_control": {
                key: float(fold_candidate[key]) - float(fold_control[key])
                for key in fold_control
                if key not in {"n_observations", "n_property_clusters"}
            },
        }
    fold_mape_deltas = [
        by_fold[fold]["delta_candidate_minus_control"]["mape_fraction"]
        for fold in by_fold
    ]
    return {
        "schema_version": "avm.phase3a-furniture-paired-oof.v1",
        "scope": (
            "corrected T00 train-only fixed five-fold Group-OOF; "
            "no validation/test targets"
        ),
        "n_observations": len(rows),
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "control": control_metrics,
        "candidate": candidate_metrics,
        "delta_candidate_minus_control": deltas,
        "mape_delta_percentage_points": 100.0 * deltas["mape_fraction"],
        "metric_direction": {
            key: (
                "closer_to_zero"
                if key == "signed_percentage_bias"
                else "lower"
                if key in lower_better
                else "higher"
            )
            for key in deltas
        },
        "folds": by_fold,
        "fold_direction_consistency": {
            "status": "descriptive_only; fixed folds are not independent experiments",
            "mape_candidate_better_folds": sum(delta < 0 for delta in fold_mape_deltas),
            "mape_candidate_worse_folds": sum(delta > 0 for delta in fold_mape_deltas),
            "mape_tied_folds": sum(delta == 0 for delta in fold_mape_deltas),
        },
        "paired_cluster_bootstrap": _paired_bootstrap(
            rows, n_resamples=n_resamples, seed=seed
        ),
        **_subgroups_and_composition(rows),
        "residual_diagnostics": _residual_diagnostics(rows),
        "candidate_metadata": candidate_metadata or {"status": "not_supplied"},
        "statistical_significance_claim": "not made",
    }
