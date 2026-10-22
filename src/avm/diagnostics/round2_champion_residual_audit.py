"""Descriptive residual concentration tables for frozen train-only champion OOF."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from avm.diagnostics.phase3a_furniture_analysis import _metrics, _quantile


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def quantile_band(value: float | None, edges: list[float], prefix: str) -> str:
    if value is None or not math.isfinite(value):
        return f"{prefix}_missing"
    for index, edge in enumerate(edges, start=1):
        if value <= edge:
            return f"{prefix}_q{index}"
    return f"{prefix}_q{len(edges) + 1}"


def project_novelty(row: Mapping[str, Any]) -> str:
    project_id = row.get("project_id")
    if (
        project_id is None
        or not str(project_id).strip()
        or str(project_id).strip().casefold() == "unknown"
    ):
        return "missing_project_id"
    support = finite_number(row.get("project_cluster_count"))
    if support is None:
        return "known_project_support_unavailable"
    return (
        "known_project_zero_outer_fit_support"
        if support == 0
        else "known_project_supported_in_outer_fit"
    )


def error_summary(
    rows: list[dict[str, Any]], global_abs_sum: float, global_ape_sum: float
) -> dict[str, Any]:
    if not rows:
        raise ValueError("champion_audit_empty_group")
    raw_metrics = _metrics(rows, "prediction_vnd")
    metrics = {
        key: float(value) if math.isfinite(float(value)) else None
        for key, value in raw_metrics.items()
    }
    targets = [float(row["target_vnd"]) for row in rows]
    predictions = [float(row["prediction_vnd"]) for row in rows]
    signed_log = [
        math.log(prediction) - math.log(target)
        for prediction, target in zip(predictions, targets, strict=True)
    ]
    absolute_errors = [
        abs(prediction - target)
        for prediction, target in zip(predictions, targets, strict=True)
    ]
    ape = [
        absolute / target
        for absolute, target in zip(absolute_errors, targets, strict=True)
    ]
    return {
        **metrics,
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "mean_signed_log_residual": sum(signed_log) / len(signed_log),
        "median_signed_log_residual": _quantile(signed_log, 0.5),
        "mean_signed_percentage_error_percent": 100.0
        * sum(
            (prediction - target) / target
            for prediction, target in zip(predictions, targets, strict=True)
        )
        / len(rows),
        "mean_absolute_error_contribution_share": sum(absolute_errors) / global_abs_sum
        if global_abs_sum
        else None,
        "mean_ape_contribution_share": sum(ape) / global_ape_sum
        if global_ape_sum
        else None,
        "small_support_descriptive_only": len(
            {str(row["property_cluster_id"]) for row in rows}
        )
        < 30,
    }


def grouped_error_tables(
    rows: Iterable[Mapping[str, Any]],
    *,
    group_fields: Iterable[str],
) -> dict[str, dict[str, Any]]:
    materialized = [dict(row) for row in rows]
    global_abs_sum = sum(
        abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
        for row in materialized
    )
    global_ape_sum = sum(
        abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
        / float(row["target_vnd"])
        for row in materialized
    )
    result: dict[str, dict[str, Any]] = {}
    for field in group_fields:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in materialized:
            value = row.get(field)
            label = "MISSING" if value is None else str(value)
            buckets[label].append(row)
        result[field] = {
            label: error_summary(group, global_abs_sum, global_ape_sum)
            for label, group in sorted(buckets.items())
        }
    return result


def error_concentration(
    rows: Iterable[Mapping[str, Any]], *, top_n: int = 25
) -> dict[str, Any]:
    materialized = [dict(row) for row in rows]
    total_abs = sum(
        abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
        for row in materialized
    )
    total_ape = sum(
        abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
        / float(row["target_vnd"])
        for row in materialized
    )
    ranked = sorted(
        materialized,
        key=lambda row: (
            -abs(float(row["prediction_vnd"]) - float(row["target_vnd"])),
            str(row["observation_id"]),
        ),
    )
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in materialized:
        by_cluster[str(row["property_cluster_id"])].append(row)
    clusters = []
    for cluster, members in by_cluster.items():
        abs_sum = sum(
            abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
            for row in members
        )
        ape_sum = sum(
            abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
            / float(row["target_vnd"])
            for row in members
        )
        clusters.append(
            {
                "property_cluster_id": cluster,
                "n_observations": len(members),
                "absolute_error_sum_vnd": abs_sum,
                "absolute_error_contribution_share": abs_sum / total_abs
                if total_abs
                else None,
                "ape_sum": ape_sum,
                "ape_contribution_share": ape_sum / total_ape if total_ape else None,
                "max_ape": max(
                    abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
                    / float(row["target_vnd"])
                    for row in members
                ),
                "dominant_price_band": max(
                    {str(row.get("price_quintile") or "MISSING") for row in members},
                    key=lambda label: sum(
                        str(row.get("price_quintile") or "MISSING") == label
                        for row in members
                    ),
                ),
            }
        )
    clusters.sort(
        key=lambda item: (-item["absolute_error_sum_vnd"], item["property_cluster_id"])
    )
    return {
        "top_rows_by_absolute_error": [
            {
                "observation_id": row["observation_id"],
                "property_cluster_id": row["property_cluster_id"],
                "price_quintile": row.get("price_quintile"),
                "absolute_error_vnd": abs(
                    float(row["prediction_vnd"]) - float(row["target_vnd"])
                ),
                "ape_fraction": abs(
                    float(row["prediction_vnd"]) - float(row["target_vnd"])
                )
                / float(row["target_vnd"]),
                "signed_log_residual": math.log(float(row["prediction_vnd"]))
                - math.log(float(row["target_vnd"])),
            }
            for row in ranked[:top_n]
        ],
        "top_clusters_by_absolute_error": clusters[:top_n],
        "top_clusters_absolute_error_share_cumulative": sum(
            item["absolute_error_contribution_share"] or 0.0
            for item in clusters[:top_n]
        ),
        "total_absolute_error_vnd": total_abs,
        "total_ape_sum": total_ape,
        "top_row_sort": "descending absolute error, then observation_id ascending",
        "top_cluster_sort": (
            "descending aggregate absolute error, then property_cluster_id ascending"
        ),
    }
