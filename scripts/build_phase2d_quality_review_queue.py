"""Create ID-level review flags without reading validation/test target bytes."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from avm.data.lineage import load_anchor
from avm.diagnostics.phase2d_data import (
    TARGET_FIELD,
    _fold_train_ids,
    _iter_records,
    _verify_used_pin,
    load_training_labels,
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.std() == 0 or ya.std() == 0:
        return None
    return float(np.corrcoef(xa, ya)[0, 1])


def _rank(values: list[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    order = np.argsort(values_array, kind="mergesort")
    ranks = np.empty(len(values_array), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while (
            end < len(order) and values_array[order[end]] == values_array[order[start]]
        ):
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def _numeric_features(row: dict[str, Any], geo: dict[str, Any]) -> dict[str, float]:
    result = {}
    for field in ("area_m2", "bedrooms", "bathrooms"):
        number = _number(row.get(field))
        if number is not None:
            result[field] = number
    coordinate = geo.get("geo_coordinate") or {}
    for field in ("latitude", "longitude"):
        number = _number(coordinate.get(field))
        if number is not None:
            result[f"geo_{field}"] = number
    for field, payload in (geo.get("geo_features") or {}).items():
        if isinstance(payload, dict):
            number = _number(payload.get("value"))
            if number is not None:
                result[f"geo_{field}"] = number
    return result


def build(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=root
    )
    data_pin = _verify_used_pin(anchor, "dataset", "path")
    geo_pin = _verify_used_pin(anchor, "dataset", "strict_geo_path")
    fold_pin = _verify_used_pin(anchor, "splits", "fold_path")
    train_ids, _ = _fold_train_ids(anchor.path_for("splits", "fold_path"))
    rows = list(_iter_records(anchor.path_for("dataset", "path")))
    if any(TARGET_FIELD in row for row in rows):
        raise ValueError("Quality covariate read decoded a target field")
    if (
        len(rows) != 6263
        or len({str(row.get("observation_id")) for row in rows}) != 6263
    ):
        raise ValueError("Corrected anchor cohort count or observation IDs changed")
    if {
        str(row["observation_id"]) for row in rows if row["partition"] == "train"
    } != train_ids:
        raise ValueError("Corrected train rows do not equal frozen train ID set")

    labels = load_training_labels(root)
    geo_rows = list(_iter_records(anchor.path_for("dataset", "strict_geo_path")))
    geo_by_id = {str(row.get("observation_id")): row for row in geo_rows}
    if len(geo_by_id) != len(geo_rows):
        raise ValueError("Strict GEO overlay has duplicate observation IDs")
    train_prices = np.asarray(list(labels.labels.values()), dtype=float)
    p01, p99 = np.quantile(train_prices, [0.01, 0.99])
    ppsqm = [
        labels.labels[row["observation_id"]] / _number(row.get("area_m2"))
        for row in rows
        if row.get("partition") == "train"
        and _number(row.get("area_m2")) is not None
        and _number(row.get("area_m2")) > 0
    ]
    ppsqm_p01, ppsqm_p99 = np.quantile(ppsqm, [0.01, 0.99])

    review_rows: list[dict[str, Any]] = []
    listing_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    train_numeric: list[tuple[dict[str, Any], dict[str, float], float, float]] = []
    for row in rows:
        obs_id = str(row.get("observation_id"))
        part = str(row.get("partition"))
        listing_id = str(row.get("source_listing_id") or "")
        area = _number(row.get("area_m2"))
        price = labels.labels.get(obs_id) if obs_id in train_ids else None
        unit_ratio = (
            price / area
            if price is not None and area is not None and area > 0
            else None
        )
        geo = geo_by_id.get(obs_id, {})
        numeric = _numeric_features(row, geo)
        if price is not None and unit_ratio is not None:
            train_numeric.append((row, numeric, float(price), float(unit_ratio)))
        flags: list[str] = []
        if price is not None:
            if price < p01:
                flags.append("asking_price_below_train_p01")
            if price > p99:
                flags.append("asking_price_above_train_p99")
            if price > 100e9:
                flags.append("asking_price_over_100b_vnd")
            if unit_ratio is not None and unit_ratio < ppsqm_p01:
                flags.append("price_over_recorded_area_below_train_p01")
            if unit_ratio is not None and unit_ratio > ppsqm_p99:
                flags.append("price_over_recorded_area_above_train_p99")
        if area is not None and area > 300:
            flags.append("recorded_area_over_300")
        if _number(row.get("bedrooms")) == 0:
            flags.append("bedrooms_zero")
        if (_number(row.get("bedrooms")) or 0) > 5:
            flags.append("bedrooms_over_5")
        if (_number(row.get("bathrooms")) or 0) > 5:
            flags.append("bathrooms_over_5")
        if listing_id:
            listing_groups[listing_id].append(row)
        if flags:
            review_rows.append(
                {
                    "observation_id": obs_id,
                    "source_listing_id": listing_id,
                    "partition": part,
                    "city": row.get("city"),
                    "district": row.get("district"),
                    "project_id": (row.get("f1_values") or {}).get("project_id"),
                    "property_cluster_id": row.get("property_cluster_id"),
                    "asking_price_vnd_train_only": price,
                    "area_m2_recorded": area,
                    "price_over_recorded_area_vnd_per_area_unit_train_only": unit_ratio,
                    "bedrooms": row.get("bedrooms"),
                    "bathrooms": row.get("bathrooms"),
                    "quality_reason": row.get("quality_reason"),
                    "price_quality": row.get("price_quality"),
                    "review_flags": flags,
                    "source_semantic_review": (
                        "NOT_REVIEWED_SOURCE_EVIDENCE_UNAVAILABLE"
                    ),
                    "interpretation": (
                        "screening flag only; retain pending source and "
                        "area-unit verification"
                    ),
                }
            )

    repeated_listing_groups = []
    for listing_id, group in sorted(listing_groups.items()):
        if len(group) < 2:
            continue
        repeated_listing_groups.append(
            {
                "source_listing_id": listing_id,
                "observation_count": len(group),
                "observation_ids": [str(row["observation_id"]) for row in group],
                "partitions": sorted({str(row["partition"]) for row in group}),
                "cities": sorted({str(row.get("city") or "UNKNOWN") for row in group}),
                "districts": sorted(
                    {str(row.get("district") or "UNKNOWN") for row in group}
                ),
                "project_ids": sorted(
                    {
                        str((row.get("f1_values") or {}).get("project_id") or "UNKNOWN")
                        for row in group
                    }
                ),
                "property_cluster_ids": sorted(
                    {str(row.get("property_cluster_id") or "UNKNOWN") for row in group}
                ),
                "review_status": "POSSIBLE_REPOST_OR_OBSERVATION_HISTORY; UNRESOLVED",
            }
        )

    raw_train = np.asarray(list(labels.labels.values()), dtype=float)
    log_train = np.log(raw_train)

    def centered(values: list[float], cities: list[str]) -> list[float]:
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, city in enumerate(cities):
            grouped[city].append(index)
        result = list(values)
        for indices in grouped.values():
            mean = float(np.mean([values[index] for index in indices]))
            for index in indices:
                result[index] -= mean
        return result

    target_correlations = []
    numeric_fields = sorted(
        {field for _, features, _, _ in train_numeric for field in features}
    )
    for field in numeric_fields:
        complete = [
            (row, features[field], price, unit_ratio)
            for row, features, price, unit_ratio in train_numeric
            if field in features
        ]
        field_values = [item[1] for item in complete]
        log_targets = [float(np.log(item[2])) for item in complete]
        log_unit = [float(np.log(item[3])) for item in complete]
        cities = [str(item[0].get("city") or "UNKNOWN") for item in complete]
        target_correlations.append(
            {
                "field": field,
                "n": len(complete),
                "pearson_with_log_asking_price": _pearson(field_values, log_targets),
                "pearson_with_log_price_over_recorded_area": _pearson(
                    field_values, log_unit
                ),
                "pearson_with_city_centered_log_asking_price": _pearson(
                    centered(field_values.copy(), cities),
                    centered(log_targets.copy(), cities),
                ),
                "spearman_with_log_asking_price": _pearson(
                    _rank(field_values).tolist(), _rank(log_targets).tolist()
                ),
            }
        )

    redundancy_pairs = []
    all_redundancy_pairs = []
    for index, left in enumerate(numeric_fields):
        for right in numeric_fields[index + 1 :]:
            complete = [
                (row, features[left], features[right])
                for row, features, _, _ in train_numeric
                if left in features and right in features
            ]
            if len(complete) < 100:
                continue
            left_values = [item[1] for item in complete]
            right_values = [item[2] for item in complete]
            city_values = [str(item[0].get("city") or "UNKNOWN") for item in complete]
            pooled = _pearson(left_values, right_values)
            within_city = _pearson(
                centered(left_values.copy(), city_values),
                centered(right_values.copy(), city_values),
            )
            pair = {
                "left": left,
                "right": right,
                "n": len(complete),
                "pearson_pooled": pooled,
                "pearson_city_centered": within_city,
            }
            all_redundancy_pairs.append(pair)
            if pooled is not None and (
                abs(pooled) >= 0.8
                or (within_city is not None and abs(within_city) >= 0.8)
            ):
                redundancy_pairs.append(pair)

    project_groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    district_groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row, _, price, unit_ratio in train_numeric:
        project = str((row.get("f1_values") or {}).get("project_id") or "")
        district = str(row.get("district") or "")
        if project:
            project_groups[project].append((price, unit_ratio))
        if district:
            district_groups[f"{row.get('city')}::{district}"].append(
                (price, unit_ratio)
            )

    def group_support(groups: dict[str, list[tuple[float, float]]]) -> dict[str, Any]:
        supports = [len(values) for values in groups.values()]
        repeated = [values for values in groups.values() if len(values) > 1]
        within_spread = [
            float(np.std(np.log([value[1] for value in values]))) for values in repeated
        ]
        return {
            "unique_groups": len(groups),
            "rows_with_group_id": sum(supports),
            "support_1": sum(value == 1 for value in supports),
            "support_2_to_4": sum(2 <= value <= 4 for value in supports),
            "support_5_plus": sum(value >= 5 for value in supports),
            "groups_with_2_plus": len(repeated),
            "median_within_group_sd_log_price_over_recorded_area": (
                float(np.median(within_spread)) if within_spread else None
            ),
            "meaning": (
                "train-only descriptive grouping; not an independent-market "
                "sample or donor-quality claim"
            ),
        }

    raw_skew = float(
        np.mean((raw_train - raw_train.mean()) ** 3) / raw_train.std() ** 3
    )
    log_skew = float(
        np.mean((log_train - log_train.mean()) ** 3) / log_train.std() ** 3
    )
    area_ratio_complete = [
        (row, features, price, ratio)
        for row, features, price, ratio in train_numeric
        if features.get("area_m2", 0) > 0
    ]
    log_area = [float(np.log(item[1]["area_m2"])) for item in area_ratio_complete]
    log_price = [float(np.log(item[2])) for item in area_ratio_complete]
    log_ratio = [float(np.log(item[3])) for item in area_ratio_complete]
    bedroom_area = [
        (float(_number(row["bedrooms"])), float(_number(row["area_m2"])))
        for row, _, _, _ in train_numeric
        if _number(row.get("bedrooms")) is not None
    ]
    bathroom_area = [
        (float(_number(row["bathrooms"])), float(_number(row["area_m2"])))
        for row, _, _, _ in train_numeric
        if _number(row.get("bathrooms")) is not None
    ]
    grouped_project_area: dict[str, list[tuple[float, float, float]]] = defaultdict(
        list
    )
    for row, _, price, ratio in train_numeric:
        project = str((row.get("f1_values") or {}).get("project_id") or "")
        area = _number(row.get("area_m2"))
        if project and area is not None and area > 0:
            grouped_project_area[project].append(
                (float(np.log(area)), float(np.log(ratio)), float(np.log(price)))
            )
    project_area_residuals: list[float] = []
    project_ratio_residuals: list[float] = []
    project_price_residuals: list[float] = []
    project_groups_support_5 = 0
    for group in grouped_project_area.values():
        if len(group) < 5:
            continue
        project_groups_support_5 += 1
        areas = [item[0] for item in group]
        ratios = [item[1] for item in group]
        prices = [item[2] for item in group]
        project_area_residuals.extend(value - float(np.mean(areas)) for value in areas)
        project_ratio_residuals.extend(
            value - float(np.mean(ratios)) for value in ratios
        )
        project_price_residuals.extend(
            value - float(np.mean(prices)) for value in prices
        )

    target_bins: dict[str, list[dict[str, Any]]] = {}
    numeric_uniqueness: dict[str, dict[str, Any]] = {}
    for field in numeric_fields:
        complete = [
            (features[field], float(np.log(price)), float(np.log(ratio)), price)
            for _, features, price, ratio in train_numeric
            if field in features
        ]
        values = np.asarray([item[0] for item in complete], dtype=float)
        cutpoints = sorted(
            set(float(value) for value in np.quantile(values, np.arange(0.1, 1.0, 0.1)))
        )
        bin_ids = np.searchsorted(cutpoints, values, side="right")
        field_bins = []
        for bin_id in sorted(set(bin_ids.tolist())):
            chosen = [
                complete[index]
                for index, current_id in enumerate(bin_ids)
                if current_id == bin_id
            ]
            field_bins.append(
                {
                    "bin": int(bin_id),
                    "n": len(chosen),
                    "feature_min": min(item[0] for item in chosen),
                    "feature_max": max(item[0] for item in chosen),
                    "median_log_asking_price": float(
                        np.median([item[1] for item in chosen])
                    ),
                    "median_log_price_over_recorded_area": float(
                        np.median([item[2] for item in chosen])
                    ),
                    "median_asking_price_vnd": float(
                        np.median([item[3] for item in chosen])
                    ),
                }
            )
        target_bins[field] = field_bins
        numeric_uniqueness[field] = {
            "n": int(values.size),
            "unique_values": int(np.unique(values).size),
            "zero_values": int(np.count_nonzero(values == 0)),
            "negative_values": int(np.count_nonzero(values < 0)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "constant": bool(np.unique(values).size == 1),
        }

    summary = {
        "schema_version": "avm.phase2d-quality-review-queue.v1",
        "anchor_id": anchor.anchor_id,
        "dataset_pin": data_pin,
        "geo_pin": geo_pin,
        "fold_pin": fold_pin,
        "train_label_source_sha256": labels.source_sha256,
        "train_ids_sha256": labels.observation_ids_sha256,
        "decoded_train_target_count": labels.decoded_target_count,
        "skipped_train_label_source_counts": labels.skipped_target_counts,
        "query_source_opened": labels.query_source_opened,
        "query_target_fields_decoded": 0,
        "target_tail_thresholds": {
            "train_p01_vnd": float(p01),
            "train_p99_vnd": float(p99),
        },
        "recorded_area_ratio_thresholds": {
            "train_p01_vnd_per_recorded_area_unit": float(ppsqm_p01),
            "train_p99_vnd_per_recorded_area_unit": float(ppsqm_p99),
            "area_unit_verified": False,
        },
        "target_distribution_shape": {
            "n": len(raw_train),
            "raw_vnd_skew_moment": raw_skew,
            "log_vnd_mean": float(log_train.mean()),
            "log_vnd_sd": float(log_train.std()),
            "log_vnd_skew_moment": log_skew,
        },
        "numeric_target_correlations": {
            "scope": "train only; pooled and city-centered descriptive correlations",
            "results": target_correlations,
            "confounding_note": (
                "City-centered values are within-city associations, not causal "
                "effects; residual composition, project, and sourcing "
                "differences remain."
            ),
        },
        "structural_correlations": {
            "scope": "train only; Pearson on complete observations",
            "bedrooms_vs_area": {
                "n": len(bedroom_area),
                "pearson": _pearson(
                    [item[0] for item in bedroom_area],
                    [item[1] for item in bedroom_area],
                ),
            },
            "bathrooms_vs_area": {
                "n": len(bathroom_area),
                "pearson": _pearson(
                    [item[0] for item in bathroom_area],
                    [item[1] for item in bathroom_area],
                ),
            },
            "log_area_vs_log_price_over_recorded_area": {
                "n": len(area_ratio_complete),
                "pearson": _pearson(log_area, log_ratio),
            },
            "log_area_vs_log_asking_price": {
                "n": len(area_ratio_complete),
                "pearson": _pearson(log_area, log_price),
            },
            "within_project_support_at_least_5": {
                "projects": project_groups_support_5,
                "rows": len(project_area_residuals),
                "pearson_log_area_vs_log_asking_price": _pearson(
                    project_area_residuals, project_price_residuals
                ),
                "pearson_log_area_vs_log_price_over_recorded_area": _pearson(
                    project_area_residuals, project_ratio_residuals
                ),
            },
            "notes": (
                "Within-project correlation uses project-demeaned train rows "
                "only and requires at least 5 rows per project; group rows are "
                "not independent. Price-per-recorded-area has area in its "
                "denominator, so its relation to area is partly mechanical."
            ),
        },
        "numeric_feature_unique_ranges": numeric_uniqueness,
        "train_only_numeric_feature_target_bins": {
            "method": (
                "feature quantile cutpoints at deciles; duplicate cutpoints "
                "collapsed; price and recorded-area ratio medians per bin"
            ),
            "records": target_bins,
        },
        "numeric_redundancy_pairs_abs_pearson_gte_0_8": {
            "scope": "train only; all numeric pairs with at least 100 complete rows",
            "results": redundancy_pairs,
            "interpretation": (
                "Pooled correlations may reflect city composition; city-centered "
                "correlations are also reported where available."
            ),
        },
        "numeric_redundancy_all_pairs": {
            "scope": "train only; complete pairs with at least 100 rows, all 20 fields",
            "pairs": all_redundancy_pairs,
            "count": len(all_redundancy_pairs),
        },
        "train_project_support": group_support(project_groups),
        "train_city_district_support": group_support(district_groups),
        "flagged_observation_rows": len(review_rows),
        "repeated_source_listing_groups": len(repeated_listing_groups),
        "review_semantics": (
            "Flags are not data-error labels; no row is removed or modified."
        ),
        "rows": review_rows,
        "repeated_listing_groups": repeated_listing_groups,
    }
    return review_rows, summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "reports/avm/phase2d_data_eda/run_20261011/quality"
    output.mkdir(parents=True, exist_ok=True)
    rows, summary = build(root)
    (output / "record_review_queue.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    columns = list(rows[0]) if rows else []
    with (output / "record_review_queue.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "review_flags": ";".join(row["review_flags"]),
                }
            )
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in {"rows", "repeated_listing_groups"}
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
