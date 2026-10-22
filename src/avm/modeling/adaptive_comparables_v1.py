"""Fold-safe adaptive comparable premium features for Data v2."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import median
from typing import Any

from avm.modeling.reference_features import _fold_by_cluster

STRUCTURAL_FIELDS = ("log_area", "bedrooms", "bathrooms")
MAX_DONORS = 5
TIER_COSTS = {"same_project": 0.0, "same_city_district": 0.5, "same_city": 1.0}
PRIOR_STRENGTH = 2.0


def _text(row: Mapping[str, Any], key: str) -> str | None:
    value = row.get(key)
    if value is None or str(value).strip().casefold() in {"", "unknown", "none"}:
        return None
    return str(value)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _cluster_id(row: Mapping[str, Any]) -> str:
    value = _text(row, "property_cluster_id")
    if value is None:
        raise ValueError("Every comparable row needs property_cluster_id")
    return value


def _representatives(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    chosen: dict[str, tuple[tuple[str, str], Mapping[str, Any]]] = {}
    seen_observations: set[str] = set()
    for row in rows:
        cluster = _cluster_id(row)
        observation = _text(row, "observation_id")
        if observation is None:
            raise ValueError("Every comparable row needs observation_id")
        if observation in seen_observations:
            raise ValueError(f"Duplicate observation_id: {observation}")
        seen_observations.add(observation)
        listing = _text(row, "source_listing_id") or ""
        key = (listing, observation)
        previous = chosen.get(cluster)
        if previous is None or key < previous[0]:
            chosen[cluster] = (key, row)
    return [chosen[key][1] for key in sorted(chosen)]


def _structural(row: Mapping[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    area = _finite(row.get("area_m2"))
    if area is not None and area > 0:
        result["log_area"] = math.log(area)
    for field in ("bedrooms", "bathrooms"):
        value = _finite(row.get(field))
        if value is not None:
            result[field] = value
    return result


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _scales(rows: list[Mapping[str, Any]]) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for field, value in _structural(row).items():
            values[field].append(value)
    result = {}
    for field in STRUCTURAL_FIELDS:
        observed = values[field]
        if observed:
            spread = _percentile(observed, 0.75) - _percentile(observed, 0.25)
            result[field] = spread if spread > 0 else 1.0
        else:
            result[field] = 1.0
    return result


def _distance(
    query: Mapping[str, Any], donor: Mapping[str, Any], scales: Mapping[str, float]
) -> float | None:
    q = _structural(query)
    d = _structural(donor)
    shared = sorted(q.keys() & d.keys())
    if not shared:
        return None
    return math.sqrt(
        sum(((q[field] - d[field]) / scales[field]) ** 2 for field in shared)
        / len(shared)
    )


def _log_ppsqm(row: Mapping[str, Any]) -> float:
    price = _finite(row.get("asking_price_vnd"))
    area = _finite(row.get("area_m2"))
    if price is None or price <= 0 or area is None or area <= 0:
        raise ValueError("Fit donor needs positive finite target and area")
    return math.log(price / area)


def _weighted_median(values: list[tuple[float, float, str]]) -> float:
    ordered = sorted(values, key=lambda item: (item[0], item[2]))
    total = sum(weight for _, weight, _ in ordered)
    halfway = total / 2
    cumulative = 0.0
    for value, weight, _cluster in ordered:
        cumulative += weight
        if cumulative >= halfway:
            return value
    return ordered[-1][0]


def build_query_feature(
    query: Mapping[str, Any],
    fit_rows: Iterable[Mapping[str, Any]],
    *,
    t00_reference_log_ppsqm: float,
) -> dict[str, Any]:
    """Build one premium feature from an outer/inner fit pool and targetless query.

    The query mapping is read only for identifiers, location and structural
    covariates. It never reads a query target. Fit-pool target values supply the
    comparable statistics, with the query cluster removed before every step.
    """

    observation = _text(query, "observation_id")
    cluster = _cluster_id(query)
    if observation is None:
        raise ValueError("Every comparable query needs observation_id")
    baseline = _finite(t00_reference_log_ppsqm)
    if baseline is None:
        raise ValueError("T00 reference log(price/m2) must be finite")

    eligible_rows = [row for row in fit_rows if _cluster_id(row) != cluster]
    representatives = _representatives(eligible_rows)
    scales = _scales(representatives)
    city = _text(query, "city")
    district = _text(query, "district")
    project = _text(query, "project_id")
    local_pool = [
        row for row in representatives if city is None or _text(row, "city") == city
    ]
    local_scope = "city" if city is not None else "global"

    scored: list[tuple[float, str, Mapping[str, Any], float, str]] = []
    for row in local_pool:
        distance = _distance(query, row, scales)
        if distance is None:
            continue
        if project is not None and _text(row, "project_id") == project:
            tier = "same_project"
        elif (
            city is not None
            and district is not None
            and _text(row, "city") == city
            and _text(row, "district") == district
        ):
            tier = "same_city_district"
        else:
            tier = "same_city"
        score = distance + TIER_COSTS[tier]
        donor_cluster = _cluster_id(row)
        scored.append((score, donor_cluster, row, distance, tier))

    scored.sort(key=lambda item: (item[0], item[1]))
    selected = scored[:MAX_DONORS]
    parent_pool = representatives
    parent_level = "global"
    if city is not None:
        city_rows = [row for row in representatives if _text(row, "city") == city]
        if district is not None:
            district_rows = [
                row for row in city_rows if _text(row, "district") == district
            ]
            if district_rows:
                parent_pool = district_rows
                parent_level = "city_district"
            elif city_rows:
                parent_pool = city_rows
                parent_level = "city"
        elif city_rows:
            parent_pool = city_rows
            parent_level = "city"

    if not parent_pool:
        raise ValueError("Comparable feature requires at least one fit donor")
    parent_value = median(_log_ppsqm(row) for row in parent_pool)
    selected_details: list[dict[str, Any]] = []
    weighted_values: list[tuple[float, float, str]] = []
    for score, donor_cluster, donor, distance, tier in selected:
        log_ppsqm = _log_ppsqm(donor)
        log_weight = -(score**2) / 2
        selected_details.append(
            {
                "property_cluster_id": donor_cluster,
                "observation_id": _text(donor, "observation_id"),
                "tier": tier,
                "structural_distance": distance,
                "rank_score": score,
                "log_price_per_m2": log_ppsqm,
            }
        )
        weighted_values.append((log_ppsqm, log_weight, donor_cluster))

    if selected:
        max_log_weight = max(item[1] for item in weighted_values)
        normalized_weights = [
            math.exp(item[1] - max_log_weight) for item in weighted_values
        ]
        weighted_values = [
            (value, weight, donor_cluster)
            for (value, _log_weight, donor_cluster), weight in zip(
                weighted_values, normalized_weights, strict=True
            )
        ]
        local_value = _weighted_median(weighted_values)
        total_weight = sum(weight for _, weight, _ in weighted_values)
        squared_weight = sum(weight**2 for _, weight, _ in weighted_values)
        effective_support = total_weight**2 / squared_weight
        alpha = effective_support / (effective_support + PRIOR_STRENGTH)
        normalized_total = sum(normalized_weights)
        weighted_mean = (
            sum(value * weight for value, weight, _cluster in weighted_values)
            / normalized_total
        )
        weighted_dispersion = math.sqrt(
            sum(
                weight * (value - weighted_mean) ** 2
                for value, weight, _cluster in weighted_values
            )
            / normalized_total
        )
        mean_selected_score = (
            sum(
                detail["rank_score"] * weight
                for detail, weight in zip(
                    selected_details, normalized_weights, strict=True
                )
            )
            / normalized_total
        )
    else:
        local_value = None
        effective_support = 0.0
        alpha = 0.0
        weighted_dispersion = None
        mean_selected_score = None
    shrunk = (
        alpha * local_value + (1 - alpha) * parent_value
        if local_value is not None
        else parent_value
    )
    return {
        "observation_id": observation,
        "property_cluster_id": cluster,
        "comparable_premium_log_ppsqm": shrunk - baseline,
        "comparable_log_ppsqm": shrunk,
        "local_weighted_median_log_ppsqm": local_value,
        "parent_log_ppsqm": parent_value,
        "parent_level": parent_level,
        "parent_support_cluster_count": len(parent_pool),
        "local_pool_scope": local_scope,
        "eligible_local_donor_count": len(scored),
        "selected_donor_count": len(selected),
        "effective_support": effective_support,
        "shrinkage_alpha": alpha,
        "mean_selected_score": mean_selected_score,
        "weighted_log_price_per_m2_dispersion": weighted_dispersion,
        "selected_tier_counts": {
            tier: sum(detail["tier"] == tier for detail in selected_details)
            for tier in TIER_COSTS
        },
        "t00_reference_log_ppsqm": baseline,
        "fit_scales": scales,
        "selected_donors": selected_details,
        "query_cluster_overlap_count": sum(item[1] == cluster for item in scored),
    }


def build_inner_oof_features(
    outer_fit_rows: Iterable[Mapping[str, Any]],
    t00_reference_by_observation: Mapping[str, float],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create cluster-held-out features using T00's deterministic fold planner."""

    rows = list(outer_fit_rows)
    observation_ids = [_text(row, "observation_id") for row in rows]
    if any(value is None for value in observation_ids):
        raise ValueError("Every outer-fit row needs observation_id")
    if len(set(observation_ids)) != len(observation_ids):
        raise ValueError("Outer-fit observation IDs must be unique")
    cluster_by_observation = {
        _text(row, "observation_id"): _cluster_id(row) for row in rows
    }
    fold_by_cluster = _fold_by_cluster(
        set(cluster_by_observation.values()), n_splits=n_splits, seed=seed
    )
    result: list[dict[str, Any]] = []
    for fold in sorted(set(fold_by_cluster.values())):
        held_clusters = {
            cluster for cluster, fold_id in fold_by_cluster.items() if fold_id == fold
        }
        inner_fit = [row for row in rows if _cluster_id(row) not in held_clusters]
        held_rows = [row for row in rows if _cluster_id(row) in held_clusters]
        for query in held_rows:
            observation = _text(query, "observation_id")
            if observation not in t00_reference_by_observation:
                raise ValueError(f"Missing inner-OOF T00 reference for {observation}")
            feature = build_query_feature(
                query,
                inner_fit,
                t00_reference_log_ppsqm=t00_reference_by_observation[observation],
            )
            if feature["query_cluster_overlap_count"] != 0:
                raise AssertionError("Inner fit pool contains the held-out cluster")
            feature["inner_fold"] = fold
            feature["inner_fit_cluster_count"] = len(
                {_cluster_id(row) for row in inner_fit}
            )
            result.append(feature)
    return sorted(result, key=lambda item: item["observation_id"])
