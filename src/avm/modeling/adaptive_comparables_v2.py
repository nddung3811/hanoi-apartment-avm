"""Fold-safe adaptive comparable premium features for Data v2."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import median
from typing import Any

import numpy as np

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


class PreparedComparableIndex:
    """Fit-pool structures, robust scales and parent references cached per fold."""

    def __init__(self, fit_rows, *, excluded_cluster_ids=None):
        excluded = excluded_cluster_ids or set()
        self.rows = _representatives(
            row for row in fit_rows if _cluster_id(row) not in excluded
        )
        if not self.rows:
            raise ValueError("Comparable feature requires at least one fit donor")
        self.clusters = tuple(_cluster_id(row) for row in self.rows)
        self.scales = _scales(self.rows)
        self.structural = np.full((len(self.rows), len(STRUCTURAL_FIELDS)), np.nan)
        for i, row in enumerate(self.rows):
            for j, field in enumerate(STRUCTURAL_FIELDS):
                value = _structural(row).get(field)
                if value is not None:
                    self.structural[i, j] = value
        self.cities = np.asarray(
            [_text(r, "city") or "" for r in self.rows], dtype=object
        )
        self.districts = np.asarray(
            [_text(r, "district") or "" for r in self.rows], dtype=object
        )
        self.projects = np.asarray(
            [_text(r, "project_id") or "" for r in self.rows], dtype=object
        )
        self.log_prices = np.asarray([_log_ppsqm(r) for r in self.rows], dtype=float)
        self.city_indexes = {
            city: np.flatnonzero(self.cities == city)
            for city in set(self.cities) - {""}
        }
        self.global_parent = (float(median(self.log_prices)), len(self.rows))
        self.city_parent = {
            city: (float(median(self.log_prices[idx])), len(idx))
            for city, idx in self.city_indexes.items()
        }
        self.district_parent = {}
        for city, idx in self.city_indexes.items():
            for district in set(self.districts[idx]) - {""}:
                cell = idx[self.districts[idx] == district]
                self.district_parent[(city, district)] = (
                    float(median(self.log_prices[cell])),
                    len(cell),
                )

    def transform(self, query, *, t00_reference_log_ppsqm):
        observation = _text(query, "observation_id")
        cluster = _cluster_id(query)
        if observation is None:
            raise ValueError("Every comparable query needs observation_id")
        if cluster in self.clusters:
            raise ValueError("Prepared comparable index contains query cluster")
        baseline = _finite(t00_reference_log_ppsqm)
        if baseline is None:
            raise ValueError("T00 reference log(price/m2) must be finite")
        city, district, project = (
            _text(query, key) for key in ("city", "district", "project_id")
        )
        indexes = (
            self.city_indexes.get(city, np.asarray([], dtype=int))
            if city
            else np.arange(len(self.rows))
        )
        query_structure = _structural(query)
        columns = [
            i for i, key in enumerate(STRUCTURAL_FIELDS) if key in query_structure
        ]
        chosen_details = []
        weighted_values = []
        mean_score = dispersion = None
        eligible_count = 0
        if len(indexes) and columns:
            donor_values = self.structural[indexes][:, columns]
            qvalues = np.asarray(
                [query_structure[STRUCTURAL_FIELDS[i]] for i in columns]
            )
            scales = np.asarray([self.scales[STRUCTURAL_FIELDS[i]] for i in columns])
            valid = np.isfinite(donor_values)
            counts = valid.sum(axis=1)
            squared = np.where(valid, ((donor_values - qvalues) / scales) ** 2, 0).sum(
                axis=1
            )
            eligible = counts > 0
            eligible_count = int(eligible.sum())
            distances = np.full(len(indexes), np.inf)
            distances[eligible] = np.sqrt(squared[eligible] / counts[eligible])
            pmatch = (
                self.projects[indexes] == project
                if project
                else np.zeros(len(indexes), dtype=bool)
            )
            dmatch = (
                self.districts[indexes] == district
                if city and district
                else np.zeros(len(indexes), dtype=bool)
            )
            costs = np.where(pmatch, 0.0, np.where(dmatch, 0.5, 1.0))
            scores = distances + costs
            pos = np.flatnonzero(eligible)
            clusters = np.asarray(
                [self.clusters[indexes[i]] for i in pos], dtype=object
            )
            order = np.lexsort((clusters, scores[pos]))[:MAX_DONORS]
            chosen_pos = pos[order]
            chosen_idx = indexes[chosen_pos]
            chosen_scores = scores[chosen_pos]
            chosen_logs = self.log_prices[chosen_idx]
            logw = -(chosen_scores**2) / 2
            weights = np.exp(logw - np.max(logw))
            weights /= weights.sum()
            for idx, pos_i, score, weight in zip(
                chosen_idx, chosen_pos, chosen_scores, weights, strict=True
            ):
                row = self.rows[int(idx)]
                tier = (
                    "same_project"
                    if pmatch[pos_i]
                    else "same_city_district"
                    if dmatch[pos_i]
                    else "same_city"
                )
                log_price = float(self.log_prices[int(idx)])
                chosen_details.append(
                    {
                        "property_cluster_id": self.clusters[int(idx)],
                        "observation_id": _text(row, "observation_id"),
                        "source_listing_id": _text(row, "source_listing_id"),
                        "tier": tier,
                        "structural_distance": float(distances[pos_i]),
                        "rank_score": float(score),
                        "weight": float(weight),
                        "log_price_per_m2": log_price,
                        "price_per_m2": math.exp(log_price),
                        "area_m2": _finite(row.get("area_m2")),
                        "bedrooms": _finite(row.get("bedrooms")),
                        "bathrooms": _finite(row.get("bathrooms")),
                    }
                )
                weighted_values.append(
                    (log_price, float(weight), self.clusters[int(idx)])
                )
            mean_score = float(np.dot(chosen_scores, weights))
            weighted_mean = float(np.dot(chosen_logs, weights))
            dispersion = float(
                np.sqrt(np.dot(weights, (chosen_logs - weighted_mean) ** 2))
            )
        if city and district and (city, district) in self.district_parent:
            parent, parent_count = self.district_parent[(city, district)]
            parent_level = "city_district"
        elif city and city in self.city_parent:
            parent, parent_count = self.city_parent[city]
            parent_level = "city"
        else:
            parent, parent_count = self.global_parent
            parent_level = "global"
        if weighted_values:
            local = _weighted_median(weighted_values)
            weights = np.asarray([item[1] for item in weighted_values])
            neff = float(weights.sum() ** 2 / np.square(weights).sum())
            alpha = neff / (neff + PRIOR_STRENGTH)
        else:
            local, neff, alpha = None, 0.0, 0.0
        shrunk = alpha * local + (1 - alpha) * parent if local is not None else parent
        return {
            "observation_id": observation,
            "property_cluster_id": cluster,
            "comparable_premium_log_ppsqm": shrunk - baseline,
            "comparable_log_ppsqm": shrunk,
            "local_weighted_median_log_ppsqm": local,
            "parent_log_ppsqm": parent,
            "parent_level": parent_level,
            "parent_support_cluster_count": parent_count,
            "local_pool_scope": "city" if city else "global",
            "eligible_local_donor_count": eligible_count,
            "selected_donor_count": len(chosen_details),
            "effective_support": neff,
            "shrinkage_alpha": alpha,
            "mean_selected_score": mean_score,
            "weighted_log_price_per_m2_dispersion": dispersion,
            "selected_tier_counts": {
                tier: sum(d["tier"] == tier for d in chosen_details)
                for tier in TIER_COSTS
            },
            "t00_reference_log_ppsqm": baseline,
            "fit_scales": self.scales,
            "selected_donors": chosen_details,
            "query_cluster_overlap_count": 0,
        }


def build_query_feature(query, fit_rows, *, t00_reference_log_ppsqm):
    """Build one feature; queries are read only for covariates and identity."""
    cluster = _cluster_id(query)
    index = PreparedComparableIndex(fit_rows, excluded_cluster_ids={cluster})
    return index.transform(query, t00_reference_log_ppsqm=t00_reference_log_ppsqm)


def build_query_features(queries, fit_rows, t00_reference_by_observation):
    """Batch outer-query features using one prepared index for the fit pool."""
    query_rows = list(queries)
    index = PreparedComparableIndex(
        fit_rows,
        excluded_cluster_ids={_cluster_id(row) for row in query_rows},
    )
    output = []
    for query in query_rows:
        observation = _text(query, "observation_id")
        if observation not in t00_reference_by_observation:
            raise ValueError(f"Missing T00 query reference for {observation}")
        output.append(
            index.transform(
                query, t00_reference_log_ppsqm=t00_reference_by_observation[observation]
            )
        )
    return sorted(output, key=lambda row: row["observation_id"])


def build_inner_oof_features(
    outer_fit_rows: Iterable[Mapping[str, Any]],
    t00_reference_by_observation: Mapping[str, float],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Use T00's cluster fold planner and one prepared index per inner fold."""
    rows = list(outer_fit_rows)
    ids = [_text(row, "observation_id") for row in rows]
    if any(value is None for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Outer-fit observation IDs must be present and unique")
    cluster_by_id = {_text(row, "observation_id"): _cluster_id(row) for row in rows}
    fold_by_cluster = _fold_by_cluster(
        set(cluster_by_id.values()), n_splits=n_splits, seed=seed
    )
    result = []
    for fold in sorted(set(fold_by_cluster.values())):
        held = {
            cluster
            for cluster, assignment in fold_by_cluster.items()
            if assignment == fold
        }
        inner_fit = [row for row in rows if _cluster_id(row) not in held]
        index = PreparedComparableIndex(inner_fit)
        held_rows = [row for row in rows if _cluster_id(row) in held]
        for query in held_rows:
            observation = _text(query, "observation_id")
            if observation not in t00_reference_by_observation:
                raise ValueError(f"Missing inner-OOF T00 reference for {observation}")
            feature = index.transform(
                query,
                t00_reference_log_ppsqm=t00_reference_by_observation[observation],
            )
            feature["inner_fold"] = fold
            feature["inner_fit_cluster_count"] = len(index.clusters)
            result.append(feature)
    return sorted(result, key=lambda item: item["observation_id"])
