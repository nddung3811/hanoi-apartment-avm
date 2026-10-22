"""Draft, fold-safe comparable premium builder for Data v2.

This version is pre-fit infrastructure. Its constants are provisional and do
not constitute a frozen candidate protocol; use only after research review.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import replace
from statistics import median
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from avm.modeling.features.contracts import FeatureContract
from avm.modeling.preprocessing import build_historical_preprocessor
from avm.modeling.reference_features import _fold_by_cluster

MAX_DONORS_V5 = 5
TIER_COSTS_V5 = {"same_project": 0.0, "same_city_district": 0.5, "same_city": 1.0}
PRIOR_STRENGTH_V5 = 2.0
STRUCTURAL_FIELDS = ("log_area", "bedrooms", "bathrooms")
CANDIDATE_FEATURE = "comparable_premium_log_ppsqm"


def t00_reference_log_map_v5(
    raw_reference_by_observation: Mapping[str, Any],
) -> dict[str, float]:
    """Convert raw T00 price-per-area references to log units exactly once."""

    logged: dict[str, float] = {}
    for identifier, raw_value in raw_reference_by_observation.items():
        value = _finite(raw_value)
        if value is None or value <= 0:
            raise ValueError("comparable_v5_t00_reference_must_be_positive_finite")
        logged[str(identifier)] = math.log(value)
    return logged


def comparable_feature_contract_v5(base: FeatureContract) -> FeatureContract:
    """Append the candidate as logical column 34, preserving every T00 slot."""

    if len(base.logical_order) != 34 or base.logical_order[-1] == CANDIDATE_FEATURE:
        raise ValueError("comparable_v5_expected_t00_contract34")
    return replace(
        base,
        logical_order=base.logical_order + (CANDIDATE_FEATURE,),
        encoded_width=None,
    )


def build_comparable_preprocessor_v5(base: FeatureContract) -> ColumnTransformer:
    """Extend T00 transforms and append numeric imputation/scaling/missingness."""

    if len(base.logical_order) != 34:
        raise ValueError("comparable_v5_expected_t00_contract34")
    base_preprocessor = build_historical_preprocessor(base)
    index = len(base.logical_order)
    transformers = deepcopy(base_preprocessor.transformers)
    transformers.extend(
        [
            (
                "comparable_numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                [index],
            ),
            (
                "comparable_missing",
                MissingIndicator(features="all"),
                [index],
            ),
        ]
    )
    return ColumnTransformer(transformers, sparse_threshold=0)


def _text(row: Mapping[str, Any], field: str) -> str | None:
    value = row.get(field)
    if value is None or str(value).strip().casefold() in {"", "unknown", "none"}:
        return None
    return str(value)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _required_identity(row: Mapping[str, Any]) -> tuple[str, str, str]:
    observation = _text(row, "observation_id")
    listing = _text(row, "source_listing_id")
    cluster = _text(row, "property_cluster_id")
    if observation is None or listing is None or cluster is None:
        raise ValueError("comparable_v5_missing_query_or_donor_identity")
    return observation, listing, cluster


def _city(row: Mapping[str, Any]) -> str:
    value = _text(row, "city")
    if value is None:
        raise ValueError("comparable_v5_city_required")
    return value


def _structural(row: Mapping[str, Any]) -> dict[str, float]:
    area = _finite(row.get("area_m2"))
    if area is None or area <= 0:
        raise ValueError("comparable_v5_positive_area_required")
    result = {"log_area": math.log(area)}
    for field in ("bedrooms", "bathrooms"):
        value = _finite(row.get(field))
        if value is not None:
            result[field] = value
    return result


def _log_ppsqm(row: Mapping[str, Any]) -> float:
    price = _finite(row.get("asking_price_vnd"))
    area = _finite(row.get("area_m2"))
    if price is None or price <= 0 or area is None or area <= 0:
        raise ValueError("comparable_v5_fit_donor_needs_positive_price_and_area")
    return math.log(price / area)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _representatives(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    chosen: dict[str, tuple[tuple[str, str], Mapping[str, Any]]] = {}
    seen_observations: set[str] = set()
    for row in rows:
        observation, listing, cluster = _required_identity(row)
        if observation in seen_observations:
            raise ValueError("comparable_v5_duplicate_observation_id")
        seen_observations.add(observation)
        area = _finite(row.get("area_m2"))
        price = _finite(row.get("asking_price_vnd"))
        if (
            _text(row, "city") is None
            or area is None
            or area <= 0
            or price is None
            or price <= 0
        ):
            continue
        key = (listing, observation)
        if cluster not in chosen or key < chosen[cluster][0]:
            chosen[cluster] = (key, row)
    if not chosen:
        raise ValueError("comparable_v5_no_eligible_donors")
    return [chosen[cluster][1] for cluster in sorted(chosen)]


def _weighted_median(values: list[tuple[float, float, str]]) -> float:
    ordered = sorted(values, key=lambda item: (item[0], item[2]))
    halfway = sum(weight for _, weight, _ in ordered) / 2
    cumulative = 0.0
    for value, weight, _cluster in ordered:
        cumulative += weight
        if cumulative >= halfway:
            return value
    return ordered[-1][0]


class PreparedComparableIndexV5:
    """A draft fit-scope donor index with explicit listing/cluster exclusion."""

    def __init__(self, fit_rows: Iterable[Mapping[str, Any]]):
        raw_rows = list(fit_rows)
        raw_identities = [_required_identity(row) for row in raw_rows]
        if len({item[0] for item in raw_identities}) != len(raw_identities):
            raise ValueError("comparable_v5_duplicate_observation_id")
        self.observation_ids = {item[0] for item in raw_identities}
        self.listing_ids = {item[1] for item in raw_identities}
        self.cluster_ids = {item[2] for item in raw_identities}
        self.excluded_missing_city_count = sum(
            _text(row, "city") is None for row in raw_rows
        )
        self.rows = _representatives(raw_rows)
        self.structural = np.full((len(self.rows), len(STRUCTURAL_FIELDS)), np.nan)
        for row_index, row in enumerate(self.rows):
            values = _structural(row)
            for field_index, field in enumerate(STRUCTURAL_FIELDS):
                if field in values:
                    self.structural[row_index, field_index] = values[field]
        self.scales: dict[str, float] = {}
        for field_index, field in enumerate(STRUCTURAL_FIELDS):
            observed = self.structural[:, field_index]
            observed = observed[np.isfinite(observed)].tolist()
            spread = (
                _percentile(observed, 0.75) - _percentile(observed, 0.25)
                if observed
                else 0.0
            )
            self.scales[field] = spread if spread > 0 else 1.0
        self.observation_by_row = np.asarray(
            [_required_identity(row)[0] for row in self.rows], dtype=object
        )
        self.listing_by_row = np.asarray(
            [_required_identity(row)[1] for row in self.rows], dtype=object
        )
        self.cluster_by_row = np.asarray(
            [_required_identity(row)[2] for row in self.rows], dtype=object
        )
        self.city_by_row = np.asarray([_city(row) for row in self.rows], dtype=object)
        self.district_by_row = np.asarray(
            [_text(row, "district") for row in self.rows], dtype=object
        )
        self.project_by_row = np.asarray(
            [_text(row, "project_id") for row in self.rows], dtype=object
        )
        self.log_price_by_row = np.asarray([_log_ppsqm(row) for row in self.rows])
        self.city_indexes = {
            key: np.flatnonzero(self.city_by_row == key)
            for key in set(self.city_by_row.tolist())
        }
        self.parent_medians = {}
        for city, city_indexes in self.city_indexes.items():
            districts = set(self.district_by_row[city_indexes].tolist()) - {None}
            for district in districts:
                district_indexes = city_indexes[
                    self.district_by_row[city_indexes] == district
                ]
                self.parent_medians[(city, district)] = median(
                    self.log_price_by_row[district_indexes].tolist()
                )
        self.city_medians = {
            city: median(self.log_price_by_row[indexes].tolist())
            for city, indexes in self.city_indexes.items()
        }
        self.global_median = median(self.log_price_by_row.tolist())

    def transform(
        self,
        query: Mapping[str, Any],
        *,
        t00_reference_log_ppsqm: float,
    ) -> dict[str, Any]:
        observation, listing, cluster = _required_identity(query)
        city = _city(query)
        query_values = _structural(query)  # log_area is mandatory in this draft.
        reference = _finite(t00_reference_log_ppsqm)
        if reference is None:
            raise ValueError("comparable_v5_t00_reference_must_be_finite")
        if observation in self.observation_ids:
            raise ValueError("comparable_v5_query_observation_in_fit_scope")
        if listing in self.listing_ids:
            raise ValueError("comparable_v5_query_listing_in_fit_scope")
        if cluster in self.cluster_ids:
            raise ValueError("comparable_v5_query_cluster_in_fit_scope")

        city_indexes = self.city_indexes.get(city, np.asarray([], dtype=int))
        district = _text(query, "district")
        project = _text(query, "project_id")
        district_indexes = np.asarray([], dtype=int)
        if len(city_indexes):
            district_indexes = city_indexes[
                (self.district_by_row[city_indexes] == district)
                if district is not None
                else np.zeros(len(city_indexes), dtype=bool)
            ]
        if len(district_indexes):
            parent_level = "city_district"
            parent_value = self.parent_medians[(city, district)]
            parent_indexes = district_indexes
        elif len(city_indexes):
            parent_level = "city"
            parent_value = self.city_medians[city]
            parent_indexes = city_indexes
        else:
            parent_level = "global"
            parent_value = self.global_median
            parent_indexes = np.arange(len(self.rows))

        selected = []
        counts = np.asarray([], dtype=int)
        if len(city_indexes):
            shared_fields = [
                field for field in STRUCTURAL_FIELDS if field in query_values
            ]
            columns = [STRUCTURAL_FIELDS.index(field) for field in shared_fields]
            donor_values = self.structural[city_indexes][:, columns]
            qvalues = np.asarray([query_values[field] for field in shared_fields])
            scales = np.asarray([self.scales[field] for field in shared_fields])
            valid = np.isfinite(donor_values)
            counts = valid.sum(axis=1)
            squared = np.where(valid, ((donor_values - qvalues) / scales) ** 2, 0).sum(
                axis=1
            )
            distances = np.sqrt(squared / counts)
            same_project = (
                (self.project_by_row[city_indexes] == project)
                if project
                else np.zeros(len(city_indexes), dtype=bool)
            )
            same_district = (
                (self.district_by_row[city_indexes] == district)
                if district
                else np.zeros(len(city_indexes), dtype=bool)
            )
            tier_costs = np.where(same_project, 0.0, np.where(same_district, 0.5, 1.0))
            scores = distances + tier_costs
            eligible = np.flatnonzero(counts > 0)
            order = np.lexsort(
                (self.cluster_by_row[city_indexes][eligible], scores[eligible])
            )[:MAX_DONORS_V5]
            selected = [
                (
                    float(scores[position]),
                    str(self.cluster_by_row[city_indexes[position]]),
                    self.rows[int(city_indexes[position])],
                    float(distances[position]),
                    "same_project"
                    if same_project[position]
                    else "same_city_district"
                    if same_district[position]
                    else "same_city",
                    int(counts[position]),
                )
                for position in eligible[order]
            ]

        log_weights = [-(item[0] ** 2) / 2 for item in selected]
        max_log_weight = max(log_weights) if log_weights else 0.0
        raw_weights = [math.exp(value - max_log_weight) for value in log_weights]
        weighted = [
            (_log_ppsqm(item[2]), weight, item[1])
            for item, weight in zip(selected, raw_weights, strict=True)
        ]
        local_value = _weighted_median(weighted) if weighted else None
        sum_w = sum(raw_weights)
        sum_w2 = sum(weight**2 for weight in raw_weights)
        effective_support = sum_w**2 / sum_w2 if sum_w2 else 0.0
        alpha = effective_support / (effective_support + PRIOR_STRENGTH_V5)
        estimate = (
            alpha * local_value + (1 - alpha) * parent_value
            if local_value is not None
            else parent_value
        )
        return {
            "observation_id": observation,
            "property_cluster_id": cluster,
            "comparable_premium_log_ppsqm": estimate - reference,
            "comparable_log_ppsqm": estimate,
            "parent_level": parent_level,
            "parent_support_cluster_count": len(parent_indexes),
            "eligible_city_donor_count": int((counts > 0).sum()),
            "excluded_missing_city_donor_count": self.excluded_missing_city_count,
            "selected_donor_count": len(selected),
            "effective_support": effective_support,
            "shrinkage_alpha": alpha,
            "shared_structural_dimension_count_min": min(
                (item[5] for item in selected), default=0
            ),
            "shared_structural_dimension_count_max": max(
                (item[5] for item in selected), default=0
            ),
            "missing_bed_bath_handling": "diagnostic_only_no_distance_penalty",
            "selected_tier_counts": {
                tier: sum(item[4] == tier for item in selected)
                for tier in TIER_COSTS_V5
            },
            "selected_donor_ids": [
                {
                    "observation_id": _required_identity(item[2])[0],
                    "source_listing_id": _required_identity(item[2])[1],
                    "property_cluster_id": item[1],
                    "tier": item[4],
                    "structural_distance": item[3],
                    "shared_structural_dimension_count": item[5],
                }
                for item in selected
            ],
            "query_listing_overlap_count": int(
                (self.listing_by_row[city_indexes] == listing).sum()
            ),
            "query_cluster_overlap_count": int(
                (self.cluster_by_row[city_indexes] == cluster).sum()
            ),
            "t00_reference_log_ppsqm": reference,
        }


def build_query_feature_v5(
    query: Mapping[str, Any],
    fit_rows: Iterable[Mapping[str, Any]],
    *,
    t00_reference_log_ppsqm: float,
) -> dict[str, Any]:
    """Create one draft premium from target-safe query covariates and fit donors."""

    # Fail before representative selection if the query is contaminated by an
    # identity overlap. The index also checks all three identities at transform.
    observation, listing, cluster = _required_identity(query)
    fit = list(fit_rows)
    for row in fit:
        donor_observation, donor_listing, donor_cluster = _required_identity(row)
        if observation == donor_observation:
            raise ValueError("comparable_v5_query_observation_in_fit_scope")
        if listing == donor_listing:
            raise ValueError("comparable_v5_query_listing_in_fit_scope")
        if cluster == donor_cluster:
            raise ValueError("comparable_v5_query_cluster_in_fit_scope")
    return PreparedComparableIndexV5(fit).transform(
        query, t00_reference_log_ppsqm=t00_reference_log_ppsqm
    )


def build_inner_oof_features_v5(
    rows: Iterable[Mapping[str, Any]],
    t00_reference_by_observation: Mapping[str, float],
    *,
    expected_fold_by_observation: Mapping[str, int],
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build comparable train features on the exact deterministic T00 inner folds."""

    fit_rows = list(rows)
    identities = [_required_identity(row) for row in fit_rows]
    observation_ids = [item[0] for item in identities]
    if len(set(observation_ids)) != len(observation_ids):
        raise ValueError("comparable_v5_duplicate_training_observation_id")
    cluster_by_observation = {item[0]: item[2] for item in identities}
    if set(expected_fold_by_observation) != set(observation_ids):
        raise ValueError("comparable_v5_expected_fold_id_set_mismatch")
    fold_by_cluster = _fold_by_cluster(
        set(cluster_by_observation.values()), n_splits=n_splits, seed=seed
    )
    observed_fold_by_id = {
        identifier: fold_by_cluster[cluster]
        for identifier, cluster in cluster_by_observation.items()
    }
    if dict(expected_fold_by_observation) != observed_fold_by_id:
        raise ValueError("comparable_v5_t00_inner_fold_mapping_mismatch")
    if set(t00_reference_by_observation) != set(observation_ids):
        raise ValueError("comparable_v5_t00_reference_id_set_mismatch")

    output: list[dict[str, Any]] = []
    for fold_id in sorted(set(fold_by_cluster.values())):
        held_clusters = {
            cluster
            for cluster, assigned in fold_by_cluster.items()
            if assigned == fold_id
        }
        inner_fit = [
            row for row in fit_rows if _required_identity(row)[2] not in held_clusters
        ]
        held_rows = [
            row for row in fit_rows if _required_identity(row)[2] in held_clusters
        ]
        donor_index = PreparedComparableIndexV5(inner_fit)
        for query in held_rows:
            observation = _required_identity(query)[0]
            targetless_query = {
                key: value for key, value in query.items() if key != "asking_price_vnd"
            }
            feature = donor_index.transform(
                targetless_query,
                t00_reference_log_ppsqm=t00_reference_by_observation[observation],
            )
            if (
                feature["query_listing_overlap_count"]
                or feature["query_cluster_overlap_count"]
            ):
                raise AssertionError("comparable_v5_inner_identity_overlap")
            feature["inner_fold"] = fold_id
            feature["inner_fit_cluster_count"] = len(
                {item[2] for item in map(_required_identity, inner_fit)}
            )
            output.append(feature)
    if {item["observation_id"] for item in output} != set(observation_ids):
        raise ValueError("comparable_v5_inner_output_id_set_mismatch")
    return output


__all__ = [
    "CANDIDATE_FEATURE",
    "MAX_DONORS_V5",
    "PRIOR_STRENGTH_V5",
    "TIER_COSTS_V5",
    "PreparedComparableIndexV5",
    "build_comparable_preprocessor_v5",
    "comparable_feature_contract_v5",
    "build_inner_oof_features_v5",
    "build_query_feature_v5",
    "t00_reference_log_map_v5",
]
