"""Leakage-aware asking-price reference features for snapshot AVM work."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median
from typing import Any

REFERENCE_LEVELS = ("project", "city_district", "city", "global")
SMOOTHING_GRID = (0.0, 2.0, 8.0)
REPRESENTATIVE_CLUSTER_RULE = (
    "One row per property_cluster_id: lexicographically smallest non-empty "
    "(source_listing_id, observation_id); the rule never inspects target values."
)
AREA_BASIS_POLICY = (
    "Use each observed area_m2 as stored; do not convert carpet/net/gross/wall "
    "area. Unknown and heterogeneous bases remain mixed and are reported."
)


def _present(value: Any) -> bool:
    return (
        value is not None
        and isinstance(value, (str, int, float))
        and (not isinstance(value, str) or bool(value.strip()))
        and str(value).strip().casefold() != "unknown"
    )


def _category(value: Any) -> str | None:
    if not _present(value):
        return None
    # Preserve current source/category spelling; no boundary crosswalk or
    # normalization is applied in this feature module.
    return str(value)


def _positive_finite(value: Any, *, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite and positive")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be finite and positive") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return number


def _row_identity(row: dict[str, Any]) -> tuple[str, str, str]:
    observation_id = _category(row.get("observation_id"))
    cluster_id = _category(row.get("property_cluster_id"))
    if observation_id is None:
        raise ValueError("Every reference row needs an observation_id")
    if cluster_id is None:
        raise ValueError(f"Missing property_cluster_id: {observation_id}")
    listing_id = _category(row.get("source_listing_id")) or ""
    return cluster_id, listing_id, observation_id


@dataclass(frozen=True)
class _Comparable:
    observation_id: str
    property_cluster_id: str
    source_listing_id: str
    project_id: str | None
    city: str | None
    district: str | None
    area_basis: str | None
    price_per_sqm: float


@dataclass(frozen=True)
class _Cell:
    value: float
    support_cluster_count: int


def representative_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one deterministic row per cluster, independent of target values."""

    seen_observation_ids: set[str] = set()
    chosen: dict[str, tuple[tuple[str, str], dict[str, Any]]] = {}
    for row in rows:
        cluster_id, listing_id, observation_id = _row_identity(row)
        if observation_id in seen_observation_ids:
            raise ValueError(f"Duplicate observation_id: {observation_id}")
        seen_observation_ids.add(observation_id)
        order_key = (listing_id, observation_id)
        previous = chosen.get(cluster_id)
        if previous is None or order_key < previous[0]:
            chosen[cluster_id] = (order_key, row)
    return [chosen[key][1] for key in sorted(chosen)]


def _comparable_rows(rows: Iterable[dict[str, Any]]) -> list[_Comparable]:
    result = []
    for row in representative_rows(rows):
        cluster_id, listing_id, observation_id = _row_identity(row)
        price = _positive_finite(row.get("asking_price_vnd"), field="asking_price_vnd")
        area = _positive_finite(row.get("area_m2"), field="area_m2")
        result.append(
            _Comparable(
                observation_id=observation_id,
                property_cluster_id=cluster_id,
                source_listing_id=listing_id,
                project_id=_category(row.get("project_id")),
                city=_category(row.get("city")),
                district=_category(row.get("district")),
                area_basis=_category(row.get("area_basis")),
                price_per_sqm=price / area,
            )
        )
    return result


def _cell_map(rows: list[_Comparable], level: str) -> dict[Any, _Cell]:
    values_by_key: dict[Any, list[float]] = defaultdict(list)
    for row in rows:
        if level == "project":
            key = row.project_id
        elif level == "city_district":
            key = (
                (row.city, row.district)
                if row.city is not None and row.district
                else None
            )
        elif level == "city":
            key = row.city
        elif level == "global":
            key = "__global__"
        else:
            raise ValueError(f"Unknown reference level: {level}")
        if key is not None:
            values_by_key[key].append(row.price_per_sqm)
    return {
        key: _Cell(value=float(median(values)), support_cluster_count=len(values))
        for key, values in values_by_key.items()
    }


def _query_keys(row: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    project_id = _category(row.get("project_id"))
    city = _category(row.get("city"))
    district = _category(row.get("district"))
    return (
        ("project", project_id),
        ("city_district", (city, district) if city is not None and district else None),
        ("city", city),
        ("global", "__global__"),
    )


class ReferenceIndex:
    """Cluster-deduplicated hierarchy fit on a declared reference pool."""

    def __init__(
        self,
        reference_rows: Iterable[dict[str, Any]],
        *,
        smoothing_strength: float = 0.0,
    ) -> None:
        if not math.isfinite(float(smoothing_strength)) or smoothing_strength < 0:
            raise ValueError("smoothing_strength must be finite and non-negative")
        self.smoothing_strength = float(smoothing_strength)
        self.comparables = _comparable_rows(reference_rows)
        self.cluster_ids = {row.property_cluster_id for row in self.comparables}
        self._indexes = {
            level: _cell_map(self.comparables, level) for level in REFERENCE_LEVELS
        }
        self._excluded_cache: dict[str, dict[str, dict[Any, _Cell]]] = {}

    def _indexes_without(self, cluster_id: str) -> dict[str, dict[Any, _Cell]]:
        cached = self._excluded_cache.get(cluster_id)
        if cached is None:
            remaining = [
                row for row in self.comparables if row.property_cluster_id != cluster_id
            ]
            cached = {level: _cell_map(remaining, level) for level in REFERENCE_LEVELS}
            self._excluded_cache[cluster_id] = cached
        return cached

    def _transform_one(
        self,
        row: dict[str, Any],
        indexes: dict[str, dict[Any, _Cell]],
        *,
        oof_fold: int | None = None,
        oof_reference_cluster_count: int | None = None,
        oof_heldout_cluster_count: int | None = None,
    ) -> dict[str, Any]:
        observation_id = _category(row.get("observation_id"))
        cluster_id = _category(row.get("property_cluster_id"))
        if observation_id is None:
            raise ValueError("Every query row needs an observation_id")
        if cluster_id is None:
            raise ValueError(f"Missing property_cluster_id: {observation_id}")

        available: list[tuple[str, _Cell]] = []
        for level, key in _query_keys(row):
            if key is not None and key in indexes[level]:
                available.append((level, indexes[level][key]))

        if available:
            fallback_level, cell = available[0]
            reference_ppsqm = cell.value
            if self.smoothing_strength > 0 and len(available) > 1:
                # Recursively shrink each finer cell toward the next available
                # parent using unique-cluster support as the weight.
                estimate = available[-1][1].value
                for _level, parent_or_cell in reversed(available[:-1]):
                    weight = parent_or_cell.support_cluster_count / (
                        parent_or_cell.support_cluster_count + self.smoothing_strength
                    )
                    estimate = weight * parent_or_cell.value + (1 - weight) * estimate
                reference_ppsqm = estimate
            support = cell.support_cluster_count
            missing = False
        else:
            fallback_level = None
            reference_ppsqm = None
            support = 0
            missing = True

        try:
            area = _positive_finite(row.get("area_m2"), field="area_m2")
        except ValueError:
            area = None
        baseline = (
            area * reference_ppsqm
            if area is not None and reference_ppsqm is not None
            else None
        )
        result = {
            "observation_id": observation_id,
            "property_cluster_id": cluster_id,
            "area_m2": area,
            "area_basis": _category(row.get("area_basis")),
            "reference_ppsqm": reference_ppsqm,
            "fallback_level": fallback_level,
            "support_cluster_count": support,
            "log1p_support_cluster_count": math.log1p(support),
            "reference_missing": missing,
            "baseline_total_price_vnd": baseline,
            "smoothing_strength": self.smoothing_strength,
        }
        if oof_fold is not None:
            result["oof_fold"] = oof_fold
            result["oof_reference_cluster_count"] = oof_reference_cluster_count
            result["oof_heldout_cluster_count"] = oof_heldout_cluster_count
            result["oof_cluster_overlap_count"] = 0
        return result

    def transform(self, rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply the index; never read a query row's target value."""

        query_rows = list(rows)
        results = []
        for row in query_rows:
            cluster_id = _category(row.get("property_cluster_id"))
            indexes = (
                self._indexes_without(cluster_id)
                if cluster_id is not None and cluster_id in self.cluster_ids
                else self._indexes
            )
            results.append(self._transform_one(row, indexes))
        return results


def _fold_by_cluster(
    cluster_ids: set[str], *, n_splits: int, seed: int
) -> dict[str, int]:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if not cluster_ids:
        return {}
    fold_count = min(n_splits, len(cluster_ids))
    ordered = sorted(
        cluster_ids,
        key=lambda cluster_id: (
            hashlib.sha256(f"{seed}:{cluster_id}".encode()).hexdigest(),
            cluster_id,
        ),
    )
    return {cluster_id: index % fold_count for index, cluster_id in enumerate(ordered)}


def oof_fold_audit(
    rows: Iterable[dict[str, Any]], *, n_splits: int = 5, seed: int = 42
) -> list[dict[str, Any]]:
    """Return cluster-ID hashes and overlap counts for the deterministic OOF plan."""

    clusters = {_row_identity(row)[0] for row in rows}
    fold_by_cluster = _fold_by_cluster(clusters, n_splits=n_splits, seed=seed)
    audit = []
    for fold in sorted(set(fold_by_cluster.values())):
        held_out = {
            cluster_id
            for cluster_id, fold_id in fold_by_cluster.items()
            if fold_id == fold
        }
        reference = clusters - held_out
        overlap = held_out & reference
        audit.append(
            {
                "fold": fold,
                "heldout_cluster_count": len(held_out),
                "reference_cluster_count": len(reference),
                "cluster_overlap_count": len(overlap),
                "heldout_cluster_ids_sha256": hashlib.sha256(
                    "\n".join(sorted(held_out)).encode()
                ).hexdigest(),
                "reference_cluster_ids_sha256": hashlib.sha256(
                    "\n".join(sorted(reference)).encode()
                ).hexdigest(),
            }
        )
    return audit


def build_oof_features(
    rows: Iterable[dict[str, Any]],
    *,
    n_splits: int = 5,
    seed: int = 42,
    smoothing_strength: float = 0.0,
) -> list[dict[str, Any]]:
    """Build training features with all rows of each query cluster held out."""

    train_rows = list(rows)
    ids = [_row_identity(row)[2] for row in train_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Training observation IDs must be unique")
    cluster_by_id = {
        str(row["observation_id"]): _row_identity(row)[0] for row in train_rows
    }
    fold_by_cluster = _fold_by_cluster(
        set(cluster_by_id.values()), n_splits=n_splits, seed=seed
    )
    output: list[dict[str, Any]] = []
    for fold in sorted(set(fold_by_cluster.values())):
        held_clusters = {
            cluster_id
            for cluster_id, fold_id in fold_by_cluster.items()
            if fold_id == fold
        }
        reference_rows = [
            row for row in train_rows if _row_identity(row)[0] not in held_clusters
        ]
        index = ReferenceIndex(reference_rows, smoothing_strength=smoothing_strength)
        if index.cluster_ids & held_clusters:
            raise AssertionError("OOF reference pool contains a held-out cluster")
        held_rows = [
            row for row in train_rows if _row_identity(row)[0] in held_clusters
        ]
        output.extend(
            index._transform_one(
                row,
                index._indexes,
                oof_fold=fold,
                oof_reference_cluster_count=len(index.cluster_ids),
                oof_heldout_cluster_count=len(held_clusters),
            )
            for row in held_rows
        )
    return sorted(output, key=lambda row: row["observation_id"])


def build_partition_features(
    train_rows: Iterable[dict[str, Any]],
    validation_rows: Iterable[dict[str, Any]],
    *,
    n_splits: int = 5,
    seed: int = 42,
    smoothing_strength: float = 0.0,
) -> dict[str, list[dict[str, Any]]]:
    """Train uses train-only cluster OOF; validation references train only."""

    train = list(train_rows)
    validation = list(validation_rows)
    train_features = build_oof_features(
        train,
        n_splits=n_splits,
        seed=seed,
        smoothing_strength=smoothing_strength,
    )
    validation_features = ReferenceIndex(
        train, smoothing_strength=smoothing_strength
    ).transform(validation)
    return {"train": train_features, "validation": validation_features}


def build_refit_features(
    train_rows: Iterable[dict[str, Any]],
    validation_rows: Iterable[dict[str, Any]],
    test_rows: Iterable[dict[str, Any]],
    *,
    n_splits: int = 5,
    seed: int = 42,
    smoothing_strength: float = 0.0,
) -> dict[str, list[dict[str, Any]]]:
    """Refit OOF features on train+validation and transform test from that pool."""

    fit_rows = [*list(train_rows), *list(validation_rows)]
    test = list(test_rows)
    fit_features = build_oof_features(
        fit_rows,
        n_splits=n_splits,
        seed=seed,
        smoothing_strength=smoothing_strength,
    )
    test_features = ReferenceIndex(
        fit_rows, smoothing_strength=smoothing_strength
    ).transform(test)
    return {"train_validation_oof": fit_features, "test": test_features}


def choose_smoothing_strength(
    train_rows: Iterable[dict[str, Any]],
    validation_rows: Iterable[dict[str, Any]],
    *,
    grid: tuple[float, ...] = SMOOTHING_GRID,
    selection_metric: str = "mae",
) -> dict[str, Any]:
    """Choose smoothing on validation, with MAE as the MAPE tie-breaker.

    ``selection_metric="mae"`` preserves the original helper behavior.
    Protocol v3 passes ``"mape"`` explicitly. Grid order is the final stable
    tie-break when both requested metric and MAE are identical.
    """

    train = list(train_rows)
    validation = list(validation_rows)
    if not grid or len(set(grid)) != len(grid):
        raise ValueError("Smoothing grid must be non-empty and contain no duplicates")
    if selection_metric not in {"mae", "mape"}:
        raise ValueError("selection_metric must be 'mae' or 'mape'")
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in grid):
        raise ValueError("Smoothing strengths must be finite and non-negative")
    candidates = []
    for grid_order, strength in enumerate(grid):
        features = ReferenceIndex(train, smoothing_strength=float(strength)).transform(
            validation
        )
        by_id = {feature["observation_id"]: feature for feature in features}
        absolute_errors = []
        absolute_percentage_errors = []
        for row in validation:
            feature = by_id[str(row["observation_id"])]
            if feature["baseline_total_price_vnd"] is None:
                continue
            target = _positive_finite(
                row.get("asking_price_vnd"), field="asking_price_vnd"
            )
            error = abs(feature["baseline_total_price_vnd"] - target)
            absolute_errors.append(error)
            absolute_percentage_errors.append(error / target * 100.0)
        candidates.append(
            {
                "grid_order": grid_order,
                "smoothing_strength": float(strength),
                "validation_n_scored": len(absolute_errors),
                "validation_mae_vnd": (
                    sum(absolute_errors) / len(absolute_errors)
                    if absolute_errors
                    else None
                ),
                "validation_mape_pct": (
                    sum(absolute_percentage_errors) / len(absolute_percentage_errors)
                    if absolute_percentage_errors
                    else None
                ),
            }
        )
    metric_key = (
        f"validation_{selection_metric}_pct"
        if selection_metric == "mape"
        else "validation_mae_vnd"
    )
    selectable = [item for item in candidates if item[metric_key] is not None]
    selected = (
        min(
            selectable,
            key=lambda item: (
                item[metric_key],
                item["validation_mae_vnd"],
                item["grid_order"],
            ),
        )
        if selectable
        else None
    )
    return {
        "selection_source": "validation_only",
        "selection_metric": selection_metric,
        "tie_break_metric": "mae",
        "grid": [float(value) for value in grid],
        "candidates": candidates,
        "selected_smoothing_strength": (
            selected["smoothing_strength"] if selected else None
        ),
    }


def area_basis_sensitivity(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Describe basis coverage and representative-cluster price/m² by basis."""

    comparables = _comparable_rows(rows)
    values_by_basis: dict[str, list[float]] = defaultdict(list)
    for row in comparables:
        basis = row.area_basis or "unknown_or_unavailable"
        values_by_basis[basis].append(row.price_per_sqm)
    known_basis_groups = {
        basis: values
        for basis, values in values_by_basis.items()
        if basis != "unknown_or_unavailable"
    }
    unknown_basis_count = len(values_by_basis.get("unknown_or_unavailable", []))
    return {
        "policy": AREA_BASIS_POLICY,
        "representative_clusters": len(comparables),
        "basis_groups": {
            basis: {
                "support_cluster_count": len(values),
                "median_observed_ppsqm": float(median(values)),
            }
            for basis, values in sorted(values_by_basis.items())
        },
        "known_basis_group_count": len(known_basis_groups),
        "basis_heterogeneity_observed": len(known_basis_groups) > 1,
        "unknown_basis_cluster_count": unknown_basis_count,
        "basis_mixing_unresolved": unknown_basis_count > 0,
        "basis_sensitivity_available": len(known_basis_groups) > 1,
        "conversion_applied": False,
    }


def feature_summary(features: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Coverage, fallback and support summaries for one partition's features."""

    rows = list(features)
    support = sorted(
        int(row["support_cluster_count"])
        for row in rows
        if not row["reference_missing"]
    )
    fallback_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        fallback_counts[row["fallback_level"] or "missing"] += 1
    return {
        "rows": len(rows),
        "reference_coverage": (
            1 - sum(bool(row["reference_missing"]) for row in rows) / len(rows)
            if rows
            else None
        ),
        "reference_missing_rows": sum(bool(row["reference_missing"]) for row in rows),
        "fallback_counts": dict(sorted(fallback_counts.items())),
        "support_cluster_count": {
            "n": len(support),
            "min": support[0] if support else None,
            "median": float(median(support)) if support else None,
            "max": support[-1] if support else None,
            "sum_query_support_cluster_counts": sum(support),
        },
    }
