"""Quality gate and fixed cluster split for snapshot A/B experiments."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from typing import Any

PARTS = ("train", "validation", "test")


def _quantiles(values: list[float]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "median": None, "p10": None, "p90": None}
    return {
        "n": len(ordered),
        "median": ordered[round((len(ordered) - 1) * 0.5)],
        "p10": ordered[round((len(ordered) - 1) * 0.1)],
        "p90": ordered[round((len(ordered) - 1) * 0.9)],
    }


def _partition_summary(
    rows: list[dict[str, Any]], *, include_distribution_details: bool = True
) -> dict[str, Any]:
    summary = {
        "rows": len(rows),
        "missing": {
            field: sum(
                not _present_text(row.get(field))
                if field == "district"
                else missing_optional_number(row.get(field))
                for row in rows
            )
            for field in ("district", "bedrooms", "bathrooms")
        },
    }
    if not include_distribution_details:
        return summary
    summary.update(
        {
            "price_vnd": _quantiles(
                [float(row["asking_price_vnd"]) for row in rows]
            ),
            "area_m2": _quantiles([float(row["area_m2"]) for row in rows]),
            "bedrooms": _quantiles(
            [
                float(row["bedrooms"])
                for row in rows
                if not missing_optional_number(row.get("bedrooms"))
            ]
            ),
            "bathrooms": _quantiles(
                [
                    float(row["bathrooms"])
                    for row in rows
                    if not missing_optional_number(row.get("bathrooms"))
                ]
            ),
        }
    )
    return summary


def _positive(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


def _present_text(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value.strip().casefold() != "unknown"
    )


def missing_optional_number(value: Any) -> bool:
    """Recognize JSON null, blank text, and numeric NaN as missing."""

    if value is None:
        return True
    candidate = value.strip() if isinstance(value, str) else value
    if isinstance(candidate, str) and not candidate:
        return True
    try:
        return math.isnan(float(candidate))
    except (TypeError, ValueError, OverflowError):
        return False


def _review_excludes(value: Any) -> bool:
    if isinstance(value, str):
        return value.casefold() != "keep"
    if isinstance(value, dict):
        decision = str(value.get("decision") or "").casefold()
        if decision not in {"keep", "quarantine", "manual_review", "exclude"}:
            raise ValueError(f"Unknown quality review decision: {decision}")
        return decision != "keep"
    raise ValueError("Quality review value must be a reason or decision object")


def exclusion_reasons(
    row: dict[str, Any], review: dict[str, Any] | None = None
) -> list[str]:
    """Return all reasons a row cannot be a supervised apartment target."""

    reasons = []
    if row.get("avm_eligibility") != "clean":
        reasons.append("avm_not_clean")
    if row.get("target_quality") != "clean":
        reasons.append("target_not_clean")
    if not _positive(row.get("asking_price_vnd")):
        reasons.append("invalid_total_price")
    if not _positive(row.get("area_m2")):
        reasons.append("invalid_area")
    if not _present_text(row.get("city")):
        reasons.append("missing_city")
    if not _present_text(row.get("source")):
        reasons.append("missing_source")
    if not _present_text(row.get("source_listing_id")):
        reasons.append("missing_source_listing_id")
    for field in ("bedrooms", "bathrooms"):
        value = row.get(field)
        if not missing_optional_number(value):
            try:
                valid = math.isfinite(float(value)) and 0 <= float(value) <= 10
            except (TypeError, ValueError):
                valid = False
            if not valid:
                reasons.append(f"implausible_{field}_review")
    if row.get("identity_status") in {"review_possible", "review_pending"}:
        reasons.append("identity_unresolved")
    if row.get("observation_type") not in {"confirmed_unit", "extracted_unit"}:
        reasons.append("not_confirmed_unit")
    if row.get("price_quality") != "valid" or row.get("price_outlier_reason"):
        reasons.append("price_quality_unresolved")
    if not _present_text(row.get("property_cluster_id")):
        reasons.append("missing_property_cluster")
    if (
        review
        and str(row.get("observation_id")) in review
        and _review_excludes(review[str(row.get("observation_id"))])
    ):
        reasons.append("external_quality_review")
    return reasons


def complete_features(row: dict[str, Any]) -> bool:
    return (
        _present_text(row.get("district"))
        and not missing_optional_number(row.get("bedrooms"))
        and not missing_optional_number(row.get("bathrooms"))
    )


def _score(seed: int, cluster_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{cluster_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def build_snapshot_cohort(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    review: dict[str, Any] | None = None,
    core_only_exception_ids: set[str] | None = None,
    include_distribution_details: bool = True,
) -> dict[str, Any]:
    """Gate once, then split whole property clusters by city without using dates.

    Core-only IDs must already have been verified against the leader policy and
    pinned quality evidence by the CLI. This function permits bypassing only the
    ``avm_not_clean`` reason and refuses any additional hold or quality failure.
    """

    if not rows:
        raise ValueError("Dataset is empty")
    raw_ids = [row.get("observation_id") for row in rows]
    ids = [value for value in raw_ids if _present_text(value)]
    if len(ids) != len(rows) or len(ids) != len(set(ids)):
        raise ValueError("Observation IDs must be present and unique")
    if review and set(review) - set(ids):
        raise ValueError("Quality review contains unknown observation IDs")
    core_only_exception_ids = core_only_exception_ids or set()
    if core_only_exception_ids - set(ids):
        raise ValueError("Core-only policy contains unknown observation IDs")
    excluded = {}
    eligible = []
    for row in rows:
        observation_id = str(row["observation_id"])
        reasons = exclusion_reasons(row, review)
        if observation_id in core_only_exception_ids:
            if reasons != ["avm_not_clean"]:
                raise ValueError(
                    "Core-only exception has non-coordinate exclusion causes: "
                    f"{observation_id}: {reasons}"
                )
            reasons = []
        if reasons:
            excluded[observation_id] = reasons
        else:
            eligible.append(row)

    # Check identity consistency across every quality class before selecting rows.
    all_cluster_cities: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if _present_text(row.get("property_cluster_id")) and _present_text(
            row.get("city")
        ):
            all_cluster_cities[str(row["property_cluster_id"]).strip()].add(
                str(row["city"]).strip()
            )
    # A property can appear under multiple listings; assign all its rows together.
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        clusters[str(row["property_cluster_id"]).strip()].append(row)
    conflicting_clusters = {
        cluster_id
        for cluster_id in clusters
        if len(all_cluster_cities[cluster_id]) != 1
    }
    if conflicting_clusters:
        for cluster_id in conflicting_clusters:
            for row in clusters.pop(cluster_id):
                excluded[str(row["observation_id"])] = ["cluster_spans_cities"]
        eligible = [
            row
            for row in eligible
            if str(row["property_cluster_id"]).strip() not in conflicting_clusters
        ]
    by_city: dict[str, list[str]] = defaultdict(list)
    for cluster_id, group in clusters.items():
        cities = {str(row["city"]).strip() for row in group}
        by_city[next(iter(cities))].append(cluster_id)

    assignment = {}
    for _city, cluster_ids in sorted(by_city.items()):
        ordered = sorted(
            cluster_ids, key=lambda cluster_id: (_score(seed, cluster_id), cluster_id)
        )
        count = len(ordered)
        n_test = round(count * 0.2)
        n_validation = round(count * 0.15)
        if count >= 3:
            n_test = max(1, n_test)
            n_validation = max(1, n_validation)
        if n_test + n_validation >= count:
            n_validation = max(0, count - n_test - 1)
        for index, cluster_id in enumerate(ordered):
            part = (
                "test"
                if index < n_test
                else "validation"
                if index < n_test + n_validation
                else "train"
            )
            assignment[cluster_id] = part

    groups = {part: [] for part in PARTS}
    for row in eligible:
        groups[assignment[str(row["property_cluster_id"]).strip()]].append(row)
    listing_parts: dict[tuple[str, str], set[str]] = defaultdict(set)
    for part, group in groups.items():
        for row in group:
            listing_parts[
                (str(row["source"]).strip(), str(row["source_listing_id"]).strip())
            ].add(part)
    if any(len(parts) > 1 for parts in listing_parts.values()):
        raise ValueError("Source listing crosses snapshot partitions")
    for part in PARTS:
        groups[part].sort(key=lambda row: str(row["observation_id"]))
    if any(not groups[part] for part in PARTS):
        raise ValueError("Cluster split requires nonempty train, validation and test")

    complete = {
        part: [row for row in groups[part] if complete_features(row)] for part in PARTS
    }
    return {
        "schema_version": "avm-snapshot-cohort-v1",
        "seed": seed,
        "split_strategy": (
            "city-stratified deterministic property-cluster split; no dates"
        ),
        "total_rows": len(rows),
        "eligible_rows": len(eligible),
        "core_only_exception_count": len(core_only_exception_ids),
        "core_only_exception_ids": sorted(core_only_exception_ids),
        "excluded": excluded,
        "excluded_review_evidence": {
            row_id: review[row_id]
            for row_id in excluded
            if review and row_id in review and _review_excludes(review[row_id])
        },
        "excluded_reason_counts": dict(
            sorted(
                Counter(
                    reason for reasons in excluded.values() for reason in reasons
                ).items()
            )
        ),
        "partitions": {
            part: {
                "b_ids": [str(row["observation_id"]) for row in groups[part]],
                "a_ids": [str(row["observation_id"]) for row in complete[part]],
                "city_counts": dict(
                    sorted(
                        Counter(
                            str(row["city"]).strip() for row in groups[part]
                        ).items()
                    )
                ),
                "summary": _partition_summary(
                    groups[part],
                    include_distribution_details=include_distribution_details,
                ),
            }
            for part in PARTS
        },
        "common_test_ids": [str(row["observation_id"]) for row in complete["test"]],
        "b_missing_feature_test_ids": [
            str(row["observation_id"])
            for row in groups["test"]
            if not complete_features(row)
        ],
    }
