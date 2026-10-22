"""Historical T00 logical feature contract and raw matrix construction."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from avm.modeling import geo_features_v3, snapshot_features_v3


@dataclass(frozen=True)
class FeatureContract:
    feature_set: str
    logical_order: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    encoded_width: int | None


@dataclass(frozen=True)
class MatrixBundle:
    matrix: np.ndarray
    references: tuple[dict[str, Any], ...]
    logical_columns: tuple[str, ...]
    consumption_audit: dict[str, Any]


@dataclass(frozen=True)
class AdaptedRows:
    rows: tuple[dict[str, Any], ...]
    audit: dict[str, Any]


def feature_contract(anchor_payload: dict[str, Any]) -> FeatureContract:
    section = anchor_payload.get("features")
    if not isinstance(section, dict):
        raise ValueError("Anchor lacks [features]")
    feature_set = str(section["feature_set"])
    numeric, categorical = snapshot_features_v3._feature_columns(feature_set)
    logical = tuple(str(item) for item in section["logical_order"])
    expected = tuple(numeric) + ("district_missing",) + tuple(categorical)
    if logical != expected:
        raise ValueError("Anchor logical order differs from historical feature order")
    count = int(section.get("logical_count", len(logical)))
    if count != len(logical):
        raise ValueError("Anchor logical feature count mismatch")
    encoded = section.get("encoded_width")
    encoded_width = int(encoded) if isinstance(encoded, int) else None
    return FeatureContract(
        feature_set, logical, tuple(numeric), tuple(categorical), encoded_width
    )


def _category(value: Any) -> str:
    if (
        value is None
        or str(value).strip() == ""
        or str(value).strip().casefold() == "unknown"
    ):
        return "UNKNOWN"
    return str(value)


def _number(value: Any) -> float:
    if value is None or value == "":
        return math.nan
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite feature value")
    return number


_SEVEN_FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)


def adapt_corrected_t00_rows(
    raw_records: Iterable[Mapping[str, Any]],
    geo_records: Iterable[Mapping[str, Any]],
    *,
    expected_partition_counts: Mapping[str, int] | None = None,
) -> AdaptedRows:
    """Rebuild TASK25's target-free covariate adapter without reading target keys."""

    geo_by_id = {
        str(item.get("observation_id")): item
        for item in geo_records
        if item.get("observation_id") is not None
    }
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, Mapping):
            raise ValueError(f"TASK24_ROW_NOT_OBJECT:{index}")
        partition = str(raw.get("partition") or "")
        if partition not in {"train", "validation", "test"}:
            raise ValueError(f"TASK24_PARTITION_INVALID:{index}")
        fallback = raw.get("raw_covariates") or {}
        if not isinstance(fallback, Mapping):
            fallback = {}
        f1 = raw.get("f1_values") or {}
        if not isinstance(f1, Mapping):
            f1 = {}
        row: dict[str, Any] = {
            "observation_id": str(raw.get("observation_id")),
            "source_listing_id": str(raw.get("source_listing_id")),
            "property_cluster_id": str(raw.get("property_cluster_id")),
            "partition": partition,
            "area_m2": raw.get("area_m2", fallback.get("area_m2")),
            "bedrooms": raw.get("bedrooms", fallback.get("bedrooms")),
            "bathrooms": raw.get("bathrooms", fallback.get("bathrooms")),
            "city": raw.get("city", fallback.get("city")),
            "district": raw.get("district", fallback.get("district")),
            # Preserve locked TASK21 behavior: nested TASK24 fields are withheld.
            **{field: None for field in _SEVEN_FIELDS},
            "project_id": f1.get("project_id"),
            "_task21_identity_status": "source_linked"
            if f1.get("project_id")
            else "unresolved",
        }
        geo = geo_by_id.get(row["observation_id"])
        if geo is None or str(geo.get("source_listing_id")) != row["source_listing_id"]:
            row["_geo_values"] = {}
            counts["geo_missing_or_listing_mismatch"] += 1
        else:
            values = geo.get("geo_values") or {}
            row["_geo_values"] = dict(values) if isinstance(values, Mapping) else {}
            counts["geo_joined"] += 1
        counts[f"partition:{partition}"] += 1
        counts["rows"] += 1
        counts["project_missing"] += int(row["project_id"] is None)
        rows.append(row)
    observed_partitions = {
        name: counts[f"partition:{name}"] for name in ("train", "validation", "test")
    }
    if expected_partition_counts is not None and observed_partitions != dict(
        expected_partition_counts
    ):
        raise ValueError(
            f"TASK25_FIXED_PARTITION_COUNTS_MISMATCH:{observed_partitions}"
        )
    return AdaptedRows(
        tuple(rows),
        {
            "rows": counts["rows"],
            "partition_counts": observed_partitions,
            "geo_joined": counts["geo_joined"],
            "geo_missing_or_listing_mismatch": counts[
                "geo_missing_or_listing_mismatch"
            ],
            "project_missing": counts["project_missing"],
            "seven_field_policy": "explicit_null_preserved_for_locked_T00",
            "target_fields_read": [],
        },
    )


def build_historical_matrix(
    rows: list[dict[str, Any]],
    reference_rows: Iterable[dict[str, Any]],
    *,
    fit_rows: list[dict[str, Any]],
    contract: FeatureContract,
) -> MatrixBundle:
    """Build the selected 34-column T00 matrix from already adapted records."""

    references_by_id = {str(item["observation_id"]): item for item in reference_rows}
    project_support: dict[str, set[str]] = {}
    for row in fit_rows:
        project = row.get("project_id")
        if project:
            project_support.setdefault(str(project), set()).add(
                str(row["property_cluster_id"])
            )

    matrix: list[list[Any]] = []
    counts = {name: 0 for name in _SEVEN_FIELDS}
    for row in rows:
        identifier = str(row["observation_id"])
        reference = references_by_id[identifier]
        area = float(row["area_m2"])
        if not math.isfinite(area) or area <= 0:
            raise ValueError("area_m2 must be positive")
        city = _category(row.get("city"))
        district = _category(row.get("district"))
        project = row.get("project_id")
        project_key = str(project) if project else "UNKNOWN"
        support = len(project_support.get(project_key, set()))
        values: dict[str, Any] = {
            "area_log": math.log(area),
            "bedrooms": _number(row.get("bedrooms")),
            "bathrooms": _number(row.get("bathrooms")),
            "district": district,
            "city": city,
            "listing_floor": _category(row.get("listing_floor")),
            "listing_furniture": _category(row.get("listing_furniture")),
            "listing_legal_status_claim": _category(
                row.get("listing_legal_status_claim")
            ),
            "listing_house_orientation": _category(
                row.get("listing_house_orientation")
            ),
            "listing_balcony_orientation": _category(
                row.get("listing_balcony_orientation")
            ),
            "area_basis": _category(row.get("area_basis")),
            "project_cluster_count_log1p": math.log1p(support),
            "project_id": project_key
            if support >= 5
            else ("RARE_PROJECT" if project else "UNKNOWN"),
            "listing_building_tower": _category(row.get("listing_building_tower")),
            "reference_ppsqm_log": math.log(reference["reference_ppsqm"])
            if reference.get("reference_ppsqm")
            else math.nan,
            "reference_support_clusters_log1p": reference[
                "log1p_support_cluster_count"
            ],
            "reference_fallback_level": reference.get("fallback_level") or "UNKNOWN",
            "area_times_reference_price_log": math.log(
                reference["baseline_total_price_vnd"]
            )
            if reference.get("baseline_total_price_vnd")
            else math.nan,
        }
        for field in _SEVEN_FIELDS:
            counts[field] += int(values[field] == "UNKNOWN")
        geo = row.get("_geo_values") or {}
        for field in geo_features_v3.LOCATION_FIELDS + geo_features_v3.POI_FIELDS:
            values[field] = _number(geo.get(field))
        matrix.append(
            [values.get(name, math.nan) for name in contract.numeric_columns]
            + [float(district == "UNKNOWN")]
            + [values.get(name, "UNKNOWN") for name in contract.categorical_columns]
        )
    return MatrixBundle(
        np.asarray(matrix, dtype=object),
        tuple(references_by_id[str(row["observation_id"])] for row in rows),
        contract.logical_order,
        {
            "seven_fields": counts,
            "row_count": len(rows),
            "raw_feature_count": len(contract.logical_order),
        },
    )
