"""Single, row-local recorded-area-per-recorded-bedroom representation."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from avm.modeling.features.contracts import FeatureContract, MatrixBundle

FEATURE_NAME = "log_recorded_area_per_recorded_bedroom"


def recorded_area_per_recorded_bedroom(row: dict[str, Any]) -> float:
    """Return ln(recorded area)-ln(recorded bedrooms), else NaN."""
    try:
        area = float(row.get("area_m2"))
        bedrooms = float(row.get("bedrooms"))
    except (TypeError, ValueError):
        return math.nan
    if not math.isfinite(area) or area <= 0:
        return math.nan
    if not math.isfinite(bedrooms) or bedrooms < 1:
        return math.nan
    return math.log(area) - math.log(bedrooms)


def candidate_contract(base: FeatureContract) -> FeatureContract:
    if FEATURE_NAME in base.logical_order:
        raise ValueError("a1_feature_already_in_base_contract")
    numeric = (*base.numeric_columns, FEATURE_NAME)
    logical = (*numeric, "district_missing", *base.categorical_columns)
    if len(logical) != len(base.logical_order) + 1:
        raise ValueError("a1_candidate_logical_width_invalid")
    return replace(
        base,
        logical_order=logical,
        numeric_columns=numeric,
        encoded_width=None,
    )


def append_feature(
    base: MatrixBundle,
    rows_by_id: dict[str, dict[str, Any]],
    contract: FeatureContract,
) -> MatrixBundle:
    """Insert the new numeric slot before district_missing; preserve base slots."""
    numeric_count = len(contract.numeric_columns)
    base_numeric_count = numeric_count - 1
    if (
        base.logical_columns
        != contract.logical_order[:base_numeric_count]
        + ("district_missing",)
        + contract.categorical_columns
        or len(base.logical_columns) != len(contract.logical_order) - 1
        or base.matrix.shape[1] != len(base.logical_columns)
    ):
        raise ValueError("a1_base_contract_order_mismatch")
    values = np.asarray(
        [
            recorded_area_per_recorded_bedroom(
                rows_by_id[str(reference["observation_id"])]
            )
            for reference in base.references
        ],
        dtype=object,
    ).reshape(-1, 1)
    matrix = np.concatenate(
        [
            base.matrix[:, :base_numeric_count],
            values,
            base.matrix[:, base_numeric_count:],
        ],
        axis=1,
    )
    if matrix.shape[1] != len(contract.logical_order):
        raise ValueError("a1_candidate_raw_width_mismatch")
    audit = dict(base.consumption_audit)
    audit.update(
        {
            "raw_feature_count": len(contract.logical_order),
            "added_feature": FEATURE_NAME,
        }
    )
    return MatrixBundle(
        matrix=matrix,
        references=base.references,
        logical_columns=contract.logical_order,
        consumption_audit=audit,
    )


def coverage_summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    feature_values = [recorded_area_per_recorded_bedroom(row) for row in rows]
    bedroom_known = 0
    bedroom_zero = 0
    for row in rows:
        try:
            bedrooms = float(row.get("bedrooms"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(bedrooms):
            bedroom_known += 1
            bedroom_zero += int(bedrooms == 0)
    return {
        "rows": len(rows),
        "eligible": int(np.isfinite(np.asarray(feature_values, dtype=float)).sum()),
        "area_positive": sum(
            1
            for row in rows
            if _finite_number(row.get("area_m2")) and float(row["area_m2"]) > 0
        ),
        "bedroom_known": bedroom_known,
        "bedroom_zero": bedroom_zero,
    }


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
