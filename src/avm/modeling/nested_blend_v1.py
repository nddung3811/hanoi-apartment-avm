"""Leakage guards and target-safe nested blend utilities, version 1.

This module prepares inner validation scopes for a fixed MR/M0 arithmetic
blend. It does not fit estimators, select a weight from outer OOF errors, or
read any heldout data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from avm.data.lineage import AnchorSpec
from avm.modeling.features.contracts import (
    MatrixBundle,
    feature_contract,
)
from avm.modeling.historical_t00 import build_scope_matrices
from avm.modeling.m0_no_reference_v1 import select_m0_raw_matrix_v1
from avm.modeling.splits import require_group_isolation

BLEND_WEIGHT_GRID_V1 = tuple(index / 10 for index in range(11))
BLEND_WEIGHT_TIE_TOLERANCE_V1 = 1e-12


def identity_components(rows: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Union row identities sharing a property cluster or source listing."""

    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            low, high = sorted((a, b))
            parent[high] = low

    row_nodes: list[tuple[str, str, str]] = []
    seen_ids: set[str] = set()
    for row in rows:
        observation_id = str(row.get("observation_id", ""))
        cluster_id = str(row.get("property_cluster_id", ""))
        listing_id = str(row.get("source_listing_id", ""))
        if not observation_id or not cluster_id or not listing_id:
            raise ValueError("blend_identity_field_missing")
        if observation_id in seen_ids:
            raise ValueError("blend_duplicate_observation_id")
        seen_ids.add(observation_id)
        cluster_node = f"cluster:{cluster_id}"
        listing_node = f"listing:{listing_id}"
        union(cluster_node, listing_node)
        row_nodes.append((observation_id, cluster_node, listing_node))
    return {
        observation_id: find(cluster_node)
        for observation_id, cluster_node, _listing_node in row_nodes
    }


def grouped_inner_splits(
    outer_fit_rows: Sequence[dict[str, Any]], *, n_splits: int = 5, seed: int = 42
) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Return deterministic GroupKFold splits with listing+cluster components."""

    if n_splits != 5 or seed != 42:
        raise ValueError("blend_v1_inner_split_constants_changed")
    if len(outer_fit_rows) < n_splits:
        raise ValueError("blend_v1_too_few_outer_fit_rows")
    groups_by_id = identity_components(outer_fit_rows)
    ids = [str(row["observation_id"]) for row in outer_fit_rows]
    groups = np.asarray([groups_by_id[identifier] for identifier in ids], dtype=object)
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    result: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    query_seen: list[str] = []
    for fit_index, query_index in splitter.split(np.zeros(len(ids)), groups=groups):
        fit = [outer_fit_rows[int(index)] for index in fit_index]
        query = [outer_fit_rows[int(index)] for index in query_index]
        audit = require_group_isolation(fit, query)
        if audit["overlap_counts"] != {
            "property_cluster_id": 0,
            "source_listing_id": 0,
        }:
            raise ValueError("blend_v1_inner_identity_overlap")
        fit_groups = {groups_by_id[str(row["observation_id"])] for row in fit}
        query_groups = {groups_by_id[str(row["observation_id"])] for row in query}
        if fit_groups & query_groups:
            raise ValueError("blend_v1_inner_component_overlap")
        query_seen.extend(str(row["observation_id"]) for row in query)
        result.append((fit, query))
    if len(result) != n_splits or sorted(query_seen) != sorted(ids):
        raise ValueError("blend_v1_inner_query_coverage_mismatch")
    if len(query_seen) != len(set(query_seen)):
        raise ValueError("blend_v1_inner_query_duplicate")
    return result


def build_nested_inner_matrices(
    inner_fit_rows: list[dict[str, Any]],
    inner_query_rows: list[dict[str, Any]],
    *,
    anchor: AnchorSpec,
) -> tuple[MatrixBundle, MatrixBundle, np.ndarray, np.ndarray]:
    """Rebuild MR raw34 and M0 raw30 exclusively from the inner fit scope.

    Callers must pass fit rows with the ID-allowlisted target and query rows
    without ``asking_price_vnd``. Saved outer-scope matrices are not accepted.
    """

    if not inner_fit_rows or not inner_query_rows:
        raise ValueError("blend_v1_empty_inner_scope")
    if any("asking_price_vnd" not in row for row in inner_fit_rows):
        raise ValueError("blend_v1_inner_fit_target_missing")
    if any("asking_price_vnd" in row for row in inner_query_rows):
        raise ValueError("blend_v1_inner_query_target_present")
    isolation = require_group_isolation(inner_fit_rows, inner_query_rows)
    if not isolation["passed"]:
        raise ValueError("blend_v1_inner_query_identity_overlap")
    matrices = build_scope_matrices(inner_fit_rows, inner_query_rows, anchor=anchor)
    contract = feature_contract(anchor.payload)
    if matrices.fit.matrix.shape != (len(inner_fit_rows), 34):
        raise ValueError("blend_v1_inner_fit_raw34_shape")
    if matrices.query.matrix.shape != (len(inner_query_rows), 34):
        raise ValueError("blend_v1_inner_query_raw34_shape")
    fit_m0 = select_m0_raw_matrix_v1(matrices.fit.matrix, contract)
    query_m0 = select_m0_raw_matrix_v1(matrices.query.matrix, contract)
    if fit_m0.shape != (len(inner_fit_rows), 30) or query_m0.shape != (
        len(inner_query_rows),
        30,
    ):
        raise ValueError("blend_v1_inner_m0_raw30_shape")
    fit_ids = {str(row["observation_id"]) for row in inner_fit_rows}
    query_ids = {str(row["observation_id"]) for row in inner_query_rows}
    if {str(item["observation_id"]) for item in matrices.fit.references} != fit_ids:
        raise ValueError("blend_v1_inner_fit_reference_ids_mismatch")
    if {str(item["observation_id"]) for item in matrices.query.references} != query_ids:
        raise ValueError("blend_v1_inner_query_reference_ids_mismatch")
    return matrices.fit, matrices.query, fit_m0, query_m0


def choose_inner_weight(
    mr_prediction_vnd: Iterable[float],
    m0_prediction_vnd: Iterable[float],
    target_vnd: Iterable[float],
) -> dict[str, Any]:
    """Select arithmetic blend weight by inner MAPE; ties favor MR (weight 1)."""

    mr = np.asarray(list(mr_prediction_vnd), dtype=float)
    m0 = np.asarray(list(m0_prediction_vnd), dtype=float)
    target = np.asarray(list(target_vnd), dtype=float)
    if mr.ndim != 1 or not len(mr) or m0.shape != mr.shape or target.shape != mr.shape:
        raise ValueError("blend_v1_weight_input_shape_mismatch")
    if (
        not np.isfinite(mr).all()
        or not np.isfinite(m0).all()
        or not np.isfinite(target).all()
        or (mr <= 0).any()
        or (m0 <= 0).any()
        or (target <= 0).any()
    ):
        raise ValueError("blend_v1_weight_values_must_be_positive_finite")
    candidates: list[tuple[float, float]] = []
    for weight in BLEND_WEIGHT_GRID_V1:
        prediction = weight * mr + (1.0 - weight) * m0
        mape = float(np.mean(np.abs(prediction - target) / target))
        candidates.append((weight, mape))
    best_mape = min(value for _, value in candidates)
    tied = [
        weight
        for weight, value in candidates
        if value <= best_mape + BLEND_WEIGHT_TIE_TOLERANCE_V1
    ]
    selected = max(tied)
    return {
        "selected_mr_weight": selected,
        "selected_m0_weight": 1.0 - selected,
        "selection_metric": "mape",
        "tie_tolerance": BLEND_WEIGHT_TIE_TOLERANCE_V1,
        "tie_rule": "largest_mr_weight",
        "inner_mape_by_mr_weight": {str(weight): value for weight, value in candidates},
        "selected_inner_mape": dict(candidates)[selected],
    }


def arithmetic_blend(
    mr_prediction_vnd: Iterable[float],
    m0_prediction_vnd: Iterable[float],
    *,
    mr_weight: float,
) -> np.ndarray:
    """Apply a frozen MR/M0 arithmetic blend in price units."""

    if not math.isfinite(float(mr_weight)) or not 0.0 <= float(mr_weight) <= 1.0:
        raise ValueError("blend_v1_mr_weight_out_of_range")
    mr = np.asarray(list(mr_prediction_vnd), dtype=float)
    m0 = np.asarray(list(m0_prediction_vnd), dtype=float)
    if mr.ndim != 1 or not len(mr) or m0.shape != mr.shape:
        raise ValueError("blend_v1_prediction_shape_mismatch")
    blended = float(mr_weight) * mr + (1.0 - float(mr_weight)) * m0
    if not np.isfinite(blended).all() or (blended <= 0).any():
        raise ValueError("blend_v1_output_not_positive_finite")
    return blended
