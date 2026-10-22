"""Composition of the locked historical T00 behavior, independent of TASK code."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from avm.data.lineage import AnchorSpec
from avm.modeling.features.contracts import (
    FeatureContract,
    MatrixBundle,
    build_historical_matrix,
    feature_contract,
)
from avm.modeling.reference_features import ReferenceIndex, build_oof_features
from avm.modeling.splits import require_group_isolation


@dataclass(frozen=True)
class ScopeMatrices:
    fit: MatrixBundle
    query: MatrixBundle
    isolation: dict[str, Any]


@dataclass(frozen=True)
class HistoricalReplay:
    fit_matrix: MatrixBundle
    query_matrix: MatrixBundle
    predictions: tuple[float, ...]
    encoded_feature_names: tuple[str, ...]
    hashes: dict[str, str]
    isolation: dict[str, Any]


def build_fit_matrix(
    rows: list[dict[str, Any]], contract: FeatureContract
) -> MatrixBundle:
    reference_cfg = {
        "n_splits": 5,
        "seed": 42,
        "smoothing_strength": 0.0,
    }
    references = build_oof_features(rows, **reference_cfg)
    return build_historical_matrix(rows, references, fit_rows=rows, contract=contract)


def build_query_matrix(
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    contract: FeatureContract,
) -> tuple[MatrixBundle, dict[str, Any]]:
    isolation = require_group_isolation(fit_rows, query_rows)
    references = ReferenceIndex(fit_rows, smoothing_strength=0.0).transform(query_rows)
    return build_historical_matrix(
        query_rows, references, fit_rows=fit_rows, contract=contract
    ), isolation


def build_scope_matrices(
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    *,
    anchor: AnchorSpec,
) -> ScopeMatrices:
    contract = feature_contract(anchor.payload)
    fit = build_fit_matrix(fit_rows, contract)
    query, isolation = build_query_matrix(fit_rows, query_rows, contract)
    return ScopeMatrices(fit, query, isolation)


def historical_matrix_hash(matrix: Any) -> str:
    def safe(value: Any) -> Any:
        if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
            return int(value)
        if isinstance(value, (np.floating, float)):
            number = float(value)
            return number if np.isfinite(number) else None
        if isinstance(value, list):
            return [safe(item) for item in value]
        return value

    values = safe(np.asarray(matrix, dtype=object).tolist())
    payload = json.dumps(
        values, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def replay_scope(
    anchor: AnchorSpec,
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
) -> HistoricalReplay:
    """Fit one locked scope; caller controls label access."""
    from avm.modeling.models import build_historical_pipeline, positive_target
    from avm.modeling.preprocessing import fit_transform_scope

    contract = feature_contract(anchor.payload)
    matrices = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
    pipeline = build_historical_pipeline(contract, anchor.payload)
    transformed_fit, transformed_query = fit_transform_scope(
        pipeline.named_steps["preprocess"], matrices.fit.matrix, matrices.query.matrix
    )
    names = tuple(
        str(name) for name in pipeline.named_steps["preprocess"].get_feature_names_out()
    )
    if (
        contract.encoded_width is not None
        and transformed_fit.shape[1] != contract.encoded_width
    ):
        raise ValueError(
            "encoded_width_mismatch: "
            f"{transformed_fit.shape[1]} != {contract.encoded_width}"
        )
    pipeline.named_steps["model"].fit(
        transformed_fit, np.log(positive_target(fit_rows))
    )
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.exp(pipeline.named_steps["model"].predict(transformed_query))
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("nonfinite_or_nonpositive_guarded_prediction")
    hashes = {
        "fit_raw": historical_matrix_hash(matrices.fit.matrix),
        "query_raw": historical_matrix_hash(matrices.query.matrix),
        "fit_encoded": historical_matrix_hash(transformed_fit),
        "query_encoded": historical_matrix_hash(transformed_query),
        "encoded_feature_names": hashlib.sha256(
            json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    return HistoricalReplay(
        matrices.fit,
        matrices.query,
        tuple(float(value) for value in predictions),
        names,
        hashes,
        matrices.isolation,
    )
