"""Target-free inference for a frozen full-DEV T00 deployment bundle."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.data.lineage import AnchorSpec
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_query_matrix


_FORBIDDEN_TARGET_KEYS = {"asking_price_vnd", "target", "label", "price_vnd"}
_ALLOWED_QUERY_KEYS = {
    "observation_id",
    "source_listing_id",
    "property_cluster_id",
    "area_m2",
    "bedrooms",
    "bathrooms",
    "city",
    "district",
    "project_id",
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
    "_geo_values",
}
_LOCKED_UNKNOWN_FIELDS = {
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_query_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("deployment_query_rows_empty")
    seen: set[str] = set()
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"deployment_query_row_not_object:{position}")
        if _FORBIDDEN_TARGET_KEYS.intersection(row):
            raise ValueError(f"deployment_query_contains_target:{position}")
        if set(row) - _ALLOWED_QUERY_KEYS:
            raise ValueError(f"deployment_query_has_uncontracted_fields:{position}")
        for field in _LOCKED_UNKNOWN_FIELDS:
            value = row.get(field)
            if value not in (None, "", "UNKNOWN"):
                raise ValueError(f"deployment_locked_semantic_field_not_unknown:{field}")
        for field in ("observation_id", "source_listing_id", "property_cluster_id"):
            value = row.get(field)
            if value is None or not str(value).strip():
                raise ValueError(f"deployment_query_missing_{field}:{position}")
        identifier = str(row["observation_id"])
        if identifier in seen:
            raise ValueError("deployment_query_duplicate_observation_id")
        seen.add(identifier)
        try:
            area = float(row["area_m2"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"deployment_query_invalid_area_m2:{position}") from exc
        if not math.isfinite(area) or area <= 0:
            raise ValueError(f"deployment_query_invalid_area_m2:{position}")
        geo = row.get("_geo_values", {})
        if geo is None:
            row["_geo_values"] = {}
        elif not isinstance(geo, dict):
            raise ValueError(f"deployment_query_invalid_geo_values:{position}")


def predict_targetless_rows(
    bundle_path: str | Path, query_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Predict VND for adapted covariate rows using the frozen T00 bundle.

    The bundle schema is `avm.data-v2.full-dev-t00-deployment-bundle.v1` and
    contains a fitted sklearn Pipeline, the pinned anchor payload, full DEV
    reference rows, and a manifest. Reference rows matching a query's cluster,
    listing ID, or observation ID are excluded before reference calculation.
    """

    path = Path(bundle_path)
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("schema_version") != (
        "avm.data-v2.full-dev-t00-deployment-bundle.v1"
    ):
        raise ValueError("deployment_bundle_schema_unsupported")
    pipeline = bundle.get("pipeline")
    anchor_payload = bundle.get("anchor_payload")
    reference_rows = bundle.get("reference_rows")
    if pipeline is None or not isinstance(anchor_payload, dict):
        raise ValueError("deployment_bundle_missing_pipeline_or_anchor")
    if not isinstance(reference_rows, list) or not reference_rows:
        raise ValueError("deployment_bundle_reference_rows_missing")
    _validate_query_rows(query_rows)

    anchor = AnchorSpec(Path("."), Path.cwd(), anchor_payload)
    contract = feature_contract(anchor.payload)
    if len(contract.logical_order) != 34:
        raise ValueError("deployment_feature_contract_width_not_34")
    preprocessor = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    prediction_rows = []
    predictions = []
    for row in query_rows:
        # Each prediction uses the same reference pool a single-row request
        # would use; companion queries must not alter one another's donors.
        query_clusters = {str(row["property_cluster_id"])}
        query_listings = {str(row["source_listing_id"])}
        query_ids = {str(row["observation_id"])}
        before_count = len(reference_rows)
        cluster_matches = sum(str(item.get("property_cluster_id")) in query_clusters for item in reference_rows)
        listing_matches = sum(str(item.get("source_listing_id")) in query_listings for item in reference_rows)
        observation_matches = sum(str(item.get("observation_id")) in query_ids for item in reference_rows)
        donors = [
            item for item in reference_rows
            if str(item.get("property_cluster_id")) not in query_clusters
            and str(item.get("source_listing_id")) not in query_listings
            and str(item.get("observation_id")) not in query_ids
        ]
        if not donors:
            raise ValueError("deployment_reference_pool_empty_after_identity_exclusion")
        query_matrix, isolation = build_query_matrix(donors, [row], contract)
        if not isolation.get("passed") or any(isolation.get("overlap_counts", {}).values()):
            raise ValueError("deployment_reference_query_cluster_overlap")
        encoded = preprocessor.transform(query_matrix.matrix)
        with np.errstate(over="ignore", invalid="ignore"):
            prediction = np.exp(estimator.predict(encoded))
        predictions.extend(float(value) for value in prediction)
        prediction_rows.append({
            "before_count": before_count,
            "donor_count": len(donors),
            "cluster_matches": cluster_matches,
            "listing_matches": listing_matches,
            "observation_matches": observation_matches,
            "cluster_matches_after": sum(str(item.get("property_cluster_id")) in query_clusters for item in donors),
            "listing_matches_after": sum(str(item.get("source_listing_id")) in query_listings for item in donors),
            "observation_matches_after": sum(str(item.get("observation_id")) in query_ids for item in donors),
            "reference": query_matrix.references[0],
        })
    predictions = np.asarray(predictions, dtype=float)
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("nonfinite_or_nonpositive_guarded_prediction")
    output = []
    for row, prediction, diagnostic in zip(
        query_rows, predictions, prediction_rows, strict=True
    ):
        reference = diagnostic["reference"]
        output.append({
            "observation_id": str(row["observation_id"]),
            "predicted_total_price_vnd": float(prediction),
            "feature_width": 34,
            "reference_fallback_level": reference.get("fallback_level"),
            "reference_support_cluster_count": reference.get(
                "support_cluster_count"
            ),
            "reference_identity_exclusion": {
                "query_cluster_count": 1,
                "query_listing_count": 1,
                "reference_pool_rows_before": diagnostic["before_count"],
                "reference_pool_rows_after": diagnostic["donor_count"],
                "rows_removed_total": diagnostic["before_count"] - diagnostic["donor_count"],
                "rows_matching_query_cluster": diagnostic["cluster_matches"],
                "rows_matching_query_listing": diagnostic["listing_matches"],
                "rows_matching_query_observation": diagnostic["observation_matches"],
                "rows_matching_query_cluster_after": diagnostic["cluster_matches_after"],
                "rows_matching_query_listing_after": diagnostic["listing_matches_after"],
                "rows_matching_query_observation_after": diagnostic["observation_matches_after"],
            },
        })
    return output


def deployment_bundle_receipt(bundle_path: str | Path) -> dict[str, Any]:
    """Return non-target-bearing bundle metadata and its live content hash."""

    path = Path(bundle_path)
    bundle = joblib.load(path)
    manifest = bundle.get("manifest") if isinstance(bundle, dict) else None
    if not isinstance(manifest, dict):
        raise ValueError("deployment_bundle_manifest_missing")
    return {
        "schema_version": bundle.get("schema_version"),
        "bundle_sha256": _sha256(path),
        "manifest": manifest,
    }
