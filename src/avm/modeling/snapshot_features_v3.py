"""Feature overlay validation and allowlisted features for snapshot protocol v3."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from avm.modeling import feature_f1_adapter, geo_features_v3, reference_features
from avm.modeling.snapshot_cohort import missing_optional_number

PROTOCOL_FEATURE_SETS = (
    "F0",
    "F1a",
    "F1b",
    "F2-ML",
    "F2-GEO-location",
    "F2-GEO-location-poi",
)
FEATURE_SET_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "F0": ("area_m2", "bedrooms", "bathrooms", "district", "city"),
    "F1a": (
        "area_m2",
        "bedrooms",
        "bathrooms",
        "district",
        "city",
        "listing_floor",
        "listing_furniture",
        "listing_legal_status_claim",
        "listing_house_orientation",
        "listing_balcony_orientation",
        "area_basis",
    ),
    "F1b": (
        "area_m2",
        "bedrooms",
        "bathrooms",
        "district",
        "city",
        "listing_floor",
        "listing_furniture",
        "listing_legal_status_claim",
        "listing_house_orientation",
        "listing_balcony_orientation",
        "area_basis",
        "project_id",
        "listing_building_tower",
        "project_cluster_count_log1p",
    ),
    "F2-ML": (
        "area_m2",
        "bedrooms",
        "bathrooms",
        "district",
        "city",
        "listing_floor",
        "listing_furniture",
        "listing_legal_status_claim",
        "listing_house_orientation",
        "listing_balcony_orientation",
        "area_basis",
        "project_id",
        "listing_building_tower",
        "project_cluster_count_log1p",
        "reference_ppsqm_log",
        "reference_support_clusters_log1p",
        "reference_fallback_level",
        "area_times_reference_price_log",
    ),
    "F2-GEO-location": (
        "area_m2", "bedrooms", "bathrooms", "district", "city",
        "listing_floor", "listing_furniture", "listing_legal_status_claim",
        "listing_house_orientation", "listing_balcony_orientation", "area_basis",
        "project_id", "listing_building_tower", "project_cluster_count_log1p",
        *geo_features_v3.LOCATION_FIELDS,
        "reference_ppsqm_log", "reference_support_clusters_log1p",
        "reference_fallback_level", "area_times_reference_price_log",
    ),
    "F2-GEO-location-poi": (
        "area_m2", "bedrooms", "bathrooms", "district", "city",
        "listing_floor", "listing_furniture", "listing_legal_status_claim",
        "listing_house_orientation", "listing_balcony_orientation", "area_basis",
        "project_id", "listing_building_tower", "project_cluster_count_log1p",
        *geo_features_v3.LOCATION_FIELDS, *geo_features_v3.POI_FIELDS,
        "reference_ppsqm_log", "reference_support_clusters_log1p",
        "reference_fallback_level", "area_times_reference_price_log",
    ),
}

_OVERLAY_TO_MODEL_FEATURE = {
    "listing_floor": "listing_floor_claim",
    "listing_furniture": "listing_furnishing_claim",
    "listing_legal_status_claim": "listing_legal_claim",
    "listing_house_orientation": "listing_entrance_orientation",
    "listing_balcony_orientation": "listing_balcony_orientation",
    "area_basis": "area_basis",
    "listing_building_tower": "project_building_tower_key",
    "project_id": "project_id",
}
_ADAPTED_FEATURE_BY_MODEL = {
    "listing_floor": "listing_floor_claim",
    "listing_furniture": "listing_furnishing_claim",
    "listing_legal_status_claim": "listing_legal_claim",
    "listing_house_orientation": "listing_entrance_orientation",
    "listing_balcony_orientation": "listing_balcony_orientation",
    "area_basis": "area_basis",
    "listing_building_tower": "project_building_tower_key",
    "project_id": "project_id",
}
_FEATURE_CONTRACT = {
    "listing_floor_claim": (
        "candidate_listing_field_with_verified_local_snapshot",
        {"source_listing_floor_number", "source_listing_qualitative_floor_band"},
    ),
    "listing_furnishing_claim": (
        "candidate_listing_field_with_verified_local_snapshot",
        {"source_listing_furnishing_claim"},
    ),
    "listing_legal_claim": (
        "candidate_listing_field_with_verified_local_snapshot",
        {"ad_claim_only_unverified"},
    ),
    "listing_entrance_orientation": (
        "candidate_listing_field_with_verified_local_snapshot",
        {"source_listing_compass_claim"},
    ),
    "listing_balcony_orientation": (
        "candidate_listing_field_with_verified_local_snapshot",
        {"source_listing_compass_claim"},
    ),
    "area_basis": (
        "listing_html_explicit_area_basis",
        {"explicit_area_basis_matched_to_observation_area"},
    ),
    "project_building_tower_key": (
        "listing_building_tower_category_scoped_to_verified_project",
        {"verified_project_scoped_tower_key"},
    ),
    "project_id": (
        "explicit_listing_project_link_joined_to_verified_project_record",
        {"verified_explicit_project_href_and_project_record"},
    ),
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROJECT_KEY = re.compile(r"^batdongsan:pj([0-9]+)$")
_BASE_FEATURE_FIELDS = ("area_m2", "bedrooms", "bathrooms", "city", "district")
_NUMERIC_BASE_FIELDS = {"bedrooms", "bathrooms"}
PROJECT_RARE_MIN_CLUSTERS = 5
REFERENCE_OOF_FOLDS = 5


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().casefold() != "unknown"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return math.isfinite(float(value))
    return True


def _category(value: Any) -> str:
    if not _present(value):
        return "UNKNOWN"
    if isinstance(value, (list, dict)):
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    result = str(value).strip()
    return "UNKNOWN" if result.casefold() == "unknown" else result


def _optional_number(value: Any) -> float:
    if missing_optional_number(value):
        return math.nan
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Numeric model feature must be finite or missing")
    return result


def _feature_columns(feature_set: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if feature_set not in FEATURE_SET_ALLOWLIST:
        raise ValueError(f"Unknown feature set: {feature_set}")
    numeric = ["area_log", "bedrooms", "bathrooms"]
    categorical = ["district", "city"]
    if feature_set in {
        "F1a", "F1b", "F2-ML", "F2-GEO-location", "F2-GEO-location-poi"
    }:
        categorical.extend(
            [
                "listing_floor",
                "listing_furniture",
                "listing_legal_status_claim",
                "listing_house_orientation",
                "listing_balcony_orientation",
                "area_basis",
            ]
        )
    if feature_set in {"F1b", "F2-ML", "F2-GEO-location", "F2-GEO-location-poi"}:
        numeric.append("project_cluster_count_log1p")
        categorical.extend(["project_id", "listing_building_tower"])
    if feature_set in {"F2-ML", "F2-GEO-location", "F2-GEO-location-poi"}:
        numeric.extend(
            [
                "reference_ppsqm_log",
                "reference_support_clusters_log1p",
                "area_times_reference_price_log",
            ]
        )
        categorical.append("reference_fallback_level")
    if feature_set in {"F2-GEO-location", "F2-GEO-location-poi"}:
        geo_fields = list(geo_features_v3.LOCATION_FIELDS)
        if feature_set == "F2-GEO-location-poi":
            geo_fields.extend(geo_features_v3.POI_FIELDS)
        numeric.extend(geo_fields)
    return tuple(numeric), tuple(categorical)


def _feature_record(row: dict[str, Any], name: str) -> dict[str, Any] | None:
    features = row.get("_f1_features")
    if not isinstance(features, dict):
        return None
    feature = features.get(name)
    return feature if isinstance(feature, dict) else None


def _adapted_value(row: dict[str, Any], model_name: str) -> Any:
    """Read a model value only when its preserved adapter provenance permits it."""

    feature_name = _ADAPTED_FEATURE_BY_MODEL[model_name]
    values = row.get("f1_values")
    provenance = row.get("f1_provenance")
    adaptation = row.get("f1_adaptation")
    if not all(isinstance(item, dict) for item in (values, provenance, adaptation)):
        return None
    source = provenance.get(feature_name)
    treatment = adaptation.get(feature_name)
    if not isinstance(source, dict) or not isinstance(treatment, dict):
        return None
    status = source.get("resolution_status")
    confidence = source.get("confidence")
    if treatment.get("resolution_status") != status or treatment.get(
        "confidence"
    ) != confidence:
        raise ValueError(f"F1 adapter provenance mismatch: {feature_name}")
    if status in feature_f1_adapter.ACCEPTED.get(feature_name, {}):
        expected_confidence, expected_treatment = feature_f1_adapter.ACCEPTED[
            feature_name
        ][status]
        if confidence != expected_confidence:
            raise ValueError(f"F1 adapter confidence mismatch: {feature_name}")
        if treatment.get("treatment") != expected_treatment:
            raise ValueError(f"F1 adapter status mismatch: {feature_name}")
        value = values.get(feature_name)
        if expected_treatment == "policy_filtered":
            if value is not None:
                raise ValueError(
                    f"Policy-filtered feature has a model value: {feature_name}"
                )
            return None
        if value is None:
            raise ValueError(
                f"Accepted F1 feature lost its model value: {feature_name}"
            )
        if feature_name == "project_id":
            evidence = source.get("evidence")
            if not isinstance(evidence, dict) or not all(
                evidence.get(field)
                for field in (
                    "listing_snapshot_sha256",
                    "project_snapshot_sha256",
                    "project_source_id",
                )
            ):
                raise ValueError("Verified project feature lacks source evidence")
        if feature_name == "project_building_tower_key":
            project_id = values.get("project_id")
            if not project_id or not str(value).startswith(f"{project_id}::"):
                raise ValueError("Verified tower feature has no matching project key")
        return value
    if status in feature_f1_adapter.NULL_STATUSES:
        if values.get(feature_name) is not None:
            raise ValueError(f"Unresolved F1 feature has a model value: {feature_name}")
        if treatment.get("treatment") != "source_missing_or_unresolved":
            raise ValueError(
                f"Unresolved F1 feature treatment mismatch: {feature_name}"
            )
        return None
    raise ValueError(f"Unrecognized F1 adapter status: {feature_name} {status!r}")


def _valid_feature_record(
    row: dict[str, Any], name: str, *, project_id: str | None = None
) -> bool:
    feature = _feature_record(row, name)
    if not feature or not _present(feature.get("value")):
        return False
    expected_source, expected_statuses = _FEATURE_CONTRACT[name]
    if (
        feature.get("source") != expected_source
        or feature.get("resolution_status") not in expected_statuses
        or feature.get("confidence") not in {"high", "medium"}
    ):
        return False
    evidence = feature.get("evidence")
    if not isinstance(evidence, dict):
        return False
    identity_ok = (
        evidence.get("source_observation_id") == str(row.get("observation_id"))
        and evidence.get("source_listing_id") == str(row.get("source_listing_id"))
        and evidence.get("candidate_dataset_sha256")
        == row.get("_f1_candidate_dataset_sha256")
        and _SHA256.fullmatch(str(evidence.get("evidence_id", ""))) is not None
    )
    listing_snapshot_ok = (
        _SHA256.fullmatch(
            str(
                evidence.get(
                    "listing_snapshot_sha256", evidence.get("snapshot_sha256", "")
                )
            )
        )
        is not None
    )
    if not identity_ok or not listing_snapshot_ok:
        return False
    if name == "project_id":
        value = str(feature["value"])
        match = _PROJECT_KEY.fullmatch(value)
        return bool(
            feature.get("confidence") == "high"
            and match
            and match.group(1) == str(evidence.get("project_source_id"))
            and _SHA256.fullmatch(str(evidence.get("project_snapshot_sha256", "")))
        )
    if name == "project_building_tower_key":
        evidence_project_id = str(evidence.get("project_source_id") or "")
        project_match = _PROJECT_KEY.fullmatch(project_id or "")
        value = str(feature["value"])
        return bool(
            project_id
            and project_match
            and project_match.group(1) == evidence_project_id
            and value.startswith(f"{project_id}::")
            and value[len(project_id) + 2 :].strip()
            and evidence_project_id
            and _SHA256.fullmatch(str(evidence.get("project_snapshot_sha256", "")))
        )
    if name == "area_basis" and evidence.get("matched_to_observation_area") is not True:
        return False
    return evidence.get("snapshot_hash_verified") is True


def _trusted_project_id(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("f1_values"), dict):
        value = _adapted_value(row, "project_id")
        return str(value) if value is not None else None
    if not _valid_feature_record(row, "project_id"):
        return None
    return str(_feature_record(row, "project_id")["value"])


def _trusted_value(row: dict[str, Any], model_name: str) -> Any:
    if isinstance(row.get("f1_values"), dict):
        return _adapted_value(row, model_name)
    source_name = _OVERLAY_TO_MODEL_FEATURE[model_name]
    project_id = (
        _trusted_project_id(row) if model_name == "listing_building_tower" else None
    )
    if not _valid_feature_record(row, source_name, project_id=project_id):
        return None
    return _feature_record(row, source_name)["value"]


def reference_rows_for_model(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach only provenance-approved F1 references for shared F2 helpers."""

    return [_reference_row(row) for row in rows]


def _reference_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "project_id": _trusted_project_id(row),
        "area_basis": _trusted_value(row, "area_basis"),
    }


def _modeling_view_records(payload: Any) -> list[dict[str, Any]]:
    rows = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Modeling view must contain a records list of objects")
    return rows


def _unique_by_id(
    rows: list[dict[str, Any]], *, label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        observation_id = row.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError(f"{label} rows need observation_id")
        if observation_id in result:
            raise ValueError(f"Duplicate {label} observation_id: {observation_id}")
        result[observation_id] = row
    return result


def validate_and_join_feature_overlay(
    base_rows: list[dict[str, Any]],
    overlay_payload: dict[str, Any],
    overlay_manifest: dict[str, Any],
    cohort: dict[str, Any],
    *,
    base_view_sha256: str,
    feature_overlay_sha256: str,
    overlay_manifest_sha256: str,
    cohort_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate the Agent 1 overlay and attach features without changing base rows."""

    overlay_sha = feature_overlay_sha256
    expected_inputs = {
        "modeling_view_sha256": base_view_sha256,
        "snapshot_cohort_sha256": cohort_sha256,
    }
    if cohort.get("input_sha256") != base_view_sha256:
        raise ValueError("Cohort input SHA-256 does not match modeling view")
    if cohort.get("modeling_view_sha256") != base_view_sha256:
        raise ValueError("Cohort modeling_view_sha256 mismatch")
    if overlay_payload.get("schema_version") != "avm-feature-f1-view-v1":
        raise ValueError("Unsupported F1 feature overlay schema")
    if overlay_payload.get("target_included") is not False:
        raise ValueError("F1 overlay must not contain target values")
    overlay_inputs = overlay_payload.get("input_hashes")
    if not isinstance(overlay_inputs, dict):
        raise ValueError("F1 overlay input hashes are missing")
    for key, expected in expected_inputs.items():
        if overlay_inputs.get(key) != expected:
            raise ValueError(f"F1 overlay {key} mismatch")
    outputs = overlay_manifest.get("outputs")
    feature_output = outputs.get("feature_view") if isinstance(outputs, dict) else None
    if (
        not isinstance(feature_output, dict)
        or feature_output.get("sha256") != overlay_sha
    ):
        raise ValueError("F1 overlay hash does not match its manifest")
    manifest_inputs = overlay_manifest.get("input_sha256")
    if not isinstance(manifest_inputs, dict):
        raise ValueError("F1 manifest input hashes are missing")
    for key, expected in expected_inputs.items():
        if manifest_inputs.get(key) != expected:
            raise ValueError(f"F1 manifest {key} mismatch")
    candidate_dataset_sha256 = overlay_inputs.get("candidate_dataset_sha256")
    if not _SHA256.fullmatch(str(candidate_dataset_sha256 or "")):
        raise ValueError("F1 overlay candidate dataset provenance hash is invalid")
    cohort_candidate_sha256 = cohort.get("candidate_dataset_sha256")
    if cohort_candidate_sha256 and candidate_dataset_sha256 != cohort_candidate_sha256:
        raise ValueError("F1 overlay candidate dataset SHA-256 does not match cohort")
    provenance_hash_fields = (
        "candidate_dataset_sha256",
        "candidate_manifest_sha256",
        "project_source_records_sha256",
        "candidate_manifest_declared_project_source_records_sha256",
    )
    for key in provenance_hash_fields:
        if overlay_inputs.get(key) != manifest_inputs.get(key):
            raise ValueError(f"F1 manifest {key} mismatch")

    by_base = _unique_by_id(base_rows, label="Modeling view")
    base_id_set = set(by_base)
    if cohort.get("total_rows") != len(base_rows):
        raise ValueError("Modeling view row count does not match cohort")
    partitions = cohort.get("partitions")
    if not isinstance(partitions, dict):
        raise ValueError("Cohort partitions are missing")
    expected_overlay: dict[str, tuple[str, bool]] = {}
    for partition, payload in partitions.items():
        for observation_id in payload.get("b_ids", []):
            if observation_id in expected_overlay:
                raise ValueError("Cohort B IDs overlap across partitions")
            expected_overlay[observation_id] = (
                partition,
                observation_id in set(payload.get("a_ids", [])),
            )
    if set(expected_overlay) - base_id_set:
        raise ValueError("Cohort contains IDs missing from modeling view")

    overlay_rows = overlay_payload.get("records")
    if not isinstance(overlay_rows, list):
        raise ValueError("F1 overlay records are missing")
    by_overlay = _unique_by_id(overlay_rows, label="F1 overlay")
    if set(by_overlay) != set(expected_overlay):
        raise ValueError("F1 overlay IDs do not equal frozen cohort B IDs")

    feature_names = tuple(_FEATURE_CONTRACT)
    feature_counts = {
        name: {"accepted": 0, "missing": 0, "provenance_rejected": 0}
        for name in feature_names
    }
    joined = []
    for observation_id, base in by_base.items():
        copied = dict(base)
        overlay = by_overlay.get(observation_id)
        if overlay is not None:
            expected_partition, expected_in_a = expected_overlay[observation_id]
            if overlay.get("partition") != expected_partition:
                raise ValueError(f"F1 overlay partition mismatch: {observation_id}")
            if overlay.get("in_A_subset") is not expected_in_a:
                raise ValueError(f"F1 overlay A membership mismatch: {observation_id}")
            if overlay.get("lineage", {}).get("source_listing_id") != base.get(
                "source_listing_id"
            ):
                raise ValueError(f"F1 overlay listing ID mismatch: {observation_id}")
            base_features = overlay.get("base_features")
            if not isinstance(base_features, dict):
                raise ValueError(f"F1 overlay core features missing: {observation_id}")
            for field_name in _BASE_FEATURE_FIELDS:
                if base_features.get(field_name) != base.get(field_name):
                    raise ValueError(
                        f"F1 overlay changes base field {field_name}: {observation_id}"
                    )
            features = overlay.get("features")
            if not isinstance(features, dict):
                raise ValueError(f"F1 overlay feature map missing: {observation_id}")
            copied["_f1_features"] = features
            copied["_f1_candidate_dataset_sha256"] = candidate_dataset_sha256
            for name in feature_names:
                feature = _feature_record(copied, name)
                if not feature or not _present(feature.get("value")):
                    feature_counts[name]["missing"] += 1
                elif _valid_feature_record(
                    copied,
                    name,
                    project_id=(
                        _trusted_project_id(copied)
                        if name == "project_building_tower_key"
                        else None
                    ),
                ):
                    feature_counts[name]["accepted"] += 1
                else:
                    feature_counts[name]["provenance_rejected"] += 1
        joined.append(copied)

    project_counts = feature_counts["project_id"]
    audit = {
        "base_modeling_view_sha256": base_view_sha256,
        "feature_overlay_sha256": overlay_sha,
        "feature_overlay_manifest_sha256": overlay_manifest_sha256,
        "cohort_sha256": cohort_sha256,
        "project_id": {
            "accepted": project_counts["accepted"],
            "missing": project_counts["missing"],
            "provenance_rejected": project_counts["provenance_rejected"],
            "key_contract": "batdongsan:pj<source_project_id>",
        },
        "feature_provenance_counts": feature_counts,
        "overlay_record_count": len(by_overlay),
        "joined_base_record_count": len(joined),
        "base_ids_preserved": set(by_base) == {row["observation_id"] for row in joined},
    }
    return joined, audit


def feature_set_manifest() -> dict[str, Any]:
    return {
        "feature_sets": {
            name: list(FEATURE_SET_ALLOWLIST[name]) for name in PROTOCOL_FEATURE_SETS
        },
        "feature_source": {
            "schema": "avm-feature-f1-view-v1",
            "join_key": "observation_id",
            "base_view_is_authoritative_for": [
                "asking_price_vnd",
                "city",
                "district",
                "observation_id",
                "property_cluster_id",
                "partition membership",
                "source_listing_id",
            ],
            "project_id_key": "batdongsan:pj<source_project_id>",
            "project_id_provenance": [
                "F1 adapter accepted high-confidence verified explicit listing href",
                "verified project record with hash-bound evidence",
                "preserved source evidence and evidence ID",
            ],
            "missing_feature_policy": "retain row and encode missing as UNKNOWN",
        },
        "transforms": {
            "area_m2": "natural_log; core area must be finite and positive",
            "bedrooms_bathrooms": "numeric; median-imputed on current fit rows",
            "numeric_missingness": "fit on current model training partition",
            "categorical_encoding": (
                "one-hot vocabulary fit on current training partition"
            ),
            "district_missing": (
                "explicit binary indicator; missing district encoded UNKNOWN"
            ),
            "project_cluster_count_log1p": (
                "distinct Agent 1 provenance-approved property clusters per project "
                "in current model training rows"
            ),
        },
        "f2_reference": {
            "module": "avm.modeling.reference_features",
            "representative_cluster_rule": (
                reference_features.REPRESENTATIVE_CLUSTER_RULE
            ),
            "oof_folds": REFERENCE_OOF_FOLDS,
            "oof_seed": "locked cohort seed",
            "validation_pool": "current branch training rows only",
            "refit_pool": "train plus validation; OOF within the combined fit rows",
            "smoothing_grid": list(reference_features.SMOOTHING_GRID),
            "project_id": "Agent 1 provenance-approved namespaced key only",
        },
        "feature_input_fingerprint_scope": (
            "raw base modeling-view SHA-256 and raw Agent 1 overlay SHA-256"
        ),
    }


@dataclass
class SnapshotFeatureStateV3:
    """Fit-derived feature state using only the declared current fit rows."""

    feature_set: str
    reference_smoothing_strength: float = 0.0
    reference_seed: int = 42
    project_cluster_support: dict[str, int] = field(default_factory=dict)
    reference_fit_rows: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        rows: list[dict[str, Any]],
        feature_set: str,
        *,
        smoothing_strength: float = 0.0,
        seed: int = 42,
    ) -> SnapshotFeatureStateV3:
        if feature_set not in FEATURE_SET_ALLOWLIST:
            raise ValueError(f"Unknown feature set: {feature_set}")
        if not math.isfinite(float(smoothing_strength)) or smoothing_strength < 0:
            raise ValueError(
                "Reference smoothing strength must be finite and non-negative"
            )
        project_clusters: dict[str, set[str]] = defaultdict(set)
        if feature_set in {
            "F1b", "F2-ML", "F2-GEO-location", "F2-GEO-location-poi"
        }:
            for row in rows:
                project_id = _trusted_project_id(row)
                cluster_id = row.get("property_cluster_id")
                if project_id and _present(cluster_id):
                    project_clusters[project_id].add(str(cluster_id))
        return cls(
            feature_set=feature_set,
            reference_smoothing_strength=float(smoothing_strength),
            reference_seed=seed,
            project_cluster_support={
                project_id: len(cluster_ids)
                for project_id, cluster_ids in project_clusters.items()
            },
            reference_fit_rows=[_reference_row(row) for row in rows]
            if feature_set
            in {"F2-ML", "F2-GEO-location", "F2-GEO-location-poi"}
            else [],
        )

    def matrix(
        self,
        rows: list[dict[str, Any]],
        *,
        training_features: bool = False,
    ) -> np.ndarray:
        numeric_columns, categorical_columns = _feature_columns(self.feature_set)
        matrix: list[list[Any]] = []
        refs_by_id: dict[str, dict[str, Any]] = {}
        if self.feature_set in {"F2-ML", "F2-GEO-location", "F2-GEO-location-poi"}:
            query_rows = reference_rows_for_model(rows)
            if training_features:
                refs = reference_features.build_oof_features(
                    query_rows,
                    n_splits=REFERENCE_OOF_FOLDS,
                    seed=self.reference_seed,
                    smoothing_strength=self.reference_smoothing_strength,
                )
            else:
                refs = reference_features.ReferenceIndex(
                    self.reference_fit_rows,
                    smoothing_strength=self.reference_smoothing_strength,
                ).transform(query_rows)
            refs_by_id = {item["observation_id"]: item for item in refs}

        for row in rows:
            area = float(row["area_m2"])
            if not math.isfinite(area) or area <= 0:
                raise ValueError("Core feature area_m2 must be finite and positive")
            city = _category(row.get("city"))
            if city == "UNKNOWN":
                raise ValueError("Core feature city must be present")
            district = _category(row.get("district"))
            values: dict[str, Any] = {
                "area_log": math.log(area),
                "bedrooms": _optional_number(row.get("bedrooms")),
                "bathrooms": _optional_number(row.get("bathrooms")),
                "district": district,
                "city": city,
            }
            if self.feature_set in {
                "F1a", "F1b", "F2-ML", "F2-GEO-location", "F2-GEO-location-poi"
            }:
                for output_field in (
                    "listing_floor",
                    "listing_furniture",
                    "listing_legal_status_claim",
                    "listing_house_orientation",
                    "listing_balcony_orientation",
                    "area_basis",
                ):
                    values[output_field] = _category(_trusted_value(row, output_field))
            if self.feature_set in {
                "F1b", "F2-ML", "F2-GEO-location", "F2-GEO-location-poi"
            }:
                project_id = _trusted_project_id(row)
                support = self.project_cluster_support.get(project_id or "", 0)
                values["project_cluster_count_log1p"] = math.log1p(support)
                if project_id and support >= PROJECT_RARE_MIN_CLUSTERS:
                    values["project_id"] = project_id
                elif project_id:
                    values["project_id"] = "RARE_PROJECT"
                else:
                    values["project_id"] = "UNKNOWN"
                values["listing_building_tower"] = _category(
                    _trusted_value(row, "listing_building_tower")
                )
            if self.feature_set in {
                "F2-ML", "F2-GEO-location", "F2-GEO-location-poi"
            }:
                reference = refs_by_id[str(row["observation_id"])]
                ppsqm = reference["reference_ppsqm"]
                area_reference = reference["baseline_total_price_vnd"]
                values["reference_ppsqm_log"] = (
                    math.log(ppsqm) if ppsqm is not None and ppsqm > 0 else math.nan
                )
                values["reference_support_clusters_log1p"] = reference[
                    "log1p_support_cluster_count"
                ]
                values["reference_fallback_level"] = (
                    reference["fallback_level"] or "UNKNOWN"
                )
                values["area_times_reference_price_log"] = (
                    math.log(area_reference)
                    if area_reference is not None and area_reference > 0
                    else math.nan
                )
            if self.feature_set in {"F2-GEO-location", "F2-GEO-location-poi"}:
                geo_fields = list(geo_features_v3.LOCATION_FIELDS)
                if self.feature_set == "F2-GEO-location-poi":
                    geo_fields.extend(geo_features_v3.POI_FIELDS)
                geo_values = row.get("_geo_values") or {}
                for field in geo_fields:
                    value = geo_values.get(field)
                    values[field] = _optional_number(value)
            matrix.append(
                [values.get(column, math.nan) for column in numeric_columns]
                + [float(district == "UNKNOWN")]
                + [values.get(column, "UNKNOWN") for column in categorical_columns]
            )
        return np.asarray(matrix, dtype=object)


def f2_reference_predictions(
    reference_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    *,
    smoothing_strength: float,
) -> tuple[np.ndarray, list[str]]:
    """Return baseline predictions from the shared leakage-aware reference index."""

    features = reference_features.ReferenceIndex(
        reference_rows_for_model(reference_rows),
        smoothing_strength=smoothing_strength,
    ).transform(reference_rows_for_model(query_rows))
    predictions = np.asarray(
        [
            math.nan
            if item["baseline_total_price_vnd"] is None
            else float(item["baseline_total_price_vnd"])
            for item in features
        ],
        dtype=float,
    )
    levels = [item["fallback_level"] or "unavailable" for item in features]
    return predictions, levels
