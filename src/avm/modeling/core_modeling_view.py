"""Build a source-preserving, core-only view for snapshot cohorting."""

from __future__ import annotations

import unicodedata
from typing import Any

from avm.modeling.snapshot_cohort import _present_text, exclusion_reasons

CORE_FEATURE_ALLOWLIST = (
    "log_area_m2",
    "bedrooms",
    "bathrooms",
    "district",
    "city",
)

MODEL_VIEW_FIELDS = (
    "observation_id",
    "source",
    "source_listing_id",
    "property_cluster_id",
    "city",
    "district",
    "bedrooms",
    "bathrooms",
    "area_m2",
    "asking_price_vnd",
    "avm_eligibility",
    "quality_eligibility",
    "quality_reason",
    "target_quality",
    "price_quality",
    "price_outlier_reason",
    "identity_eligibility",
    "identity_status",
    "observation_type",
    "semantic_review_label",
    "semantic_review_source",
    "semantic_review_confidence",
    "semantic_review_evidence_codes",
    "semantic_rule",
    "provenance",
)

DISTRICT_LABELS_WITHHELD = {"huyện thanh quan"}


def _unique_by_observation_id(
    rows: list[dict[str, Any]], *, label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} rows must be objects")
        observation_id = row.get("observation_id")
        if not _present_text(observation_id):
            raise ValueError(f"{label} has a missing observation ID")
        if observation_id in result:
            raise ValueError(f"{label} has duplicate observation ID: {observation_id}")
        result[observation_id] = row
    return result


def validate_core_only_policy(
    candidate_rows: list[dict[str, Any]],
    quality_rows: list[dict[str, Any]],
    analysis_rows: list[dict[str, Any]],
    geo_review_rows: list[dict[str, Any]],
    policy: dict[str, Any],
    merged_review: dict[str, dict[str, Any]],
    *,
    verified_hashes: dict[str, str],
) -> dict[str, Any]:
    """Verify leader-approved coordinate-only exceptions against pinned inputs.

    ``verified_hashes`` is computed by the CLI from the bytes on disk. It must
    contain candidate_dataset, price_area_audit, source_decisions, geo_review,
    both source-review inputs, and adjudicator_code SHA-256 values.
    """

    expected_status = "conservative_policy_adjudication_complete_not_cohort_frozen"
    if policy.get("status") != expected_status:
        raise ValueError("Unexpected core-only adjudication status")
    expected_policy = (
        "Only coordinate_not_valid bypasses avm_not_clean; preserve every other "
        "gate, source-city labels; no coordinates or GEO features. City vintage "
        "remains source-labelled, not current-boundary normalized."
    )
    if policy.get("core_policy") != expected_policy:
        raise ValueError("Unexpected core-only policy text")

    input_hashes = policy.get("input_hashes")
    review_hashes = policy.get("review_sources_sha256")
    if not isinstance(input_hashes, dict) or not isinstance(review_hashes, dict):
        raise ValueError("Core-only policy input hashes are missing")
    expected_policy_hashes = {
        "candidate_dataset": input_hashes.get("candidate"),
        "price_area_audit": input_hashes.get("audit"),
        "source_decisions": policy.get("source_decisions_sha256"),
        "geo_review": review_hashes.get("geo_review"),
        "source_review_B_delta": review_hashes.get("B_delta"),
        "source_review_C_full": review_hashes.get("C_full"),
        "adjudicator_code": policy.get("adjudicator_code_sha256"),
    }
    for name, expected in expected_policy_hashes.items():
        if not isinstance(expected, str) or verified_hashes.get(name) != expected:
            raise ValueError(f"Core-only policy {name} SHA-256 mismatch")

    candidate_by_id = _unique_by_observation_id(candidate_rows, label="Candidate")
    quality_by_id = _unique_by_observation_id(quality_rows, label="Quality input")
    analysis_by_id = _unique_by_observation_id(analysis_rows, label="Core analysis")
    geo_by_id = _unique_by_observation_id(geo_review_rows, label="GEO review")
    if set(candidate_by_id) != set(quality_by_id):
        raise ValueError("Core-only quality observation IDs do not match candidate")
    if set(analysis_by_id) - set(candidate_by_id):
        raise ValueError("Core analysis contains unknown candidate IDs")
    if set(geo_by_id) - set(candidate_by_id):
        raise ValueError("GEO review contains unknown candidate IDs")

    raw_allowlist = policy.get("core_only_approved_exception_ids")
    if not isinstance(raw_allowlist, list) or any(
        not _present_text(value) for value in raw_allowlist
    ):
        raise ValueError("Core-only approved exception IDs must be a string list")
    allowlist = [str(value) for value in raw_allowlist]
    if len(allowlist) != len(set(allowlist)):
        raise ValueError("Core-only approved exception IDs contain duplicates")
    if policy.get("core_only_exception_count") != len(allowlist):
        raise ValueError("Core-only exception count does not match its IDs")
    if set(allowlist) - set(candidate_by_id):
        raise ValueError("Core-only policy contains unknown candidate IDs")

    valid_ids: list[str] = []
    for observation_id in allowlist:
        row = candidate_by_id[observation_id]
        quality = quality_by_id[observation_id]
        analysis = analysis_by_id.get(observation_id)
        geo_review = geo_by_id.get(observation_id)
        if analysis is None or geo_review is None:
            raise ValueError(f"Core-only source evidence is missing: {observation_id}")
        if geo_review.get("proposed_class") != "core_candidate_no_spatial":
            raise ValueError(f"Core-only GEO review class mismatch: {observation_id}")
        if not isinstance(geo_review.get("evidence"), list) or not geo_review[
            "evidence"
        ]:
            raise ValueError(f"Core-only GEO evidence is missing: {observation_id}")

        if row.get("quality_reason") != "coordinate_not_valid":
            raise ValueError(f"Core-only candidate cause mismatch: {observation_id}")
        if quality.get("eligibility_reason") != "coordinate_not_valid":
            raise ValueError(f"Core-only quality cause mismatch: {observation_id}")
        if quality.get("eligibility") != "quarantine":
            raise ValueError(
                f"Core-only quality eligibility mismatch: {observation_id}"
            )
        if quality.get("eligible_for_price_model") is not True:
            raise ValueError(f"Core-only source price gate failed: {observation_id}")
        if quality.get("eligible_for_geo_enrichment") is not False:
            raise ValueError(f"Core-only GEO gate mismatch: {observation_id}")
        if row.get("identity_eligibility") != "clean" or quality.get(
            "identity_eligibility"
        ) != "clean":
            raise ValueError(f"Core-only identity gate failed: {observation_id}")
        if quality.get("target_status") != "usable_clean":
            raise ValueError(f"Core-only target quality mismatch: {observation_id}")
        if quality.get("price_quality") != "valid":
            raise ValueError(f"Core-only price quality mismatch: {observation_id}")
        if quality.get("price_semantics") not in {
            "exact_total",
            "total_with_displayed_unit",
        }:
            raise ValueError(f"Core-only target semantics mismatch: {observation_id}")
        if quality.get("price_vnd") != row.get("asking_price_vnd"):
            raise ValueError(f"Core-only target value mismatch: {observation_id}")
        if quality.get("area_m2") != row.get("area_m2"):
            raise ValueError(f"Core-only area value mismatch: {observation_id}")
        if quality.get("city") != row.get("city"):
            raise ValueError(f"Core-only source city mismatch: {observation_id}")
        if quality.get("listing_id") != row.get("source_listing_id"):
            raise ValueError(f"Core-only source listing mismatch: {observation_id}")
        if quality.get("observation_type") != row.get("observation_type"):
            raise ValueError(
                f"Core-only observation semantics mismatch: {observation_id}"
            )
        if analysis.get("quality_observation_eligibility_reason") != (
            "coordinate_not_valid"
        ):
            raise ValueError(f"Core-only analysis cause mismatch: {observation_id}")
        if str(analysis.get("eligible_for_price_model_source", "")).casefold() != (
            "true"
        ):
            raise ValueError(f"Core-only analyzed price gate failed: {observation_id}")
        if str(analysis.get("city_address_conflict", "")).casefold() != "false":
            raise ValueError(f"Core-only city conflict: {observation_id}")

        reasons = exclusion_reasons(row, merged_review)
        if reasons != ["avm_not_clean"]:
            raise ValueError(
                "Core-only exception has non-coordinate exclusion causes: "
                f"{observation_id}: {reasons}"
            )
        valid_ids.append(observation_id)

    return {
        "policy_sha256": verified_hashes.get("policy_sha256"),
        "exception_ids": sorted(valid_ids),
        "exception_count": len(valid_ids),
        "verification": "coordinate_not_valid_is_the_only_bypass_needed_reason",
    }


def build_core_modeling_view(
    rows: list[dict[str, Any]],
    *,
    core_only_exception_ids: set[str],
    merged_review: dict[str, dict[str, Any]],
    provenance: dict[str, Any],
    policy_sha256: str,
) -> dict[str, Any]:
    """Project source rows to core and gate metadata without editing inputs."""

    by_id = _unique_by_observation_id(rows, label="Candidate")
    if core_only_exception_ids - set(by_id):
        raise ValueError("Core-only exception contains unknown candidate IDs")
    if set(merged_review) - set(by_id):
        raise ValueError("Merged review contains unknown candidate IDs")

    records: list[dict[str, Any]] = []
    withheld_district_ids: list[str] = []
    for source_row in rows:
        observation_id = str(source_row["observation_id"])
        record = {field: source_row.get(field) for field in MODEL_VIEW_FIELDS}
        source_provenance = source_row.get("provenance") or {}
        record["provenance"] = {
            key: source_provenance.get(key)
            for key in (
                "raw_snapshot_path",
                "raw_snapshot_sha256",
                "raw_parser_version",
                "quality_listing_id",
                "quality_observation_id",
            )
            if key in source_provenance
        }
        district = record.get("district")
        normalized_district = (
            unicodedata.normalize("NFC", district).strip().casefold()
            if isinstance(district, str)
            else None
        )
        if normalized_district in DISTRICT_LABELS_WITHHELD:
            record["district"] = None
            record["district_missing_reason"] = "street_name_misparsed_as_district"
            withheld_district_ids.append(observation_id)
        else:
            record["district_missing_reason"] = None
        hold = merged_review.get(observation_id)
        record["review_hold"] = dict(hold) if hold else None
        record["exclusion_labels"] = list((hold or {}).get("labels") or [])
        record["core_only_exception"] = (
            {
                "applied": True,
                "sole_bypass_reason": "coordinate_not_valid",
            }
            if observation_id in core_only_exception_ids
            else {"applied": False, "sole_bypass_reason": None}
        )
        records.append(record)

    return {
        "schema_version": "avm-core-modeling-view-v1",
        "target": "asking_price_vnd",
        "target_semantics": "total asking price in Vietnamese dong (VND)",
        "feature_allowlist": list(CORE_FEATURE_ALLOWLIST),
        "forbidden_feature_families": [
            "coordinates",
            "GEO-derived fields",
            "asking-price-per-square-metre",
            "text",
            "project fields",
            "dates",
            "IDs and identity fields",
            "quality and review flags",
        ],
        "source_candidate_modified": False,
        "source_city_labels_preserved_verbatim": True,
        "boundary_mapping_applied": False,
        "district_withholding_policy": {
            "source_label": "Huyện Thanh Quan",
            "view_value": None,
            "reason": "street_name_misparsed_as_district; no Dĩ An recovery",
            "row_count": len(withheld_district_ids),
            "observation_ids": sorted(withheld_district_ids),
        },
        "core_only_policy_sha256": policy_sha256,
        "provenance": dict(provenance),
        "records": records,
    }
