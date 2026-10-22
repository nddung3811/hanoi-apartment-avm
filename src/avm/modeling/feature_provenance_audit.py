"""Coverage of field-level project and GEO provenance in an AVM artifact."""

from __future__ import annotations

from collections import Counter
from typing import Any

PROJECT_FIELDS = {
    "project_num_towers": "num_towers",
    "project_num_floors": "num_floors",
    "project_total_units": "total_units",
    "project_land_area": "land_area",
    "project_construction_start_year": "construction_start_year",
    "project_completion_year": "completion_year",
    "project_handover_year": "handover_year",
}
GEO_FIELDS = (
    "distance_primary_center_m",
    "distance_major_road_m",
    "distance_school_m",
    "distance_hospital_m",
    "parks_1km",
    "schools_1km",
    "hospitals_2km",
)


def audit_feature_provenance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Dataset is empty")
    project = {}
    for field, source_field in PROJECT_FIELDS.items():
        counters = Counter()
        examples = []
        for row in rows:
            if row.get(field) is None:
                continue
            counters["with_value"] += 1
            metadata = row.get("project_metadata") or {}
            evidence = metadata.get("field_evidence") or {}
            status = metadata.get("field_extraction_status") or {}
            provenance = metadata.get("provenance") or {}
            field_evidence = evidence.get(source_field)
            if field_evidence:
                counters["with_field_evidence"] += 1
                if (
                    isinstance(field_evidence, dict)
                    and field_evidence.get("value") == row[field]
                ):
                    counters["evidence_value_matches_flat"] += 1
            elif len(examples) < 10:
                examples.append(str(row.get("observation_id")))
            if metadata.get(source_field) == row[field]:
                counters["metadata_value_matches_flat"] += 1
            if status.get(source_field) == "parsed":
                counters["status_parsed"] += 1
            if provenance.get("snapshot_sha256"):
                counters["with_snapshot_sha256"] += 1
            if provenance.get("fetched_at_utc"):
                counters["with_fetched_at_utc"] += 1
            if (
                isinstance(field_evidence, dict)
                and field_evidence.get("confidence") is not None
            ):
                counters["with_field_confidence"] += 1
        project[field] = {**dict(counters), "missing_evidence_examples": examples}
    geo = {}
    for field in GEO_FIELDS:
        counters = Counter()
        for row in rows:
            if row.get(field) is None:
                continue
            counters["with_value"] += 1
            status = row.get("geo_feature_status") or {}
            provenance = row.get("geo_provenance") or {}
            if status.get(field) == "available":
                counters["status_available"] += 1
            if provenance.get("osm_snapshot"):
                counters["with_osm_snapshot"] += 1
            if row.get("geo_point_id"):
                counters["with_geo_point_id"] += 1
            if row.get("coordinate_resolution_status") in {
                "listing_valid",
                "project_map_proxy",
            }:
                counters["with_usable_coordinate_status"] += 1
            if (
                isinstance(status.get(field), dict)
                and status[field].get("confidence") is not None
            ):
                counters["with_field_confidence"] += 1
        geo[field] = dict(counters)
    return {
        "schema_version": "avm-feature-provenance-audit-v1",
        "rows": len(rows),
        "project_fields": project,
        "geo_fields": geo,
        "coordinate_status": dict(
            sorted(
                Counter(
                    str(row.get("coordinate_resolution_status") or "UNKNOWN")
                    for row in rows
                ).items()
            )
        ),
    }
