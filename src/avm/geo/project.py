"""Project registry schema helpers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from .models import ProjectMetadata

PROJECT_FIELDS = (
    "project_id",
    "project_name_normalized",
    "developer_id",
    "developer_foreign_flag",
    "latitude",
    "longitude",
    "province",
    "city",
    "district",
    "handover_date",
    "handover_year",
    "number_towers",
    "number_units",
    "project_land_area_m2",
    "mixed_use_flag",
    "pool_flag",
)


def project_metadata_from_row(row: Mapping[str, Any]) -> ProjectMetadata:
    """Build a future project record from a registry row, without scraping."""

    handover = row.get("handover_date")
    if isinstance(handover, str) and handover:
        try:
            handover = date.fromisoformat(handover[:10])
        except ValueError:
            handover = None
    elif isinstance(handover, datetime):
        handover = handover.date()
    return ProjectMetadata(
        **{
            field: row.get(field)
            for field in PROJECT_FIELDS
            if field != "handover_date"
        },
        handover_date=handover,
    )


def enrich_project_metadata(
    row: Mapping[str, Any], project: ProjectMetadata | None
) -> dict[str, Any]:
    if project is None:
        return {field: None for field in PROJECT_FIELDS} | {
            "project_age_at_listing": None,
            "project_age_at_listing_days": None,
            "project_handover_date": None,
        }
    values = {field: getattr(project, field) for field in PROJECT_FIELDS}
    if values["handover_date"]:
        values["handover_date"] = values["handover_date"].isoformat()
    values.update(project.derived_for_listing(row.get("listing_date")))
    return values
