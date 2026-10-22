"""Inventory of unresolved listing/project locations for manual adjudication."""

from __future__ import annotations

from collections import Counter
from typing import Any

UNRESOLVED = {
    "project_city_mismatch",
    "project_map_point_cross_city",
    "unresolved",
}


def audit_location_queue(rows: list[dict[str, Any]]) -> dict[str, Any]:
    queue = [
        row for row in rows if row.get("coordinate_resolution_status") in UNRESOLVED
    ]
    groups = {}
    for status in sorted(UNRESOLVED):
        subset = [
            row for row in queue if row.get("coordinate_resolution_status") == status
        ]
        groups[status] = {
            "rows": len(subset),
            "listing_address_rows": sum(
                bool(row.get("listing_full_location")) for row in subset
            ),
            "project_address_rows": sum(
                bool(row.get("project_address")) for row in subset
            ),
            "project_id_rows": sum(bool(row.get("project_id")) for row in subset),
            "district_rows": sum(bool(row.get("district")) for row in subset),
            "by_city": dict(
                sorted(
                    Counter(str(row.get("city") or "UNKNOWN") for row in subset).items()
                )
            ),
            "observation_ids": sorted(str(row["observation_id"]) for row in subset),
        }
    return {
        "schema_version": "avm-location-queue-audit-v1",
        "total_rows": len(rows),
        "unresolved_rows": len(queue),
        "by_status": groups,
        "decision": "read_only_queue; require at least two agreeing location sources",
    }
