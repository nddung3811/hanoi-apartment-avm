"""Cross-tab rescued project coordinates against remaining quality gates."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any


def audit_geo_rescue(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rescued = [
        row
        for row in rows
        if row.get("coordinate_resolution_status") == "project_map_proxy"
    ]
    combinations = Counter()
    ids_by_eligibility = defaultdict(list)
    legacy_only = []
    for row in rescued:
        eligibility = str(row.get("avm_eligibility") or "UNKNOWN")
        ids_by_eligibility[eligibility].append(str(row["observation_id"]))
        semantics = str(
            row.get("semantic_review_label") or row.get("observation_type") or "UNKNOWN"
        )
        combinations[
            (
                eligibility,
                str(row.get("target_quality") or "UNKNOWN"),
                str(row.get("identity_status") or "UNKNOWN"),
                semantics,
                str(row.get("price_quality") or "UNKNOWN"),
            )
        ] += 1
        if (
            eligibility == "quarantine"
            and row.get("quality_reason") == "coordinate_not_valid"
            and row.get("target_quality") == "clean"
            and row.get("price_quality") == "valid"
            and isinstance(row.get("asking_price_vnd"), int | float)
            and math.isfinite(row["asking_price_vnd"])
            and row["asking_price_vnd"] > 0
            and isinstance(row.get("area_m2"), int | float)
            and math.isfinite(row["area_m2"])
            and row["area_m2"] > 0
            and row.get("identity_eligibility") == "clean"
            and row.get("identity_status") not in {"review_possible", "review_pending"}
            and row.get("observation_type") in {"confirmed_unit", "extracted_unit"}
        ):
            legacy_only.append(str(row["observation_id"]))
    return {
        "schema_version": "avm-geo-rescue-audit-v1",
        "total_rows": len(rows),
        "project_map_proxy_rows": len(rescued),
        "by_eligibility": {
            key: {"count": len(value), "observation_ids": sorted(value)}
            for key, value in sorted(ids_by_eligibility.items())
        },
        "intersections": [
            {
                "avm_eligibility": key[0],
                "target_quality": key[1],
                "identity_status": key[2],
                "listing_semantics": key[3],
                "price_quality": key[4],
                "count": count,
            }
            for key, count in sorted(combinations.items())
        ],
        "legacy_coordinate_flag_only": {
            "count": len(legacy_only),
            "observation_ids": sorted(legacy_only),
        },
    }
