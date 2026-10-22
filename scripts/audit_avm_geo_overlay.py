"""Audit GEO coverage after joining the target-free overlay to the accepted F1 view."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from avm.modeling import geo_features_v3


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapted-view", required=True, type=Path)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--overlay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    adapted = _load(args.adapted_view)
    cohort = _load(args.cohort)
    overlay = _load(args.overlay)
    rows, join_audit = geo_features_v3.join_geo_overlay(
        adapted["records"], overlay, overlay_sha256=_sha(args.overlay)
    )
    by_id = {row["observation_id"]: row for row in rows}
    partitions = cohort["partitions"]
    fields = geo_features_v3.ALL_FIELDS

    def group(ids: list[str]) -> dict:
        subset = [by_id[item] for item in ids]
        return {
            "rows": len(subset),
            "coordinate_accepted": sum(
                row.get("_geo_coordinate", {}).get("coordinate_resolution_status")
                == "listing_valid"
                for row in subset
            ),
            "feature_present": {
                field: sum(
                    row.get("_geo_values", {}).get(field) is not None
                    for row in subset
                )
                for field in fields
            },
            "by_city": {
                city: {
                    "rows": len(city_rows),
                    "coordinate_accepted": sum(
                        row.get("_geo_coordinate", {}).get(
                            "coordinate_resolution_status"
                        )
                        == "listing_valid"
                        for row in city_rows
                    ),
                    "feature_present": {
                        field: sum(
                            row.get("_geo_values", {}).get(field) is not None
                            for row in city_rows
                        )
                        for field in fields
                    },
                }
                for city, city_rows in sorted(
                    _by_city(subset).items(), key=lambda item: item[0]
                )
            },
        }

    result = {
        "schema_version": "avm-feature-geo-coverage-v1",
        "status": "audited_target_free",
        "inputs": {
            "adapted_view": str(args.adapted_view),
            "adapted_view_sha256": _sha(args.adapted_view),
            "cohort": str(args.cohort),
            "cohort_sha256": _sha(args.cohort),
            "geo_overlay": str(args.overlay),
            "geo_overlay_sha256": _sha(args.overlay),
        },
        "join_audit": join_audit,
        "partitions": {
            part: group(list(block["b_ids"])) for part, block in partitions.items()
        },
        "policy": {
            "accepted_coordinate_resolution_status": ["listing_valid"],
            "project_coordinates_used": False,
            "base_city_district_preserved": True,
            "target_values_used": 0,
            "missing_rows_retained": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


def _by_city(rows: list[dict]) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        result[str(row.get("city") or "UNKNOWN")].append(row)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
