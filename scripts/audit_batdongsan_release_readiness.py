"""Create non-destructive review queues and release gates for a frozen cohort."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from avm.timestamp_evidence import VERIFIED_TIMESTAMP_PROVENANCE


def _records(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Invalid records artifact: {path}")
    return payload["records"]


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_audit(dataset_dir: Path, output_dir: Path) -> dict:
    rows = _records(dataset_dir / "modeling_dataset.json")
    raw = {
        str(row["listing_id"]): row for row in _records(dataset_dir / "frozen_raw.json")
    }
    edges = _records(dataset_dir / "identity_review_queue.json")
    projects = _records(dataset_dir / "project_alias_registry.json")
    report = json.loads((dataset_dir / "report.json").read_text(encoding="utf-8"))
    if len(rows) != report["rows"]:
        raise ValueError("Dataset row count disagrees with frozen report")

    pending = []
    pending_ids: set[str] = set()
    for edge in edges:
        if edge["human_review"] != "PENDING":
            continue
        left_id, right_id = edge["listing_ids"]
        left, right = raw[left_id], raw[right_id]
        pending_ids.update((left_id, right_id))
        same_title = left.get("title") == right.get("title")
        same_description = left.get("description") == right.get("description")
        same_price = left.get("asking_price_vnd") is not None and left.get(
            "asking_price_vnd"
        ) == right.get("asking_price_vnd")
        same_coordinate = (
            left.get("latitude") is not None
            and left.get("longitude") is not None
            and (left.get("latitude"), left.get("longitude"))
            == (right.get("latitude"), right.get("longitude"))
        )
        priority = (
            0
            if same_title and same_description and same_price and same_coordinate
            else 1
            if same_title and same_description
            else 2
            if edge["title_jaccard"] >= 0.85
            else 3
        )
        pending.append(
            {
                "listing_ids": edge["listing_ids"],
                "project_id": edge["project_id"],
                "area_m2": edge["area_m2"],
                "bedrooms": edge["bedrooms"],
                "title_jaccard": edge["title_jaccard"],
                "same_tower_floor": edge["same_tower_floor"],
                "same_title": same_title,
                "same_description": same_description,
                "same_price": same_price,
                "same_coordinate": same_coordinate,
                "prices_vnd": [
                    left.get("asking_price_vnd"),
                    right.get("asking_price_vnd"),
                ],
                "floors": [left.get("floor"), right.get("floor")],
                "towers": [
                    left.get("building_tower"),
                    right.get("building_tower"),
                ],
                "posting_dates": [
                    left.get("posting_date"),
                    right.get("posting_date"),
                ],
                "raw_snapshot_paths": [
                    left.get("_snapshot_path"),
                    right.get("_snapshot_path"),
                ],
                "priority": priority,
                "review_verdict": "PENDING",
            }
        )
    pending.sort(
        key=lambda row: (row["priority"], -row["title_jaccard"], row["listing_ids"])
    )

    conflict_rows = [
        {
            "project_id": row["project_id"],
            "listing_support": row["listing_support"],
            "cities": row["cities"],
            "districts": row["districts"],
            "wards": row["wards"],
            "aliases": row["aliases"],
            "source_detail_available": row["source_project_record"] is not None,
            "conflict_type": (
                "administrative_vintage_alias_candidate"
                if set(row["cities"]) == {"Binh Duong", "Ho Chi Minh City"}
                and len(row["districts"]) <= 1
                else "unresolved_location_conflict"
            ),
            "review_verdict": "PENDING",
        }
        for row in projects
        if row["location_conflict"]
    ]
    conflict_rows.sort(key=lambda row: (-row["listing_support"], row["project_id"]))

    provisional = [
        row
        for row in rows
        if row["observed_at_provenance"]
        in {"snapshot_file_mtime_provisional", "operator_supplied"}
    ]
    evidence_resolved = [
        row
        for row in rows
        if row["observed_at_provenance"] == VERIFIED_TIMESTAMP_PROVENANCE
    ]
    timestamp_targets = provisional + evidence_resolved
    timestamp_summary = report.get("timestamp_evidence", {})
    unknown_time_sources = {row["observed_at_provenance"] for row in rows} - {
        "crawler_acquisition_time",
        "snapshot_file_mtime_provisional",
        "operator_supplied",
        VERIFIED_TIMESTAMP_PROVENANCE,
    }
    if unknown_time_sources:
        raise ValueError(f"Unknown timestamp provenance: {unknown_time_sources}")
    trusted_clean_uncontested = sum(
        row["avm_eligibility"] == "clean"
        and row["target_quality"] == "clean"
        and row["observed_at_provenance"]
        in {
            "crawler_acquisition_time",
            VERIFIED_TIMESTAMP_PROVENANCE,
        }
        and row["source_listing_id"] not in pending_ids
        for row in rows
    )
    result = {
        "schema_version": "batdongsan-release-readiness-audit-v2",
        "dataset": str(dataset_dir),
        "rows": len(rows),
        "geo_coverage_complete": report["geo_cache_hits"]
        == report["geo_points_eligible"],
        "pending_identity_edges": len(pending),
        "pending_identity_listing_ids": len(pending_ids),
        "possible_identity_listing_ids": report["identity_review_possible"],
        "identity_excluded_listing_ids": report["identity_excluded_listing_ids"],
        "identity_priority_counts": dict(
            Counter(str(row["priority"]) for row in pending)
        ),
        "project_location_conflicts": len(conflict_rows),
        "project_conflict_types": dict(
            Counter(row["conflict_type"] for row in conflict_rows)
        ),
        "provisional_timestamp_rows": len(provisional),
        "provisional_timestamp_by_city": dict(
            Counter(str(row["city"]) for row in provisional)
        ),
        "trusted_clean_uncontested_rows": trusted_clean_uncontested,
        "timestamp_evidence_provided": timestamp_summary.get(
            "evidence_provided", False
        ),
        "timestamp_evidence_sha256": timestamp_summary.get("evidence_sha256"),
        "timestamp_evidence_sources": timestamp_summary.get("evidence_sources", []),
        "timestamp_evidence_source_record_inputs": timestamp_summary.get(
            "source_record_inputs", []
        ),
        "timestamp_evidence_resolved_observation_rows": len(evidence_resolved),
        "timestamp_evidence_resolved_listing_ids": len(
            {row["source_listing_id"] for row in evidence_resolved}
        ),
        "timestamp_evidence_unresolved_observation_rows": len(provisional),
        "timestamp_evidence_unresolved_listing_ids": len(
            {row["source_listing_id"] for row in provisional}
        ),
        "timestamp_evidence_status_counts": dict(
            Counter(
                str(row.get("timestamp_evidence_status", "not_provided"))
                for row in timestamp_targets
            )
        ),
        "temporal_training_gate": "BLOCKED"
        if provisional or pending
        else "REVIEW_REQUIRED",
        "notes": [
            "Priority is review order, never an automatic identity verdict.",
            "Provisional mtime rows must be excluded or given exact per-listing "
            "acquisition evidence; crawler timestamps take precedence.",
            "Global operator timestamps are untrusted for temporal training.",
            "Current project and GEO facts are not historical prediction-time "
            "features.",
        ],
    }
    _write(output_dir / "readiness.json", result)
    _write(output_dir / "identity_review_packet.json", {"records": pending})
    _write(output_dir / "project_conflict_review.json", {"records": conflict_rows})
    _write(
        output_dir / "timestamp_review.json",
        {
            "records": [
                {
                    "observation_id": row["observation_id"],
                    "source_listing_id": row["source_listing_id"],
                    "city": row["city"],
                    "observed_at_provisional": row["observed_at"],
                    "raw_snapshot_path": row["provenance"]["raw_snapshot_path"],
                    "timestamp_evidence_status": row.get(
                        "timestamp_evidence_status", "not_provided"
                    ),
                    "timestamp_evidence_source": row.get(
                        "timestamp_evidence_source"
                    ),
                    "action": "EXCLUDE_FROM_TEMPORAL_TRAINING_UNTIL_VERIFIED",
                }
                for row in provisional
            ]
        },
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_audit(args.dataset_dir, args.output_dir), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
