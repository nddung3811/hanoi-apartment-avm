"""Evidence-only review buckets for unresolved listing semantics."""

from __future__ import annotations

from collections import Counter
from typing import Any


def audit_uncertain_semantics(
    modeling_rows: list[dict[str, Any]], raw_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    uncertain = {
        str(row["source_listing_id"])
        for row in modeling_rows
        if row.get("observation_type") == "uncertain_form_proxy"
    }
    raw_by_id = {str(row["listing_id"]): row for row in raw_rows}
    if len(raw_by_id) != len(raw_rows):
        raise ValueError("Duplicate frozen raw listing IDs")
    missing = sorted(uncertain - raw_by_id.keys())
    if missing:
        raise ValueError(f"Missing frozen raw listing IDs: {missing[:10]}")
    records = []
    for listing_id in sorted(uncertain):
        raw = raw_by_id[listing_id]
        evidence = set(raw.get("multi_unit_evidence") or [])
        description_length = len(str(raw.get("description") or ""))
        buckets = []
        if (
            "multiple_distinct_areas" in evidence
            and "multiple_distinct_prices" not in evidence
        ):
            buckets.append("multiple_areas_without_multiple_price_evidence")
        if (
            "multiple_distinct_prices" in evidence
            and "multiple_distinct_areas" not in evidence
        ):
            buckets.append("multiple_prices_without_multiple_area_evidence")
        if (
            "multiple_distinct_areas" in evidence
            and "multiple_distinct_prices" in evidence
        ):
            buckets.append("multiple_areas_and_prices_pairing_unverified")
        if "multiple_bedroom_configurations" in evidence:
            buckets.append("multiple_configurations_grain_unverified")
        if any(code.startswith("explicit:") for code in evidence):
            buckets.append("inventory_language_grain_unverified")
        if description_length < 150:
            buckets.append("short_description")
        if not buckets:
            buckets.append("single_vs_multiple_unresolved")
        records.append(
            {
                "source_listing_id": listing_id,
                "review_buckets_not_labels": buckets,
                "parser_evidence_codes": sorted(evidence),
                "description_length": description_length,
                "snapshot_path": raw.get("_snapshot_path"),
            }
        )
    return {
        "schema_version": "avm-uncertain-semantics-audit-v1",
        "uncertain_listing_count": len(uncertain),
        "bucket_counts_nonexclusive": dict(
            sorted(
                Counter(
                    bucket
                    for record in records
                    for bucket in record["review_buckets_not_labels"]
                ).items()
            )
        ),
        "records": records,
        "decision": "review_queue_only; no observation status changes",
    }
