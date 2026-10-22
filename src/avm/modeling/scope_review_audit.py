"""Find title cues for manual review of non-apartment property scope."""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Any

SCOPE_CUES = {
    "hotel": ("khach san", "hotel"),
    "office": ("officetel", "van phong", "office-tel"),
    "commercial_unit": ("shophouse", "shop house", "can thuong mai"),
    "land_house": ("biet thu", "lien ke", "nha pho", "dat nen"),
    "commercial_floor": ("mat bang kinh doanh", "san thuong mai"),
}


def _fold(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(char)
    )


def audit_scope_review(
    modeling_rows: list[dict[str, Any]], raw_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    raw_by_id = {str(row["listing_id"]): row for row in raw_rows}
    if len(raw_by_id) != len(raw_rows):
        raise ValueError("Duplicate frozen raw listing IDs")
    candidates = [
        row
        for row in modeling_rows
        if row.get("avm_eligibility") == "clean"
        and row.get("observation_type") in {"confirmed_unit", "extracted_unit"}
    ]
    candidate_ids = {str(row["source_listing_id"]) for row in candidates}
    missing = sorted(candidate_ids - raw_by_id.keys())
    if missing:
        raise ValueError(f"Missing frozen raw listing IDs: {missing[:10]}")
    records = []
    for row in candidates:
        listing_id = str(row["source_listing_id"])
        raw = raw_by_id[listing_id]
        title = str(raw.get("title") or "")
        folded = _fold(title)
        matches = {
            category: [cue for cue in cues if cue in folded]
            for category, cues in SCOPE_CUES.items()
        }
        matches = {category: cues for category, cues in matches.items() if cues}
        if not matches:
            continue
        records.append({
            "observation_id": str(row["observation_id"]),
            "source_listing_id": listing_id,
            "city": row.get("city"),
            "scope_review_cues": matches,
            "title": title,
            "snapshot_path": raw.get("_snapshot_path"),
            "decision": "manual_review_only",
        })
    return {
        "schema_version": "avm-property-scope-review-v1",
        "clean_unit_candidates_scanned": len(candidates),
        "review_candidate_rows": len(records),
        "category_counts_nonexclusive": dict(sorted(Counter(
            category
            for row in records
            for category in row["scope_review_cues"]
        ).items())),
        "records": records,
        "decision": "title cues only; do not auto-exclude or relabel",
    }
