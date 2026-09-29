"""Export a non-destructive, stratified review sample for uncertain listings.

The output is an annotation aid only. It does not change parser labels or AVM
eligibility and deliberately omits free-text titles/descriptions and contacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SNAPSHOT = ROOT / "data/quality/national_quality/snapshot-cfe61c7dad6e"
DEFAULT_CSV = ROOT / "data/quality/batdongsan_uncertain_review_sample_120.csv"
DEFAULT_REPORT = ROOT / "data/quality/batdongsan_uncertain_review_sample_120.json"

INVENTORY_CUES = (
    "quy can",
    "danh sach can",
    "bang hang",
    "gio hang",
    "nhieu can",
    "cac can",
    "ngoai ra con",
    "inventory",
    "nhieu lua chon",
)
SINGLE_FOCUS_CUES = (
    "chu ban can",
    "chinh chu ban can",
    "ban can ho",
    "can nay",
    "1 can cuoi cung",
    "ma can",
)
PROJECT_CUES = (
    "mo ban",
    "booking",
    "ra mat",
    "chu dau tu",
    "tong so can",
    "quy mo du an",
)
NUMERIC_EVIDENCE = {
    "multiple_distinct_areas",
    "multiple_distinct_prices",
    "multiple_bedroom_configurations",
}


def _fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def review_priority(record: dict[str, Any]) -> str:
    """Return a review queue, never a semantic class or eligibility decision."""

    text = _fold(f"{record.get('title') or ''} {record.get('description') or ''}")
    has_inventory = any(cue in text for cue in INVENTORY_CUES)
    has_single_focus = any(cue in text for cue in SINGLE_FOCUS_CUES)
    has_project = any(cue in text for cue in PROJECT_CUES)
    evidence = set(record.get("multi_unit_evidence") or [])
    has_numeric_evidence = bool(evidence & NUMERIC_EVIDENCE)

    if has_inventory and (has_single_focus or has_project):
        return "mixed_context_review"
    if has_project:
        return "project_ad_review"
    if has_inventory:
        return "inventory_review"
    if has_single_focus:
        return "single_focus_review"
    if has_numeric_evidence:
        return "numeric_context_review"
    return "other_uncertain_review"


def _stable_city_queues(
    rows: list[dict[str, Any]], seed: int
) -> deque[dict[str, Any]]:
    by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_city[str(row.get("province_city") or "UNKNOWN")].append(row)
    city_queues: dict[str, deque[dict[str, Any]]] = {}
    for city, city_rows in by_city.items():
        city_queues[city] = deque(
            sorted(
                city_rows,
                key=lambda row: hashlib.sha256(
                    f"{seed}:{row['listing_id']}".encode()
                ).hexdigest(),
            )
        )
    ordered: deque[dict[str, Any]] = deque()
    while any(city_queues.values()):
        for city in sorted(city_queues):
            if city_queues[city]:
                ordered.append(city_queues[city].popleft())
    return ordered


def select_stratified_sample(
    records: list[dict[str, Any]], *, limit: int = 120, seed: int = 42
) -> list[dict[str, Any]]:
    """Round-robin exact evidence signatures and cities deterministically."""

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        signature = "|".join(sorted(record.get("multi_unit_evidence") or []))
        strata[signature or "<no_evidence>"].append(record)

    queues = {
        signature: _stable_city_queues(rows, seed)
        for signature, rows in strata.items()
    }
    stratum_order = deque(
        sorted(strata, key=lambda key: (-len(strata[key]), key))
    )
    selected: list[dict[str, Any]] = []
    while stratum_order and len(selected) < limit:
        signature = stratum_order.popleft()
        city_queue = queues[signature]
        if city_queue:
            selected.append(city_queue.popleft())
        if city_queue:
            stratum_order.append(signature)
    return selected


def build_review_package(
    quality_records: list[dict[str, Any]],
    raw_records: list[dict[str, Any]],
    *,
    limit: int = 120,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_by_id = {str(row["listing_id"]): row for row in raw_records}
    uncertain = [
        row for row in quality_records if row.get("listing_semantics") == "uncertain"
    ]
    missing_raw_ids = [
        str(row["listing_id"])
        for row in uncertain
        if str(row["listing_id"]) not in raw_by_id
    ]
    if missing_raw_ids:
        raise ValueError(
            f"uncertain listings missing raw records: {missing_raw_ids[:5]}"
        )

    cue_counts: Counter[str] = Counter()
    signatures: Counter[str] = Counter()
    priority_counts: Counter[str] = Counter()
    for quality_row in uncertain:
        raw = raw_by_id[str(quality_row["listing_id"])]
        evidence = set(raw.get("multi_unit_evidence") or [])
        text = _fold(f"{raw.get('title') or ''} {raw.get('description') or ''}")
        has_inventory = any(cue in text for cue in INVENTORY_CUES)
        has_single = any(cue in text for cue in SINGLE_FOCUS_CUES)
        has_project = any(cue in text for cue in PROJECT_CUES)
        if evidence & NUMERIC_EVIDENCE:
            cue_counts["numeric_multiplicity_evidence"] += 1
        if any(item.startswith("explicit:") for item in evidence):
            cue_counts["explicit_inventory_marker_evidence"] += 1
        if has_inventory:
            cue_counts["inventory_words_in_primary_text"] += 1
        if has_single:
            cue_counts["single_focus_words_in_primary_text"] += 1
        if has_project:
            cue_counts["project_or_launch_words_in_primary_text"] += 1
        if has_inventory and has_single:
            cue_counts["inventory_and_single_focus_overlap"] += 1
        signature = "|".join(sorted(evidence)) or "<no_evidence>"
        signatures[signature] += 1
        priority_counts[review_priority(raw)] += 1

    sample_pool = [
        {
            **raw_by_id[str(quality_row["listing_id"])],
            "listing_semantics": quality_row.get("listing_semantics"),
            "unit_extraction_status": quality_row.get(
                "unit_extraction_status"
            ),
        }
        for quality_row in uncertain
    ]
    quality_by_id = {str(row["listing_id"]): row for row in uncertain}
    sample = select_stratified_sample(sample_pool, limit=limit, seed=seed)
    output_rows: list[dict[str, Any]] = []
    sample_strata: Counter[str] = Counter()
    sample_cities: Counter[str] = Counter()
    for raw in sample:
        quality_row = quality_by_id[str(raw["listing_id"])]
        evidence = sorted(raw.get("multi_unit_evidence") or [])
        signature = "|".join(evidence) or "<no_evidence>"
        sample_strata[signature] += 1
        city = str(raw.get("province_city") or "UNKNOWN")
        sample_cities[city] += 1
        output_rows.append(
            {
                "listing_id": str(raw["listing_id"]),
                "url": raw.get("url"),
                "province_city": city,
                "previous_listing_semantics": quality_row.get("listing_semantics"),
                "previous_unit_extraction_status": quality_row.get(
                    "unit_extraction_status"
                ),
                "multi_unit_evidence": "|".join(evidence),
                "review_priority_only_not_label": review_priority(raw),
                "price_text": raw.get("price_text"),
                "area_m2": raw.get("area_m2"),
                "bedrooms": raw.get("bedrooms"),
                "bathrooms": raw.get("bathrooms"),
                "manual_listing_kind": "",
                "manual_unit_count": "",
                "manual_tuple_status": "",
                "manual_confidence": "",
                "manual_notes": "",
            }
        )

    report = {
        "source_snapshot": "snapshot-cfe61c7dad6e",
        "source_quality_record_count": len(quality_records),
        "uncertain_record_count": len(uncertain),
        "sample_count": len(output_rows),
        "sample_seed": seed,
        "sample_selection": "round-robin by evidence signature, then city",
        "candidate_cue_counts_not_labels": dict(sorted(cue_counts.items())),
        "review_priority_counts_not_labels": dict(sorted(priority_counts.items())),
        "evidence_signature_count": len(signatures),
        "evidence_signature_counts": dict(
            sorted(signatures.items(), key=lambda item: (-item[1], item[0]))
        ),
        "sample_city_counts": dict(sorted(sample_cities.items())),
        "sample_signature_counts": dict(
            sorted(sample_strata.items(), key=lambda item: (-item[1], item[0]))
        ),
        "manual_labels_prepopulated": False,
        "source_semantics_modified": False,
        "network_requests": 0,
        "privacy_note": (
            "No title, description, seller, agent, phone, or email is copied "
            "into the review table."
        ),
    }
    return output_rows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if args.output_csv.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite an existing review artifact")

    quality_payload = json.loads(
        (args.snapshot_dir / "quality_listing.json").read_text(encoding="utf-8")
    )
    raw_payload = json.loads(
        (args.snapshot_dir / "raw.json").read_text(encoding="utf-8")
    )
    rows, report = build_review_package(
        quality_payload["records"], raw_payload["records"],
        limit=args.limit,
        seed=args.seed,
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        with args.output_report.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
    except Exception:
        args.output_csv.unlink(missing_ok=True)
        raise
    print(
        json.dumps(
            {
                "sample_count": report["sample_count"],
                "quality_record_count": report["source_quality_record_count"],
                "uncertain_record_count": report["uncertain_record_count"],
                "output_csv": str(args.output_csv),
                "output_report": str(args.output_report),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
