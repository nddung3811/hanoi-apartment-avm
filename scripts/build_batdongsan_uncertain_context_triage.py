"""Build a non-destructive context-triage holdout for uncertain listings.

This is a review-queue experiment only. It does not assign listing semantics,
change AVM eligibility, or alter parser/canonical artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_batdongsan_uncertain_review_sample import (  # noqa: E402
    select_stratified_sample,
)

DEFAULT_SNAPSHOT = ROOT / "data/quality/national_quality/snapshot-cfe61c7dad6e"
DEFAULT_PREVIOUS_REVIEW = (
    ROOT / "data/quality/batdongsan_uncertain_review_sample_120.csv"
)
DEFAULT_ANNOTATIONS = (
    ROOT / "data/quality/batdongsan_uncertain_review_annotations_120.csv"
)
DEFAULT_OUTPUT_CSV = (
    ROOT / "data/quality/batdongsan_uncertain_context_holdout_120_v3.csv"
)
DEFAULT_OUTPUT_REPORT = (
    ROOT / "data/quality/batdongsan_uncertain_context_holdout_120_v3_report.json"
)
TRIAGE_VERSION = "batdongsan-uncertain-context-triage-v3"

INVENTORY_CUES = (
    "quy can",
    "bang hang",
    "danh sach can",
    "nhieu can",
    "cac can",
    "gio hang",
    "so luong can",
    "ngoai ra con",
)
PROJECT_CUES = (
    "mo ban",
    "ra mat",
    "tong so can",
    "quy mo du an",
    "du an sap",
    "booking",
)
SINGLE_FOCUS_CUES = (
    "ma can",
    "can nay",
    "thong tin can ho",
    "chinh chu",
    "chu nha ban",
    "ban lai can",
    "can dang o",
    "can chuyen nhuong",
)
AREA_CONTEXT_CUES = (
    "tim tuong",
    "thong thuy",
    "gross",
    "net area",
)
PRICE_CONTEXT_CUES = (
    "trieu/m2",
    "trieu/m²",
    "thanh toan",
    "tra truoc",
    "chiet khau",
    "vay ngan hang",
    "gia thi truong",
    "giam tu",
    "gia tu",
    "gia tham khao",
)
LAYOUT_CONTEXT_CUES = (
    "cai tao thanh",
    "co the lam thanh",
    "co the chuyen thanh",
    "chuyen doi thanh",
)
OUT_OF_SCOPE_CUES = (
    "shophouse",
    "van phong",
    "mat bang kinh doanh",
    "san thuong mai",
)


def _fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def context_triage(record: dict[str, Any]) -> dict[str, Any]:
    """Return review bucket/reasons, deliberately not a semantic prediction."""

    title = str(record.get("title") or "")
    description = str(record.get("description") or "")
    folded_title = _fold(title)
    folded_text = _fold(f"{title} {description}")
    evidence = set(record.get("multi_unit_evidence") or [])

    inventory = [cue for cue in INVENTORY_CUES if cue in folded_text]
    project = [cue for cue in PROJECT_CUES if cue in folded_text]
    single_focus = [cue for cue in SINGLE_FOCUS_CUES if cue in folded_text]
    area_context = [cue for cue in AREA_CONTEXT_CUES if cue in folded_text]
    price_context = [cue for cue in PRICE_CONTEXT_CUES if cue in folded_text]
    layout_context = [cue for cue in LAYOUT_CONTEXT_CUES if cue in folded_text]
    # Description text commonly mentions rental yields or nearby commercial
    # amenities. Treat scope language as a review cue only when it is in title.
    out_of_scope = [cue for cue in OUT_OF_SCOPE_CUES if cue in folded_title]

    # A title naming a concrete apartment configuration is a review signal,
    # not proof that the ad refers to a single unit.
    focal_title = re.search(
        r"\bcan\s+(?:studio|[1-9]\s*(?:pn|phong ngu))\b", folded_title
    )
    if not single_focus and focal_title:
        single_focus.append("title_focal_apartment_configuration")

    numeric_context = bool(area_context or price_context or layout_context)
    multi_evidence = sorted(
        item
        for item in evidence
        if item in {
            "multiple_distinct_areas",
            "multiple_distinct_prices",
            "multiple_bedroom_configurations",
        }
    )
    reasons: list[str] = []
    reasons.extend(f"inventory:{cue.replace(' ', '_')}" for cue in inventory)
    reasons.extend(f"project:{cue.replace(' ', '_')}" for cue in project)
    reasons.extend(f"single_focus:{cue.replace(' ', '_')}" for cue in single_focus)
    reasons.extend(f"area_context:{cue.replace(' ', '_')}" for cue in area_context)
    reasons.extend(f"price_context:{cue.replace(' ', '_')}" for cue in price_context)
    reasons.extend(f"layout_context:{cue.replace(' ', '_')}" for cue in layout_context)
    reasons.extend(f"out_of_scope:{cue.replace(' ', '_')}" for cue in out_of_scope)
    reasons.extend(f"parser_evidence:{item}" for item in multi_evidence)

    if out_of_scope:
        bucket = "scope_review"
    elif inventory and single_focus:
        bucket = "conflicting_inventory_and_focal_signals"
    elif inventory and project:
        bucket = "project_inventory_review"
    elif inventory:
        bucket = "inventory_context_review"
    elif project and not single_focus:
        bucket = "project_marketing_review"
    elif single_focus and numeric_context:
        bucket = "focal_listing_with_contextual_numbers"
    elif single_focus:
        bucket = "focal_listing_review"
    elif numeric_context or multi_evidence:
        bucket = "numeric_context_review"
    else:
        bucket = "unresolved_context_review"

    return {
        "review_bucket_only_not_label": bucket,
        "review_reason_codes": sorted(set(reasons)) or ["no_specific_context_cue"],
        "parser_numeric_evidence": multi_evidence,
        "source_semantics_modified": False,
    }


def _read_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_package(
    quality_records: list[dict[str, Any]],
    raw_records: list[dict[str, Any]],
    *,
    previously_reviewed_ids: set[str],
    annotations: list[dict[str, str]],
    limit: int = 120,
    seed: int = 43,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_by_id = {str(row["listing_id"]): row for row in raw_records}
    uncertain = [
        row for row in quality_records if row.get("listing_semantics") == "uncertain"
    ]
    missing = [
        str(row["listing_id"])
        for row in uncertain
        if str(row["listing_id"]) not in raw_by_id
    ]
    if missing:
        raise ValueError(f"uncertain IDs missing raw records: {missing[:5]}")

    holdout_pool: list[dict[str, Any]] = []
    all_buckets: Counter[str] = Counter()
    for quality_row in uncertain:
        raw = raw_by_id[str(quality_row["listing_id"])]
        triage = context_triage(raw)
        all_buckets[triage["review_bucket_only_not_label"]] += 1
        if str(quality_row["listing_id"]) in previously_reviewed_ids:
            continue
        holdout_pool.append(
            {
                **raw,
                "province_city": raw.get("province_city") or raw.get("city"),
                "listing_semantics": quality_row.get("listing_semantics"),
                "unit_extraction_status": quality_row.get("unit_extraction_status"),
                "_triage": triage,
            }
        )

    selected = select_stratified_sample(holdout_pool, limit=limit, seed=seed)
    rows: list[dict[str, Any]] = []
    holdout_buckets: Counter[str] = Counter()
    for raw in selected:
        triage = raw["_triage"]
        bucket = triage["review_bucket_only_not_label"]
        holdout_buckets[bucket] += 1
        rows.append(
            {
                "listing_id": str(raw["listing_id"]),
                "url": raw.get("url"),
                "province_city": raw.get("province_city") or raw.get("city"),
                "previous_listing_semantics": raw.get("listing_semantics"),
                "previous_unit_extraction_status": raw.get("unit_extraction_status"),
                "multi_unit_evidence": "|".join(
                    sorted(raw.get("multi_unit_evidence") or [])
                ),
                "review_bucket_only_not_label": bucket,
                "review_reason_codes": "|".join(triage["review_reason_codes"]),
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

    prior_counts = Counter(row.get("proposed_review_label", "") for row in annotations)
    comparison: dict[str, dict[str, int]] = defaultdict(dict)
    annotations_by_id = {str(row.get("listing_id")): row for row in annotations}
    for row in uncertain:
        listing_id = str(row["listing_id"])
        annotation = annotations_by_id.get(listing_id)
        if not annotation:
            continue
        bucket = context_triage(raw_by_id[listing_id])["review_bucket_only_not_label"]
        label = annotation.get("proposed_review_label") or "unlabeled"
        comparison[bucket][label] = comparison[bucket].get(label, 0) + 1

    report = {
        "schema_version": TRIAGE_VERSION,
        "source_snapshot": "snapshot-cfe61c7dad6e",
        "source_quality_record_count": len(quality_records),
        "uncertain_population": len(uncertain),
        "previously_reviewed_ids_excluded": len(previously_reviewed_ids),
        "holdout_pool_count": len(holdout_pool),
        "holdout_count": len(rows),
        "holdout_seed": seed,
        "sample_selection": (
            "evidence-signature/city stratification, excluding all prior review IDs"
        ),
        "population_review_buckets_not_semantic_labels": dict(
            sorted(all_buckets.items())
        ),
        "holdout_review_buckets_not_semantic_labels": dict(
            sorted(holdout_buckets.items())
        ),
        "prior_annotation_label_counts_descriptive_only": dict(
            sorted(prior_counts.items())
        ),
        "prior_annotation_cross_tab_descriptive_not_accuracy": {
            bucket: dict(sorted(counts.items()))
            for bucket, counts in sorted(comparison.items())
        },
        "annotation_limitations": [
            "Prior annotations are preliminary assistant judgments, not "
            "human gold labels.",
            "The prior sample was stratified; cross-tabs are not accuracy estimates.",
            "The holdout has blank manual labels and needs review before "
            "production changes.",
        ],
        "source_semantics_modified": False,
        "parser_or_canonical_data_modified": False,
        "network_requests": 0,
        "privacy_note": (
            "Artifact contains identifiers, URLs, structured values, and reason "
            "codes; title/description/contact text is omitted."
        ),
    }
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument(
        "--previous-review-csv", type=Path, default=DEFAULT_PREVIOUS_REVIEW
    )
    parser.add_argument("--annotations-csv", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_OUTPUT_REPORT)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if args.output_csv.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite an existing triage artifact")

    quality_payload = json.loads(
        (args.snapshot_dir / "quality_listing.json").read_text(encoding="utf-8")
    )
    raw_payload = json.loads(
        (args.snapshot_dir / "raw.json").read_text(encoding="utf-8")
    )
    previous_rows = _read_csv(args.previous_review_csv)
    annotations = _read_csv(args.annotations_csv)
    previous_ids = {str(row["listing_id"]) for row in previous_rows}
    rows, report = build_package(
        quality_payload["records"],
        raw_payload["records"],
        previously_reviewed_ids=previous_ids,
        annotations=annotations,
        limit=args.limit,
        seed=args.seed,
    )
    if len(rows) != args.limit:
        raise ValueError(f"requested {args.limit} holdout rows, found {len(rows)}")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", encoding="utf-8-sig", newline="") as handle:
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
            {"holdout_count": len(rows), "report": str(args.output_report)},
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
