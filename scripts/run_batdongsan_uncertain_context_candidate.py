"""Apply experimental context rules to uncertain Batdongsan rows offline.

This script writes candidate labels to a new sidecar only. It does not mutate
the production parser, quality snapshot, canonical dataset, or AVM eligibility.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT = ROOT / "data/quality/national_quality/snapshot-cfe61c7dad6e"
DEFAULT_REVIEW = (
    ROOT / "data/quality/batdongsan_uncertain_context_assistant_review_120_v3.csv"
)
DEFAULT_OUTPUT_CSV = (
    ROOT / "data/quality/batdongsan_uncertain_context_candidate_3027_v4.csv"
)
DEFAULT_OUTPUT_REPORT = (
    ROOT / "data/quality/batdongsan_uncertain_context_candidate_3027_v4_report.json"
)
DEFAULT_COMPARE_CSV = (
    ROOT / "data/quality/batdongsan_uncertain_context_candidate_3027_v3.csv"
)
DEFAULT_REVIEW_QUEUE_CSV = (
    ROOT
    / "data/quality/batdongsan_uncertain_context_candidate_3027_v4_review_queue.csv"
)

sys.path.insert(0, str(ROOT / "src"))

from avm.parsing.batdongsan_context_candidate import (  # noqa: E402
    AREA_ABSOLUTE_TOLERANCE_M2,
    AREA_RELATIVE_TOLERANCE,
    CANDIDATE_VERSION,
    PRICE_RELATIVE_TOLERANCE,
    classify_context_candidate,
)


def _read_json_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or any(
        not isinstance(row, dict) for row in records
    ):
        raise ValueError(f"invalid records payload: {path}")
    return records


def _read_review(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_candidate_rows(
    quality_records: list[dict[str, Any]],
    raw_records: list[dict[str, Any]],
    review_records: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build candidate sidecar rows and descriptive comparison metrics."""

    quality_by_id: dict[str, dict[str, Any]] = {}
    for row in quality_records:
        listing_id = str(row.get("listing_id", ""))
        if not listing_id or listing_id in quality_by_id:
            raise ValueError("quality snapshot has missing or duplicate listing IDs")
        quality_by_id[listing_id] = row

    raw_by_id: dict[str, dict[str, Any]] = {}
    for row in raw_records:
        listing_id = str(row.get("listing_id", ""))
        if not listing_id or listing_id in raw_by_id:
            raise ValueError("raw snapshot has missing or duplicate listing IDs")
        raw_by_id[listing_id] = row

    uncertain = [
        row for row in quality_records if row.get("listing_semantics") == "uncertain"
    ]
    uncertain_ids = {str(row["listing_id"]) for row in uncertain}
    missing_raw = sorted(uncertain_ids - raw_by_id.keys())
    if missing_raw:
        raise ValueError(f"uncertain rows missing raw records: {missing_raw[:5]}")

    review_by_id: dict[str, dict[str, str]] = {}
    for row in review_records:
        listing_id = str(row.get("listing_id", ""))
        if not listing_id or listing_id in review_by_id:
            raise ValueError("review sidecar has missing or duplicate listing IDs")
        review_by_id[listing_id] = row
    review_outside_population = sorted(review_by_id.keys() - uncertain_ids)

    output_rows: list[dict[str, Any]] = []
    candidate_counts: Counter[str] = Counter()
    candidate_by_review: dict[str, Counter[str]] = defaultdict(Counter)
    original_evidence_counts: Counter[str] = Counter()
    suppressed_evidence_counts: Counter[str] = Counter()
    city_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for quality in uncertain:
        listing_id = str(quality["listing_id"])
        raw = raw_by_id[listing_id]
        candidate = classify_context_candidate(raw)
        label = str(candidate["candidate_semantics"])
        candidate_counts[label] += 1
        city = str(raw.get("province_city") or raw.get("city") or "unknown")
        city_counts[city][label] += 1
        for evidence in raw.get("multi_unit_evidence") or []:
            original_evidence_counts[str(evidence)] += 1
        for evidence in candidate.get("suppressed_parser_evidence") or []:
            suppressed_evidence_counts[str(evidence)] += 1

        review = review_by_id.get(listing_id)
        review_label = review.get("assistant_review_class") if review else None
        if review_label:
            candidate_by_review[review_label][label] += 1

        output_rows.append(
            {
                "listing_id": listing_id,
                "city": city,
                "previous_listing_semantics": quality.get("listing_semantics"),
                "previous_unit_extraction_status": quality.get(
                    "unit_extraction_status"
                ),
                "previous_avm_eligibility": quality.get("avm_eligibility"),
                "previous_multi_unit_listing": raw.get("multi_unit_listing"),
                "previous_multi_unit_evidence": "|".join(
                    sorted(str(value) for value in raw.get("multi_unit_evidence") or [])
                ),
                "candidate_semantics": label,
                "candidate_reason_codes": "|".join(
                    sorted(str(value) for value in candidate.get("reason_codes") or [])
                ),
                "suppressed_parser_evidence": "|".join(
                    sorted(
                        str(value)
                        for value in candidate.get("suppressed_parser_evidence") or []
                    )
                ),
                "candidate_unit_tuples": json.dumps(
                    candidate.get("unit_tuples", []), ensure_ascii=True, sort_keys=True
                ),
                "candidate_evidence_counts": json.dumps(
                    candidate.get("evidence_counts", {}),
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                "assistant_review_class_descriptive_only": review_label or "",
                "assistant_review_confidence_descriptive_only": (
                    review.get("confidence", "") if review else ""
                ),
                "production_semantics_modified": False,
            }
        )

    # IDs outside the uncertain population are excluded from this experiment.
    reviewed_in_population = review_by_id.keys() & uncertain_ids
    unreviewed_ids = uncertain_ids - review_by_id.keys()
    report = {
        "schema_version": CANDIDATE_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_snapshot": "snapshot-cfe61c7dad6e",
        "network_requests": 0,
        "source_quality_rows": len(quality_records),
        "source_raw_rows": len(raw_records),
        "uncertain_population_denominator": len(uncertain),
        "uncertain_ids_unique": len(uncertain_ids),
        "raw_join_missing_ids": len(missing_raw),
        "candidate_row_count": len(output_rows),
        "candidate_rule_configuration": {
            "area_compatibility": {
                "absolute_tolerance_m2": AREA_ABSOLUTE_TOLERANCE_M2,
                "relative_tolerance": AREA_RELATIVE_TOLERANCE,
                "merge_requires_both_tolerances": True,
                "rationale": (
                    "Conservative rounding compatibility: small absolute and "
                    "relative difference; area ranges and gross/net basis pairs "
                    "are handled separately."
                ),
            },
            "price_compatibility": {
                "relative_tolerance": PRICE_RELATIVE_TOLERANCE,
                "rationale": (
                    "Only near-identical representations are grouped; this is "
                    "not used to infer a new target price."
                ),
            },
            "non_positive_text_prices": "ignored_as_invalid_numeric_evidence",
            "context_classification_v4": {
                "payment_schedule_finance_discount_and_rental_amounts": (
                    "excluded_from_independent_sale-price counts when locally labeled"
                ),
                "price_and_area_ranges": "range endpoints are not independent units",
                "unit_specific_identifier": (
                    "one explicit unit code plus a single coherent structured "
                    "price-area pair can support a focal-unit candidate despite "
                    "surrounding project copy"
                ),
                "project_ad_precedence": (
                    "broad project/launch copy without specific unit evidence "
                    "is a project ad"
                ),
                "multi_unit_candidate": (
                    "requires at least two distinct locally linked "
                    "area-layout-total-price tuples plus inventory wording; "
                    "no tuples are emitted"
                ),
            },
            "unit_tuple_generation": "disabled",
        },
        "candidate_semantics_counts": dict(sorted(candidate_counts.items())),
        "candidate_semantics_rates": {
            key: value / len(output_rows) if output_rows else None
            for key, value in sorted(candidate_counts.items())
        },
        "candidate_by_city": {
            city: dict(sorted(counts.items()))
            for city, counts in sorted(city_counts.items())
        },
        "parser_evidence_occurrences_before_context_rules": dict(
            sorted(original_evidence_counts.items())
        ),
        "parser_evidence_suppressed_by_context_rules": dict(
            sorted(suppressed_evidence_counts.items())
        ),
        "assistant_review_holdout": {
            "input_rows": len(review_records),
            "unique_ids": len(review_by_id),
            "ids_in_uncertain_population": len(reviewed_in_population),
            "ids_outside_uncertain_population": len(review_outside_population),
            "unreviewed_uncertain_ids": len(unreviewed_ids),
            "candidate_by_assistant_review_class_descriptive_only": {
                review_label: dict(sorted(candidates.items()))
                for review_label, candidates in sorted(candidate_by_review.items())
            },
            "warning": (
                "The v3 labels are preliminary assistant judgments from a stratified "
                "review set, not human gold labels or a probability sample. Counts "
                "are descriptive only; do not call them accuracy or extrapolate to "
                "the population."
            ),
        },
        "tuple_generation": {
            "unit_tuples_emitted": sum(
                len(json.loads(row["candidate_unit_tuples"])) for row in output_rows
            ),
            "policy": "No unit tuple is synthesized in this candidate experiment.",
        },
        "semantics_and_artifacts": {
            "production_parser_modified": False,
            "canonical_dataset_modified": False,
            "source_quality_snapshot_modified": False,
            "eligibility_modified": False,
            "raw_payload_modified": False,
        },
        "limitations": [
            "Candidate semantics are experimental suggestions, not production labels.",
            (
                "A likely single-unit candidate does not certify target-price or "
                "area quality."
            ),
            (
                "Multi-unit tuple extraction is out of scope; no combinations "
                "are inferred."
            ),
            "Assistant review cross-tabs are descriptive, not accuracy estimates.",
        ],
    }
    return output_rows, report


def build_transition_review_queue(
    previous_rows: list[dict[str, str]],
    current_rows: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Return an ID-only review queue for rows whose candidate class changed."""
    previous_by_id: dict[str, dict[str, str]] = {}
    for row in previous_rows:
        listing_id = str(row.get("listing_id", ""))
        if not listing_id or listing_id in previous_by_id:
            raise ValueError("comparison CSV has missing or duplicate listing IDs")
        previous_by_id[listing_id] = row

    current_by_id: dict[str, dict[str, Any]] = {}
    for row in current_rows:
        listing_id = str(row.get("listing_id", ""))
        if not listing_id or listing_id in current_by_id:
            raise ValueError("current rows have missing or duplicate listing IDs")
        current_by_id[listing_id] = row

    if previous_by_id.keys() != current_by_id.keys():
        raise ValueError("v3 and current candidate ID populations differ")

    queue: list[dict[str, str]] = []
    for listing_id in sorted(current_by_id):
        previous = previous_by_id[listing_id]
        current = current_by_id[listing_id]
        candidate_v3 = str(previous.get("candidate_semantics", ""))
        candidate_v4 = str(current.get("candidate_semantics", ""))
        if candidate_v3 == candidate_v4:
            continue
        queue.append(
            {
                "listing_id": listing_id,
                "city": str(current.get("city", "unknown")),
                "candidate_v3": candidate_v3,
                "candidate_v4": candidate_v4,
                "candidate_reason_codes_v4": str(
                    current.get("candidate_reason_codes", "")
                ),
            }
        )
    return queue


def build_candidate_comparison(
    previous_rows: list[dict[str, str]], current_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build a descriptive, same-ID v3-to-v4 candidate transition table."""
    queue = build_transition_review_queue(previous_rows, current_rows)
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    for row in queue:
        transitions[row["candidate_v3"]][row["candidate_v4"]] += 1
    previous_counts = Counter(
        str(row.get("candidate_semantics", "")) for row in previous_rows
    )
    current_counts = Counter(
        str(row.get("candidate_semantics", "")) for row in current_rows
    )
    return {
        "previous_version": "batdongsan-context-candidate-v0.3.0",
        "current_version": CANDIDATE_VERSION,
        "previous_rows": len(previous_rows),
        "current_rows": len(current_rows),
        "same_listing_id_population": True,
        "changed_rows": len(queue),
        "previous_counts": dict(sorted(previous_counts.items())),
        "current_counts": dict(sorted(current_counts.items())),
        "transition_counts": {
            old: dict(sorted(new.items()))
            for old, new in sorted(transitions.items())
        },
        "interpretation": (
            "Rule-development comparison only; labels are candidates, not ground truth."
        ),
    }


def write_outputs(
    rows: list[dict[str, Any]],
    report: dict[str, Any],
    output_csv: Path,
    output_report: Path,
    *,
    review_queue_rows: list[dict[str, Any]] | None = None,
    review_queue_path: Path | None = None,
) -> None:
    destinations = [output_csv, output_report]
    if (review_queue_rows is None) != (review_queue_path is None):
        raise ValueError("review queue rows and path must be provided together")
    if review_queue_path is not None:
        destinations.append(review_queue_path)
    resolved = [path.resolve() for path in destinations]
    if len(set(resolved)) != len(resolved):
        raise ValueError("output paths must differ")
    if any(path.exists() for path in destinations):
        raise FileExistsError("refusing to overwrite existing candidate artifacts")
    if not rows:
        raise ValueError("candidate row set is empty")

    from io import StringIO

    csv_buffer = StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    report_text = (
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )

    # Prepare every output before publishing any final path.
    contents: list[tuple[Path, str]] = [
        (output_csv, csv_buffer.getvalue()),
        (output_report, report_text),
    ]
    if review_queue_path is not None and review_queue_rows is not None:
        queue_buffer = StringIO(newline="")
        queue_fields = (
            list(review_queue_rows[0])
            if review_queue_rows
            else [
                "listing_id",
                "city",
                "candidate_v3",
                "candidate_v4",
                "candidate_reason_codes_v4",
            ]
        )
        queue_writer = csv.DictWriter(queue_buffer, fieldnames=queue_fields)
        queue_writer.writeheader()
        queue_writer.writerows(review_queue_rows)
        contents.append((review_queue_path, queue_buffer.getvalue()))

    staged: list[tuple[Path, Path]] = []
    try:
        for destination, content in contents:
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temp_name = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                suffix=".partial",
                dir=destination.parent,
            )
            temp_path = Path(temp_name)
            encoding = "utf-8-sig" if destination.suffix == ".csv" else "utf-8"
            with os.fdopen(
                descriptor, "w", encoding=encoding, newline=""
            ) as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            staged.append((temp_path, destination))
        for temporary, destination in staged:
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite: {destination}")
            temporary.rename(destination)
    except Exception:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        # A first final file may already have been published if the second
        # rename fails; preserve it as evidence instead of deleting it.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_OUTPUT_REPORT)
    parser.add_argument("--compare-csv", type=Path, default=DEFAULT_COMPARE_CSV)
    parser.add_argument(
        "--review-queue-csv", type=Path, default=DEFAULT_REVIEW_QUEUE_CSV
    )
    args = parser.parse_args()

    quality = _read_json_records(args.snapshot_dir / "quality_listing.json")
    raw = _read_json_records(args.snapshot_dir / "raw.json")
    review = _read_review(args.review_csv)
    rows, report = build_candidate_rows(quality, raw, review)
    prior_rows = _read_review(args.compare_csv)
    review_queue_rows = build_transition_review_queue(prior_rows, rows)
    report["comparison_v3"] = build_candidate_comparison(prior_rows, rows)
    report["review_queue"] = {
        "changed_candidate_rows": len(review_queue_rows),
        "path": str(args.review_queue_csv),
        "fields": [
            "listing_id",
            "city",
            "candidate_v3",
            "candidate_v4",
            "candidate_reason_codes_v4",
        ],
        "contains_title_description_url_or_contact": False,
    }
    write_outputs(
        rows,
        report,
        args.output_csv,
        args.output_report,
        review_queue_rows=review_queue_rows,
        review_queue_path=args.review_queue_csv,
    )
    print(
        json.dumps(
            {
                "candidate_rows": len(rows),
                "candidate_counts": report["candidate_semantics_counts"],
                "output_csv": str(args.output_csv),
                "output_report": str(args.output_report),
                "network_requests": 0,
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
