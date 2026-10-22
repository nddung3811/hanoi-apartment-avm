"""Build one auditable classification record for every listing in the 2,302 queue."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE_SNAPSHOT = (
    ROOT / "data/quality/national_quality/snapshot-6128cb9c61d0"
)
DEFAULT_V17_SNAPSHOT = ROOT / "data/quality/national_quality/snapshot-fb6ac666b8ad"
DEFAULT_V18_SNAPSHOT = ROOT / "data/quality/national_quality/snapshot-89d360b56310"
DEFAULT_LLM_REVIEW = (
    ROOT / "data/quality/batdongsan_listing_semantics_llm_review_20260930.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "data/quality/batdongsan_listing_semantics_classification_2302_20260930_v2.json"
)
SCHEMA_VERSION = "batdongsan-listing-semantics-classification-v2"


def _records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Expected records list: {path}")
    return records


def _by_listing_id(
    records: list[dict[str, Any]], *, source: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in records:
        listing_id = str(row["listing_id"])
        if listing_id in result:
            raise ValueError(f"Duplicate listing_id in {source}: {listing_id}")
        result[listing_id] = row
    return result


def build_classification(
    queue_observations: list[dict[str, Any]],
    queue_listings: list[dict[str, Any]],
    v17_listings: list[dict[str, Any]],
    v18_listings: list[dict[str, Any]],
    llm_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge deterministic decisions and LLM review without changing train gates."""

    queue_ids = {
        str(row["listing_id"])
        for row in queue_observations
        if row.get("eligibility_reason") == "listing_semantics_quarantined"
    }
    if len(queue_ids) != 2302:
        raise ValueError(f"Expected 2,302 queue IDs, found {len(queue_ids)}")

    queue_by_id = _by_listing_id(queue_listings, source="queue listing snapshot")
    v17_by_id = _by_listing_id(v17_listings, source="v17 listing snapshot")
    v18_by_id = _by_listing_id(v18_listings, source="v18 listing snapshot")
    llm_by_id = _by_listing_id(llm_records, source="LLM review")
    missing_snapshot_ids = queue_ids - (
        queue_by_id.keys() & v17_by_id.keys() & v18_by_id.keys()
    )
    if missing_snapshot_ids:
        raise ValueError(
            "Queue IDs missing from listing snapshots: "
            f"{sorted(missing_snapshot_ids)[:5]}"
        )

    v17_resolved = {
        listing_id
        for listing_id in queue_ids
        if v17_by_id[listing_id].get("listing_semantics") == "single_unit"
    }
    expected_llm_ids = queue_ids - v17_resolved
    if set(llm_by_id) != expected_llm_ids:
        missing = sorted(expected_llm_ids - llm_by_id.keys())[:5]
        extra = sorted(llm_by_id.keys() - expected_llm_ids)[:5]
        raise ValueError(f"LLM review ID mismatch; missing={missing}, extra={extra}")

    label_map = {
        "single_unit": "single_unit",
        "multi_unit": "multi_unit",
        "inventory_catalog": "inventory_catalog",
        "unresolved": "insufficient_evidence",
    }
    rows: list[dict[str, Any]] = []
    for listing_id in sorted(queue_ids, key=int):
        initial = queue_by_id[listing_id]
        v18 = v18_by_id[listing_id]
        llm = llm_by_id.get(listing_id)
        if listing_id in v17_resolved:
            final_classification = "single_unit"
            source = "deterministic_rule_v17"
            confidence = "rule_confirmed"
            evidence_codes = []
            root_cause = None
            disposition = "create_single_observation"
        elif v18.get("listing_semantics") == "single_unit":
            final_classification = "single_unit"
            source = "deterministic_rule_v18"
            confidence = "rule_confirmed"
            evidence_codes = list(llm.get("evidence_codes") or [])
            root_cause = llm.get("root_cause")
            disposition = "create_single_observation"
        else:
            if llm is None or llm.get("label") not in label_map:
                raise ValueError(f"Missing or invalid LLM label for {listing_id}")
            final_classification = label_map[str(llm["label"])]
            source = "llm_review"
            confidence = str(llm["confidence"])
            evidence_codes = list(llm.get("evidence_codes") or [])
            root_cause = llm.get("root_cause")
            disposition = {
                "single_unit": "create_single_observation",
                "multi_unit": "split_into_unit_observations",
                "inventory_catalog": "split_into_unit_observations",
                "insufficient_evidence": "manual_review_required",
            }[final_classification]

        rows.append(
            {
                "listing_id": listing_id,
                "final_classification": final_classification,
                "classification_source": source,
                "classification_confidence": confidence,
                "pipeline_disposition": disposition,
                "root_cause": root_cause,
                "evidence_codes": evidence_codes,
                "initial_parser_evidence": sorted(
                    initial.get("multi_unit_evidence") or []
                ),
                "v18_listing_semantics": v18.get("listing_semantics"),
                "v18_semantic_rule": v18.get("semantic_rule"),
            }
        )

    return rows, classification_report(rows)


def classification_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize semantic routing separately from downstream field quality."""

    class_counts = Counter(row["final_classification"] for row in rows)
    source_counts = Counter(row["classification_source"] for row in rows)
    disposition_counts = Counter(row["pipeline_disposition"] for row in rows)
    return {
        "queue_size": len(rows),
        "classified_records": len(rows),
        "classification_coverage": 1.0,
        "classification_counts": dict(sorted(class_counts.items())),
        "classification_source_counts": dict(sorted(source_counts.items())),
        "pipeline_disposition_counts": dict(sorted(disposition_counts.items())),
        "single_observation_inputs": disposition_counts["create_single_observation"],
        "split_listing_inputs": disposition_counts["split_into_unit_observations"],
        "manual_review_required": disposition_counts["manual_review_required"],
        "notes": [
            "Classification coverage and AVM eligibility are separate measures.",
            "Single-unit classification creates an observation even when fields "
            "are missing; field quality is evaluated downstream.",
            "Multi-unit and inventory listings create only explicitly bound unit "
            "tuples; unbound units remain attached to the source listing.",
            "Insufficient-evidence is an explicit final review class, not a "
            "missing classification record.",
        ],
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-snapshot", type=Path, default=DEFAULT_QUEUE_SNAPSHOT)
    parser.add_argument("--v17-snapshot", type=Path, default=DEFAULT_V17_SNAPSHOT)
    parser.add_argument("--v18-snapshot", type=Path, default=DEFAULT_V18_SNAPSHOT)
    parser.add_argument("--llm-review", type=Path, default=DEFAULT_LLM_REVIEW)
    parser.add_argument(
        "--adjudication",
        type=Path,
        action="append",
        default=[],
        help="Additional review file used to resolve insufficient-evidence rows.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {args.output}")

    input_paths = {
        "queue_observations": args.queue_snapshot / "quality_observation.json",
        "queue_listings": args.queue_snapshot / "quality_listing.json",
        "v17_listings": args.v17_snapshot / "quality_listing.json",
        "v18_listings": args.v18_snapshot / "quality_listing.json",
        "llm_review": args.llm_review,
    }
    llm_payload = json.loads(args.llm_review.read_text(encoding="utf-8"))
    rows, report = build_classification(
        _records(input_paths["queue_observations"]),
        _records(input_paths["queue_listings"]),
        _records(input_paths["v17_listings"]),
        _records(input_paths["v18_listings"]),
        llm_payload["records"],
    )
    row_by_id = {row["listing_id"]: row for row in rows}
    adjudication_paths: dict[str, Path] = {}
    seen_adjudication_ids: set[str] = set()
    for index, path in enumerate(args.adjudication, start=1):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError(f"Adjudication has no records: {path}")
        adjudication_paths[f"adjudication_{index}"] = path
        for decision in records:
            listing_id = str(decision.get("listing_id") or "")
            label = decision.get("label")
            if listing_id in seen_adjudication_ids:
                raise ValueError(f"Duplicate adjudication ID: {listing_id}")
            if listing_id not in row_by_id:
                raise ValueError(f"Unknown adjudication ID: {listing_id}")
            if row_by_id[listing_id]["final_classification"] != "insufficient_evidence":
                raise ValueError(f"Adjudication ID was not insufficient: {listing_id}")
            if label not in {
                "single_unit",
                "multi_unit",
                "inventory_catalog",
                "insufficient_evidence",
            }:
                raise ValueError(
                    f"Invalid adjudication label for {listing_id}: {label}"
                )
            seen_adjudication_ids.add(listing_id)
            row = row_by_id[listing_id]
            row["final_classification"] = label
            row["classification_source"] = "llm_adjudication"
            row["classification_confidence"] = decision.get("confidence")
            row["evidence_codes"] = list(decision.get("evidence_codes") or [])
            row["pipeline_disposition"] = (
                "create_single_observation"
                if label == "single_unit"
                else "split_into_unit_observations"
                if label in {"multi_unit", "inventory_catalog"}
                else "manual_review_required"
            )
    report = classification_report(rows)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_paths": {
            **{key: str(path) for key, path in input_paths.items()},
            **{key: str(path) for key, path in adjudication_paths.items()},
        },
        "source_sha256": {
            **{key: _sha256(path) for key, path in input_paths.items()},
            **{key: _sha256(path) for key, path in adjudication_paths.items()},
        },
        "report": report,
        "records": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), **report}, ensure_ascii=True))


if __name__ == "__main__":
    main()
