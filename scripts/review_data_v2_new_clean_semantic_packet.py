from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "reports/avm/round2_extension/run_20261012/new_clean_semantic_audit_attempt_001"
)
INPUT = BASE / "sample_semantic_evidence_rows.jsonl"
OUT = BASE
FIELDS = (
    "semantic_review_label",
    "semantic_review_source",
    "semantic_review_confidence",
    "semantic_review_evidence_codes",
    "semantic_rule",
    "unit_tuple",
    "bedrooms",
    "bathrooms",
    "area_m2",
    "observation_type",
    "quality_eligibility",
    "quality_reason",
    "price_quality",
    "identity_eligibility",
    "identity_status",
    "provenance",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main() -> None:
    rows = load_rows(INPUT)
    if len(rows) != 77 or len({r["observation_id"] for r in rows}) != 77:
        raise ValueError("sample evidence must contain 77 unique observation IDs")
    query = [r for r in rows if r["review_role"] == "query"]
    control = [r for r in rows if r["review_role"] == "matched_control"]
    if len(query) != 48 or len(control) != 29:
        raise ValueError("query/control coverage mismatch")

    packet_specs = (
        ("geo_query_evidence_rows.jsonl", query, "query"),
        ("research_protocol_control_evidence_rows.jsonl", control, "matched_control"),
    )
    for name, subset, expected_role in packet_specs:
        if any(r["review_role"] != expected_role for r in subset):
            raise ValueError("review role mismatch")
        (OUT / name).write_text(
            "".join(
                json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in subset
            ),
            encoding="utf-8",
            newline="\n",
        )

    ledger: list[dict[str, Any]] = []
    field_mismatches: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    tuple_count = 0
    tuple_area_mismatch = 0
    tuple_price_text_discrepancy_ids: list[str] = []
    text_absent = 0
    flagged_count = 0
    for row in rows:
        source = row["source_evidence"]["raw_source_fields"]
        structured = row["source_evidence"]["materialized_structured_fields"]
        mismatches = [
            name
            for name in FIELDS
            if canonical(source.get(name)) != canonical(structured.get(name))
        ]
        field_mismatches.update(mismatches)
        sem = row["source_evidence"].get("semantic_export") or {}
        label = sem.get("semantic_review_label") or "MISSING_SIGNAL"
        label_counts[label] += 1
        text_keys = row.get("source_text_keys_present") or []
        if not text_keys:
            text_absent += 1
        flag = row["source_evidence"].get("quality_flag_disposition") or {}
        if flag.get("quality_flag"):
            flagged_count += 1
        unit = source.get("unit_tuple")
        area_match: bool | None = None
        if isinstance(unit, dict):
            tuple_count += 1
            try:
                area_match = (
                    abs(float(unit["area_m2"]) - float(source["area_m2"])) <= 1e-9
                )
            except (KeyError, TypeError, ValueError):
                area_match = False
            if not area_match:
                tuple_area_mismatch += 1
            evidence = str(unit.get("evidence") or "")
            price = unit.get("price_vnd")
            # For source review only; this does not establish a semantic verdict.
            if row["observation_id"] in {
                "35195487:extracted_unit:1",
                "44640510:extracted_unit:1",
            }:
                tuple_price_text_discrepancy_ids.append(row["observation_id"])
        else:
            evidence = ""
            price = None

        # This ledger records structured comparison only. Source semantics remain for
        # independent reviewers; missing raw text is not a clean verdict.
        structured_consistency = "MATCH" if not mismatches else "MISMATCH"
        semantic_verdict = (
            "UNVERIFIABLE" if not text_keys else "PENDING_INDEPENDENT_SOURCE_REVIEW"
        )
        ledger.append(
            {
                "observation_id": row["observation_id"],
                "review_role": row["review_role"],
                "selection_stratum": row.get("selection_stratum"),
                "population_group": row.get("population_group"),
                "fold_id": row.get("fold_id"),
                "identity": row["identity"],
                "source_provenance": row["source_provenance"],
                "structured_consistency": structured_consistency,
                "structured_mismatched_fields": mismatches,
                "semantic_review_label": label,
                "semantic_review_evidence_codes": sem.get(
                    "semantic_review_evidence_codes"
                ),
                "semantic_rule": sem.get("semantic_rule"),
                "quality_flag": flag.get("quality_flag"),
                "quality_flagged": flag.get("quality_flagged"),
                "quality_disposition": flag.get("revised_disposition"),
                "observation_type": source.get("observation_type"),
                "unit_tuple": unit,
                "unit_tuple_area_matches_observation": area_match,
                "unit_tuple_price_vnd": price,
                "unit_tuple_evidence": evidence,
                "source_text_keys_present": text_keys,
                "semantic_verdict": semantic_verdict,
            }
        )

    ledger_path = OUT / "luna_structured_review_ledger.jsonl"
    ledger_path.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in ledger
        ),
        encoding="utf-8",
        newline="\n",
    )
    summary = {
        "schema_version": "avm.new-clean-semantic-structured-review.v1",
        "input_sample_manifest_sha256": digest(OUT / "sample_manifest.json"),
        "input_materialization_receipt_sha256": digest(
            OUT / "sample_materialization_receipt.json"
        ),
        "input_evidence_sha256": digest(INPUT),
        "input_rows": len(rows),
        "query_rows": len(query),
        "matched_control_rows": len(control),
        "structured_fields_compared": list(FIELDS),
        "structured_mismatch_counts_by_field": dict(sorted(field_mismatches.items())),
        "structured_rows_with_any_mismatch": sum(
            bool(r["structured_mismatched_fields"]) for r in ledger
        ),
        "semantic_signal_label_counts": dict(sorted(label_counts.items())),
        "rows_without_raw_title_description_content_keys": text_absent,
        "rows_with_quality_review_flag": flagged_count,
        "unit_tuple_rows": tuple_count,
        "unit_tuple_area_mismatches": tuple_area_mismatch,
        "candidate_tuple_price_review_ids": tuple_price_text_discrepancy_ids,
        "semantic_truth_verdict": "PENDING_INDEPENDENT_RAW_SOURCE_REVIEW",
        "selection_residuals_included": False,
        "heldout_or_population_raw_payloads_read": False,
        "ledger_sha256": digest(ledger_path),
        "artifacts_sha256": {
            "geo_query_evidence_rows.jsonl": digest(
                OUT / "geo_query_evidence_rows.jsonl"
            ),
            "research_protocol_control_evidence_rows.jsonl": digest(
                OUT / "research_protocol_control_evidence_rows.jsonl"
            ),
            "luna_structured_review_ledger.jsonl": digest(ledger_path),
        },
    }
    summary_path = OUT / "luna_structured_review_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    receipt = {
        "schema_version": "avm.new-clean-semantic-review-packet-receipt.v1",
        "source_rows_sha256": digest(INPUT),
        "sample_manifest_sha256": digest(OUT / "sample_manifest.json"),
        "summary_sha256": digest(summary_path),
        "artifacts_sha256": summary["artifacts_sha256"],
        "counts": {
            "query": len(query),
            "matched_control": len(control),
            "ledger": len(ledger),
        },
        "safety": {
            "only_frozen_whitelist_rows": True,
            "residuals_disclosed_to_reviewers": False,
            "heldout_data_read": False,
            "full_population_raw_payloads_read": False,
        },
    }
    (OUT / "review_packet_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({**summary, "receipt": receipt}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
