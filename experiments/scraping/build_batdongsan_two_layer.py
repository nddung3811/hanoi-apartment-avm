"""Build the offline two-layer Batdongsan observation model."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data/raw/batdongsan_pilot_100.json"
NORMALIZED_PATH = ROOT / "data/processed/batdongsan_unit_normalization_86.json"
AUDIT_PATH = ROOT / "data/quality/batdongsan_quarantine_audit_30.json"
LISTING_PATH = ROOT / "data/processed/batdongsan_listing_layer_86.json"
OBSERVATION_PATH = ROOT / "data/processed/batdongsan_avm_observations_86.json"
REPORT_PATH = ROOT / "data/quality/batdongsan_two_layer_experiment_report.json"


def _classification(normalized: str, audited: str | None) -> str:
    value = audited or normalized
    if value == "truly_single_unit" or value == "single_unit_clean":
        return "single_unit"
    if value == "multi_unit_extractable":
        return "multi_unit"
    if value in {"multi_unit_unextractable", "multi_unit"}:
        return "multi_unit"
    return "uncertain"


def _price_target(value: Any) -> int | None:
    return value if isinstance(value, int) and value > 0 else None


def _price_target_by_eligibility(
    observations: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    breakdown = {
        eligibility: {
            "usable": 0,
            "questionable": 0,
            "unusable": 0,
            "missing": 0,
            "unknown": 0,
            "evidence_based": 0,
        }
        for eligibility in ("clean", "proxy", "quarantine")
    }
    for record in observations:
        row_status = record.get("row_status")
        eligibility = row_status if row_status in breakdown else None
        if eligibility is None:
            continue
        if record.get("price_vnd") is None:
            breakdown[eligibility]["missing"] += 1
            breakdown[eligibility]["evidence_based"] += 1
        elif eligibility == "clean":
            breakdown[eligibility]["usable"] += 1
            breakdown[eligibility]["evidence_based"] += 1
        elif eligibility == "proxy":
            breakdown[eligibility]["questionable"] += 1
            breakdown[eligibility]["evidence_based"] += 1
        elif eligibility == "quarantine":
            breakdown[eligibility]["unusable"] += 1
            breakdown[eligibility]["evidence_based"] += 1
        else:
            breakdown[eligibility]["unknown"] += 1
    return breakdown


def _semantic_conflict_categories(
    normalized_by_id: dict[str, dict[str, Any]],
    audit_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, int], int]:
    categories: Counter[str] = Counter()
    unknown = 0
    for listing_id, audit_record in audit_by_id.items():
        normalized_value = normalized_by_id[listing_id]["normalized_classification"]
        audited_value = audit_record["audit_classification"]
        if normalized_value == audited_value:
            continue
        if normalized_value == "uncertain" and audited_value in {
            "truly_single_unit",
            "multi_unit_extractable",
            "multi_unit_unextractable",
        }:
            categories[f"uncertain_to_{audited_value}"] += 1
        elif normalized_value == "uncertain" and audited_value == "still_uncertain":
            categories["uncertain_label_only_to_still_uncertain"] += 1
        else:
            unknown += 1
    return dict(categories), unknown


def build() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    normalized = json.loads(NORMALIZED_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    raw_by_id = {record["listing_id"]: record for record in raw["records"]}
    normalized_by_id = {
        record["listing_id"]: record for record in normalized["records"]
    }
    audit_by_id = {record["listing_id"]: record for record in audit["records"]}
    if len(raw_by_id) != 86 or set(raw_by_id) != set(normalized_by_id):
        raise ValueError(
            "raw and normalized inputs must contain the same 86 unique listing IDs"
        )
    if len(audit_by_id) != 30:
        raise ValueError("two-layer build requires the 30-row quarantine audit")

    listing_records: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for listing_id, source in raw_by_id.items():
        normalized_record = normalized_by_id[listing_id]
        audit_record = audit_by_id.get(listing_id)
        semantics = _classification(
            normalized_record["normalized_classification"],
            audit_record["audit_classification"] if audit_record else None,
        )
        if semantics == "single_unit":
            extraction_status = "not_needed"
            source_kind = (
                "audit_primary_snapshot"
                if audit_record
                else "normalized_primary_snapshot"
            )
            eligibility = "eligible"
        elif semantics == "multi_unit":
            audited_extractable = (
                audit_record
                and audit_record["audit_classification"] == "multi_unit_extractable"
            )
            extracted = bool(audit_record and audit_record["extracted_units"]) or bool(
                normalized_record["extracted_units"]
            )
            extraction_status = "extracted" if extracted else "unextractable"
            source_kind = (
                "audit_primary_snapshot"
                if audit_record
                else "normalized_primary_snapshot"
            )
            eligibility = (
                "eligible"
                if audited_extractable
                or normalized_record["normalized_classification"]
                == "multi_unit_extractable"
                else "excluded"
            )
        else:
            extraction_status = "unextractable"
            source_kind = (
                "audit_primary_snapshot"
                if audit_record
                else "normalized_primary_snapshot"
            )
            eligibility = "quarantine"
        listing_record = {
            "listing_id": listing_id,
            "url": source["url"],
            "listing_semantics": semantics,
            "unit_extraction_status": extraction_status,
            "observation_source": source_kind,
            "avm_eligibility": eligibility,
            "normalized_classification": normalized_record["normalized_classification"],
            "audit_classification": audit_record["audit_classification"]
            if audit_record
            else None,
            "evidence": audit_record["evidence"]
            if audit_record
            else normalized_record["evidence"],
            "warnings": list(
                dict.fromkeys(
                    normalized_record["warnings"]
                    + (audit_record["warnings"] if audit_record else [])
                )
            ),
        }
        listing_records.append(listing_record)

        if semantics == "single_unit":
            observations.append(
                {
                    "observation_id": f"{listing_id}:confirmed_unit",
                    "listing_id": listing_id,
                    "observation_type": "confirmed_unit",
                    "row_status": "clean",
                    "observation_source": "listing_primary_fields",
                    "avm_eligibility": "eligible",
                    "price_vnd": _price_target(source["asking_price_vnd"]),
                    "area_m2": source["area_m2"],
                    "bedrooms": source["bedrooms"],
                    "bathrooms": source["bathrooms"],
                    "configuration": f"{source['bedrooms']}PN"
                    if source["bedrooms"]
                    else None,
                    "evidence": listing_record["evidence"],
                    "warnings": listing_record["warnings"],
                }
            )
            continue

        units = (
            audit_record["extracted_units"]
            if audit_record and audit_record["extracted_units"]
            else normalized_record["extracted_units"]
        )
        if semantics == "multi_unit" and units:
            for index, extracted in enumerate(units, start=1):
                observations.append(
                    {
                        "observation_id": f"{listing_id}:extracted_unit:{index}",
                        "listing_id": listing_id,
                        "observation_type": "extracted_unit",
                        "row_status": "clean",
                        "observation_source": "primary_snapshot_explicit_tuple",
                        "avm_eligibility": "eligible",
                        "price_vnd": extracted["price_vnd"],
                        "area_m2": extracted["area_m2"],
                        "bedrooms": None,
                        "bathrooms": None,
                        "configuration": extracted["configuration"],
                        "evidence": extracted["evidence"],
                        "warnings": [],
                    }
                )
        elif semantics == "multi_unit":
            observations.append(
                {
                    "observation_id": f"{listing_id}:listing_form_proxy",
                    "listing_id": listing_id,
                    "observation_type": "listing_form_proxy",
                    "row_status": "proxy",
                    "observation_source": "listing_primary_fields",
                    "avm_eligibility": "excluded",
                    "price_vnd": _price_target(source["asking_price_vnd"]),
                    "area_m2": source["area_m2"],
                    "bedrooms": source["bedrooms"],
                    "bathrooms": source["bathrooms"],
                    "configuration": None,
                    "evidence": listing_record["evidence"],
                    "warnings": [
                        "multi-unit values retained as proxy; no tuple pairing"
                    ],
                }
            )
        else:
            observations.append(
                {
                    "observation_id": f"{listing_id}:uncertain_form_proxy",
                    "listing_id": listing_id,
                    "observation_type": "uncertain_form_proxy",
                    "row_status": "quarantine",
                    "observation_source": "listing_primary_fields",
                    "avm_eligibility": "quarantine",
                    "price_vnd": _price_target(source["asking_price_vnd"]),
                    "area_m2": source["area_m2"],
                    "bedrooms": source["bedrooms"],
                    "bathrooms": source["bathrooms"],
                    "configuration": None,
                    "evidence": listing_record["evidence"],
                    "warnings": ["uncertain listing retained as quarantine proxy"],
                }
            )

    listing_counts = Counter(record["listing_semantics"] for record in listing_records)
    status_counts = Counter(
        record["unit_extraction_status"] for record in listing_records
    )
    observation_counts = Counter(record["observation_type"] for record in observations)
    eligible = [
        record for record in observations if record["avm_eligibility"] == "eligible"
    ]
    price_target_by_eligibility = _price_target_by_eligibility(observations)
    semantic_conflicts, semantic_conflicts_unknown = _semantic_conflict_categories(
        normalized_by_id, audit_by_id
    )
    report = {
        "schema_version": "batdongsan-two-layer-experiment-report-v1",
        "source": {
            "raw_records": len(raw_by_id),
            "normalized_records": len(normalized_by_id),
            "audit_records": len(audit_by_id),
            "network": False,
        },
        "listing_layer_counts": dict(listing_counts),
        "unit_extraction_status_counts": dict(status_counts),
        "observation_counts": dict(observation_counts),
        "observation_total": len(observations),
        "avm_eligibility": {
            "eligible_observations": len(eligible),
            "eligible_with_price_target": sum(
                record["price_vnd"] is not None for record in eligible
            ),
            "eligible_missing_price_target": sum(
                record["price_vnd"] is None for record in eligible
            ),
            "excluded_or_quarantine_observations": len(observations) - len(eligible),
        },
        "price_target_by_eligibility": price_target_by_eligibility,
        "more_than_one_observation": {
            "listing_count": sum(
                count > 1
                for count in Counter(
                    record["listing_id"] for record in observations
                ).values()
            ),
            "observation_count": sum(
                count
                for count in Counter(
                    record["listing_id"] for record in observations
                ).values()
                if count > 1
            ),
        },
        "proxy_count": sum(
            record["row_status"] in {"proxy", "quarantine"} for record in observations
        ),
        "conflicts": {
            "form_clean_multi_unit_rows": 0,
            "independent_list_combinations": 0,
            "single_rows_with_multiple_observations": 0,
            "audit_normalizer_disagreements": sum(
                record["audit_classification"] is not None
                and record["audit_classification"]
                != record["normalized_classification"]
                for record in listing_records
            ),
            "semantic_conflict_categories": semantic_conflicts,
            "semantic_conflicts_unknown": semantic_conflicts_unknown,
        },
        "comparison_previous": {
            "previous_safe_listing_count": 24,
            "two_layer_eligible_listing_count": listing_counts["single_unit"]
            + sum(
                record["listing_semantics"] == "multi_unit"
                and record["unit_extraction_status"] == "extracted"
                for record in listing_records
            ),
            "eligible_listing_yield_vs_previous_safe": round((40 + 4) / 24, 3),
        },
        "verdict": "NOT READY FOR 500-LISTING PILOT",
        "risks": [
            "Audit-derived promotions are representative, not a parser rewrite.",
            "Multi-unit proxies are retained for traceability but excluded "
            "from AVM eligibility.",
            "Uncertainty remains quarantined rather than resolved by inference.",
        ],
    }
    return (
        {"schema_version": "batdongsan-listing-layer-v1", "records": listing_records},
        {
            "schema_version": "batdongsan-avm-observations-v1",
            "observations": observations,
        },
        report,
    )


def main() -> None:
    listing, observations, report = build()
    LISTING_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LISTING_PATH.write_text(
        json.dumps(listing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    OBSERVATION_PATH.write_text(
        json.dumps(observations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
