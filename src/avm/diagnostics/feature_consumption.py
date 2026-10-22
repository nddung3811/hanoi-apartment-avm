"""Read-only adapters for the sealed feature-consumption evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FEATURE_CONSUMPTION_SCHEMA = "phase0.feature-consumption.v1"
T00_LOGICAL_FEATURE_COUNT = 34
T00_ENCODED_WIDTH = 493
T00_CONSTANT_UNKNOWN_FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)
STAGES = (
    "structured_source",
    "parsed_F1_candidate",
    "approved_F1",
    "corrected_TASK24",
    "TASK25_input",
    "encoded_matrix",
    "booster_split_use",
)


def read_feature_consumption_contract(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_feature_consumption_contract(payload)
    return payload


def validate_feature_consumption_contract(payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != FEATURE_CONSUMPTION_SCHEMA:
        raise ValueError("Unsupported feature-consumption contract schema")
    if payload.get("anchor") != "corrected_t00_20261010":
        raise ValueError("Feature-consumption contract is not for corrected T00")
    cohort = payload.get("fit_cohort", {})
    if cohort.get("n") != 5021 or cohort.get("test_excluded") is not True:
        raise ValueError(
            "Feature-consumption cohort scope differs from the sealed T00 scope"
        )
    fields = payload.get("fields")
    if not isinstance(fields, list):
        raise ValueError("Feature-consumption fields must be a list")
    by_name = {item.get("field"): item for item in fields if isinstance(item, dict)}
    if set(by_name) != set(T00_CONSTANT_UNKNOWN_FIELDS):
        raise ValueError("The seven locked T00 UNKNOWN fields do not match the seal")
    for name, item in by_name.items():
        model_input = item.get("TASK25_input", {})
        if (
            model_input.get("n_nonmissing") != 0
            or model_input.get("n_UNKNOWN") != 5021
            or model_input.get("raw34_value") != "UNKNOWN"
            or model_input.get("booster_split_count") != 0
        ):
            raise ValueError(f"Sealed UNKNOWN behavior differs for {name}")


def feature_gap_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Project the verified seven-field lineage into the Phase 1 audit schema."""

    validate_feature_consumption_contract(payload)
    result: list[dict[str, Any]] = []
    for field in payload["fields"]:
        upstream = {
            stage: field.get(stage)
            for stage in (
                "structured_source",
                "parsed_F1_candidate",
                "approved_F1",
                "corrected_TASK24",
            )
        }
        result.append(
            {
                "field_id": field["field"],
                "schema_version": "avm.feature-gap-row.v1",
                "anchor_id": payload["anchor"],
                "fit_cohort_n": payload["denominator"],
                "upstream": upstream,
                "currently_consumed": {
                    "stage": "TASK25_input",
                    "status": "constant_unknown",
                    "value": "UNKNOWN",
                    "n_nonmissing": 0,
                    "n_unknown": 5021,
                    "estimator_received": True,
                    "information_variation": False,
                },
                "lost_at_stage": "TASK25_model_input",
                "missing_reason": field.get("missing_reason"),
                "encoding": {
                    "width": T00_ENCODED_WIDTH,
                    "column_index_0based": field["TASK25_input"].get(
                        "encoded_index_0based"
                    ),
                    "column_name": field["TASK25_input"].get("encoded_name"),
                    "sample_rows": field["TASK25_input"].get("sample_encoded_n"),
                    "sample_unique_values": field["TASK25_input"].get(
                        "sample_encoded_unique"
                    ),
                    "booster_split_count": field["TASK25_input"].get(
                        "booster_split_count"
                    ),
                    "width_interpretation": "encoded columns, not business features",
                },
                "engineerability": "unassessed_phase1_schema_only",
                "leakage_risk": "requires_future_review",
                "hypothesis": None,
                "experiment": None,
                "decision": "no_change_in_phase1",
                "evidence_scope": {
                    "raw_html_replayed": payload.get("source_depth", {}).get(
                        "raw_HTML_replayed"
                    ),
                    "full_fit_matrix_present": False,
                },
            }
        )
    return result
