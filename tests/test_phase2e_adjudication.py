from avm.diagnostics.phase2e_adjudication import (
    _f1_value,
    _key_value,
    _project_id,
    _row_reason,
    _stage_field,
)


def test_corrected_alias_lookup_uses_exact_contract_field():
    corrected = {
        "f1_values": {
            "listing_furnishing_claim": "fully_furnished",
            "listing_floor": 12,
            "listing_floor_claim": None,
        }
    }
    assert _f1_value(corrected, "listing_furniture") == "fully_furnished"
    assert _f1_value(corrected, "listing_floor") is None


def test_nested_provenance_value_does_not_count_as_corrected_field_value():
    row = {
        "corrected_covariates": {
            "f1_values": {"listing_floor_claim": None},
            "f1_provenance": {
                "listing_floor_claim": {
                    "value": "floor-12",
                    "resolution_status": "missing_source_value",
                }
            },
        }
    }
    value = _f1_value(row["corrected_covariates"], "listing_floor")
    assert value is None
    assert _row_reason(row, "listing_floor", value)[0] == "SOURCE_MISSING"


def test_status_without_value_is_not_nonmissing_evidence():
    present, value = _key_value(
        {"path": "f1_adaptation.listing_floor", "evidence": {"treatment": "unknown"}}
    )
    assert present is False
    assert value is None
    assert _key_value({"path": "f1_values.listing_floor", "evidence": "12"}) == (
        True,
        "12",
    )


def test_stage_field_uses_contract_declared_path():
    row = {
        "seven_fields": {
            "listing_floor": {
                "adapter_evidence": {
                    "contract": {
                        "approved_F1": {
                            "field_path": "records[].f1_values.listing_floor_claim"
                        }
                    }
                },
                "source_to_adapter_traces": {
                    "approved_F1": [
                        {"path": "f1_values.listing_floor_claim", "evidence": None},
                        {
                            "path": "f1_provenance.listing_floor_claim",
                            "evidence": {"value": 12},
                        },
                    ]
                },
            }
        }
    }
    result = _stage_field(row, "approved_F1", "listing_floor")
    assert result["key_present"] is True
    assert result["explicit_null_or_empty"] is True
    assert result["nonmissing_values"] == []


def test_policy_filtered_floor_requires_row_level_band_and_policy_evidence():
    row = {
        "corrected_covariates": {
            "f1_values": {"listing_floor_claim": None},
            "f1_provenance": {
                "listing_floor_claim": {
                    "resolution_status": "source_listing_qualitative_floor_band"
                }
            },
            "f1_adaptation": {"listing_floor_claim": {"treatment": "policy_filtered"}},
        },
        "seven_fields": {
            "listing_floor": {
                "source_to_adapter_traces": {
                    "parsed_F1_candidate": [
                        {
                            "path": "features.listing_floor_claim",
                            "evidence": {"value": "middle_unspecified"},
                        }
                    ]
                }
            }
        },
    }
    assert _row_reason(row, "listing_floor", None)[0] == "POLICY_FILTERED"
    row["seven_fields"]["listing_floor"]["source_to_adapter_traces"][
        "parsed_F1_candidate"
    ][0]["evidence"]["value"] = "12"
    assert _row_reason(row, "listing_floor", None)[0] == "UNKNOWN_UNRESOLVED"


def test_project_support_can_use_verified_corrected_f1_project_id():
    row = {
        "project_id": None,
        "corrected_covariates": {"f1_values": {"project_id": "source:project-7"}},
    }
    assert _project_id(row) == "source:project-7"
