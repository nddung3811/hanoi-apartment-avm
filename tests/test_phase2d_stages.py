from __future__ import annotations

import json

from avm.diagnostics import phase2d_stages


def test_target_safe_reader_skips_nested_target_values(tmp_path, monkeypatch):
    payload = {
        "records": [
            {
                "observation_id": "obs-1",
                "asking_price_vnd": {"poison": "must not decode"},
                "features": {
                    "asking_price": "must not decode either",
                    "listing_floor_claim": {"value": "high"},
                },
            }
        ]
    }
    path = tmp_path / "stage.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    original_decode = phase2d_stages._decode
    decoded_slices = []

    def track_decode(data, start, end):
        value_bytes = bytes(data[start:end])
        decoded_slices.append(value_bytes)
        assert b"must not decode" not in value_bytes
        return original_decode(data, start, end)

    monkeypatch.setattr(phase2d_stages, "_decode", track_decode)
    records, skipped = phase2d_stages.read_target_safe_records(path)
    assert records == [
        {
            "observation_id": "obs-1",
            "features": {"listing_floor_claim": {"value": "high"}},
        }
    ]
    assert skipped == {"asking_price": 1, "asking_price_vnd": 1}
    assert all(b"must not decode" not in chunk for chunk in decoded_slices)


def test_stage_scalar_aliases_and_unknown_are_preserved():
    values = phase2d_stages._stage_scalar_values(
        {
            "observation_id": "obs-1",
            "features": {
                "listing_floor_claim": {"value": "unknown"},
                "listing_furnishing_claim": {"value": None},
            },
        }
    )
    assert values["listing_floor"] == [
        ("features.listing_floor_claim.value", "unknown")
    ]
    assert values["listing_furniture"] == [
        ("features.listing_furnishing_claim.value", None)
    ]


def test_scalar_arrays_keep_parent_field_name_not_list_index():
    values = phase2d_stages._stage_scalar_values(
        {
            "observation_id": "obs-1",
            "nested": {"labels": [["a", "b"], ["c"]]},
        }
    )
    assert "0" not in values
    assert values["labels"] == [
        ("nested.labels.0", ["a", "b"]),
        ("nested.labels.1", ["c"]),
    ]


def test_missing_reason_uses_id_linked_stage_values():
    stages = {
        "structured_source_candidate": {
            "value": "NE",
            "value_state": "KNOWN",
            "key_present": True,
            "stage": "structured_source_candidate",
        },
        "parsed_F1_candidate": {
            "value": "NE",
            "value_state": "KNOWN",
            "key_present": True,
            "stage": "parsed_F1_candidate",
        },
    }
    assert phase2d_stages._reason_for_row(
        "listing_balcony_orientation",
        stages,
        task25_fields={"listing_balcony_orientation"},
        structurally_absent_fields=set(),
    ) == ("LOST_IN_ADAPTER", "adapter_code_rule_plus_id_linked_upstream")
