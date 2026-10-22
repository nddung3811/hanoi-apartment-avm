from avm.diagnostics.phase2e_shared_cache import (
    FIELDS,
    _compact,
    _field_traces,
    _trace_has_value,
)


def test_target_keys_are_removed_recursively_before_copy():
    source = {
        "observation_id": "obs-1",
        "asking_price_vnd": 123,
        "nested": {"price": 4, "ok": 1},
    }
    assert _compact(source) == {
        "observation_id": "obs-1",
        "nested": {"ok": 1},
    }
    assert source["asking_price_vnd"] == 123


def test_alias_paths_are_retained_as_separate_evidence():
    record = {
        "listing_floor": "12",
        "raw_covariates": {"listing_floor_claim": "12th floor"},
        "f1_values": {"listing_floor_claim": "12"},
    }
    traces = _field_traces(record)
    assert set(traces) == set(FIELDS)
    assert {item["path"] for item in traces["listing_floor"]} == {
        "listing_floor",
        "raw_covariates.listing_floor_claim",
        "f1_values.listing_floor_claim",
    }


def test_status_only_evidence_does_not_claim_a_value():
    assert not _trace_has_value({"evidence": {"status": "missing"}})
    assert not _trace_has_value({"evidence": {"value": None}})
    assert _trace_has_value({"evidence": {"value": "unknown"}})
    assert _trace_has_value({"evidence": 0})

