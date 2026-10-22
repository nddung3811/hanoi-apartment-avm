from avm.modeling.uncertain_semantics_audit import audit_uncertain_semantics


def test_uncertain_semantics_buckets_are_evidence_only():
    modeling = [{"source_listing_id": "1", "observation_type": "uncertain_form_proxy"}]
    raw = [
        {
            "listing_id": "1",
            "description": "short",
            "multi_unit_evidence": ["multiple_distinct_areas"],
            "_snapshot_path": "fixture.html",
        }
    ]
    result = audit_uncertain_semantics(modeling, raw)
    assert result["uncertain_listing_count"] == 1
    assert result["records"][0]["review_buckets_not_labels"] == [
        "multiple_areas_without_multiple_price_evidence",
        "short_description",
    ]
