from avm.modeling.scope_review_audit import audit_scope_review


def test_scope_cues_only_create_manual_review_candidate():
    modeling = [{
        "observation_id": "one",
        "source_listing_id": "123",
        "city": "Nha Trang",
        "avm_eligibility": "clean",
        "observation_type": "confirmed_unit",
    }]
    raw = [{
        "listing_id": "123",
        "title": "Bán khách sạn 32 phòng",
        "_snapshot_path": "fixture.html",
    }]
    result = audit_scope_review(modeling, raw)
    assert result["review_candidate_rows"] == 1
    assert result["records"][0]["scope_review_cues"] == {"hotel": ["khach san"]}
    assert result["records"][0]["decision"] == "manual_review_only"
