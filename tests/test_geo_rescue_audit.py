from avm.modeling.geo_rescue_audit import audit_geo_rescue


def test_geo_rescue_does_not_promote_unresolved_target():
    rows = [
        {
            "observation_id": "price_missing",
            "coordinate_resolution_status": "project_map_proxy",
            "avm_eligibility": "quarantine",
            "quality_reason": "coordinate_not_valid",
            "target_quality": "unresolved",
            "price_quality": "unresolved",
            "identity_eligibility": "clean",
            "identity_status": "singleton_unverified",
            "observation_type": "confirmed_unit",
        },
        {
            "observation_id": "old_geo_flag",
            "coordinate_resolution_status": "project_map_proxy",
            "avm_eligibility": "quarantine",
            "quality_reason": "coordinate_not_valid",
            "target_quality": "clean",
            "price_quality": "valid",
            "asking_price_vnd": 2_000_000_000,
            "area_m2": 50,
            "identity_eligibility": "clean",
            "identity_status": "singleton_unverified",
            "observation_type": "confirmed_unit",
        },
    ]
    result = audit_geo_rescue(rows)
    assert result["project_map_proxy_rows"] == 2
    assert result["legacy_coordinate_flag_only"]["observation_ids"] == ["old_geo_flag"]
