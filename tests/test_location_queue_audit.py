from avm.modeling.location_queue_audit import audit_location_queue


def test_location_queue_keeps_conflicts_separate_from_resolved():
    rows = [
        {
            "observation_id": "bad",
            "coordinate_resolution_status": "project_city_mismatch",
            "city": "Hanoi",
            "listing_full_location": "listing address",
            "project_address": "project address",
            "project_id": "123",
        },
        {
            "observation_id": "good",
            "coordinate_resolution_status": "project_map_proxy",
        },
    ]
    result = audit_location_queue(rows)
    assert result["unresolved_rows"] == 1
    group = result["by_status"]["project_city_mismatch"]
    assert group["listing_address_rows"] == 1
    assert group["project_address_rows"] == 1
    assert group["observation_ids"] == ["bad"]
