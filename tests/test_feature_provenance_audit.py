from avm.modeling.feature_provenance_audit import audit_feature_provenance


def test_project_and_geo_evidence_are_counted_per_value():
    rows = [
        {
            "observation_id": "one",
            "project_num_towers": 4,
        "project_metadata": {
            "num_towers": 4,
                "field_evidence": {"num_towers": {"source": "scale", "value": 4}},
                "field_extraction_status": {"num_towers": "parsed"},
                "provenance": {
                    "snapshot_sha256": "abc",
                    "fetched_at_utc": "2026-01-01Z",
                },
            },
            "distance_school_m": 100,
            "geo_feature_status": {"distance_school_m": "available"},
            "geo_provenance": {"osm_snapshot": "fixture"},
            "geo_point_id": "point",
            "coordinate_resolution_status": "listing_valid",
        }
    ]
    result = audit_feature_provenance(rows)
    project = result["project_fields"]["project_num_towers"]
    assert project["with_value"] == 1
    assert project["with_field_evidence"] == 1
    assert project["evidence_value_matches_flat"] == 1
    assert project["metadata_value_matches_flat"] == 1
    assert project.get("with_field_confidence", 0) == 0
    geo = result["geo_fields"]["distance_school_m"]
    assert geo["with_value"] == 1
    assert geo["with_osm_snapshot"] == 1
    assert geo["with_usable_coordinate_status"] == 1
