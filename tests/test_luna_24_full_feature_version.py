from __future__ import annotations

import json

from avm.data import luna_24_full_feature_version as task24


def test_selective_reader_skips_test_targets_and_unallowlisted_fields(tmp_path):
    source = {
        "schema_version": "synthetic.v1",
        "records": [
            {
                "observation_id": "test:1",
                "partition": "test",
                "source_listing_id": "listing-test",
                "property_cluster_id": "cluster-test",
                "base_features": {
                    "area_m2": 64.0,
                    "bedrooms": 2,
                    "city": "Hà Nội",
                    "district": None,
                },
                "f1_values": {"listing_floor_claim": "tầng 5", "project_id": None},
                "f1_provenance": {
                    "listing_floor_claim": {
                        "value": "tầng 5",
                        "source": "listing",
                        "confidence": "medium",
                        "resolution_status": "source_listing_floor_number",
                        "evidence": {"evidence_id": "evidence-1"},
                    }
                },
                "asking_price_vnd": "THIS_MUST_NOT_BE_DECODED",
                "price_per_m2": "ALSO_FORBIDDEN",
                "contact": {"phone": "not-to-copy"},
                "unlisted_feature": "not-to-copy",
            }
        ],
    }
    path = tmp_path / "view.json"
    path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")

    rows = task24.read_adapted_records_target_free(path)

    assert len(rows) == 1
    assert rows[0]["observation_id"] == "test:1"
    assert "asking_price_vnd" not in rows[0]
    assert "price_per_m2" not in rows[0]
    assert "contact" not in rows[0]
    assert "unlisted_feature" not in rows[0]
    assert rows[0]["f1_values"]["listing_floor_claim"] == "tầng 5"


def test_test_reference_uses_only_fit_pool_and_emits_no_target():
    fit_rows = []
    for index in range(5):
        fit_rows.append(
            {
                "observation_id": f"train:{index}",
                "partition": "train" if index < 4 else "validation",
                "source_listing_id": f"listing:{index}",
                "property_cluster_id": f"cluster:{index}",
                "asking_price_vnd": 100_000_000 + index * 10_000_000,
                "area_m2": 50.0,
                "city": "Hà Nội",
                "district": "Quận A",
                "district_epoch_status": "parent_district_epoch_unverified",
                "f1_values": {"project_id": "project:test"},
            }
        )
    query = {
        "observation_id": "test:1",
        "partition": "test",
        "source_listing_id": "listing:test",
        "property_cluster_id": "cluster:test",
        "city": "Hà Nội",
        "district": "Quận A",
        "district_epoch_status": "parent_district_epoch_unverified",
        "f1_values": {"project_id": "project:test"},
        "f1_provenance": {
            "project_id": {
                "resolution_status": (
                    "verified_explicit_project_href_and_project_record"
                ),
                "confidence": "high",
            }
        },
    }

    stats = task24._reference_stats(fit_rows)
    features, audit = task24._test_features(query, fit_rows, stats)

    assert audit["query_target_loaded"] is False
    assert audit["query_cluster_excluded"] is True
    assert audit["query_listing_excluded"] is True
    assert features["project_id_category"] == "project:test"
    assert features["district_category"] != "__MISSING__"
    assert features["project_reference_ppsqm"] is not None
    assert not (task24.FORBIDDEN_X_FIELDS & set(features))


def test_strict_json_writer_rejects_non_finite_values_and_normalizes_unicode():
    encoded = task24.strict_json_bytes({"name": "a\u0301", "value": 2.0})
    decoded = json.loads(encoded.decode("utf-8"))
    assert decoded["name"] == "á"
    try:
        task24.strict_json_bytes({"value": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("allow_nan=False must reject non-finite values")
