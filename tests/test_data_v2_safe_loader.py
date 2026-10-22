"""Tests that protected rows are identity-scanned but never fully decoded."""

from __future__ import annotations

import json

from scripts.data_v2_safe_loader import index_records, materialize_allowed


def test_protected_record_nested_target_and_raw_text_are_skipped(tmp_path):
    source = tmp_path / "group.json"
    source.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "observation_id": "heldout:unit",
                        "source_listing_id": "heldout",
                        "property_cluster_id": "cluster:heldout",
                        "asking_price_vnd": 9_999_999_999,
                        "main_text": "do not decode heldout source text",
                        "nested": {"target": 9_999_999_999, "html": "secret text"},
                    },
                    {
                        "observation_id": "train:unit",
                        "source_listing_id": "train",
                        "property_cluster_id": "cluster:train",
                        "asking_price_vnd": 5_000_000_000,
                        "main_text": "development row",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    indexed = index_records(source)
    materialized = []
    rows = materialize_allowed(
        source,
        indexed,
        observation_ids={"heldout:unit"},
        listing_ids={"heldout"},
        cluster_ids={"cluster:heldout"},
        on_materialize=materialized.append,
    )
    assert len(indexed) == 2
    assert [row["observation_id"] for row in rows] == ["train:unit"]
    assert [row["observation_id"] for row in materialized] == ["train:unit"]
    assert "asking_price_vnd" not in indexed[0].identity
    assert "main_text" not in indexed[0].identity
    assert rows[0]["asking_price_vnd"] == 5_000_000_000


def test_source_listing_and_cluster_blacklists_protect_all_rows(tmp_path):
    source = tmp_path / "group.json"
    source.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "observation_id": "other:unit",
                        "source_listing_id": "heldout-listing",
                        "property_cluster_id": "other-cluster",
                        "asking_price_vnd": 1,
                    },
                    {
                        "observation_id": "another:unit",
                        "source_listing_id": "another-listing",
                        "property_cluster_id": "heldout-cluster",
                        "asking_price_vnd": 2,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    rows = materialize_allowed(
        source,
        index_records(source),
        observation_ids=set(),
        listing_ids={"heldout-listing"},
        cluster_ids={"heldout-cluster"},
    )
    assert rows == []
