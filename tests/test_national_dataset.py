"""Frozen national dataset contracts on a small offline fixture."""

from __future__ import annotations

import json
from pathlib import Path

from avm.geo.cache import PersistentGeoCache
from avm.geo.models import GeoDataCatalog
from avm.geo.pipeline import GeoEnrichmentPipeline
from avm.national_dataset import build_dataset


def _write(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps({"records": records}), encoding="utf-8")


def test_builder_keeps_provenance_and_reviewed_cluster(tmp_path: Path) -> None:
    raw = tmp_path / "raw.json"
    listing = tmp_path / "listing.json"
    observation = tmp_path / "observation.json"
    candidates = tmp_path / "candidates.json"
    projects = tmp_path / "projects.json"
    review = tmp_path / "review.json"
    raw_rows = [
        {
            "listing_id": listing_id,
            "crawl_time": "2026-01-01T00:00:00+00:00",
            "title": "Same apartment listing",
            "project": "Demo Tower",
            "bedrooms": 2,
            "bathrooms": 2,
            "floor": "12",
            "building_tower": "A",
            "parser_version": "fixture-v1",
        }
        for listing_id in ("1", "2")
    ]
    _write(raw, raw_rows)
    _write(listing, [{"listing_id": item["listing_id"]} for item in raw_rows])
    _write(
        observation,
        [
            {
                "observation_id": f"{item['listing_id']}:unit",
                "listing_id": item["listing_id"],
                "city": "Hanoi",
                "district": "District A",
                "eligibility": "clean",
                "target_status": "usable_clean",
                "price_vnd": 4_000_000_000,
                "area_m2": 80,
                "coordinate_quality": "city_mismatch",
            }
            for item in raw_rows
        ],
    )
    candidates.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "source_project_id": "77",
                        "evidence": [
                            {"snapshot_path": "1.html"},
                            {"snapshot_path": "2.html"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    projects.write_text(json.dumps({"detail_records": []}), encoding="utf-8")
    _write(
        review,
        [
            {
                "listing_ids": ["1", "2"],
                "verdict": "MATCH",
                "reason": "Exact fixture advert with same project and unit fields.",
            }
        ],
    )
    result = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        identity_review_path=review,
        output_dir=tmp_path / "out",
    )
    frozen = Path(result["output_dir"])
    rows = json.loads((frozen / "modeling_dataset.json").read_text())["records"]
    assert len(rows) == 2
    assert rows[0]["project_id"] == "batdongsan:pj77"
    assert rows[0]["property_cluster_id"] == rows[1]["property_cluster_id"]
    assert rows[0]["property_cluster_confidence"] == 0.9
    assert rows[0]["geo_point_id"] is None
    assert result["identity_reviewed_edges"] == 1
    assert result["identity_review_pending"] == 0
    assert len(json.loads((frozen / "clean.json").read_text())["records"]) == 2
    assert len(json.loads((frozen / "frozen_raw.json").read_text())["records"]) == 2

    _write(
        review,
        [
            {
                "listing_ids": ["1", "2"],
                "verdict": "POSSIBLE",
                "reason": "Same project and area; apartment identity unresolved.",
            }
        ],
    )
    possible = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        identity_review_path=review,
        output_dir=tmp_path / "out_possible",
    )
    possible_dir = Path(possible["output_dir"])
    assert possible["identity_review_possible"] == 2
    assert possible["identity_excluded_listing_ids"] == 2
    assert len(json.loads((possible_dir / "clean.json").read_text())["records"]) == 0
    assert len(json.loads((possible_dir / "proxy.json").read_text())["records"]) == 2


def test_builder_prefers_crawler_acquisition_time(tmp_path: Path) -> None:
    raw = tmp_path / "raw.json"
    listing = tmp_path / "listing.json"
    observation = tmp_path / "observation.json"
    candidates = tmp_path / "candidates.json"
    projects = tmp_path / "projects.json"
    _write(
        raw,
        [
            {
                "listing_id": "1",
                "crawl_time": "2026-09-22T12:00:00+00:00",
                "project": "Demo Tower",
            }
        ],
    )
    _write(listing, [{"listing_id": "1"}])
    _write(
        observation,
        [
            {
                "observation_id": "1:unit",
                "listing_id": "1",
                "city": "Hanoi",
                "eligibility": "clean",
                "target_status": "usable_clean",
                "price_vnd": 4_000_000_000,
                "area_m2": 80,
                "coordinate_quality": "valid",
                "latitude": 21.012345,
                "longitude": 105.812345,
            }
        ],
    )
    candidates.write_text(json.dumps({"candidates": []}), encoding="utf-8")
    projects.write_text(json.dumps({"detail_records": []}), encoding="utf-8")
    cache_path = tmp_path / "geo.sqlite"
    result = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        output_dir=tmp_path / "out",
        geo_cache_path=cache_path,
    )
    model = json.loads(
        (Path(result["output_dir"]) / "modeling_dataset.json").read_text()
    )["records"][0]
    assert model["observed_at"] == "2026-09-22T12:00:00+00:00"
    assert model["observed_at_provenance"] == "crawler_acquisition_time"
    assert result["geo_cache_hits"] == 0

    with PersistentGeoCache(cache_path, osm_snapshot="fixture") as cache:
        GeoEnrichmentPipeline(GeoDataCatalog(), centers=()).enrich_many_cached(
            [
                {
                    "listing_id": "1",
                    "latitude": 21.012345,
                    "longitude": 105.812345,
                    "city": "Hanoi",
                    "district": None,
                }
            ],
            cache,
        )
    enriched = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        output_dir=tmp_path / "out",
        geo_cache_path=cache_path,
    )
    assert enriched["output_dir"] != result["output_dir"]
    assert enriched["geo_cache_hits"] == 1
