"""Frozen national dataset contracts on a small offline fixture."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from avm.geo.cache import PersistentGeoCache
from avm.geo.models import GeoDataCatalog
from avm.geo.pipeline import GeoEnrichmentPipeline
from avm.national_dataset import build_dataset


def _write(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps({"records": records}), encoding="utf-8")


def test_project_html_map_point_rescues_only_nonconflicting_project(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw.json"
    listing = tmp_path / "listing.json"
    observation = tmp_path / "observation.json"
    candidates = tmp_path / "candidates.json"
    projects = tmp_path / "projects.json"
    points = tmp_path / "points.json"
    _write(raw, [{"listing_id": "1", "project": "Demo"}])
    _write(listing, [{"listing_id": "1"}])
    _write(
        observation,
        [
            {
                "observation_id": "1:unit",
                "listing_id": "1",
                "city": "Hanoi",
                "district": "A",
                "eligibility": "quarantine",
                "identity_eligibility": "clean",
                "target_status": "usable_clean",
                "price_quality": "valid",
                "eligibility_reason": "coordinate_not_valid",
                "coordinate_quality": "city_mismatch",
                "latitude": 10.0,
                "longitude": 106.0,
                "price_vnd": 4_000_000_000,
                "area_m2": 80,
            }
        ],
    )
    candidates.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "source_project_id": "77",
                        "evidence": [{"snapshot_path": "1.html"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    projects.write_text(
        json.dumps(
            {"detail_records": [{"source_project_id": "77", "location": "Hanoi"}]}
        ),
        encoding="utf-8",
    )
    points.write_text(
        json.dumps(
            {
                "schema_version": "batdongsan-project-map-points-v1",
                "project_records_sha256": hashlib.sha256(
                    projects.read_bytes()
                ).hexdigest(),
                "records": [
                    {
                        "source_project_id": "77",
                        "status": "map_point_vietnam_plausible",
                        "latitude": 21.0,
                        "longitude": 105.8,
                        "snapshot_path": "pj77.html",
                        "snapshot_sha256": "fixture-hash",
                        "evidence_path": "paramsMap.latitude/longitude",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    result = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        project_coordinates_path=points,
        output_dir=tmp_path / "out",
    )
    row = json.loads(
        (Path(result["output_dir"]) / "modeling_dataset.json").read_text()
    )["records"][0]
    assert row["listing_latitude"] == 10.0
    assert row["latitude"] == 21.0
    assert row["geo_coordinate_source"] == "project_html_map_proxy"
    assert row["geo_point_id"] == "21.000000,105.800000"
    assert row["avm_eligibility"] == "proxy"
    assert row["quality_eligibility"] == "quarantine"

    raw_rows = json.loads(raw.read_text())["records"]
    _write(raw, raw_rows + [{"listing_id": "2", "project": "Other"}])
    _write(listing, [{"listing_id": "1"}, {"listing_id": "2"}])
    obs_rows = json.loads(observation.read_text())["records"]
    _write(
        observation,
        obs_rows
        + [
            {
                **obs_rows[0],
                "observation_id": "2:unit",
                "listing_id": "2",
                "city": "Binh Duong",
            }
        ],
    )
    candidates.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "source_project_id": "77",
                        "evidence": [{"snapshot_path": "1.html"}],
                    },
                    {
                        "source_project_id": "78",
                        "evidence": [{"snapshot_path": "2.html"}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    projects.write_text(
        json.dumps(
            {
                "detail_records": [
                    {"source_project_id": "77", "location": "Hanoi"},
                    {"source_project_id": "78", "location": "Binh Duong"},
                ]
            }
        ),
        encoding="utf-8",
    )
    point_payload = json.loads(points.read_text())
    point_payload["records"].append(
        {**point_payload["records"][0], "source_project_id": "78"}
    )
    point_payload["project_records_sha256"] = hashlib.sha256(
        projects.read_bytes()
    ).hexdigest()
    points.write_text(json.dumps(point_payload), encoding="utf-8")
    conflicted = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        project_coordinates_path=points,
        output_dir=tmp_path / "out_conflicted",
    )
    conflicted_rows = json.loads(
        (Path(conflicted["output_dir"]) / "modeling_dataset.json").read_text()
    )["records"]
    assert all(row["geo_point_id"] is None for row in conflicted_rows)
    assert all(
        row["coordinate_resolution_status"] == "project_map_point_cross_city"
        for row in conflicted_rows
    )


def test_project_location_resolves_registry_city_conflict_per_listing(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw.json"
    listing = tmp_path / "listing.json"
    observation = tmp_path / "observation.json"
    candidates = tmp_path / "candidates.json"
    projects = tmp_path / "projects.json"
    points = tmp_path / "points.json"
    _write(
        raw,
        [
            {"listing_id": "1", "project": "Demo"},
            {"listing_id": "2", "project": "Demo"},
        ],
    )
    _write(listing, [{"listing_id": "1"}, {"listing_id": "2"}])
    base = {
        "eligibility": "quarantine",
        "identity_eligibility": "clean",
        "target_status": "usable_clean",
        "price_quality": "valid",
        "eligibility_reason": "coordinate_not_valid",
        "coordinate_quality": "city_mismatch",
        "latitude": 10.0,
        "longitude": 106.0,
        "price_vnd": 4_000_000_000,
        "area_m2": 80,
    }
    _write(
        observation,
        [
            {**base, "observation_id": "1:unit", "listing_id": "1", "city": "Hanoi"},
            {
                **base,
                "observation_id": "2:unit",
                "listing_id": "2",
                "city": "An Giang",
            },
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
    projects.write_text(
        json.dumps(
            {
                "detail_records": [
                    {
                        "source_project_id": "77",
                        "address": "Gia Lam, Hanoi",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    points.write_text(
        json.dumps(
            {
                "schema_version": "batdongsan-project-map-points-v1",
                "project_records_sha256": hashlib.sha256(
                    projects.read_bytes()
                ).hexdigest(),
                "records": [
                    {
                        "source_project_id": "77",
                        "status": "map_point_vietnam_plausible",
                        "latitude": 21.0,
                        "longitude": 105.8,
                        "snapshot_path": "pj77.html",
                        "snapshot_sha256": "fixture-hash",
                        "evidence_path": "paramsMap.latitude/longitude",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    result = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        project_coordinates_path=points,
        output_dir=tmp_path / "out",
    )
    rows = json.loads(
        (Path(result["output_dir"]) / "modeling_dataset.json").read_text()
    )["records"]
    by_city = {row["city"]: row for row in rows}
    assert by_city["Hanoi"]["coordinate_resolution_status"] == "project_map_proxy"
    assert by_city["Hanoi"]["geo_point_id"] == "21.000000,105.800000"
    assert by_city["An Giang"]["coordinate_resolution_status"] == (
        "project_city_mismatch"
    )
    assert by_city["An Giang"]["geo_point_id"] is None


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
            "full_location": "Demo street, District A",
            "furniture": "Fully furnished",
            "legal_status": "Ownership certificate",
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
                "eligibility_reason": "coordinate_not_valid",
                "coordinate_quarantine_reason": "outside_city_plausibility_envelope",
                "observation_type": "confirmed_unit",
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
    projects.write_text(
        json.dumps(
            {
                "detail_records": [
                    {
                        "source_project_id": "77",
                        "address": "Demo project address",
                        "num_towers": 3,
                        "completion_year": 2020,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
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
    assert rows[0]["listing_building_tower"] == "A"
    assert rows[0]["listing_floor"] == "12"
    assert rows[0]["listing_full_location"] == "Demo street, District A"
    assert rows[0]["listing_furniture"] == "Fully furnished"
    assert rows[0]["listing_legal_status"] == "Ownership certificate"
    assert rows[0]["project_address"] == "Demo project address"
    assert rows[0]["project_num_towers"] == 3
    assert rows[0]["project_completion_year"] == 2020
    assert rows[0]["quality_reason"] == "coordinate_not_valid"
    assert (
        rows[0]["coordinate_quarantine_reason"] == "outside_city_plausibility_envelope"
    )
    assert rows[0]["observation_type"] == "confirmed_unit"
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


def test_extracted_unit_uses_its_own_configuration_and_review_provenance(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw.json"
    listing = tmp_path / "listing.json"
    observation = tmp_path / "observation.json"
    candidates = tmp_path / "candidates.json"
    projects = tmp_path / "projects.json"
    _write(raw, [{"listing_id": "1", "bedrooms": 3, "bathrooms": 2}])
    _write(listing, [{"listing_id": "1"}])
    _write(
        observation,
        [
            {
                "observation_id": "1:extracted_unit:1",
                "listing_id": "1",
                "city": "Hanoi",
                "district": "District A",
                "eligibility": "clean",
                "target_status": "usable_clean",
                "price_vnd": 4_000_000_000,
                "area_m2": 52,
                "coordinate_quality": "valid",
                "latitude": 21.0,
                "longitude": 105.8,
                "observation_type": "extracted_unit",
                "unit_tuple": {"configuration": "1PN"},
                "semantic_review_label": "inventory_catalog",
                "semantic_review_source": "llm_adjudication",
                "semantic_review_confidence": "high",
                "semantic_review_evidence_codes": ["multiple_units"],
            }
        ],
    )
    candidates.write_text(json.dumps({"candidates": []}), encoding="utf-8")
    projects.write_text(json.dumps({"detail_records": []}), encoding="utf-8")

    result = build_dataset(
        raw_path=raw,
        quality_listing_path=listing,
        quality_observation_path=observation,
        candidates_path=candidates,
        project_records_path=projects,
        output_dir=tmp_path / "out",
    )
    row = json.loads(
        (Path(result["output_dir"]) / "modeling_dataset.json").read_text()
    )["records"][0]
    assert row["bedrooms"] == 1
    assert row["bathrooms"] is None
    assert row["semantic_review_label"] == "inventory_catalog"
    assert row["semantic_review_source"] == "llm_adjudication"
    assert row["semantic_review_confidence"] == "high"
    assert row["semantic_review_evidence_codes"] == ["multiple_units"]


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
