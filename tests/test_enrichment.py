from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from avm.enrichment import (
    HANOI_REFERENCE_LATITUDE,
    HANOI_REFERENCE_LONGITUDE,
    build_v02_rows,
    extract_project_evidence,
    haversine_km,
    select_detail_enrichment_ids,
)


def _canonical_row(listing_id: str = "1") -> dict[str, object]:
    return {
        "source": "mogi",
        "source_listing_id": listing_id,
        "listing_url": "https://mogi.vn/listing-" + listing_id,
        "crawl_timestamp": datetime(2026, 9, 14, tzinfo=UTC),
        "published_at": "01/01/2026",
        "title_raw": "Căn hộ",
        "asking_price_vnd": 5_000_000_000,
        "asking_price_log": 22.3,
        "area_m2": 70.0,
        "bedrooms": 2,
        "bathrooms": 2,
        "location_raw": "Quận Cầu Giấy, Hà Nội",
        "district": "Cầu Giấy",
        "asking_price_per_m2": 70_000_000,
        "card_parser_version": "mogi-card-v1.1.0",
        "detail_parser_version": None,
        "has_detail_validation": False,
        "listing_type": None,
        "out_of_scope_candidate": False,
        "quality_status": "INCLUDED_CARD_ONLY",
        "exclusion_reasons": "[]",
        "primary_exclusion_reason": None,
        "quality_flags": "[]",
        "detail_quality_flags": "[]",
    }


def test_project_mapping_is_conservative_and_does_not_take_target_input() -> None:
    evidence = extract_project_evidence(
        title="Bán căn hộ Vinhomes D'Capital tại Hà Nội",
        listing_url="https://mogi.vn/listing-id1",
    )
    assert evidence["project_canonical"] == "Vinhomes D'Capitale"
    assert evidence["project_source"] == "TITLE_EXPLICIT"
    assert evidence["project_confidence"] == pytest.approx(0.88)
    assert "asking_price" not in extract_project_evidence.__code__.co_varnames


def test_explicit_detail_project_and_spatial_join() -> None:
    detail = SimpleNamespace(
        title_raw="Căn hộ tại Ecolife Capitol",
        url="https://mogi.vn/listing-1",
        description_raw="Mô tả",
        project_name_raw="Ecolife Capitol",
        project_id_raw="prj4778",
        project_source="MOGI_INTERNAL_PRJ_LINK",
        latitude=21.0147853,
        longitude=105.7878805,
        coordinate_source="MOGI_GOOGLE_MAP_EMBED",
        coordinate_hanoi_plausible=True,
    )
    row = build_v02_rows([_canonical_row()], {"1": detail})[0]
    assert row["project_canonical"] == "Ecolife Capitol"
    assert row["project_source"] == "MOGI_INTERNAL_PRJ_LINK"
    assert row["project_id_raw"] == "prj4778"
    assert row["coordinates_missing"] is False
    assert row["distance_to_hanoi_center_km"] > 0
    assert row["has_detail_validation"] is True


def test_haversine_and_coordinate_validation() -> None:
    assert haversine_km(
        HANOI_REFERENCE_LATITUDE,
        HANOI_REFERENCE_LONGITUDE,
        HANOI_REFERENCE_LATITUDE,
        HANOI_REFERENCE_LONGITUDE,
    ) == pytest.approx(0)
    assert (
        haversine_km(200, 105, HANOI_REFERENCE_LATITUDE, HANOI_REFERENCE_LONGITUDE)
        is None
    )
    assert (
        haversine_km(None, 105, HANOI_REFERENCE_LATITUDE, HANOI_REFERENCE_LONGITUDE)
        is None
    )


def test_detail_selection_is_bounded_and_excludes_existing_ids() -> None:
    rows = [
        {
            "source_listing_id": str(index),
            "district": "Cầu Giấy" if index % 2 else "Ba Đình",
            "asking_price_vnd": 5_000_000_000 + index * 100_000_000,
            "area_m2": 70.0 + index,
        }
        for index in range(100)
    ]
    selected = select_detail_enrichment_ids(
        rows, existing_detail_ids={"0", "1"}, max_requests=80
    )
    assert len(selected) == 80
    assert not {"0", "1"} & set(selected)
    assert selected == select_detail_enrichment_ids(
        rows, existing_detail_ids={"0", "1"}, max_requests=80
    )
