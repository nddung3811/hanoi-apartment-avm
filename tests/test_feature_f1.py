from __future__ import annotations

import copy

import pytest

from avm.modeling.feature_f1 import (
    assert_feature_view_safe,
    build_feature_f1_view,
    extract_area_basis_mentions_from_html,
    normalize_building_tower_claim,
    normalize_floor_claim,
    normalize_furnishing_claim,
    normalize_legal_claim,
    normalize_orientation,
    resolve_area_basis,
    summarize_feature_coverage,
)


def _candidate_row(
    observation_id: str,
    *,
    listing_id: str | None = None,
    project: bool = True,
    floor: str | None = "12",
    furniture: str | None = "Đầy đủ",
    legal: str | None = "Sổ đỏ",
    house_orientation: str | None = "Đông",
    balcony_orientation: str | None = "Tây Bắc",
    tower: str | None = "Tòa A1",
    area: float | None = 50.0,
    cluster: str | None = None,
) -> dict:
    project_id = "batdongsan:pj6001" if project else None
    metadata = (
        {
            "source_project_id": "6001",
            "provenance": {
                "source_project_id": "6001",
                "snapshot_path": "pj6001-abcd1234.html",
                "snapshot_sha256": "project-snapshot-hash",
            },
        }
        if project
        else None
    )
    return {
        "observation_id": observation_id,
        "source_listing_id": listing_id or f"listing-{observation_id}",
        "project_id": project_id,
        "project_match_method": "explicit_project_href" if project else None,
        "project_match_confidence": 1.0 if project else None,
        "project_metadata": metadata,
        "listing_floor": floor,
        "listing_furniture": furniture,
        "listing_legal_status": legal,
        "listing_house_orientation": house_orientation,
        "listing_balcony_orientation": balcony_orientation,
        "listing_building_tower": tower,
        "area_m2": area,
        "city": "Nguồn TP A",
        "district": "Quận Nguồn",
        "bedrooms": 2,
        "bathrooms": 1,
        "asking_price_vnd": 2_000_000_000,
        "property_cluster_id": cluster or f"cluster-{observation_id}",
    }


def _modeling_row(candidate: dict) -> dict:
    return {
        "observation_id": candidate["observation_id"],
        "source_listing_id": candidate["source_listing_id"],
        "city": candidate["city"],
        "district": candidate["district"],
        "area_m2": candidate["area_m2"],
        "bedrooms": candidate["bedrooms"],
        "bathrooms": candidate["bathrooms"],
        "asking_price_vnd": candidate["asking_price_vnd"],
        "property_cluster_id": candidate["property_cluster_id"],
    }


def _fixture_view() -> tuple[dict, dict, dict, dict, dict, dict, dict]:
    candidates = [
        _candidate_row("obs-1", listing_id="duplicate-listing", cluster="cluster-1"),
        _candidate_row(
            "obs-2", listing_id="duplicate-listing", floor="18", cluster="cluster-2"
        ),
        _candidate_row("obs-3", project=False, floor=None, furniture=None, area=None),
        _candidate_row("obs-4", legal="Đang chờ sổ", cluster="cluster-4"),
    ]
    modeling_view = {"records": [_modeling_row(row) for row in candidates]}
    cohort = {
        "eligible_rows": 4,
        "partitions": {
            "train": {"b_ids": ["obs-1", "obs-2"], "a_ids": ["obs-1"]},
            "validation": {"b_ids": ["obs-3"], "a_ids": []},
            "test": {"b_ids": ["obs-4"], "a_ids": ["obs-4"]},
        },
    }
    candidate_dataset = {"records": candidates}
    input_hashes = {
        "candidate_dataset_sha256": "candidate-hash",
        "snapshot_cohort_sha256": "cohort-hash",
    }
    listing_refs = {
        row["observation_id"]: {
            "path": f"data/raw/detail_html/{row['observation_id']}.html",
            "sha256": f"listing-hash-{row['observation_id']}",
            "verified": True,
        }
        for row in candidates
    }
    project_refs = {
        "6001": {
            "path": "data/raw/project_html/pj6001-abcd1234.html",
            "sha256": "project-snapshot-hash",
            "verified": True,
            "snapshot_basename": "pj6001-abcd1234.html",
        }
    }
    area_resolutions = {
        "obs-1": {"value": "gross", "status": "explicit", "confidence": "high"}
    }
    return (
        modeling_view,
        cohort,
        candidate_dataset,
        input_hashes,
        listing_refs,
        project_refs,
        area_resolutions,
    )


def test_claim_normalizers_keep_source_claim_semantics_and_reject_ambiguity():
    assert normalize_floor_claim("Tầng 15") == (
        15,
        "source_listing_floor_number",
        "medium",
    )
    assert normalize_floor_claim("cao")[0] == "high_unspecified"
    assert normalize_furnishing_claim("Đầy đủ")[0] == "fully_furnished"
    assert normalize_furnishing_claim("Đầy đủ, không nội thất")[0] is None
    legal, status, _confidence = normalize_legal_claim("Sổ đỏ chính chủ")
    assert legal == ["certificate_claim"]
    assert status == "ad_claim_only_unverified"
    pending, pending_status, _confidence = normalize_legal_claim("Đang chờ sổ")
    assert pending == ["pending_certificate_claim"]
    assert pending_status == "ad_claim_only_unverified"
    assert normalize_orientation("Đông Bắc")[0] == "NE"
    assert normalize_orientation("Đông hoặc Tây")[0] is None
    assert normalize_building_tower_claim("Tòa A1")[0] == "toa:A1"
    assert normalize_building_tower_claim("Tòa A1, Block B2")[0] is None


def test_area_basis_parser_uses_visible_explicit_labels_and_requires_area_match():
    html = """
    <div>Diện tích 50 m² thông thủy</div>
    <script>100 m2 tim tuong</script>
    <div>Diện tích 55 m2 tim tường/thông thủy</div>
    """
    mentions = extract_area_basis_mentions_from_html(html)
    assert ("50", "net") in mentions
    assert not any(area == "100" for area, _basis in mentions)
    assert resolve_area_basis(mentions, 50.0) == (
        "net",
        "explicit_area_basis_matched_to_observation_area",
        "high",
    )
    conflict = extract_area_basis_mentions_from_html("<p>50/50 m2 (gross/net)</p>")
    assert resolve_area_basis(conflict, 50.0)[0] is None


def test_builder_preserves_ids_partitions_a_subset_and_source_city_without_target():
    modeling, cohort, candidate, hashes, listing_refs, project_refs, area = (
        _fixture_view()
    )
    modeling["records"][0]["city"] = "Accepted Modeling City"
    modeling["records"][0]["district"] = None
    view = build_feature_f1_view(
        modeling,
        cohort,
        candidate,
        input_hashes=hashes,
        listing_snapshot_refs=listing_refs,
        project_snapshot_refs=project_refs,
        area_basis_resolutions=area,
    )
    rows = {row["observation_id"]: row for row in view["records"]}
    assert list(rows) == ["obs-1", "obs-2", "obs-3", "obs-4"]
    assert rows["obs-1"]["partition"] == rows["obs-2"]["partition"] == "train"
    assert rows["obs-3"]["partition"] == "validation"
    assert rows["obs-4"]["partition"] == "test"
    assert rows["obs-1"]["in_A_subset"] is True
    assert rows["obs-2"]["in_A_subset"] is False
    assert rows["obs-1"]["base_features"]["city"] == "Accepted Modeling City"
    assert rows["obs-1"]["base_features"]["district"] is None
    assert (
        rows["obs-1"]["features"]["listing_floor_claim"]["resolution_status"]
        == "listing_source_conflict"
    )
    assert rows["obs-2"]["features"]["listing_floor_claim"]["value"] is None
    assert (
        rows["obs-1"]["features"]["listing_legal_claim"]["evidence"][
            "verified_legal_status"
        ]
        is False
    )
    assert rows["obs-4"]["features"]["listing_legal_claim"]["value"] == [
        "pending_certificate_claim"
    ]
    assert rows["obs-1"]["features"]["area_basis"]["value"] == "gross"
    assert rows["obs-3"]["features"]["project_id"]["value"] is None
    assert rows["obs-3"]["features"]["listing_floor_claim"]["value"] is None
    assert rows["obs-1"]["features"]["project_id"]["value"] == "batdongsan:pj6001"
    assert (
        rows["obs-1"]["features"]["project_building_tower_key"]["value"]
        == "batdongsan:pj6001::toa:A1"
    )
    assert rows["obs-1"]["features"]["train_project_cluster_support_log1p"][
        "value"
    ] == pytest.approx(1.0986122886681096)
    assert view["target_included"] is False
    assert view["price_text_or_url_included"] is False
    assert_feature_view_safe(view)

    coverage = summarize_feature_coverage(view)
    assert coverage["rows"] == 4
    assert coverage["features"]["listing_floor_claim"]["missing"] == 3
    assert coverage["by_city"]["Nguồn TP A"]["project_id"]["rows"] == 3
    assert coverage["by_city"]["Accepted Modeling City"]["project_id"]["rows"] == 1


def test_builder_rejects_duplicate_ids_and_unverified_project_sources():
    modeling, cohort, candidate, hashes, listing_refs, project_refs, area = (
        _fixture_view()
    )
    duplicate = copy.deepcopy(modeling)
    duplicate["records"].append(copy.deepcopy(duplicate["records"][0]))
    with pytest.raises(ValueError, match="duplicate observation_id"):
        build_feature_f1_view(
            duplicate,
            cohort,
            candidate,
            input_hashes=hashes,
            listing_snapshot_refs=listing_refs,
            project_snapshot_refs=project_refs,
            area_basis_resolutions=area,
        )

    unverified_projects = {"6001": {**project_refs["6001"], "verified": False}}
    view = build_feature_f1_view(
        modeling,
        cohort,
        candidate,
        input_hashes=hashes,
        listing_snapshot_refs=listing_refs,
        project_snapshot_refs=unverified_projects,
        area_basis_resolutions=area,
    )
    first = view["records"][0]
    assert first["features"]["project_id"]["value"] is None
    assert first["features"]["project_building_tower_key"]["value"] is None
    assert first["features"]["train_project_cluster_support_log1p"]["value"] is None


def test_safety_gate_rejects_price_urls_and_unredacted_text():
    with pytest.raises(ValueError, match="Forbidden feature-view keys"):
        assert_feature_view_safe({"records": [{"asking_price_vnd": 1}]})
    with pytest.raises(ValueError, match="price-like text or a URL"):
        assert_feature_view_safe({"records": [{"feature": {"value": "2 tỷ"}}]})
    with pytest.raises(ValueError, match="price-like text or a URL"):
        assert_feature_view_safe(
            {"records": [{"feature": {"value": "https://example.test"}}]}
        )
