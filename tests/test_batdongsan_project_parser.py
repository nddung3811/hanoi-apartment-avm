import json
import unicodedata
from pathlib import Path

import pytest

from avm.parsing.batdongsan_project import (
    PARSER_VERSION,
    parse_project_detail,
    parse_project_directory,
)
from avm.parsing.project_field_extraction import (
    _nested_masterplan_component_units,
    _unit_count_exceeds_floor_capacity,
)

DIRECTORY_URL = "https://batdongsan.com.vn/du-an-bat-dong-san"
PROJECT_URL = "https://batdongsan.com.vn/du-an-can-ho-chung-cu-ha-noi/green-home-pj6277"
FIXTURES = Path(__file__).parent / "fixtures"


def test_directory_accepts_projects_and_ignores_listings_or_other_hosts() -> None:
    html = """
    <section class="project-card">
      <h3>Green Home</h3>
      <a href="/du-an-can-ho-chung-cu-ha-noi/green-home-pj6277">Xem dự án</a>
    </section>
    <a href="https://batdongsan.com.vn/du-an-can-ho-chung-cu-hn/green-home-pj6277">
      Duplicate
    </a>
    <a href="/ban-can-ho-chung-cu/green-home-pr6277">Listing</a>
    <a href="https://example.com/other-project-pj999">Other site</a>
    <a href="/du-an-can-ho-chung-cu-hn/no-name-pj7000"></a>
    """

    rows = parse_project_directory(html, DIRECTORY_URL)

    assert [row["source_project_id"] for row in rows] == ["6277", "7000"]
    assert rows[0]["source"] == "batdongsan"
    assert rows[0]["source_url"].endswith("green-home-pj6277")
    assert rows[0]["name"] == "Green Home"
    assert rows[0]["field_evidence"]["name"]["source"] == "card_h3"
    assert rows[1]["name"] is None
    assert rows[1]["missing_fields"] == ["name"]
    assert "price" not in rows[0]


def test_project_detail_extracts_explicit_metadata_with_evidence() -> None:
    html = """
    <main>
      <h1>Green Home Residence</h1>
      <dl class="project-facts">
        <div><dt>Địa chỉ</dt><dd>Phường An Phú, Thành phố Thủ Đức</dd></div>
        <div><dt>Chủ đầu tư pháp lý</dt><dd>Công ty TNHH Green Home Việt Nam</dd></div>
        <div><dt>Trạng thái</dt><dd>Đang bàn giao</dd></div>
        <div><dt>Số tòa</dt><dd>5 tòa</dd></div>
        <div><dt>Số căn</dt><dd>1.200 căn</dd></div>
      </dl>
      <section data-field="description">
        Khu căn hộ có vị trí thuận tiện.
      </section>
      <section class="project-amenities">
        <ul><li>Hồ bơi</li><li>Phòng gym</li></ul>
      </section>
    </main>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["source_project_id"] == "6277"
    assert record["name"] == "Green Home Residence"
    assert record["title"] == "Green Home Residence"
    assert record["location"] == "Phường An Phú, Thành phố Thủ Đức"
    assert record["developer_legal_entity"] == "Công ty TNHH Green Home Việt Nam"
    assert record["status"] == "Đang bàn giao"
    assert record["scale"] == {
        "number_of_towers": "5 tòa",
        "number_of_units": "1.200 căn",
    }
    assert record["amenities"] == ["Hồ bơi", "Phòng gym"]
    assert record["status"] == "Đang bàn giao"
    assert record["field_evidence"]["developer_legal_entity"]["source"].startswith(
        "label:"
    )
    assert record["source_fields"]["location"].startswith("label:")
    assert record["missing_fields"] == []
    assert record["provenance"]["parser_version"] == PARSER_VERSION
    assert not any("price" in key.lower() for key in record)


def test_real_project_layout_claims_and_filters_sensitive_feature_text() -> None:
    html = (FIXTURES / "batdongsan_project_detail_layouts.html").read_text(
        encoding="utf-8"
    )

    record = parse_project_detail(html, PROJECT_URL)

    assert record["location"] == "Phường An Phú, Thành phố Thủ Đức"
    assert record["field_evidence"]["location"]["source"] == (
        "selector:.re__project-address"
    )
    assert record["field_conflicts"]["location"] == record["field_claims"]["location"]
    assert [claim["source"] for claim in record["field_claims"]["location"]] == [
        "selector:.re__project-address",
        "label:Địa chỉ",
    ]

    assert record["status"] is None
    assert [claim["source"] for claim in record["field_claims"]["status"]] == [
        "selector:.re__prj-tag-info",
        "selector:.re__prj-tag-info",
        "label:Trạng thái",
    ]
    assert record["field_conflicts"]["status"] == record["field_claims"]["status"]
    assert record["field_review_reasons"]["status"] == ["status_ambiguous"]
    assert "status" in record["missing_fields"]
    assert record["status_claim_review_status"] == "unverified"

    assert record["description"] == ("Giới thiệu Khu căn hộ mẫu có công viên nội khu.")
    assert record["amenities"] == ["Hồ bơi", "Phòng gym"]
    feature_text = " ".join([record["description"], *record["amenities"]])
    for excluded in ("bản đồ", "hotline", "0900", "đăng ký", "giá bán", "tỷ"):
        assert excluded not in feature_text.casefold()

    assert record["developer_claim_raw"] == "Công ty Mẫu"
    assert record["developer_legal_role_status"] == "unverified"
    assert record["provenance"]["parser_version"] == PARSER_VERSION


def test_all_audited_project_conflict_ids_keep_both_claims() -> None:
    html = (FIXTURES / "batdongsan_project_detail_layouts.html").read_text(
        encoding="utf-8"
    )
    conflicts = json.loads(
        (FIXTURES / "batdongsan_project_conflict_ids.json").read_text(encoding="utf-8")
    )
    project_path = PROJECT_URL.rsplit("-pj", maxsplit=1)[0]

    assert len(conflicts["project_ids"]) == 9
    for project_id in conflicts["project_ids"]:
        record = parse_project_detail(html, f"{project_path}-pj{project_id}")
        assert {claim["source"] for claim in record["field_claims"]["location"]} == {
            "selector:.re__project-address",
            "label:Địa chỉ",
        }
        assert {claim["source"] for claim in record["field_claims"]["status"]} == {
            "selector:.re__prj-tag-info",
            "label:Trạng thái",
        }
        assert set(record["field_conflicts"]) >= {"location", "status"}
        assert record["status"] is None
        assert record["field_review_reasons"]["status"] == ["status_ambiguous"]


def test_status_placeholder_stays_a_raw_claim_and_remains_missing() -> None:
    html = """
    <h1>Sample Project</h1>
    <div class="re__prj-tag-info"><label>Đang cập nhật</label></div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["status"] is None
    assert record["field_claims"]["status"] == [
        {
            "value": "Đang cập nhật",
            "source": "selector:.re__prj-tag-info",
        }
    ]
    assert record["field_review_reasons"]["status"] == ["status_placeholder"]
    assert "status" in record["missing_fields"]


def test_description_rejects_contact_number_split_across_text_blocks() -> None:
    html = """
    <h1>Sample Project</h1>
    <div class="js__prj-detail-content">
      <p>0900</p>
      <p>000000</p>
      <p>Safe feature text.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["description"] is None
    assert "description" in record["missing_fields"]


def test_project_detail_keeps_missing_fields_explicit_and_does_not_parse_price() -> (
    None
):
    html = """
    <html><head><title>Small Project | Batdongsan</title></head>
    <body><p>Giá từ 3 tỷ đồng</p></body></html>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["title"] == "Small Project | Batdongsan"
    assert record["location"] is None
    assert record["developer_legal_entity"] is None
    assert record["scale"] is None
    assert record["amenities"] is None
    assert "location" in record["missing_fields"]
    assert "developer_legal_entity" in record["missing_fields"]
    assert not any("price" in key.lower() for key in record)


def test_project_detail_prefers_value_cell_over_label_cell() -> None:
    html = """
    <h1>FourS Tower</h1>
    <table><tbody class="re__project-attr">
      <tr><td class="re__attr-item-label" itemprop="name"><h4>Số căn hộ</h4></td>
          <td class="re__attr-item-value" itemprop="value">1.281 căn</td></tr>
      <tr><td class="re__attr-item-label" itemprop="name"><h4>Số tòa</h4></td>
          <td class="re__attr-item-value" itemprop="value">3 tòa</td></tr>
      <tr><td class="re__attr-item-label" itemprop="name"><h4>Chủ đầu tư</h4></td>
          <td class="re__attr-item-value" itemprop="value">Tập đoàn Sun Group</td></tr>
    </tbody></table>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["developer_legal_entity"] == "Tập đoàn Sun Group"
    assert record["scale"] == {
        "number_of_units": "1.281 căn",
        "number_of_towers": "3 tòa",
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/project-pj6277",
        "https://batdongsan.com.vn/ban-can-ho/green-home-pr6277",
        "https://batdongsan.com.vn/du-an/green-home",
    ],
)
def test_detail_rejects_non_project_urls(url: str) -> None:
    with pytest.raises(ValueError, match="Batdongsan project URL"):
        parse_project_detail("<h1>Not a project</h1>", url)


def test_directory_ignores_invalid_source_url_and_malformed_links() -> None:
    html = '<a href="/project-pj12">No valid ID suffix</a>'

    assert parse_project_directory(html, "https://example.com/directory") == []


def test_main_project_status_excludes_related_project_cards() -> None:
    html = """
    <h1>Main project</h1>
    <div class="project-main-info">
      <div class="re__prj-tag-info"><label>Đã bàn giao</label></div>
    </div>
    <div class="re__prj-card-compact">
      <div class="re__prj-tag-info"><label>Đang mở bán</label></div>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["status"] == "Đã bàn giao"
    assert record["field_claims"]["status"] == [
        {"value": "Đã bàn giao", "source": "selector:.re__prj-tag-info"}
    ]


def test_main_project_placeholder_does_not_use_related_status() -> None:
    html = """
    <h1>Main project</h1>
    <div class="project-main-info">
      <div class="re__prj-tag-info"><label>Đang cập nhật</label></div>
    </div>
    <div class="re__prj-card-compact">
      <div class="re__prj-tag-info"><label>Đã bàn giao</label></div>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["status"] is None
    assert record["field_review_reasons"]["status"] == ["status_placeholder"]


def test_project_scale_extracts_typed_values_with_raw_evidence() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-address">Phường A, Hà Nội</div>
    <div class="re__project-box-item"><label>Quy mô</label>
      <span>Gồm 4 tòa tháp cao 20 tầng nổi, 02 tầng hầm, 1.281 căn hộ</span>
    </div>
    <div class="re__project-box-item"><label>Diện tích khu đất</label>
      <span>1,8 ha</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["address"] == "Phường A, Hà Nội"
    assert record["num_towers"] == 4
    assert record["num_floors"] == 20
    assert record["total_units"] == 1281
    assert record["land_area"] == 18000
    assert record["field_extraction_status"]["num_floors"] == "parsed"
    assert record["field_claims"]["num_floors"][0]["source"] == "scale.raw"


def test_project_scale_keeps_conflicting_tower_counts_for_review() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="re__project-box-item"><label>Quy mô</label>
      <span>Gồm 4 tòa tháp căn hộ cao 20 tầng nổi</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert {claim["value"] for claim in record["field_claims"]["num_towers"]} == {
        3,
        4,
    }


def test_project_years_keep_planned_and_phase_claims_out_of_canonical_values() -> None:
    html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      <p>Dự án đã khởi công vào năm 2021.</p>
      <p>Dự kiến hoàn thành phần hầm năm 2023.</p>
      <p>Dự kiến bàn giao vào năm 2026.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["construction_start_year"] == 2021
    assert record["completion_year"] is None
    assert record["handover_year"] is None
    assert record["field_claims"]["handover_year"][0]["temporal_status"] == "planned"
    assert (
        record["field_extraction_status"]["handover_year"] == "present_text_candidate"
    )


def test_floor_range_is_not_a_single_project_floor_count() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-box-item"><label>Quy mô</label>
      <span>14 tòa tháp cao từ 24 đến 29 tầng</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 14
    assert record["num_floors"] is None
    assert record["field_extraction_status"]["num_floors"] == "present_ambiguous"


def test_repeated_tower_subcounts_are_not_mistaken_for_total() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-box-item"><label>Quy mô</label>
      <span>1 tòa cao 35 tầng và 1 tòa cao 50 tầng</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_tower_or_phase_milestone_does_not_become_project_year() -> None:
    html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      <p>Khối C đã đưa vào sử dụng từ đầu năm 2019.</p>
      <p>Phân khu Marina Villas, Zone 8 đã bàn giao năm 2020.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["completion_year"] is None
    assert record["handover_year"] is None
    assert record["field_claims"]["completion_year"][0]["scope"] == (
        "component_or_phase"
    )
    assert record["field_claims"]["handover_year"][0]["scope"] == ("component_or_phase")


def test_combining_unicode_keeps_year_evidence_aligned_with_source() -> None:
    sentence = unicodedata.normalize(
        "NFD", "Dự án đã chính thức khởi công vào tháng 8/2025."
    )
    html = f'<h1>Project</h1><div class="js__prj-detail-content">{sentence}</div>'

    record = parse_project_detail(html, PROJECT_URL)

    assert record["construction_start_year"] == 2025
    raw = record["field_claims"]["construction_start_year"][0]["raw"]
    assert "khởi công" in unicodedata.normalize("NFC", raw)
    assert "2025" in raw


def test_road_milestones_do_not_become_apartment_project_years() -> None:
    html = """
    <h1>Apartment project</h1>
    <div class="js__prj-detail-content">
      <p>Lễ khởi công đường Vành đai 3 diễn ra ngày 24/9/2022.</p>
      <p>Hai tuyến đường này hoàn thành vào năm 2025.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["construction_start_year"] is None
    assert record["completion_year"] is None
    assert record["field_claims"]["construction_start_year"][0]["scope"] == (
        "external_infrastructure"
    )


def test_numbered_zone_and_system_completion_stay_component_claims() -> None:
    html = """
    <h1>Apartment project</h1>
    <div class="js__prj-detail-content">
      <p>Khu 1, Khu 2 da hoan thien dua vao su dung vao nam 2016.</p>
      <p>He thong bai do xe da hoan thanh vao nam 2020.</p>
    </div>
    """
    record = parse_project_detail(html, PROJECT_URL)

    assert record["completion_year"] is None
    assert {claim["scope"] for claim in record["field_claims"]["completion_year"]} == {
        "component_or_phase"
    }


def test_status_year_after_tower_or_document_detail_is_not_project_handover() -> None:
    for status, expected_scope in (
        ("Da ban giao Thang 10/2022: ban giao toa SA2", "component_or_phase"),
        ("Da ban giao 7/2023: Da ban giao so hong", "legal_document"),
        ("Da ban giao 2/2024: mo ban dot moi", "sales_update"),
        ("Da ban giao 2/2024: dang ban nhung can cuoi", "sales_update"),
        ("Da ban giao Hoan thanh toan bo nam 2016", "other_status_event"),
        ("Da ban giao Da dua vao van hanh tu thang 4/2023", "other_status_event"),
    ):
        html = (
            '<h1>Project</h1><div class="project-main-info">'
            f'<div class="re__prj-tag-info"><label>{status}</label></div></div>'
        )
        record = parse_project_detail(html, PROJECT_URL)
        assert record["handover_year"] is None
        assert record["field_claims"]["handover_year"][0]["scope"] == expected_scope


def test_other_project_comparison_table_does_not_supply_target_year() -> None:
    html = """
    <h1>Target project</h1>
    <div class="js__prj-detail-content">
      <p>Target project du kien ban giao nam 2027.</p>
      <table><tr><th>Du an</th><th>Tien do</th></tr>
        <tr><td>Other project</td><td>Da ban giao nam 2021</td></tr>
      </table>
    </div>
    """
    record = parse_project_detail(html, PROJECT_URL)

    assert record["handover_year"] is None
    assert [claim["value"] for claim in record["field_claims"]["handover_year"]] == [
        2027
    ]


def test_floor_total_is_not_lost_because_basement_follows_it() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>Toa nha 25 tang, 2 tang ham, 4 tang thuong mai va 21 tang can ho</span>
    </div>
    """
    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_floors"] == 25
    assert {c["value"] for c in record["field_claims"]["num_floors"]} == {
        25,
        4,
        21,
    }


def test_floor_components_and_non_apartment_units_are_candidates_only() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>1 tang ham, 1 tang thuong mai, 12 tang can ho,
      104 can nha lien ke</span>
    </div>
    """
    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_floors"] is None
    assert record["total_units"] is None
    assert record["field_claims"]["total_units"][0]["scope"] == ("non_apartment_units")


def test_commercial_floor_area_is_not_land_area() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>234 can biet thu; 5.000 m2 tong dien tich san thuong mai</span>
    </div>
    """
    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


def test_approximate_counts_remain_candidates() -> None:
    html = """
    <h1>Project</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>Khoang 5 toa va gan 500 can ho</span>
    </div>
    """
    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["total_units"] is None
    assert record["field_claims"]["num_towers"][0]["scope"] == "approximate"
    assert record["field_claims"]["total_units"][0]["scope"] == "approximate"


def test_explicit_project_totals_in_description_are_promoted() -> None:
    html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      Du an co quy mo gom 6 toa, cung cap 2.040 can ho tren khu dat 18.500 m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 6
    assert record["total_units"] == 2040
    assert record["land_area"] == 18500
    for field in ("num_towers", "total_units", "land_area"):
        assert record["field_extraction_status"][field] == "parsed"
        assert record["field_claims"][field][0]["scope"] == ("project_total_explicit")


def test_component_counts_and_non_land_areas_in_description_are_not_promoted() -> None:
    html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      Moi block co 20 can ho tren mot tang. Dien tich cay xanh 8.000 m2,
      tong dien tich san xay dung 120.000 m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["land_area"] is None
    assert record["field_extraction_status"]["total_units"] == (
        "present_text_candidate"
    )


def test_parent_city_tower_count_is_not_assigned_to_child_building() -> None:
    html = """
    <h1>N03-T8 Ngoại Giao Đoàn</h1>
    <div class="js__prj-detail-content">
      Khu đô thị Ngoại Giao Đoàn gồm 23 tòa chung cư cao cấp.
      Tòa nhà N03-T8 nằm trong khu đô thị này.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert any(
        claim["value"] == 23 and claim["scope"] != "project_total_explicit"
        for claim in record["field_claims"]["num_towers"]
    )


def test_peer_project_and_subproject_tower_counts_are_not_promoted() -> None:
    html = """
    <h1>The Emerald Boulevard</h1>
    <div class="js__prj-detail-content">
      The Origami có quy mô 21 tháp trong đại đô thị Vinhomes Grand Park.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None


def test_units_per_floor_and_enumerated_low_rise_units_are_not_total_units() -> None:
    html = """
    <h1>Khu nhà ở số 6 Đội Nhân</h1>
    <div class="js__prj-detail-content">
      Dự án thiết kế 6 căn hộ trên 1 sàn.
      Liền kề có số căn 144 căn, bao gồm: + 30 căn mặt tiền 6m.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    scopes = {claim["scope"] for claim in record["field_claims"]["total_units"]}
    assert "per_component" in scopes or "non_apartment_units" in scopes


def test_explicit_apartment_subtotal_can_be_parsed_from_product_breakdown() -> None:
    html = """
    <h1>Sophia Center</h1>
    <div class="js__prj-detail-content">
      Sophia Center có 353 sản phẩm, gồm 324 căn hộ, 23 gian thương mại
      và 6 căn shophouse.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 324


def test_land_area_excludes_landscaping_and_community_facility_subareas() -> None:
    html = """
    <h1>Citi Alto</h1>
    <div class="js__prj-detail-content">
      Citi Alto dành 7.800m2 diện tích khu đất cho cảnh quan và tiện ích.
      Diện tích sinh hoạt cộng đồng là 134,4m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


def test_generic_total_area_and_parent_city_area_are_not_project_land_area() -> None:
    generic_html = """
    <h1>The Felix</h1>
    <div class="js__prj-detail-content">
      Dự án có tổng diện tích 9.465m2.
    </div>
    """
    parent_html = """
    <h1>Udic Westlake</h1>
    <div class="js__prj-detail-content">
      Udic Westlake nằm trên khu đất rộng 394,135ha, thuộc Khu đô thị Ciputra.
    </div>
    """

    generic = parse_project_detail(generic_html, PROJECT_URL)
    parent = parse_project_detail(parent_html, PROJECT_URL)

    assert generic["land_area"] is None
    assert parent["land_area"] is None


def test_explicit_target_project_land_area_is_still_promoted() -> None:
    html = """
    <h1>Sora Gardens 2</h1>
    <div class="js__prj-detail-content">
      Sora Gardens 2 có diện tích khu đất 7.948m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 7948


def test_tower_parent_subproject_count_is_not_promoted() -> None:
    html = """
    <h1>Vinhomes Star City</h1>
    <div class="js__prj-detail-content">
      The Royal Residences la phan khu tai Vinhomes Star City, gom 13 block.
      Quy hoach: + 3 toa K-Park + 4 toa The Kyoto + 3 toa The Sentosa.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None


def test_tower_subtotals_are_not_promoted_as_a_project_total() -> None:
    html = """
    <h1>Mandarin Garden 2</h1>
    <div class="js__prj-detail-content">
      Du an gom 2 toa chung cu. Quy mo: + 2 toa cao 30 tang + 2 toa cao 25 tang.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None


def test_tower_count_must_agree_with_listed_building_ranges() -> None:
    html = """
    <h1>Khu do thi My Dinh I</h1>
    <div class="js__prj-detail-content">
      Du an co 17 toa chung cu ky hieu A1 den A3, B1 den B6, C1 den C7.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None


def test_different_block_and_tower_counts_need_review() -> None:
    html = """
    <h1>Imperia An Phu</h1>
    <div class="js__prj-detail-content">
      Imperia An Phu gom 4 block co 10 thap cao 23 - 28 tang.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_townhouse_blocks_are_not_counted_as_apartment_towers() -> None:
    html = """
    <h1>Son Tra Ocean View</h1>
    <div class="js__prj-detail-content">
      Son Tra Ocean View gom 12 block nha pho tren khuon vien 10ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None


def test_unit_types_per_floor_and_list_items_are_not_project_totals() -> None:
    html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      San pham du an bao gom - 42 can ho 92m2 - 42 can ho 112m2 - 14 can ho 212m2.
    </div>
    """
    per_floor_html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      Tong so 16 can ho tren moi tang.
    </div>
    """

    listed = parse_project_detail(html, PROJECT_URL)
    per_floor = parse_project_detail(per_floor_html, PROJECT_URL)

    assert listed["total_units"] is None
    assert per_floor["total_units"] is None


def test_total_apartments_with_a_low_rise_subtotal_is_not_promoted() -> None:
    html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      Tong so can ho: 532 can ho. Trong do co 98 can nha lien ke.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None


def test_lower_bound_land_area_is_not_saved_as_an_exact_measurement() -> None:
    html = """
    <h1>Project</h1>
    <div class="js__prj-detail-content">
      Du an duoc quy hoach tren quy dat rong hon 1ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_claims"]["land_area"][0]["scope"] == "approximate"


def test_land_area_allocation_conflict_is_left_for_review() -> None:
    html = """
    <h1>The King Tower</h1>
    <div class="js__prj-detail-content">
      Du an co quy mo 18.025m2, trong do: Dien tich dat o 5.356,7m2,
      dien tich dat hon hop 8.797,2m2, dat giao thong 3.848,2m2,
      dat cay xanh 142,9m2 va dat bai do xe 105m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_conflicting_exact_land_plot_measurements_are_left_for_review() -> None:
    html = """
    <h1>Park View Apartment</h1>
    <div class="js__prj-detail-content">
      Du an nam tren khu dat rong 1,1ha. Dien tich khu dat: 7.269,2m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_construction_plot_area_is_not_promoted_as_total_land_area() -> None:
    html = """
    <h1>Riverpark Residence</h1>
    <div class="js__prj-detail-content">
      Khu dat rong 16.747m2. Dien tich dat danh cho cong trinh la 6.799m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


def test_phase_unit_counts_are_not_promoted_as_parent_project_total() -> None:
    html = """
    <h1>Hong Ha Eco City</h1>
    <div class="js__prj-detail-content">
      Xay dung nha o xa hoi - giai doan 1. Du an tai o dat N05 se cung cap
      336 can ho. Nang tong so can ho cua du an trong giai doan 1 len 890.
      Xay dung nha o thuong mai - giai doan 2 gom 8 toa nha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert all(
        claim["scope"] in {"per_component", "component_or_phase"}
        for claim in record["field_claims"]["total_units"]
    )


@pytest.mark.parametrize(
    "claim",
    [
        "Du an co tong cong 700 can ho va phong khach san.",
        "Du an co 903 can ho chung cu va officetel.",
    ],
)
def test_mixed_apartment_and_hotel_or_officetel_totals_need_review(claim: str) -> None:
    html = f"""
    <h1>Mixed Project</h1>
    <div class="js__prj-detail-content">{claim}</div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_structured_total_conflicting_with_apartment_subcount_needs_review() -> None:
    html = """
    <h1>The Aspira</h1>
    <dl class="project-facts">
      <div><dt>So can</dt><dd>1.212 can</dd></div>
    </dl>
    <div class="js__prj-detail-content">
      Du an cung cap 1.204 can ho de o va 08 can ho thuong mai.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_count_stays_valid_when_hotel_rooms_are_listed_separately() -> None:
    html = """
    <h1>TTC Plaza Da Nang</h1>
    <div class="js__prj-detail-content">
      Du an co 126 can ho luu tru, 150 phong khach san va van phong cho thue.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 126


def test_units_for_a_named_child_tower_are_not_parent_project_total() -> None:
    html = """
    <h1>Diamond Island</h1>
    <div class="js__prj-detail-content">
      Thap Bahamas tai Dao Kim Cuong Diamond Island gom co 209 can ho.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None


def test_apartment_total_after_enumerated_blocks_stays_project_level() -> None:
    html = """
    <h1>Eco Xuan Lai Thieu</h1>
    <div class="js__prj-detail-content">
      Du an Eco Xuan gom 3 block A, B, C, cung cap tong cong 740 can ho.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 740


def test_land_area_in_hectares_with_implausible_magnitude_needs_review() -> None:
    html = """
    <h1>The Terra An Hung</h1>
    <div class="js__prj-detail-content">
      The Terra An Hung duoc trien khai tren quy dat 35.574ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"
    assert record["field_claims"]["land_area"][0]["scope"] == ("implausible_magnitude")


def test_land_use_subareas_for_golf_and_school_are_not_project_land_area() -> None:
    golf_html = """
    <h1>Vinhomes Royal Island</h1>
    <div class="js__prj-detail-content">
      Dat san golf: 159ha nam giua trung tam dao, chiem hon 28%.
    </div>
    """
    school_html = """
    <h1>Chung cu My Duc</h1>
    <div class="js__prj-detail-content">
      Chung cu My Duc co khu truong hoc 4 tang tren dien tich 3.000m2.
    </div>
    """

    golf = parse_project_detail(golf_html, PROJECT_URL)
    school = parse_project_detail(school_html, PROJECT_URL)

    assert golf["land_area"] is None
    assert school["land_area"] is None


def test_land_area_product_range_is_not_promoted_as_project_land_area() -> None:
    html = """
    <h1>CityLand Park Hills</h1>
    <div class="js__prj-detail-content">
      CityLand Park Hills co dien tich dat dao dong tu 97 - 188m2.
      Du an duoc xay dung tren khu dat gan 27ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_conflicting_current_area_and_planned_area_are_left_for_review() -> None:
    html = """
    <h1>Danko Riverside</h1>
    <div class="js__prj-detail-content">
      Danko Riverside quy mo: Khoang 46.2 ha (461.980m2).
      Dien tich dat hien trang: 23.003m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_parent_twin_tower_site_area_is_not_assigned_to_one_named_tower() -> None:
    html = """
    <h1>Muong Thanh Luxury Ha Long Centre II Hotel</h1>
    <div class="js__prj-detail-content">
      Muong Thanh Luxury Ha Long Centre II Hotel la 1 trong 2 toa thap doi.
      Du an duoc quy hoach tren khu dat rong 2.9ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


def test_structured_tower_count_conflict_with_one_block_description_needs_review() -> (
    None
):
    html = """
    <h1>Anland Complex</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Anland Complex có quy mô: 1 block hình chữ U, gồm 2 tầng hầm và 25 tầng cao.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_structured_unit_count_conflict_with_explicit_total_needs_review() -> None:
    html = """
    <h1>Happy One Sora</h1>
    <div class="re__project-box-item"><label>Số căn</label><span>507 căn</span></div>
    <div class="js__prj-detail-content">
      Happy One Sora có số lượng căn hộ: 482 căn,
      gồm 410 căn thương mại và 72 căn xã hội.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


@pytest.mark.parametrize(
    "claim",
    [
        "Cung ứng 3.599 căn hộ và shophouse.",
        (
            "Cơ cấu gồm 1.790 căn hộ ở, 650 căn hộ lưu trú/condotel và "
            "20 shophouse, tổng cộng 2.460 sản phẩm."
        ),
        "Số lượng căn hộ là 440 căn, gồm 420 căn hộ ở và 20 shophouse.",
    ],
)
def test_project_unit_total_mixed_with_non_apartment_products_needs_review(
    claim: str,
) -> None:
    count = (
        "2.460 căn"
        if "2.460" in claim
        else "440 căn"
        if "440" in claim
        else "3.599 căn"
    )
    html = f"""
    <h1>Mixed Project</h1>
    <div class="re__project-box-item"><label>Số căn</label><span>{count}</span></div>
    <div class="js__prj-detail-content">{claim}</div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_total_product_breakdown_without_apartment_count_is_not_total_units() -> None:
    html = """
    <h1>Swan Bay</h1>
    <div class="js__prj-detail-content">
      <p>Phân khu Swanbay Oasia nằm trong Khu đô thị Swan Bay.
      OASIA được mở bán năm 2021. Dự án có quy mô 442 căn gồm:
      Small Shop 42 căn, Garden Villa 138 căn, Shop Villa 102 căn,
      Stacked Villa 160 căn.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"
    assert any(
        claim["scope"] == "mixed_unit_types"
        for claim in record["field_claims"]["total_units"]
    )


def test_named_blocks_inside_masterplan_are_not_promoted_to_project_units() -> None:
    html = """
    <h1>Khu đô thị mới Định Công</h1>
    <div class="re__project-box-item">
      <label>Quy mô</label>
      <span>35 ha, gồm hai tòa nhà chung cư 9-12 tầng CT5 và CT6 (275 căn hộ)</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] != "parsed"
    assert any(
        claim["scope"] == "per_component"
        for claim in record["field_claims"]["total_units"]
    )


@pytest.mark.parametrize(
    "claim",
    [
        "Alpha Residence co tong so 532 can ho, trong do co 98 can nha lien ke.",
        "Alpha Residence co tong so 532 can ho. Trong do co 98 can nha lien ke.",
        "Alpha Residence co tong so 532 can ho. Trong do co 98 phong khach san.",
        "Alpha Residence co tong so 532 can ho. Trong do co 98 can ho du lich.",
        "Alpha Residence co tong so 532 can ho. Trong do co 20 shop house.",
        "Alpha Residence co tong so 532 can ho. Trong do co 12 penthouse.",
        "Alpha Residence co tong so 532 can ho. Trong do co 20 can SOHO.",
        "Alpha Residence co tong so 532 can ho. Trong do co 98 can lien ke.",
        "Alpha Residence co tong so 532 can ho. Trong do co 98 can nha o.",
        "Alpha Residence co tong so 532 can ho. Trong do co so can nha: 98.",
    ],
)
def test_explicit_apartment_count_with_low_rise_breakdown_needs_review(
    claim: str,
) -> None:
    html = f"""
    <h1>Alpha Residence</h1>
    <div class="js__prj-detail-content">{claim}</div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_public_facility_land_subarea_is_not_promoted_as_project_land() -> None:
    html = """
    <h1>Hung Phu Urban Area</h1>
    <div class="js__prj-detail-content">
      Diện tích đất công cộng: 81.543m2 (chiếm 18,77%).
      Diện tích đất ở: 180.160m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


def test_conflicting_land_claims_with_different_units_need_review() -> None:
    html = """
    <h1>Bac Rach Chiec</h1>
    <div class="js__prj-detail-content">
      Khu dân cư Bắc Rạch Chiếc có quy mô 78ha.
      Dự án sở hữu quỹ đất 825.283m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


@pytest.mark.parametrize(
    "name,claim",
    [
        (
            "The Opus One - Vinhomes Grand Park",
            "The Opus One thừa hưởng tiện ích trên quỹ đất rộng 271ha.",
        ),
        (
            "HPC Landmark 105",
            (
                "HPC Landmark 105 tọa lạc trong tổ hợp dự án Usilk City "
                "trên khu đất 9,2ha."
            ),
        ),
    ],
)
def test_parent_project_land_area_is_not_assigned_to_subproject(
    name: str, claim: str
) -> None:
    html = f"""
    <h1>{name}</h1>
    <div class="js__prj-detail-content">{claim}</div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


@pytest.mark.parametrize(
    "title,structured_towers,description",
    [
        (
            "FourS Garden",
            "3 block cao 15 tầng",
            "FourS Garden gồm 2 block cao 16 tầng.",
        ),
        (
            "Hue Heritage",
            "4 tòa",
            "Hue Heritage có 2 khối tháp cao 30 tầng.",
        ),
        (
            "Nam Do Complex",
            "2 tòa cao 25 tầng",
            "Nam Do Complex có 4 khối công trình cao 28 tầng.",
        ),
    ],
)
def test_conflicting_project_tower_counts_across_source_sections_need_review(
    title: str, structured_towers: str, description: str
) -> None:
    html = f"""
    <h1>{title}</h1>
    <dl class="project-facts">
      <div><dt>Số tòa</dt><dd>{structured_towers}</dd></div>
    </dl>
    <div class="js__prj-detail-content">{description}</div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_structured_tower_count_with_conflicting_description_totals_needs_review() -> (
    None
):
    html = """
    <h1>Ocean Park 2</h1>
    <dl class="project-facts">
      <div><dt>Số tòa</dt><dd>24 tòa</dd></div>
    </dl>
    <div class="js__prj-detail-content">
      Ocean Park 2 có 24 tòa căn hộ. Dự án có 34 tòa chung cư cao tầng
      và theo dự kiến khoảng 40 tòa.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_matching_approximate_unit_claim_is_not_saved_as_an_exact_total() -> None:
    html = """
    <h1>Origami Residence</h1>
    <dl class="project-facts">
      <div><dt>Số căn</dt><dd>12.000 căn</dd></div>
    </dl>
    <div class="js__prj-detail-content">
      Origami Residence sẽ cung ứng khoảng 12.000 căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


@pytest.mark.parametrize(
    "title,structured_units,description",
    [
        (
            "Skylake Residence",
            "1.800 căn",
            (
                "Skylake Residence gồm Tòa S1 có tổng số 396 căn, Tòa S2 có "
                "tổng số 730 căn và Tòa S3 có tổng số 729 căn."
            ),
        ),
        (
            "Era Town",
            "3.162 căn",
            (
                "Era Town có Block A1: 304 căn, Block A2: 428 căn, "
                "Block B1 gồm có 240 căn hộ và Block B2 gồm có 318 căn hộ."
            ),
        ),
    ],
)
def test_structured_unit_total_conflicting_with_component_sum_needs_review(
    title: str, structured_units: str, description: str
) -> None:
    html = f"""
    <h1>{title}</h1>
    <dl class="project-facts">
      <div><dt>Số căn</dt><dd>{structured_units}</dd></div>
    </dl>
    <div class="js__prj-detail-content">{description}</div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_separately_counted_penthouses_make_apartment_total_ambiguous() -> None:
    html = """
    <h1>The Summit</h1>
    <dl class="project-facts">
      <div><dt>Số căn</dt><dd>140 căn hộ</dd></div>
    </dl>
    <div class="js__prj-detail-content">
      The Summit có 140 căn hộ và 6 penthouse.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_mixed_apartment_and_townhouse_total_needs_review() -> None:
    html = """
    <h1>Lotus Central</h1>
    <div class="js__prj-detail-content">
      Lotus Central gồm hai tòa căn hộ và dãy nhà phố thương mại. Quy mô: 288 căn.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_distinct_project_level_apartment_categories_need_review() -> None:
    html = """
    <h1>SJ Town</h1>
    <dl class="project-facts">
      <div><dt>Số căn</dt><dd>1.211 căn</dd></div>
    </dl>
    <div class="js__prj-detail-content">
      Tổng số căn hộ NOXH để bán: 1.211 căn. Tổng số lượng căn hộ dịch vụ
      thương mại cho thuê: 96 căn.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_hotel_towers_are_not_promoted_as_apartment_towers() -> None:
    html = """
    <h1>Wyndham Thermal</h1>
    <dl class="project-facts">
      <div><dt>Số tòa</dt><dd>2 tòa</dd></div>
    </dl>
    <div class="js__prj-detail-content">
      Wyndham Thermal gồm 2 tòa khách sạn cao 32 tầng.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_project_tower_claim_is_not_conflicted_by_unrelated_comparison_table_rows() -> (
    None
):
    html = """
    <h1>A&amp;T Riverside</h1>
    <dl class="project-facts">
      <div><dt>Số tòa</dt><dd>2 tòa</dd></div>
    </dl>
    <div class="js__prj-detail-content">
      A&amp;T Riverside có 2 tòa căn hộ. Bảng so sánh có mục giá tham khảo
      và loại hình sản phẩm: The Emerald có 3 tháp. Thông tin được tổng hợp
      từ nhiều nguồn chỉ mang giá trị tham khảo.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_land_area_of_a_project_subsection_is_not_promoted() -> None:
    html = """
    <h1>The Golden An Khanh</h1>
    <div class="js__prj-detail-content">
      Chung cu The Golden An Khanh nam trong mot phan thuoc khu dat rong 33ha.
      Tien ich The Golden An Khanh la mot phan thuoc khu dat 33ha trong quan the
      288,8ha cua khu do thi moi Nam An Khanh.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"
    assert all(
        claim["scope"] == "component_or_phase"
        for claim in record["field_claims"]["land_area"]
    )


def test_land_area_limited_to_phase_one_is_not_promoted() -> None:
    html = """
    <h1>ID Town</h1>
    <div class="js__prj-detail-content">
      ID Town co tong dien tich dat 25.274,40m2 (dien tich trien khai giai doan 1,
      chiem khoang 80% tong dien tich nha o xa hoi).
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_phase_one_unit_count_is_not_promoted_as_full_project_total() -> None:
    html = """
    <h1>ID Town</h1>
    <div class="re__project-box-item"><label>So can</label><span>628 can</span></div>
    <div class="js__prj-detail-content">
      Quy mo hon 2,5ha (giai doan 1), ID Town gom 4 block nha o xa hoi
      voi so luong 628 can ho.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


@pytest.mark.parametrize(
    "scale_raw,structured_units",
    [
        (
            "6 toa, trong do co 4 toa can ho va 2 toa Soho",
            "3.000 can",
        ),
        (
            "69 can biet thu lien ke va 1.791 can ho",
            "2.368 can",
        ),
    ],
)
def test_mixed_building_or_home_types_do_not_supply_apartment_total(
    scale_raw: str, structured_units: str
) -> None:
    html = f"""
    <h1>Mixed Project</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>{scale_raw}</span>
    </div>
    <div class="re__project-box-item"><label>So can</label>
      <span>{structured_units}</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_label_followed_by_lien_ke_is_not_counted_as_apartments() -> None:
    html = """
    <h1>Khu dan cu Gia Hoa</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>74 can ho lien ke, 401 biet thu lien lap, 196 biet thu song lap</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert all(
        claim["scope"] == "non_apartment_units"
        for claim in record["field_claims"]["total_units"]
    )


def test_standalone_can_ho_lien_ke_is_not_counted_as_apartments() -> None:
    html = """
    <h1>Khu dan cu Gia Hoa</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>74 can ho lien ke</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_text_candidate"
    assert all(
        claim["scope"] == "non_apartment_units"
        for claim in record["field_claims"]["total_units"]
    )


def test_explicit_apartment_count_survives_mixed_soho_scale() -> None:
    html = """
    <h1>Sunshine Riverside</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>4 toa can ho va 2 toa Soho</span>
    </div>
    <div class="re__project-box-item"><label>So can ho</label>
      <span>1.791 can ho</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 1791
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_phase_count_in_previous_sentence_does_not_suppress_project_total() -> None:
    html = """
    <h1>ID Town</h1>
    <div class="re__project-box-item"><label>So can</label>
      <span>628 can</span>
    </div>
    <div class="re__project-box-item"><label>Mo ta</label>
      <span>Giai doan 1 co 300 can ho.
        Toan bo du an ID Town co tong so 628 can ho.</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 628
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_explicit_project_total_overrides_same_sentence_phase_mention() -> None:
    html = """
    <h1>ID Town</h1>
    <div class="re__project-box-item"><label>So can</label>
      <span>628 can</span>
    </div>
    <div class="re__project-box-item"><label>Mo ta</label>
      <span>Giai doan 1 co 628 can ho,
        toan bo du an ID Town co tong so 628 can ho.</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 628
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_phase_area_in_next_sentence_does_not_suppress_project_land_area() -> None:
    html = """
    <h1>Sunshine Riverside</h1>
    <div class="re__project-box-item"><label>Dien tich khu dat</label>
      <span>95.000 m2</span>
    </div>
    <div class="re__project-box-item"><label>Mo ta</label>
      <span>Du an Sunshine Riverside co tong dien tich 9,5 ha.
        Giai doan 1 co quy mo nho hon.</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 95_000
    assert record["field_extraction_status"]["land_area"] == "parsed"


def test_phase_mention_in_another_html_block_does_not_suppress_project_total() -> None:
    html = """
    <h1>Le Grand Jardin</h1>
    <div class="re__project-box-item"><label>So can</label>
      <span>1.120 can ho</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Du an gom hai phan khu Lake View va Garden View.</p>
      <p>Le Grand Jardin co tong so 1.120 can ho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 1120
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_phase_total_does_not_override_an_explicit_whole_project_total() -> None:
    html = """
    <h1>Lavita Thuan An</h1>
    <div class="re__project-box-item"><label>So can</label>
      <span>2.409 can</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Giai doan 1 co tong so 2.000 can ho.</p>
      <p>Toan bo du an Lavita Thuan An co tong so 2.409 can ho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 2409
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_distant_phase_subtotal_does_not_conflict_with_project_scale() -> None:
    html = """
    <h1>Alpha Residence</h1>
    <div class="re__project-box-item"><label>So can ho</label>
      <span>5.000 can</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Giai doan 1 co tong so 2.000 can ho.</p>
      <p>Toan bo du an Alpha Residence co tong so 5.000 can ho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 5000
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_distant_low_rise_types_do_not_downrate_generic_apartment_total() -> None:
    html = """
    <h1>Vinhomes Grand Park</h1>
    <div class="re__project-box-item"><label>So can ho</label>
      <span>43.500 can ho</span>
    </div>
    <div class="js__prj-detail-content">
      <p>
        Vinhomes Grand Park co tong so can ho 43.500 can,
        ngoai ra khu thap tang co 500 can nha pho.
      </p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 43_500
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_low_rise_apartment_breakdown_preserves_total() -> None:
    html = """
    <h1>Alpha Residence</h1>
    <div class="js__prj-detail-content">
      <p>Alpha Residence co tong so can ho 532 can, gom cac toa can ho cao tang;
      ngoai ra khu thap tang co 500 can nha pho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 532
    assert record["field_extraction_status"]["total_units"] == "parsed"


@pytest.mark.parametrize(
    "additive_marker",
    [
        "ngoai ra",
        "cung voi do",
        "dong thoi",
        "cung luc do",
        "them nua",
        "cong them",
    ],
)
def test_additive_low_rise_count_does_not_downrate_generic_total(
    additive_marker: str,
) -> None:
    html = f"""
    <h1>Alpha Residence</h1>
    <div class="js__prj-detail-content">
      <p>Alpha Residence co tong so 532 can, gom cac toa can ho cao tang;
      {additive_marker} khu thap tang co 500 can nha pho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 532
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_additive_item_inside_breakdown_stays_mixed() -> None:
    html = """
    <h1>Alpha Residence</h1>
    <div class="js__prj-detail-content">
      <p>Alpha Residence co tong so 532 can, gom 300 can ho cao tang,
      cong them 232 can nha pho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_description_apartment_total_survives_separate_low_rise_count() -> None:
    html = """
    <h1>Vinhomes Grand Park</h1>
    <div class="js__prj-detail-content">
      <p>Vinhomes Grand Park co tong so can ho 43.500 can,
      ngoai ra khu thap tang co 500 can nha pho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 43_500
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_explicit_apartment_total_conflicting_with_scale_is_reviewed() -> None:
    html = """
    <h1>Lavita Thuan An</h1>
    <div class="re__project-box-item"><label>So can</label>
      <span>2.409 can</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Lavita Thuan An co tong so 2.477 can ho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_total_exceeding_floor_capacity_needs_review() -> None:
    html = """
    <h1>River Panorama</h1>
    <div class="re__project-box-item"><label>So toa</label><span>1 toa</span></div>
    <div class="re__project-box-item">
      <label>So can ho</label><span>1.795 can</span>
    </div>
    <div class="js__prj-detail-content">
      <p>River Panorama gom 1 toa thap cao 35 tang.
      Trong do 33 tang con lai duoc bo tri can ho.</p>
      <p>Mat do can ho cua du an chi 16 can/san.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"
    assert record["field_review_reasons"]["total_units"] == [
        "unit_total_exceeds_floor_capacity"
    ]


def test_basement_count_does_not_limit_apartment_floor_capacity() -> None:
    html = """
    <h1>Alpha Residence</h1>
    <div class="re__project-box-item"><label>So toa</label><span>1 toa</span></div>
    <div class="re__project-box-item">
      <label>So can ho</label><span>100 can</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Alpha Residence co 2 tang ham va mat do 16 can/san.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 100
    assert record["field_extraction_status"]["total_units"] == "parsed"


@pytest.mark.parametrize("floor_phrase", ["1 tang ap mai", "1 tang mai"])
def test_roof_levels_do_not_limit_apartment_floor_capacity(
    floor_phrase: str,
) -> None:
    assert not _unit_count_exceeds_floor_capacity(
        17,
        f"{floor_phrase}, mat do 16 can/san",
        1,
    )


def test_minimum_units_per_floor_does_not_limit_project_capacity() -> None:
    assert not _unit_count_exceeds_floor_capacity(
        513,
        "29 tang noi, mat do tu 13 can/san",
        1,
    )


def test_bcons_sala_apartment_total_survives_minimum_density_claim() -> None:
    html = """
    <h1>Bcons Sala</h1>
    <div class="re__project-box-item"><label>So toa</label><span>1 toa</span></div>
    <div class="re__project-box-item">
      <label>So can ho</label><span>513 can</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Chung cu Bcons Sala gom 1 toa thap cao 29 tang voi tong cong
      513 can ho va 11 can shophouse o khoi de.</p>
      <p>Mat do can ho tu 13 can/san.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 513
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_apartment_area_is_not_masterplan_land_area_signal_for_child_units() -> None:
    assert not _nested_masterplan_component_units(
        "cac toa CT5 va CT6, dien tich can ho 35m2", "Khu do thi Alpha"
    )

    html = """
    <h1>Khu do thi Alpha</h1>
    <div class="re__project-box-item">
      <label>So can ho</label><span>275 can</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Khu do thi Alpha co cac toa CT5 va CT6, dien tich can ho 35m2,
      quy mo 275 can ho.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 275
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_named_cluster_unit_breakdown_mismatch_needs_review() -> None:
    html = """
    <h1>The Rainbow - Vinhomes Grand Park</h1>
    <div class="js__prj-detail-content">
      <p>Phân khu The Rainbow - Vinhomes Grand Park cung ứng
      tổng cộng 10.343 căn hộ.</p>
      <p>Cụm S1 gồm 6 tòa và 3.327 căn hộ.</p>
      <p>Cụm S2 gồm 4 tòa và 2.263 căn hộ.</p>
      <p>Cụm S3 gồm 4 tòa và 2.250 căn hộ.</p>
      <p>Cụm S5 gồm 3 tòa và 2.519 căn hộ.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_linked_apartment_type_counts_conflicting_with_total_need_review() -> None:
    html = """
    <h1>Grandeur Palace Giảng Võ</h1>
    <div class="js__prj-detail-content">
      <p>Dự án Grandeur Palace Giảng Võ có tổng cộng 143 căn hộ.</p>
      <p>Khối chung cư gồm 78 căn hộ hạng sang cùng 6 căn hộ thông tầng.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_label_does_not_override_mixed_officetel_scope() -> None:
    html = """
    <h1>The Peak Garden</h1>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>903 căn</span>
    </div>
    <div class="js__prj-detail-content">
      The Peak Garden có 903 căn hộ chung cư và officetel.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_total_with_unseparated_officetel_inventory_needs_review() -> None:
    html = """
    <h1>Prosper Phố Đông</h1>
    <div class="js__prj-detail-content">
      <p>Dự án Prosper Phố Đông cung cấp ra thị trường
      596 căn hộ với nhiều loại diện tích.</p>
      <p>Tầng 2-4 là căn hộ officetel, tầng 5-25 là căn hộ ở.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_total_with_unspecified_penthouse_count_needs_review() -> None:
    html = """
    <h1>Hà Nội Aqua Central</h1>
    <div class="js__prj-detail-content">
      Dự án có tổng cộng 238 căn hộ và penthouse.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_and_office_lodging_products_need_review() -> None:
    html = """
    <h1>M Riverside Đà Nẵng</h1>
    <div class="js__prj-detail-content">
      Công trình cung cấp 321 căn hộ thương mại và văn phòng làm việc kết hợp lưu trú.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_near_equal_phase_land_area_claim_is_not_reported_as_exact() -> None:
    html = """
    <h1>Chung cu H9-CT1 Starlake</h1>
    <div class="re__project-box-item"><label>Dien tich khu dat</label>
      <span>25.000 m2</span>
    </div>
    <div class="js__prj-detail-content">
      <p>H9-CT1 Starlake nam tren khu dat rong 2.5ha.</p>
      <p>Tong dien tich dat: 24.775m2 (Giai doan 1).</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_conflicting_page_title_and_body_addresses_leave_land_area_unresolved() -> None:
    html = """
    <h1>MoonBay Residence 384 Le Thanh Tong</h1>
    <div class="js__prj-detail-content">
      <p>MoonBay Residence 382 Le Thanh Tong la du an nha o xa hoi.</p>
      <p>MoonBay Residence 384 Le Thanh Tong duoc quy hoach tren quy dat 1.9ha.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_nearby_amenity_address_does_not_hide_project_land_area() -> None:
    html = """
    <h1>Alpha Residence 384 Le Thanh Tong</h1>
    <div class="js__prj-detail-content">
      <p>Alpha Residence 384 Le Thanh Tong co quy mo khu dat 1.9ha.</p>
      <p>Truong hoc tai 382 Le Thanh Tong nam cach du an 300m.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 19000
    assert record["field_extraction_status"]["land_area"] == "parsed"


def test_west_gate_mixed_scale_count_is_not_project_apartment_total() -> None:
    html = """
    <h1>Westgate</h1>
    <div class="re__project-box-item">
      <label>Số căn</label><span>2.000 căn</span>
    </div>
    <div class="re__project-box-item">
      <label>Quy mô</label>
      <span>2000 Căn hộ chung cư, Thương Mại, Dịch Vụ, Văn Phòng,
      Shophouse, Officetel</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_apartment_only_scale_label_survives_mixed_product_description() -> None:
    html = """
    <h1>Westgate</h1>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>2.000 căn hộ</span>
    </div>
    <div class="re__project-box-item">
      <label>Quy mô</label>
      <span>2000 Căn hộ chung cư, Thương Mại, Dịch Vụ, Văn Phòng,
      Shophouse, Officetel</span>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 2000
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_landmark_35_commercial_apartments_do_not_cover_resettlement_units() -> None:
    html = """
    <h1>Landmark 35</h1>
    <div class="js__prj-detail-content">
      <p>Dự án có quy mô khu đất 8.496,4m² với hai tháp cao 35 tầng,
      cung cấp tổng cộng 621 căn hộ.</p>
      <p>Dự án quy hoạch hai khối công trình độc lập: khối 35 tầng bố trí
      không gian thương mại, dịch vụ, văn phòng và căn hộ cao tầng; khối 12 tầng
      sử dụng cho khu căn hộ tái định cư và dãy ki-ốt phục vụ kinh doanh.</p>
      <p>Số lượng sản phẩm: 621 căn hộ thương mại, 40 ki-ốt hiện đại,
      145 căn hộ tái định cư.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_east_gate_structured_total_conflicts_with_block_apartment_sum() -> None:
    html = """
    <h1>The East Gate</h1>
    <div class="re__project-box-item">
      <label>Số căn</label><span>710 căn</span>
    </div>
    <div class="js__prj-detail-content">
      <p>The East Gate có quy mô 2 block cao 19 tầng nổi và 2 tầng hầm.
      Trong đó: Block A: Số căn hộ: 284; Tầng căn hộ: tầng 3-19; mỗi tầng có
      5 căn hộ 1 phòng ngủ và 11 căn hộ 2 phòng ngủ. Block B: Số căn hộ: 428;
      Tầng căn hộ: tầng 3-19; mỗi tầng có 17 căn hộ 1 phòng ngủ và 7 căn hộ
      2 phòng ngủ.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_phase_block_subtotals_do_not_conflict_with_explicit_project_total() -> None:
    html = """
    <h1>Alpha</h1>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>5.000 căn hộ</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Giai đoạn 1 gồm Block A: Số căn hộ: 100; Block B: Số căn hộ: 120.</p>
      <p>Toàn bộ dự án Alpha có tổng số 5.000 căn hộ.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 5000
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_phase_subtype_counts_do_not_conflict_with_project_total() -> None:
    html = """
    <h1>Alpha</h1>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>5.000 căn hộ</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Số lượng sản phẩm:</p>
      <p>Giai đoạn 1: 2.000 căn hộ thương mại.</p>
      <p>Giai đoạn 2: 500 căn hộ tái định cư.</p>
      <p>Toàn bộ dự án Alpha có tổng số 5.000 căn hộ.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 5000
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_equal_apartment_subtype_counts_are_not_deduplicated() -> None:
    html = """
    <h1>Subtype Project</h1>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>300 căn hộ</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Số lượng sản phẩm: 300 căn hộ thương mại.</p>
      <p>300 căn hộ tái định cư.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_named_tower_roles_count_only_apartment_towers() -> None:
    html = """
    <h1>Epic Tower</h1>
    <div class="re__project-box-item">
      <label>Quy mo</label><span>2 toa thap cao 30 tang</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Epic Tower co 2 toa: Thap A la can ho o; Thap B la van phong cho thue.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 1
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert any(
        claim["rule_id"] == "apartment_tower_role_assignment_v1" and claim["value"] == 1
        for claim in record["field_claims"]["num_towers"]
    )


def test_incomplete_named_tower_roles_remain_ambiguous() -> None:
    html = """
    <h1>Mixed Tower Project</h1>
    <div class="re__project-box-item">
      <label>Quy mo</label><span>3 toa thap cao 30 tang</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Mixed Tower Project có 3 tháp: Tháp A là căn hộ ở; Tháp B là khách sạn.
      Chức năng tháp C chưa rõ.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_tower_roles_from_neighboring_project_are_ignored() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item">
      <label>Quy mô</label><span>2 tòa tháp cao 30 tầng</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Target Tower gồm 2 tháp cao 30 tầng.</p>
      <p>Dự án bên cạnh: Tháp A là căn hộ ở; Tháp B là văn phòng.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_named_tower_roles_from_neighbor_sentence_are_ignored_on_same_line() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Target Tower gồm 2 tháp. Dự án Beta Center có 2 tháp:
      tháp A là căn hộ ở; tháp B là văn phòng.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert not any(
        claim["rule_id"] == "apartment_tower_role_assignment_v1"
        for claim in record["field_claims"]["num_towers"]
    )


def test_all_non_apartment_tower_roles_are_not_counted_as_apartment_towers() -> None:
    html = """
    <h1>Hotel Tower Project</h1>
    <div class="re__project-box-item">
      <label>Quy mô</label><span>2 tòa tháp cao 30 tầng</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Hotel Tower Project có 2 tháp: Tháp A là khách sạn; Tháp B là khách sạn.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_lodging_apartments_are_not_classified_as_residential_towers() -> None:
    html = """
    <h1>Mixed Stay Project</h1>
    <div class="re__project-box-item">
      <label>Quy mô</label><span>2 tòa tháp cao 30 tầng</span>
    </div>
    <div class="js__prj-detail-content">
      <p>Mixed Stay Project có 2 tháp: Tháp A là căn hộ lưu trú;
      Tháp B là khách sạn.</p>
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_anonymous_complete_mixed_tower_roles_count_only_the_apartment_tower() -> None:
    html = """
    <h1>The Legend City</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      The Legend City là tổ hợp 2 tòa tháp gồm tòa tháp căn hộ và
      tòa tháp thương mại dịch vụ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 1
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert any(
        claim["rule_id"] == "apartment_tower_role_inventory_v1"
        for claim in record["field_claims"]["num_towers"]
    )


def test_commercial_project_tower_count_is_not_used_as_apartment_towers() -> None:
    html = """
    <h1>Trung tâm thương mại TSQ</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Trung tâm thương mại TSQ gồm 2 tòa TM-01 và TM-02.
      Dự án chung cư CT-01 ở khu vực lân cận có 2 tòa nhà.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "target_project_title_is_non_residential"
        in record["field_review_reasons"]["num_towers"]
    )


def test_generic_tower_count_for_resort_lodging_is_not_promoted() -> None:
    html = """
    <h1>Maia Resort Hồ Tràm</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Maia Resort Hồ Tràm là dự án nghỉ dưỡng gồm 2 tòa căn hộ khách sạn.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "tower_count_lodging_scope_requires_review"
        in record["field_review_reasons"]["num_towers"]
    )


def test_structured_exact_unit_count_conflicts_with_approximate_description() -> None:
    html = """
    <h1>HH1 Linh Đàm</h1>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>2.000 căn</span>
    </div>
    <div class="js__prj-detail-content">
      Chung cư HH1 Linh Đàm được thiết kế gồm 3 tòa, mỗi tầng 20 căn hộ.
      Dự án cung cấp cho thị trường hơn 2.000 căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"


def test_land_area_component_and_nearby_subarea_do_not_replace_site_total() -> None:
    html = """
        <h1>Gem Park Hải Phòng</h1>
    <div class="js__prj-detail-content">
      Dự án chung cư Gem Park có tổng diện tích quy hoạch 22.403m2, trong đó:
      Diện tích xây dựng là 4.443,8m2. Diện tích đất công trình công cộng
      17.992,5m2. Dự án Gem Park Hải Phòng gồm 4 tòa tháp căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 22_403
    assert record["field_extraction_status"]["land_area"] == "parsed"
    assert all(
        claim["value"] != 17_992.5 for claim in record["field_claims"]["land_area"]
    )


def test_conflicting_land_area_and_generic_total_area_need_review() -> None:
    html = """
    <h1>Phú Gia Residence</h1>
    <div class="js__prj-detail-content">
      Phú Gia Residence được xây dựng trên diện tích đất 2.129,7m2.
      Tổng diện tích: 2.127,7m2. Diện tích xây dựng: 1.118m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None
    assert record["field_extraction_status"]["land_area"] == "present_ambiguous"


def test_anonymous_tower_roles_from_neighbor_project_do_not_relabel_target() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Target Tower gồm 2 tháp cao 30 tầng.
      Dự án bên cạnh có 2 tháp: tháp căn hộ và tháp thương mại.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert not any(
        claim["rule_id"] == "apartment_tower_role_inventory_v1"
        for claim in record["field_claims"]["num_towers"]
    )


def test_parent_project_tower_count_is_not_promoted_from_a_phase() -> None:
    html = """
    <h1>The Golden An Khánh</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="js__prj-detail-content">
      The Golden An Khánh giai đoạn 2 gồm 3 tòa chung cư.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "tower_count_may_belong_to_phase_or_child_project"
        in record["field_review_reasons"]["num_towers"]
    )


def test_phase_specific_tower_title_keeps_its_own_count() -> None:
    html = """
    <h1>The Golden An Khánh 32T</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="js__prj-detail-content">
      The Golden An Khánh 32T giai đoạn 2 gồm 3 tòa chung cư.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 3
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_incomplete_roles_do_not_disable_lodging_tower_guard() -> None:
    html = """
    <h1>Mixed Stay Project</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="js__prj-detail-content">
      Mixed Stay Project có 3 tòa: tháp A là căn hộ ở, hai tòa còn lại là condotel.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "tower_count_lodging_scope_requires_review"
        in record["field_review_reasons"]["num_towers"]
    )


def test_bare_resort_mention_does_not_make_residential_tower_count_ambiguous() -> None:
    html = """
    <h1>Bay Residence</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Bay Residence gồm 2 tòa tháp căn hộ. Khu nghỉ dưỡng và khách sạn ở gần đó.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_mixed_commercial_apartment_title_keeps_generic_tower_count_ambiguous() -> None:
    html = """
    <h1>Trung tâm thương mại căn hộ TSQ</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Trung tâm thương mại căn hộ TSQ gồm 2 tòa nhà.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_total_area_with_only_building_area_is_not_land_area() -> None:
    html = """
    <h1>Alpha Garden</h1>
    <div class="js__prj-detail-content">
      Alpha Garden có tổng diện tích 20.000m2, trong đó diện tích xây dựng 8.000m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


def test_land_site_total_is_kept_when_followed_by_green_space_allocation() -> None:
    html = """
    <h1>Alpha Garden</h1>
    <div class="js__prj-detail-content">
      Alpha Garden có tổng diện tích đất 22ha, trong đó 8ha dành cho cây xanh.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 220_000
    assert record["field_extraction_status"]["land_area"] == "parsed"


def test_neighboring_project_land_area_does_not_create_false_conflict() -> None:
    html = """
    <h1>Alpha Garden</h1>
    <div class="js__prj-detail-content">
      Alpha Garden có diện tích đất 20ha. Khu đô thị Beta Central có quỹ đất 45ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 200_000
    assert record["field_extraction_status"]["land_area"] == "parsed"


def test_child_project_does_not_inherit_parent_masterplan_land_area() -> None:
    html = """
    <h1>Alpha Garden</h1>
    <div class="js__prj-detail-content">
      Alpha Garden thuộc khu đô thị Beta City có quỹ đất 20ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] is None


def test_land_breakdown_stops_before_bare_neighbor_project_name() -> None:
    html = """
    <h1>Alpha Garden</h1>
    <div class="js__prj-detail-content">
      Alpha Garden có tổng diện tích đất 20ha, trong đó diện tích đất ở 10ha,
      diện tích đất giao thông 6ha, diện tích đất cây xanh 4ha.
      Beta Central có quỹ đất 13ha, trong đó diện tích đất ở 5ha,
      diện tích đất giao thông 4ha, diện tích đất cây xanh 4ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 200_000
    assert record["field_extraction_status"]["land_area"] == "parsed"


def test_child_project_land_area_is_kept_when_ownership_is_explicit() -> None:
    html = """
    <h1>Alpha Garden</h1>
    <div class="js__prj-detail-content">
      Alpha Garden thuộc khu đô thị Beta City, diện tích khu đất riêng của
      Alpha Garden là 2ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 20_000
    assert record["field_extraction_status"]["land_area"] == "parsed"


def test_anonymous_tower_roles_need_target_name_not_generic_project_subject() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Target Tower là văn phòng. Dự án bên cạnh gồm 2 tòa tháp:
      tòa tháp căn hộ và tòa tháp thương mại dịch vụ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert all(
        claim["rule_id"] != "apartment_tower_role_inventory_v1"
        for claim in record["field_claims"]["num_towers"]
    )


def test_anonymous_resort_roles_wait_for_lodging_cue_in_next_sentence() -> None:
    html = """
    <h1>Maia Resort Hồ Tràm</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Maia Resort Hồ Tràm là dự án nghỉ dưỡng. Dự án gồm 2 tòa tháp:
      tòa tháp căn hộ và tòa tháp thương mại dịch vụ.
      Căn hộ du lịch khai thác lưu trú.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "tower_count_lodging_scope_requires_review"
        in record["field_review_reasons"]["num_towers"]
    )


def test_parent_project_does_not_inherit_tower_count_from_named_precinct() -> None:
    html = """
    <h1>Vinhomes Star City</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="js__prj-detail-content">
      The Sentosa là phân khu căn hộ trong Vinhomes Star City, gồm 3 tòa tháp.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_explicit_whole_project_tower_total_survives_phase_subtotal() -> None:
    html = """
    <h1>Alpha Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>6 tòa</span></div>
    <div class="js__prj-detail-content">
      Alpha Tower có tổng số toàn khu là 6 tòa, giai đoạn 2 gồm 3 tòa.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 6
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_mixed_title_accepts_matching_explicit_apartment_tower_count() -> None:
    html = """
    <h1>Trung tâm thương mại căn hộ TSQ</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Trung tâm thương mại căn hộ TSQ gồm 2 tòa tháp căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_unanchored_neighbor_tower_count_is_not_promoted_without_scale_data() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="js__prj-detail-content">
      Target Tower là văn phòng. Dự án bên cạnh gồm 2 tòa tháp:
      tòa tháp căn hộ và tòa tháp thương mại dịch vụ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert not any(
        claim["scope"] == "project_total_explicit" and claim["value"] == 2
        for claim in record["field_claims"]["num_towers"]
    )


def test_neighbor_tower_count_does_not_conflict_with_target_project_scale() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="js__prj-detail-content">
      Target Tower gồm 3 tòa tháp căn hộ. Beta Office có 2 tòa tháp văn phòng.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 3
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_neighbor_apartment_total_does_not_conflict_with_target_project_scale() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số căn hộ</label><span>500 căn</span></div>
    <div class="js__prj-detail-content">
      Target Tower có tổng số căn hộ 500 căn. Beta Residence có tổng số căn hộ 100 căn.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 500
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_office_only_project_tower_count_is_not_counted_as_apartment_towers() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="js__prj-detail-content">
      Target Tower là tòa nhà văn phòng, quy mô gồm 2 tòa tháp.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "target_project_description_is_office_only"
        in record["field_review_reasons"]["num_towers"]
    )


def test_apartment_tower_count_in_next_sentence_overrides_office_only_guard() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="js__prj-detail-content">
      Target Tower là tòa nhà văn phòng. Target Tower có 3 tòa tháp căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 3
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_apartment_and_office_tower_subtotals_resolve_residential_tower_count() -> None:
    html = """
    <h1>Target Tower</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>5 tòa</span></div>
    <div class="js__prj-detail-content">
      Target Tower gồm 3 tòa tháp căn hộ và 2 tòa tháp văn phòng.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 3
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert any(
        claim["rule_id"] == "apartment_tower_type_breakdown_v1"
        for claim in record["field_claims"]["num_towers"]
    )


def test_land_breakdown_cuts_unaccented_neighbor_project_statement() -> None:
    html = """
    <h1>Alpha Garden</h1>
    <div class="js__prj-detail-content">
      Alpha Garden co tong dien tich dat 20ha, trong do dien tich dat o 10ha,
      dien tich dat giao thong 6ha, dien tich dat cay xanh 4ha.
      Beta Central co quy dat 13ha, trong do dien tich dat o 5ha,
      dien tich dat giao thong 4ha, dien tich dat cay xanh 4ha.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 200_000
    assert record["field_extraction_status"]["land_area"] == "parsed"


def test_grand_view_conflicting_block_counts_are_ambiguous() -> None:
    html = """
    <h1>Grand View</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="re__project-box-item"><label>Số căn hộ</label><span>313 căn</span></div>
    <div class="js__prj-detail-content">
      Quy mô căn hộ The Grand View - Phú Mỹ Hưng Quận 7: 1,38ha.
      Gồm 2 block 1&2 cao 16 tầng. Tầng 1 có 17 căn shophouse,
      tầng 2 có 5 căn hộ; tầng 3-16 có 308 căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert record["total_units"] == 313
    assert record["field_extraction_status"]["total_units"] == "parsed"
    assert (
        "conflicting_block_and_tower_counts"
        in record["field_review_reasons"]["num_towers"]
    )


def test_unit_total_waits_when_structured_count_has_conflicting_tower_scope() -> None:
    html = """
    <h1>Vinhomes Times City - Park Hill</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>12 tòa</span></div>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>3.727 căn</span>
    </div>
    <div class="js__prj-detail-content">
      Vinhomes Times City Park Hill có 8 tòa nhà từ Park 1 đến Park 8.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"
    assert (
        "unit_total_scope_depends_on_conflicting_tower_counts"
        in record["field_review_reasons"]["total_units"]
    )


def test_floor_density_schedule_conflict_makes_unit_total_ambiguous() -> None:
    html = """
    <h1>Safira Khang Dien</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>4 tòa</span></div>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>1.570 căn</span>
    </div>
    <div class="js__prj-detail-content">
      Safira Khang Dien có tổng cộng 1.570 căn hộ và 4 tòa tháp.
      Từ tầng 3 đến tầng 8 là căn hộ, mỗi sàn có 14 căn hộ.
      Từ tầng 9 đến tầng 21 có 19 căn hộ/sàn. Tầng 22 là tầng kỹ thuật.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"
    assert (
        "unit_total_conflicts_with_floor_density_schedule"
        in record["field_review_reasons"]["total_units"]
    )


def test_project_number_before_toa_lac_is_not_a_tower_count() -> None:
    html = """
    <h1>Legacy 66</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>1 tòa</span></div>
    <div class="re__project-box-item"><label>Số căn hộ</label><span>323 căn</span></div>
    <div class="js__prj-detail-content">
      Legacy 66 gồm 1 tòa tháp cao 22 tầng và 323 căn hộ.
      Legacy 66 tọa lạc tại số 66 đường Tân Thành.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 1
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert record["total_units"] == 323
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_floor_range_label_tower_a_is_not_a_count_of_25_towers() -> None:
    html = """
    <h1>IA20 Ciputra</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>3 tòa</span></div>
    <div class="re__project-box-item">
      <label>Số căn hộ</label><span>1.468 căn</span>
    </div>
    <div class="js__prj-detail-content">
      IA20 Ciputra có 3 tòa chung cư cao tầng.
      Mặt bằng tầng 4-25 tòa A có 18 căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 3
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert record["total_units"] == 1468
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_nearby_approximate_total_does_not_override_exact_unit_count() -> None:
    html = """
    <h1>Sunshine River Park</h1>
    <div class="re__project-box-item"><label>Số tòa</label><span>2 tòa</span></div>
    <div class="re__project-box-item"><label>Số căn hộ</label><span>888 căn</span></div>
    <div class="js__prj-detail-content">
      Sunshine River Park gồm 2 tòa tháp, cung ứng gần 900 căn hộ.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert record["total_units"] == 888
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_apartment_subtype_counts_reconcile_mixed_product_page_total() -> None:
    html = """
    <h1>Misaki Tower</h1>
    <div class="re__project-box-item"><label>Số căn hộ</label><span>196 căn</span></div>
    <div class="js__prj-detail-content">
      Misaki Tower có 196 căn hộ. Số lượng sản phẩm: 196 căn.
      Loại hình sản phẩm: shophouse, căn hộ.
      Diện tích sản phẩm: căn 2 phòng ngủ (140 căn),
      căn 2 phòng ngủ+1 (28 căn), căn 3 phòng ngủ (28 căn).
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["total_units"] == 196
    assert record["field_extraction_status"]["total_units"] == "parsed"


def test_floor_plan_floor_lists_are_not_parsed_as_tower_counts() -> None:
    html = """
    <h1>Can ho New Galaxy</h1>
    <div class="re__project-box-item"><label>So toa</label><span>6 toa</span></div>
    <div class="js__prj-detail-content">
      New Galaxy co 6 block cao 19 tang.
      Mat bang tang 4-9-11-18 Block Trendy, Lovely, Kindly.
      Mat bang tang 10 Block Funny, Sporty, Creative.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 6
    assert record["field_extraction_status"]["num_towers"] == "parsed"
    assert not any(
        claim["value"] in {10, 18} for claim in record["field_claims"]["num_towers"]
    )


def test_unassigned_mixed_use_tower_count_remains_ambiguous() -> None:
    html = """
    <h1>The Golden An Khanh</h1>
    <div class="re__project-box-item"><label>So toa</label><span>3 toa</span></div>
    <div class="js__prj-detail-content">
      The Golden An Khanh la to hop gom chung cu cao tang, thuong mai dich vu,
      van phong va khu tien ich. Trang khong phan ro chuc nang tung toa.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "mixed_residential_nonresidential_tower_scope_requires_review"
        in record["field_review_reasons"]["num_towers"]
    )


def test_single_mixed_use_residential_tower_is_still_counted() -> None:
    html = """
    <h1>Ngoc Ha Plaza Phuc Yen</h1>
    <div class="re__project-box-item"><label>So toa</label><span>1 toa</span></div>
    <div class="js__prj-detail-content">
      Ngoc Ha Plaza Phuc Yen la to hop thuong mai, van phong va chung cu.
      Toa nha gom khu thuong mai, van phong va 99 can ho cao cap.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 1
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_explicit_apartment_tower_scale_overrides_parent_mixed_uses() -> None:
    html = """
    <h1>Green Pearl 378 Minh Khai</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>Gom 2 toa chung cu, 504 can ho va 69 biet thu</span></div>
    <div class="js__prj-detail-content">
      Green Pearl 378 Minh Khai la khu phuc hop can ho, van phong va thuong mai.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] == 2
    assert record["field_extraction_status"]["num_towers"] == "parsed"


def test_mixed_product_type_list_without_tower_roles_needs_review() -> None:
    html = """
    <h1>The Sapphire Residence</h1>
    <div class="re__project-box-item"><label>So toa</label><span>2 toa</span></div>
    <div class="js__prj-detail-content">
      The Sapphire Residence co loai hinh san pham: can ho cao cap, ShopOffice,
      biet thu. Quy mo gom 2 toa thap cao 31 tang.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"


def test_branded_residence_managed_by_hotel_operator_needs_tower_review() -> None:
    html = """
    <h1>Lusso Saigon</h1>
    <div class="re__project-box-item"><label>So toa</label><span>2 toa</span></div>
    <div class="js__prj-detail-content">
      Lusso Saigon thuoc dong san pham Branded Residence; thuong hieu khach san
      WorldHotels quan ly van hanh. Lusso Saigon gom 2 khoi thap A1, A2 va
      1.136 can ho.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert (
        "tower_count_lodging_scope_requires_review"
        in record["field_review_reasons"]["num_towers"]
    )


def test_foreign_project_alias_in_opening_description_holds_numeric_counts() -> None:
    html = """
    <h1>My Phuc</h1>
    <div class="re__project-box-item"><label>Quy mo</label>
      <span>2 block cao 17 tang</span></div>
    <div class="re__project-box-item"><label>So can</label><span>960 can</span></div>
    <div class="js__prj-detail-content">
      Heaven Riverview - chung cu My Phuc la du an can ho cao cap.
      Heaven Riverview gom 2 block va cung cap 960 can ho.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["num_towers"] is None
    assert record["field_extraction_status"]["num_towers"] == "present_ambiguous"
    assert record["total_units"] is None
    assert record["field_extraction_status"]["total_units"] == "present_ambiguous"
    assert (
        "project_description_identity_mismatch"
        in record["field_review_reasons"]["num_towers"]
    )


def test_rounded_land_area_does_not_conflict_with_nearby_exact_area() -> None:
    html = """
    <h1>Monrei Saigon</h1>
    <div class="re__project-box-item"><label>Dien tich khu dat</label>
      <span>Khoang 1,8 ha; mot ho so gioi thieu ghi 18.146,7 m2</span></div>
    <div class="js__prj-detail-content">
      Monrei Saigon co quy dat khoang 1,8 ha; mot ho so gioi thieu ghi
      18.146,7 m2.
    </div>
    """

    record = parse_project_detail(html, PROJECT_URL)

    assert record["land_area"] == 18_146.7
    assert record["field_extraction_status"]["land_area"] == "parsed"
