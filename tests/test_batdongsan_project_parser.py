import json
import unicodedata
from pathlib import Path

import pytest

from avm.parsing.batdongsan_project import (
    PARSER_VERSION,
    parse_project_detail,
    parse_project_directory,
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
    assert record["field_claims"]["total_units"][0]["scope"] == (
        "non_apartment_units"
    )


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
