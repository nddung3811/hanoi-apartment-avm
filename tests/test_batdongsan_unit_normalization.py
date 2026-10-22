from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = (
    Path(__file__).parents[1] / "experiments/scraping/normalize_batdongsan_units.py"
)
SPEC = importlib.util.spec_from_file_location("normalize_batdongsan_units", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_explicit_same_clause_pair_is_extractable() -> None:
    units = MODULE._explicit_units("1PN - 5 ty, 2PN 83m2 - 7 ty, 3PN 95m2 - 8,7 ty")

    assert [(u["price_vnd"], u["area_m2"], u["configuration"]) for u in units] == [
        (7_000_000_000, 83.0, "2PN"),
        (8_700_000_000, 95.0, "3PN"),
    ]


def test_independent_price_and_area_lists_are_not_zipped() -> None:
    assert (
        MODULE._explicit_units("1PN - 4,6 ty; 2PN - 7 ty; 3PN - 8,5 ty; area 53m2")
        == []
    )


def test_non_unit_area_near_price_is_not_emitted_as_tuple() -> None:
    assert MODULE._explicit_units(
        "3PN 104m2, có sân vườn 10m2 view thoáng. Giá: 9.9 tỷ"
    ) == []


def test_area_and_price_ranges_are_not_paired_one_to_one() -> None:
    assert MODULE._explicit_units(
        "Penthouse: cặp căn 236m2 - 242m2 (156 - 170 tỷ)"
    ) == []


def test_floor_number_is_not_misread_as_billion_price() -> None:
    assert MODULE._explicit_units("Căn 85m2 tại tầng 20th, view thoáng") == []
    units = MODULE._explicit_units("Căn 85m2 giá 20 tỷ")
    assert len(units) == 1
    assert units[0]["price_vnd"] == 20_000_000_000
    assert units[0]["area_m2"] == 85.0
    assert units[0]["eligibility"] == "clean"


def test_vietnamese_price_shorthand_is_normalized() -> None:
    cases = {
        "Căn 69m2 giá 3 tỷ 400": 3_400_000_000,
        "Căn 69m2 giá 3ty5": 3_500_000_000,
        "Căn 69m2 giá 3tỷ750": 3_750_000_000,
        "Căn 69m2 giá 2.950 triệu": 2_950_000_000,
    }
    for text, expected in cases.items():
        assert MODULE._explicit_units(text)[0]["price_vnd"] == expected


def test_ambiguous_or_non_total_prices_are_rejected() -> None:
    assert MODULE._explicit_units("Căn 54m2 giá tham khảo 2,5 tỷ") == []
    assert MODULE._explicit_units("Căn 66m2 giá từ 3,8-4,7 tỷ") == []
    assert MODULE._explicit_units("Căn 180m2 giá 160tr/m") == []
    assert MODULE._explicit_units("Căn 106m2 giá 17 tỷ - 2x tỷ") == []
    assert MODULE._explicit_units("Căn 41,3m: 112tr tương đương 4,6 tỷ") == []
    assert MODULE._explicit_units("Căn 65m2 giá từ 5ty1 - 5ty4") == []
    assert MODULE._explicit_units("Diện tích từ 37,7 - 83,6m2. Giá 1tỷ430") == []


def test_price_per_one_square_meter_is_not_extracted_as_an_apartment_total() -> None:
    assert MODULE._explicit_units(
        "Chỉ với 130tr/1 m² bạn có thể sở hữu căn 2PN trực diện Sông Hàn."
    ) == []


def test_distinct_rows_with_same_tuple_are_preserved() -> None:
    units = MODULE._explicit_units(
        "Căn A 66m2 giá 2,4 tỷ\nCăn B 66m2 giá 2,4 tỷ"
    )
    assert len(units) == 2
    assert [unit["source_row"] for unit in units] == [1, 2]


def test_alternate_area_measure_can_resolve_single_unit() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Bán căn hộ 84m2, 2 phòng ngủ",
            "description": (
                "Diện tích tim tường 84.6m², thông thủy 79.13m². Giá 3.8 tỷ."
            ),
            "area_m2": 84.0,
            "asking_price_vnd": 3_800_000_000,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )
    assert verdict is False
    assert rule == "single_unit_alternate_area_measure"


def test_payment_options_do_not_prove_multiple_units() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Căn 1PN 46m2 giá tốt",
            "description": "Giá vay 4.52 tỷ. Giá TTS 4.03 tỷ.",
            "area_m2": 46.0,
            "asking_price_vnd": 4_030_000_000,
            "multi_unit_listing": True,
            "multi_unit_evidence": ["explicit:quy_can", "multiple_distinct_prices"],
        }
    )
    assert verdict is None
    assert rule == "payment_options_not_distinct_units"


def test_generic_launch_ad_with_two_area_measures_stays_uncertain() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Mở bán căn hộ 36.5m2 giá từ 3 tỷ",
            "description": "Căn điển hình tim tường 36.5m², thông thủy 33m².",
            "area_m2": 36.5,
            "asking_price_vnd": 3_000_000_000,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )
    assert verdict is None
    assert rule is None


def test_collective_housing_is_not_promoted_as_apartment_unit() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Chính chủ bán nhà tập thể 35m2",
            "description": "Diện tích sử dụng 40m², giá 750 triệu.",
            "area_m2": 35.0,
            "asking_price_vnd": 750_000_000,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )
    assert verdict is None
    assert rule is None


def test_inventory_with_distinct_units_stays_multiple() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Bảng hàng căn hộ",
            "description": "Căn 2PN 70m2 giá 3 tỷ; căn 3PN 90m2 giá 4 tỷ",
            "area_m2": 70.0,
            "asking_price_vnd": 3_000_000_000,
            "multi_unit_listing": True,
            "multi_unit_evidence": [
                "explicit:bang_hang",
                "multiple_distinct_areas",
                "multiple_distinct_prices",
                "multiple_bedroom_configurations",
            ],
        }
    )
    assert verdict is True
    assert rule is None


def test_numeric_inventory_mention_blocks_single_unit_promotion() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Ban can ho 73m2",
            "description": (
                "Dien tich tim tuong 73m2, thong thuy 69m2. "
                "Tham khao quy 500 can can ban."
            ),
            "area_m2": 73.0,
            "asking_price_vnd": 6_000_000_000,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )
    assert verdict is None
    assert rule is None


def test_floor_and_apartment_number_resolves_area_only_uncertainty() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Can ho 1PN; tang 11, can 03; Charmora City",
            "description": (
                "Loai can 1 phong ngu; tang 11 can 03. "
                "Dien tich 49.2m2, dien tich tim tuong 53.4m2."
            ),
            "area_m2": 49.2,
            "bedrooms": 1,
            "asking_price_vnd": None,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert verdict is False
    assert rule == "single_unit_identified_area_pair"


def test_unique_unit_code_and_labeled_areas_resolve_without_title_tuple() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Bcons Asahi chinh chu can CH.26.19 gia 2,89 ty",
            "description": (
                "Ma can CH.26.19; dien tich tim tuong 59.63m2; "
                "dien tich thong thuy 53.05m2; 2 phong ngu."
            ),
            "area_m2": 59.63,
            "bedrooms": 2,
            "asking_price_vnd": 2_890_000_000,
            "price_text": "2,89 ty ~48,4 trieu/m2",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert verdict is False
    assert rule == "single_unit_labeled_area_pair"


def test_project_type_menu_does_not_promote_a_single_title_tuple() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Ban can ho 1PN 52m2 gia 5 ty",
            "description": (
                "San pham can ho gom studio, 1PN, 2PN, 3PN va penthouse. "
                "Quy mo du an gom nhieu toa."
            ),
            "area_m2": 52.0,
            "bedrooms": 1,
            "asking_price_vnd": 5_000_000_000,
            "price_text": "5 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_prices"],
        }
    )

    assert verdict is None
    assert rule is None


def test_title_price_without_seller_cue_does_not_resolve_price_variants() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Can ho 53m2 linh hoat 2PN chi 2,5 ty",
            "description": "Can ho 1PN+ co the bo tri thanh 2PN.",
            "area_m2": 53.0,
            "bedrooms": 2,
            "asking_price_vnd": 2_500_000_000,
            "price_text": "2,5 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_prices"],
        }
    )

    assert verdict is None
    assert rule is None


def test_seller_cue_in_description_resolves_a_specific_title_price_tuple() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Can ho 2PN 72m2 huong ho du an Green Park",
            "description": (
                "Chu nha can ban can ho nay. Gia vay 4,2 ty; "
                "gia thanh toan som 3,9 ty."
            ),
            "area_m2": 72.0,
            "bedrooms": 2,
            "asking_price_vnd": 4_200_000_000,
            "price_text": "4,2 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_prices"],
        }
    )

    assert verdict is False
    assert rule == "single_unit_seller_description_tuple"


def test_seller_description_cue_does_not_override_inventory_context() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Can ho 2PN 72m2 huong ho du an Green Park",
            "description": (
                "Chu nha can ban trong quy can noi bo. Gia vay 4,2 ty; "
                "gia thanh toan som 3,9 ty."
            ),
            "area_m2": 72.0,
            "bedrooms": 2,
            "asking_price_vnd": 4_200_000_000,
            "price_text": "4,2 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_prices"],
        }
    )

    assert verdict is None
    assert rule is None


def test_seller_and_one_configuration_resolve_area_pair_without_title_area() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Chinh chu gui ban can ho 3PN Heritage West Lake",
            "description": (
                "Chuyen cong tac nen can gui ban can ho. Dien tich tim tuong "
                "157m2, dien tich thong thuy 145m2; thiet ke 3 phong ngu."
            ),
            "area_m2": 157.0,
            "bedrooms": 3,
            "asking_price_vnd": None,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert verdict is False
    assert rule == "single_unit_seller_labeled_area_pair"


def test_seller_area_pair_with_multiple_configurations_stays_uncertain() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Chinh chu gui ban can ho 3PN Heritage West Lake",
            "description": (
                "Dien tich tim tuong 157m2, dien tich thong thuy 145m2; "
                "co the chon loai 2PN hoac 3PN."
            ),
            "area_m2": 157.0,
            "bedrooms": 3,
            "asking_price_vnd": 18_000_000_000,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert verdict is None
    assert rule is None


def test_seller_area_pair_does_not_override_inventory_context() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Chinh chu gui ban can ho 3PN Heritage West Lake",
            "description": (
                "Quy can gom loai 3PN, dien tich tim tuong 157m2 va "
                "dien tich thong thuy 145m2."
            ),
            "area_m2": 157.0,
            "bedrooms": 3,
            "asking_price_vnd": 18_000_000_000,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert verdict is None
    assert rule is None


def test_unique_unit_code_does_not_override_inventory_context() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "D.01 can 2PN 64.47m2 gia 9.8 ty",
            "description": (
                "Ma can D.01, 2PN, dien tich 64.47m2, gia 9.8 ty. "
                "Chu tin nam nhieu quy can tai du an."
            ),
            "area_m2": 64.47,
            "bedrooms": 2,
            "asking_price_vnd": 9_800_000_000,
            "price_text": "9,8 ty ~152 trieu/m2",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_prices"],
        }
    )

    assert verdict is None
    assert rule is None


def test_unit_code_parser_ignores_non_identifier_words() -> None:
    assert MODULE._unit_code_count("ma can cu the, can so voi") == 0
    assert MODULE._unit_code_count("ma can hh - b - 42 - 08") == 1


def test_short_unit_number_needs_a_floor_to_be_unique() -> None:
    assert not MODULE._has_explicit_unit_identifier(
        "ban can ho 2pn", "ma can 08 toa c1"
    )
    assert MODULE._has_explicit_unit_identifier(
        "ban can ho 2pn", "ma can 09, tang 20"
    )


def test_placeholder_floor_and_code_stay_unidentified() -> None:
    text = "ma can: pr6. xx13; 1pn 47m2"
    assert MODULE._unit_code_count(text) == 1
    assert not MODULE._has_explicit_unit_identifier(text, text)
    assert not MODULE._has_explicit_unit_identifier(
        "can 2pn", "ma can b2.0x.04"
    )
    assert not MODULE._has_explicit_unit_identifier(
        "can 2pn", "ma can l12b-xx05"
    )
    assert not MODULE._has_explicit_unit_identifier(
        "can studio", "f1-06-0x"
    )


def test_bare_tower_code_is_not_a_unit_code() -> None:
    assert not MODULE._has_explicit_unit_identifier(
        "ban can ho 2pn s2.10", "ban can ho 2pn; toa s2.10"
    )
    assert MODULE._has_explicit_unit_identifier(
        "hot lumiere essence peak y3-32-02 3br",
        "hot lumiere essence peak y3-32-02 3br",
    )
    assert MODULE._unit_code_count("studio-1-2-3-4") == 0


def test_code_label_followed_by_field_name_does_not_make_unit_code() -> None:
    assert MODULE._unit_code_count("ma can 17 - tang cao") == 1
    assert not MODULE._has_explicit_unit_identifier(
        "ban can 2pn", "ma can 17 - tang cao"
    )


def test_floor_range_does_not_identify_one_physical_unit() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Chiet khau can goc 2PN 80m2 ma can 01",
            "description": (
                "Ma can 01; gia 3.2 ty (tang 5-14); dien tich 80m2."
            ),
            "area_m2": 80.0,
            "bedrooms": 2,
            "asking_price_vnd": 3_200_000_000,
            "price_text": "3,2 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_prices"],
        }
    )

    assert verdict is None
    assert rule is None


def test_internal_project_inventory_keeps_unidentified_offer_in_review() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Ban can goc 3PN 102m2 quỹ nội bộ, 16,6 tỷ",
            "description": (
                "Quy noi bo du an. Can goc 3PN, dien tich 102m2, "
                "tang thap, view cong vien. Gia 16,6 ty."
            ),
            "area_m2": 102.0,
            "bedrooms": 3,
            "asking_price_vnd": 16_600_000_000,
            "price_text": "16,6 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_prices"],
        }
    )

    assert verdict is None
    assert rule is None


def test_generic_project_phrase_is_not_a_unit_code() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Can ho 2PN 69m2 gia 2.55 ty The Aspira",
            "description": (
                "Phong kinh doanh tu van can so voi nhieu chinh sach. "
                "Can 2PN dien tich 69m2, gia chi tu 37 trieu/m2."
            ),
            "area_m2": 69.0,
            "bedrooms": 2,
            "asking_price_vnd": 2_550_000_000,
            "price_text": "2,55 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["explicit:cac_can"],
        }
    )

    assert verdict is None
    assert rule is None


def test_multiple_positions_and_floors_keep_product_type_in_review() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Can ho 2PN Imperia Sensa Park, huong Dong Nam",
            "description": (
                "Dien tich tim tuong 70m2 va thong thuy 63m2. "
                "Xuat hien tai ca Sensa A va Sensa B; co nhieu vi tri "
                "va khoang tang de lua chon."
            ),
            "area_m2": 63.0,
            "bedrooms": 2,
            "asking_price_vnd": None,
            "multi_unit_listing": None,
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert verdict is None
    assert rule is None


def test_placeholder_unit_floor_does_not_count_as_unique_identifier() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Ban can ho 2PN 66.46m2 gia 4.9 ty",
            "description": (
                "Ma can: 04 tang X; loai 2PN; dien tich 66.46m2; "
                "gia 4.9 ty; thong tin du an Aqua Tower."
            ),
            "area_m2": 66.46,
            "bedrooms": 2,
            "asking_price_vnd": 4_900_000_000,
            "price_text": "4,9 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": ["explicit:cac_can", "multiple_distinct_prices"],
        }
    )

    assert verdict is None
    assert rule is None


def test_explicit_two_apartments_are_never_reclassified_as_one_unit() -> None:
    verdict, rule = MODULE._review_semantics(
        {
            "title": "Nha toi muon ban nhanh 2 can trong thang 9",
            "description": (
                "Can ho 1PN 43m2 gia 3.2 ty; can so 2: 2PN 55m2 gia 3.65 ty."
            ),
            "area_m2": 43.0,
            "bedrooms": 1,
            "asking_price_vnd": 3_200_000_000,
            "price_text": "3,2 ty",
            "multi_unit_listing": None,
            "multi_unit_evidence": [
                "multiple_distinct_areas",
                "multiple_distinct_prices",
            ],
        }
    )

    assert verdict is None
    assert rule is None


def test_persisted_normalization_has_exactly_86_records() -> None:
    output, report = MODULE.build()

    assert output["source_record_count"] == 86
    assert len(output["records"]) == 86
    assert sum(report["counts"].values()) == 86
    assert report["counts"] == {
        "uncertain": 19,
        "single_unit_clean": 28,
        "multi_unit_unextractable": 23,
        "multi_unit_extractable": 16,
    }
