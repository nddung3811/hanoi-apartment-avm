import pytest

from avm.parsing.batdongsan_context_candidate import (
    AREA_ABSOLUTE_TOLERANCE_M2,
    AREA_RELATIVE_TOLERANCE,
    CANDIDATE_VERSION,
    PRICE_RELATIVE_TOLERANCE,
    classify_context_candidate,
)


def _record(title="", description="", **overrides):
    record = {
        "title": title,
        "description": description,
        "asking_price_vnd": 4_800_000_000,
        "area_m2": 65,
        "bedrooms": 2,
        "multi_unit_listing": True,
        "multi_unit_evidence": [],
    }
    record.update(overrides)
    return record


def test_generic_inventory_words_alone_do_not_prove_multi_unit():
    for phrase in ("quỹ căn", "giỏ hàng", "các căn"):
        result = classify_context_candidate(
            _record(f"Bán căn hộ 2PN {phrase}, giá tốt")
        )
        assert result["candidate_semantics"] == "still_uncertain"
        assert (
            "inventory_wording_without_linked_unit_evidence"
            in result["reason_codes"]
        )


def test_gross_net_area_pair_is_suppressed_as_one_unit():
    result = classify_context_candidate(
        _record("Bán căn này 115/107m2", "Diện tích tim tường/thông thủy, căn hộ 2PN")
    )
    assert result["candidate_semantics"] == "single_unit_candidate"
    assert "area_basis_pair_gross_net" in result["suppressed_parser_evidence"]


def test_adjacent_thong_thuy_pairs_suppress_only_the_pair_areas():
    for pair in ("57,8m2 (thông thủy 53.1m2)", "68m2 (thông thủy 62m2)"):
        result = classify_context_candidate(
            _record(
                f"Bán căn này {pair}, diện tích khác 80m2",
                "Mã căn A1205, nội dung chỉ có một căn.",
            )
        )
        assert result["candidate_semantics"] == "still_uncertain"
        assert "area_basis_pair_gross_net" in result["suppressed_parser_evidence"]


def test_both_area_basis_labels_in_either_order_suppress_labeled_values_only():
    for phrase in (
        "108,08m2 tim tuong, 98,82m2 thong thuy",
        "98,82m2 thong thuy, 108,08m2 tim tuong",
    ):
        result = classify_context_candidate(
            _record(
                "Bán gấp căn hộ 2PN 108,08m2",
                phrase,
                area_m2=108.08,
            )
        )
        assert result["candidate_semantics"] == "single_unit_candidate"
        assert "area_basis_pair_gross_net" in result["suppressed_parser_evidence"]


@pytest.mark.parametrize(
    ("first", "second", "should_merge"),
    [
        (61, 61.2, True),
        (108, 108.08, True),
        (115.4, 116, True),
        (110, 115, False),
        (77, 85, False),
    ],
)
def test_rounded_area_mentions_merge_only_within_both_tolerances(
    first, second, should_merge
):
    result = classify_context_candidate(
        _record(
            f"Bán gấp căn 3PN {first}m2",
            f"Diện tích đo lại {second}m2.",
            area_m2=first,
        )
    )
    merged = "rounded_area_mentions_merged" in result["suppressed_parser_evidence"]
    assert merged is should_merge
    if should_merge:
        assert result["candidate_semantics"] == "single_unit_candidate"
    else:
        assert result["candidate_semantics"] == "still_uncertain"


def test_repeated_primary_area_and_adjacent_thong_thuy_pair_are_not_multi():
    for area in ("57.8m2", "68m2"):
        water_area = "53.1m2" if area == "57.8m2" else "62m2"
        result = classify_context_candidate(
            _record(
                f"Căn hộ diện tích {area}",
                f"{area} (thông thủy {water_area})",
                area_m2=float(area.removesuffix("m2")),
            )
        )
        assert result["candidate_semantics"] != "multi_unit_candidate"
        assert "area_basis_pair_gross_net" in result["suppressed_parser_evidence"]


def test_area_range_suppression_does_not_clear_unrelated_area_mentions():
    result = classify_context_candidate(
        _record(
            "Quỹ căn 60-80m2, còn căn 95m2",
            "Có căn 2PN và căn 3PN.",
        )
    )
    assert result["candidate_semantics"] == "still_uncertain"
    assert (
        "area_range_endpoints_not_independent_units"
        in result["suppressed_parser_evidence"]
    )
    assert "multiple_explicitly_linked_unit_tuples" not in result["reason_codes"]


def test_1pn_plus_1_and_potential_layout_are_not_two_configurations():
    result = classify_context_candidate(
        _record("Bán căn 1PN+1", "Có thể cải tạo thành 2PN, mã căn A1205")
    )
    assert result["candidate_semantics"] == "single_unit_candidate"
    assert "flexible_1pn_plus_1_layout" in result["suppressed_parser_evidence"]
    assert "potential_layout_not_current_configuration" in result[
        "suppressed_parser_evidence"
    ]


def test_per_square_meter_payment_discount_and_reference_prices_are_not_unit_evidence():
    text = (
        "Căn này 65m2 2PN, giá 4.8 tỷ; 75 triệu/m2, thanh toán trước 1 tỷ, "
        "vay ngân hàng 2 tỷ, giảm từ 5 tỷ, giá tham khảo 5.2 tỷ "
        "và giá cho thuê 20 triệu."
    )
    result = classify_context_candidate(_record("Mã căn A1205", text))
    assert result["candidate_semantics"] == "single_unit_candidate"
    assert "multiple_unconfounded_prices" not in result["reason_codes"]


def test_billion_plus_million_price_phrase_is_one_amount():
    result = classify_context_candidate(
        _record(
            "Căn hộ 2PN giá 2,45 tỷ",
            "Giá bán: 2 tỷ 450 triệu.",
            asking_price_vnd=2_450_000_000,
            area_m2=65,
        )
    )
    assert "multiple_unconfounded_prices" not in result["reason_codes"]
    assert "compound_billion_million_amount" in result["suppressed_parser_evidence"]
    assert result["unit_tuples"] == []


def test_zero_billion_mention_is_ignored_with_valid_structured_target():
    result = classify_context_candidate(
        _record(
            "Bán gấp căn 2PN 65m2, giá 0 tỷ",
            "Giá bán theo hồ sơ: 0 tỷ.",
            asking_price_vnd=2_450_000_000,
            area_m2=65,
        )
    )
    assert "multiple_unconfounded_prices" not in result["reason_codes"]
    assert result["unit_tuples"] == []


def test_price_mentions_are_float_normalized_and_clustered_at_half_percent():
    compatible = classify_context_candidate(
        _record(
            "Bán gấp căn 2PN 65m2 giá 1.768 tỷ",
            "Giá bán khoảng 1.768 tỷ.",
            asking_price_vnd=1_770_000_000,
        )
    )
    assert "multiple_unconfounded_prices" not in compatible["reason_codes"]
    assert "rounded_price_mentions_merged" in compatible["suppressed_parser_evidence"]

    decimal_format = classify_context_candidate(
        _record(
            "Bán gấp căn 2PN 65m2 giá 4.350 tỷ",
            "Giá bán 4.35 tỷ.",
            asking_price_vnd=4_350_000_000,
        )
    )
    assert "multiple_unconfounded_prices" not in decimal_format["reason_codes"]

    distinct = classify_context_candidate(
        _record(
            "Quỹ căn 65m2 giá 4.5 tỷ và 4.8 tỷ",
            "Có các căn 2PN và 3PN.",
            asking_price_vnd=4_500_000_000,
        )
    )
    assert "multiple_unconfounded_prices" in distinct["reason_codes"]
    assert "rounded_price_mentions_merged" not in distinct["suppressed_parser_evidence"]


def test_singular_sale_title_is_focal_without_inventory_or_project_conflict():
    result = classify_context_candidate(
        _record(
            "Bán gấp căn 3PN 108m2 giá 4.350 tỷ",
            "",
            asking_price_vnd=4_350_000_000,
            area_m2=108,
        )
    )
    assert result["candidate_semantics"] == "single_unit_candidate"
    assert "explicit_focal_unit_cue" in result["reason_codes"]


def test_broad_project_wording_keeps_structured_target_conservative():
    result = classify_context_candidate(
        _record(
            "Tổng thể dự án có nhiều loại căn hộ",
            "Mặt bằng tổng thể gồm nhiều layout và dải diện tích.",
        )
    )
    assert result["candidate_semantics"] == "project_ad_candidate"


def test_project_launch_without_focal_unit_is_project_ad_candidate():
    result = classify_context_candidate(
        _record(
            "Mở bán dự án căn hộ 2PN",
            "Toàn dự án có nhiều diện tích và layout, liên hệ xem bảng hàng.",
        )
    )
    assert result["candidate_semantics"] == "project_ad_candidate"
    assert "project_wide_or_launch_copy" in result["reason_codes"]


def test_named_project_in_focal_resale_is_not_project_ad():
    result = classify_context_candidate(
        _record(
            "Bán căn hộ 2PN tại dự án Green Park",
            "Mã căn A1205, diện tích 65m2, giá 4.8 tỷ.",
        )
    )
    assert result["candidate_semantics"] == "single_unit_candidate"


def test_named_project_inventory_with_linked_tuples_remains_multi_unit():
    result = classify_context_candidate(
        _record(
            "Quỹ căn dự án Green Park",
            "65m2 2PN 4.8 tỷ; 72m2 2PN 5.2 tỷ.",
        )
    )
    assert result["candidate_semantics"] == "multi_unit_candidate"
    assert result["unit_tuples"] == []


def test_generic_project_and_inventory_without_project_wide_evidence_is_uncertain():
    result = classify_context_candidate(
        _record("Quỹ căn tại dự án Green Park", "Căn hộ 2PN.")
    )
    assert result["candidate_semantics"] == "still_uncertain"


def test_generic_apartment_2pn_does_not_imply_a_single_unit():
    result = classify_context_candidate(
        _record("Căn hộ 2PN giá 4.8 tỷ, diện tích 65m2")
    )
    assert result["candidate_semantics"] == "still_uncertain"


def test_clear_repeated_inventory_tuples_are_multi_unit_candidate_only():
    result = classify_context_candidate(
        _record(
            "Quỹ căn còn lại",
            "65m2 2PN 4.8 tỷ; 72m2 2PN 5.2 tỷ; 90m2 3PN 6.9 tỷ.",
        )
    )
    assert result["candidate_semantics"] == "multi_unit_candidate"
    assert "multiple_unconfounded_prices" in result["reason_codes"]
    assert result["unit_tuples"] == []


def test_repeated_tuples_precede_project_launch_and_unrelated_reference_price():
    result = classify_context_candidate(
        _record(
            "Mở bán dự án, quỹ căn nhiều lựa chọn",
            "65m2 2PN 4.8 tỷ; 72m2 2PN 5.2 tỷ. "
            "Giá tham khảo căn tương tự là 9 tỷ.",
        )
    )
    assert result["candidate_semantics"] == "multi_unit_candidate"
    assert result["unit_tuples"] == []


def test_specific_unit_code_overrides_project_wide_copy_and_payment_options():
    result = classify_context_candidate(
        _record(
            "Mo ban du an studio S5A-10-06 30.1m2",
            "Ma can S5A-10-06. Gia vay ngan hang 2.950 ty; "
            "gia thanh toan tien do 2.860 ty; "
            "gia thanh toan som 2.488 ty (TTS). "
            "Quy mo du an 1120 can, co studio, 1PN va 2PN.",
            asking_price_vnd=2_488_000_000,
            area_m2=30.1,
            bedrooms=None,
        )
    )
    assert result["candidate_semantics"] == "single_unit_candidate"
    assert "explicit_unit_identifier_supports_focal_unit" in result["reason_codes"]
    assert result["evidence_counts"]["explicit_unit_identifiers"] == 1
    assert "payment_schedule_or_finance_prices_excluded" in result[
        "suppressed_parser_evidence"
    ]
    assert "multiple_unconfounded_prices" not in result["reason_codes"]
    assert result["unit_tuples"] == []


def test_payment_prices_for_one_unit_do_not_form_multiple_linked_tuples():
    result = classify_context_candidate(
        _record(
            "Studio ma can CH-1101 30.1m2",
            "Gia vay 2.950 ty; gia thanh toan tien do 2.860 ty; "
            "gia thanh toan som 2.488 ty.",
            asking_price_vnd=2_488_000_000,
            area_m2=30.1,
            bedrooms=None,
        )
    )
    assert result["candidate_semantics"] == "single_unit_candidate"
    assert result["evidence_counts"]["linked_unit_tuples"] == 0
    assert "multiple_unconfounded_prices" not in result["reason_codes"]


def test_rental_yield_and_per_square_meter_amounts_are_not_sale_price_tuples():
    result = classify_context_candidate(
        _record(
            "Ban studio 37.4m2 gia 3.6 ty",
            "Thong tin can nay: 1PN, 1WC. Cho thue 14 trieu/thang; "
            "khai thac 20 trieu/dem; don gia tham khao 95 trieu/m2.",
            asking_price_vnd=3_600_000_000,
            area_m2=37.4,
            bedrooms=1,
        )
    )
    assert "multiple_unconfounded_prices" not in result["reason_codes"]
    assert result["unit_tuples"] == []


def test_price_range_is_not_multiple_current_total_prices():
    result = classify_context_candidate(
        _record(
            "Quy can 65m2 2PN gia tu 4.8 den 5.2 ty",
            "Gia thi truong tham khao.",
            asking_price_vnd=4_800_000_000,
        )
    )
    assert "multiple_unconfounded_prices" not in result["reason_codes"]
    assert "price_range_endpoints_not_independent_units" in result[
        "suppressed_parser_evidence"
    ]
    assert result["candidate_semantics"] == "still_uncertain"


def test_explicit_linked_unit_tuples_are_counted_but_never_emitted():
    result = classify_context_candidate(
        _record(
            "Quy can con lai",
            "Can A: 65m2 2PN gia 4.8 ty; can B: 72m2 2PN gia 5.2 ty.",
            area_m2=None,
            asking_price_vnd=None,
        )
    )
    assert result["candidate_semantics"] == "multi_unit_candidate"
    assert result["evidence_counts"]["linked_unit_tuples"] == 2
    assert result["unit_tuples"] == []


def test_single_candidate_is_not_allowed_with_remaining_plural_dimension():
    result = classify_context_candidate(
        _record(
            "Bán căn này 65m2 2PN, có thể cải tạo thành 3PN",
            "Giá 4.8 tỷ, thanh toán trước 1 tỷ; còn lựa chọn 4PN.",
        )
    )
    assert result["candidate_semantics"] == "still_uncertain"


def test_malformed_or_missing_inputs_are_uncertain_and_deterministic():
    malformed = _record("Quỹ căn", asking_price_vnd="not-a-price", area_m2=0)
    first = classify_context_candidate(malformed)
    second = classify_context_candidate(malformed)
    assert first == second
    assert first["candidate_semantics"] == "still_uncertain"
    assert first["unit_tuples"] == []
    assert classify_context_candidate(None)["candidate_semantics"] == "still_uncertain"


def test_candidate_version_is_present_and_stable():
    result = classify_context_candidate(_record(""))
    assert CANDIDATE_VERSION == "batdongsan-context-candidate-v0.4.0"
    assert result["candidate_version"] == CANDIDATE_VERSION


def test_tolerance_constants_are_exported_with_documented_values():
    assert AREA_ABSOLUTE_TOLERANCE_M2 == 0.75
    assert AREA_RELATIVE_TOLERANCE == 0.0075
    assert PRICE_RELATIVE_TOLERANCE == 0.005


def test_result_never_generates_unit_tuples_even_for_positive_control():
    record = _record(
        "Bảng hàng nhiều căn",
        "65m2 2PN 4.8 tỷ; 72m2 2PN 5.2 tỷ.",
    )
    assert classify_context_candidate(record)["unit_tuples"] == []
