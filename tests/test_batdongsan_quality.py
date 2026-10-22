from __future__ import annotations

from avm.quality import (
    canonicalize_replay_url,
    classify_avm_eligibility,
    coordinate_is_in_city,
    coordinate_quality,
    parse_displayed_price_per_m2,
    price_quality,
)


def test_city_aware_coordinate_validation_does_not_use_hanoi_as_national_box() -> None:
    assert coordinate_is_in_city("Ho Chi Minh City", 10.78, 106.70)
    assert not coordinate_is_in_city("Ho Chi Minh City", 21.0289, 105.8524)
    assert coordinate_is_in_city("Da Nang", 16.06, 108.22)
    assert coordinate_is_in_city("Binh Duong", 10.95, 106.70)
    assert coordinate_is_in_city("Hung Yen", 20.88, 106.06)
    assert coordinate_is_in_city("Khanh Hoa", 12.25, 109.19)
    assert coordinate_is_in_city("Khanh Hoa", 11.56, 108.98)
    assert not coordinate_is_in_city("Khanh Hoa", 21.0289, 105.8524)
    assert not coordinate_is_in_city("Binh Duong", 21.0289, 105.8524)


def test_repeated_default_coordinate_is_quarantined_by_city() -> None:
    default = (21.0289486098, 105.8524472259)
    hanoi = coordinate_quality(
        city="Hanoi",
        latitude=default[0],
        longitude=default[1],
        is_repeated_default=True,
        default_coordinate=default,
    )
    hcm = coordinate_quality(
        city="Ho Chi Minh City",
        latitude=default[0],
        longitude=default[1],
        is_repeated_default=True,
        default_coordinate=default,
    )
    assert hanoi["coordinate_quality"] == "suspicious_default"
    assert hcm["coordinate_quality"] == "city_mismatch"


def test_missing_city_reference_is_distinct_and_stays_fail_closed() -> None:
    default = (21.0289486098, 105.8524472259)
    unsupported = coordinate_quality(
        city="Can Tho",
        latitude=10.04,
        longitude=105.78,
        is_repeated_default=False,
        default_coordinate=default,
    )
    repeated_default = coordinate_quality(
        city="Can Tho",
        latitude=default[0],
        longitude=default[1],
        is_repeated_default=True,
        default_coordinate=default,
    )
    supported_outside = coordinate_quality(
        city="Da Nang",
        latitude=21.0289,
        longitude=105.8524,
        is_repeated_default=False,
        default_coordinate=default,
    )

    assert unsupported == {
        "coordinate_quality": "city_reference_missing",
        "coordinate_quarantine_reason": "city_plausibility_reference_missing",
        "coordinate_default_coordinate": False,
    }
    assert repeated_default == {
        "coordinate_quality": "city_mismatch",
        "coordinate_quarantine_reason": (
            "repeated_hanoi_default_coordinate_in_non_hanoi_city"
        ),
        "coordinate_default_coordinate": True,
    }
    assert supported_outside == {
        "coordinate_quality": "city_mismatch",
        "coordinate_quarantine_reason": "outside_city_plausibility_envelope",
        "coordinate_default_coordinate": False,
    }
    assert classify_avm_eligibility(
        base_eligibility="clean",
        coordinate_quality_label=unsupported["coordinate_quality"],
        price_quality_label="valid",
        price_outlier_reason=None,
        eligible_for_price_model=True,
    ) == {
        "eligibility": "quarantine",
        "eligibility_reason": "coordinate_not_valid",
    }


def test_tracking_query_is_ignored_but_path_semantics_are_not() -> None:
    stored = "https://example.test/pr1?c=d1&utm_source=sample"
    replayed = "https://example.test/pr1"
    assert canonicalize_replay_url(stored) == replayed
    assert canonicalize_replay_url("https://example.test/pr2") != replayed


def test_displayed_unit_price_and_non_unit_area_are_quality_signals() -> None:
    assert parse_displayed_price_per_m2("9,9 tỷ ~95,19 triệu/m²") == 95_190_000
    observation = {
        "observation_type": "extracted_unit",
        "eligibility": "clean",
        "price_vnd": 9_900_000_000,
        "area_m2": 10.0,
        "unit_tuple": {"evidence": "có sân vườn 10m2 view thoáng. giá: 9.9 tỷ"},
    }
    result = price_quality(
        observation=observation,
        raw={"area_m2": 104.0},
        price_semantics="explicit_unit_tuple",
        derived_price_per_m2=990_000_000,
    )
    assert result["price_quality"] == "misparsed"
    assert result["eligible_for_price_model"] is False


def test_explicit_land_listing_is_not_eligible_as_an_apartment_observation() -> None:
    observation = {
        "observation_type": "confirmed_unit",
        "eligibility": "clean",
        "price_vnd": 20_850_000_000,
        "area_m2": 3208.0,
    }
    result = price_quality(
        observation=observation,
        raw={
            "title": "Bán 3.208m2 đất (TMDV) trung tâm P. Ninh Hòa",
            "area_m2": 3208.0,
        },
        price_semantics="exact_total",
        derived_price_per_m2=6_499_376.56,
    )
    assert result == {
        "price_quality": "misparsed",
        "price_outlier_reason": "land_listing_area_is_not_apartment_area",
        "eligible_for_price_model": False,
    }


def test_two_apartments_with_a_combined_area_are_not_one_unit() -> None:
    observation = {
        "observation_type": "extracted_unit",
        "eligibility": "clean",
        "price_vnd": 80_000_000_000,
        "area_m2": 545.0,
        "unit_tuple": {"evidence": "Tổng diện tích: 545m². Giá bán: 80 tỷ all in."},
    }
    result = price_quality(
        observation=observation,
        raw={
            "area_m2": 220.0,
            "description": (
                "Siêu phẩm 2 căn hộ 3PN và 4PN liền kề: Tổng diện tích: "
                "545m². Giá bán: 80 tỷ all in."
            ),
        },
        price_semantics="explicit_unit_tuple",
        derived_price_per_m2=146_788_990.83,
    )
    assert result == {
        "price_quality": "misparsed",
        "price_outlier_reason": "combined_apartment_area_is_not_single_unit_area",
        "eligible_for_price_model": False,
    }


def test_apartment_title_is_not_quarantined_for_project_land_copy() -> None:
    observation = {
        "observation_type": "confirmed_unit",
        "eligibility": "clean",
        "price_vnd": 5_000_000_000,
        "area_m2": 60.0,
    }
    result = price_quality(
        observation=observation,
        raw={"title": "Bán căn hộ 2PN tại dự án trên quỹ đất ven sông"},
        price_semantics="exact_total",
        derived_price_per_m2=83_333_333.33,
    )
    assert result["price_quality"] == "valid"
    assert result["eligible_for_price_model"] is True


def test_project_with_generic_quy_dat_title_is_not_classified_as_a_land_listing() -> (
    None
):
    observation = {
        "observation_type": "confirmed_unit",
        "eligibility": "clean",
        "price_vnd": 8_410_000_000,
        "area_m2": 73.13,
    }
    result = price_quality(
        observation=observation,
        raw={
            "title": (
                "Chính thức mở bán tòa thương mại tại IA 25 Ciputra - "
                "Quỹ đất Bộ Công An, chỉ hiếm có 350 căn"
            )
        },
        price_semantics="exact_total",
        derived_price_per_m2=115_000_000,
    )
    assert result["price_quality"] == "valid"
    assert result["eligible_for_price_model"] is True


def test_clean_gate_rejects_invalid_coordinate_even_with_usable_target() -> None:
    result = classify_avm_eligibility(
        base_eligibility="clean",
        coordinate_quality_label="suspicious_default",
        price_quality_label="valid",
        price_outlier_reason=None,
        eligible_for_price_model=True,
    )
    assert result == {
        "eligibility": "quarantine",
        "eligibility_reason": "coordinate_not_valid",
    }


def test_clean_gate_demotes_missing_target_to_proxy() -> None:
    result = classify_avm_eligibility(
        base_eligibility="clean",
        coordinate_quality_label="valid",
        price_quality_label="unresolved",
        price_outlier_reason="missing_or_non_positive_total_price",
        eligible_for_price_model=False,
    )
    assert result == {
        "eligibility": "proxy",
        "eligibility_reason": "missing_or_non_positive_total_price",
    }


def test_clean_gate_requires_valid_target_and_coordinate() -> None:
    result = classify_avm_eligibility(
        base_eligibility="clean",
        coordinate_quality_label="valid",
        price_quality_label="valid",
        price_outlier_reason=None,
        eligible_for_price_model=True,
    )
    assert result == {"eligibility": "clean", "eligibility_reason": None}
