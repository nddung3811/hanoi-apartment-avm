import pytest

from avm.modeling.baselines import (
    ModelRow,
    district_median_unit_prices,
    global_median_unit_price,
    inverse_transform_target,
    predict_district_median,
    split_rows,
    transform_target,
)


def _row(listing_id: str, district: str, price: int) -> ModelRow:
    return ModelRow(listing_id, district, 100.0, 3, 2, price)


def test_aggregate_baselines_use_train_only_and_fallback_global() -> None:
    train = (
        _row("1", "Cầu Giấy", 10_000_000_000),
        _row("2", "Cầu Giấy", 8_000_000_000),
    )
    global_median = global_median_unit_price(train)
    district_medians = district_median_unit_prices(train)
    predictions = predict_district_median(
        (_row("3", "Cầu Giấy", 1), _row("4", "Ba Đình", 1)),
        district_medians=district_medians,
        global_median=global_median,
    )
    assert district_medians["Cầu Giấy"] == 90_000_000
    assert predictions == [9_000_000_000, 9_000_000_000]


def test_split_has_no_duplicate_ids_and_is_deterministic() -> None:
    rows = tuple(
        _row(str(index), "Cầu Giấy" if index < 5 else "Ba Đình", index * 1_000_000_000)
        for index in range(1, 11)
    )
    first = split_rows(rows, seed=42)
    second = split_rows(rows, seed=42)
    assert first == second
    assert not set(row.source_listing_id for row in first[0]) & {
        row.source_listing_id for row in first[1]
    }


def test_split_rejects_duplicate_source_ids() -> None:
    rows = (
        _row("same", "Cầu Giấy", 1_000_000_000),
        _row("same", "Ba Đình", 2_000_000_000),
    )
    with pytest.raises(ValueError, match="duplicate source_listing_id"):
        split_rows(rows)


def test_target_log_transform_round_trip() -> None:
    assert inverse_transform_target(transform_target(5_500_000_000)) == pytest.approx(
        5_500_000_000
    )
    with pytest.raises(ValueError):
        transform_target(0)
