import pytest

from avm.modeling.ablation import (
    FeatureRow,
    _project_support,
    _project_support_metrics,
    load_split_artifact,
    write_split_artifact,
)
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


def test_split_artifact_reuse_and_project_support(tmp_path) -> None:
    rows = tuple(
        FeatureRow(
            source_listing_id=str(index),
            district="Cầu Giấy",
            area_m2=70,
            bedrooms=2,
            bathrooms=2,
            asking_price_vnd=5_000_000_000 + index * 100_000_000,
            project_canonical="Project A" if index < 3 else None,
        )
        for index in range(1, 11)
    )
    path = tmp_path / "split.json"
    artifact = write_split_artifact(rows, path)
    train, test = load_split_artifact(rows, path)
    assert len(train) + len(test) == 10
    assert set(artifact["train_ids"]) == {row.source_listing_id for row in train}
    support = _project_support(rows[:5], rows[5:])
    assert "unknown_project" in support["test_rows_by_support"]


def test_project_support_distinguishes_seen_unseen_and_unknown() -> None:
    train = (
        FeatureRow(
            "train-a", "Cầu Giấy", 70, 2, 2, 5_000_000_000, project_canonical="A"
        ),
        FeatureRow(
            "train-b", "Cầu Giấy", 75, 2, 2, 5_500_000_000, project_canonical="A"
        ),
    )
    test = (
        FeatureRow(
            "test-seen", "Cầu Giấy", 70, 2, 2, 5_000_000_000, project_canonical="A"
        ),
        FeatureRow(
            "test-unseen",
            "Cầu Giấy",
            70,
            2,
            2,
            5_000_000_000,
            project_canonical="B",
        ),
        FeatureRow("test-unknown", "Cầu Giấy", 70, 2, 2, 5_000_000_000),
    )
    support = _project_support(train, test)
    groups = support["test_rows_by_support"]
    assert groups["seen_project"]["count"] == 1
    assert groups["seen_project"]["project_train_support"] == {"test-seen": 2}
    assert groups["unseen_project"]["count"] == 1
    assert groups["unknown_project"]["count"] == 1


def test_project_support_metrics_are_reported_per_group() -> None:
    train = (
        FeatureRow(
            "train", "Cầu Giấy", 70, 2, 2, 5_000_000_000, project_canonical="A"
        ),
    )
    test = (
        FeatureRow(
            "seen", "Cầu Giấy", 70, 2, 2, 5_000_000_000, project_canonical="A"
        ),
        FeatureRow(
            "unseen", "Cầu Giấy", 70, 2, 2, 6_000_000_000, project_canonical="B"
        ),
        FeatureRow("unknown", "Cầu Giấy", 70, 2, 2, 7_000_000_000),
    )
    metrics = _project_support_metrics(train, test, [5_000_000_000] * 3)
    assert metrics["seen_project"]["count"] == 1
    assert metrics["seen_project"]["mae_vnd"] == 0
    assert metrics["unseen_project"]["mae_vnd"] == 1_000_000_000
    assert metrics["unknown_project"]["mae_vnd"] == 2_000_000_000
