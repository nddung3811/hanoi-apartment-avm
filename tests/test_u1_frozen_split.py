import pytest

from scripts.run_u1_frozen_split import freeze_manifest, historical_labels


def test_historical_label_copies_must_agree_and_cover_query():
    row = {"observation_id": "a", "version": "V2", "target_vnd": 100}
    assert historical_labels([row, row.copy()], ["a"]) == {"a": 100}
    with pytest.raises(ValueError, match="Conflicting"):
        historical_labels([row, {**row, "target_vnd": 200}], ["a"])
    with pytest.raises(ValueError, match="coverage"):
        historical_labels([row], ["a", "b"])


def test_manifest_is_written_before_any_feature_fit(tmp_path, monkeypatch):
    import scripts.run_u1_frozen_split as runner

    cohort = rows()
    monkeypatch.setattr(
        runner, "load_historical_cohort", lambda _: (cohort, None, {"params": {}}, {})
    )
    monkeypatch.setattr(runner, "contract", lambda: None)

    def fail_before_fit(*args, **kwargs):
        assert (tmp_path / "run/split_manifest.json").is_file()
        raise RuntimeError("intentional pre-fit check")

    monkeypatch.setattr(runner, "_build_training_matrices", fail_before_fit)
    with pytest.raises(RuntimeError, match="pre-fit"):
        runner.run(tmp_path, tmp_path / "run", "grouped", None)


def rows():
    return [
        {
            "observation_id": str(index),
            "source_listing_id": f"listing-{index}",
            "property_cluster_id": f"cluster-{index}",
        }
        for index in range(100)
    ]


def test_connected_identity_split_is_deterministic_and_complete():
    cohort = rows()
    cohort[1]["source_listing_id"] = cohort[0]["source_listing_id"]
    cohort[2]["property_cluster_id"] = cohort[1]["property_cluster_id"]
    first = freeze_manifest(cohort, mode="grouped")
    assert first == freeze_manifest(list(reversed(cohort)), mode="grouped")
    groups = [set(ids) for ids in first["partitions"].values()]
    assert set.union(*groups) == {str(index) for index in range(100)}
    assert sum(map(len, groups)) == 100
    assert any({"0", "1", "2"} <= group for group in groups)
    assert all(
        abs(len(group) - target) <= 3
        for group, target in zip(groups, (70, 15, 15), strict=True)
    )


def test_temporal_mode_rejects_missing_or_naive_timestamps():
    with pytest.raises(ValueError, match="timestamp evidence"):
        freeze_manifest(rows(), mode="temporal")
    with pytest.raises(ValueError, match="timezone-aware"):
        freeze_manifest(
            rows(),
            mode="temporal",
            timestamps={str(i): "2026-01-01T10:00:00" for i in range(100)},
        )


def test_duplicate_ids_are_rejected():
    cohort = rows()
    cohort[1]["observation_id"] = cohort[0]["observation_id"]
    with pytest.raises(ValueError, match="unique"):
        freeze_manifest(cohort, mode="grouped")
