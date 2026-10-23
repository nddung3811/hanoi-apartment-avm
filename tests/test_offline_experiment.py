import json
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta

import duckdb
import pytest

from avm.modeling import model_adapters, offline_experiment
from avm.modeling.offline_experiment import (
    ExperimentRow,
    eda_report,
    freeze_split_manifest,
    load_experiment_rows,
    prepare_model_rows,
    run_offline_experiment,
    temporal_cluster_split,
)
from scripts.run_offline_avm_experiment import TRUSTED_TIME_PROVENANCE, main


def test_runner_trusted_time_sources_include_verified_evidence() -> None:
    assert "crawler_acquisition_time" in TRUSTED_TIME_PROVENANCE
    assert "verified_listing_acquisition_evidence" in TRUSTED_TIME_PROVENANCE


def _rows(count: int = 40) -> tuple[ExperimentRow, ...]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return tuple(
        ExperimentRow(
            observation_id=f"observation-{index}",
            source="fixture",
            source_listing_id=f"listing-{index}",
            property_cluster_id=f"property-{index}",
            observed_at=start + timedelta(days=index),
            avm_eligibility="clean",
            target_quality="clean",
            asking_price_vnd=3_000_000_000 + index * 80_000_000,
            area_m2=55 + index % 20,
            bedrooms=2 + index % 2,
            bathrooms=2,
            district="District A" if index % 2 else "District B",
            city="Hanoi",
        )
        for index in range(count)
    )


def test_fixed_manifest_is_order_independent_and_reused_before_training(monkeypatch):
    rows = _rows()
    manifest = freeze_split_manifest(rows, validation_share=0.2, test_share=0.2)
    assert manifest == freeze_split_manifest(
        tuple(reversed(rows)), validation_share=0.2, test_share=0.2
    )
    report, artifact = run_offline_experiment(
        rows, models=("B0_global_median_unit_price",),
        validation_share=0.2, test_share=0.2, split_manifest=manifest,
    )
    assert report["split_manifest_reused"] is True
    assert report["split_sizes"] == {"train": 24, "validation": 8, "test": 8}
    assert artifact == manifest
    def forbid_training(*args, **kwargs):
        raise AssertionError("Training must follow manifest validation")
    monkeypatch.setattr(offline_experiment, "_predict_named", forbid_training)
    changed = (replace(rows[0], asking_price_vnd=1_000_000_000), *rows[1:])
    with pytest.raises(ValueError, match="manifest"):
        run_offline_experiment(
            changed, models=("B0_global_median_unit_price",),
            validation_share=0.2, test_share=0.2, split_manifest=manifest,
        )


def test_manifest_keeps_property_clusters_out_of_earlier_partitions():
    rows = list(_rows())
    rows[-1] = replace(rows[-1], property_cluster_id=rows[0].property_cluster_id)
    manifest = freeze_split_manifest(tuple(rows))
    assert manifest["purged_train_rows"] == 1
    assert rows[0].observation_id not in manifest["train_ids"]
    assert rows[-1].observation_id in manifest["test_ids"]


def test_prepare_model_rows_rejects_duplicate_observation_ids():
    rows = _rows()
    with pytest.raises(ValueError, match="unique"):
        prepare_model_rows((*rows, rows[0]))


def test_cli_freezes_without_training_and_reuses_manifest(tmp_path, monkeypatch):
    data = tmp_path / "observations.json"
    data.write_text(json.dumps([asdict(row) for row in _rows()], default=str))
    manifest_path = tmp_path / "split.json"
    argv = [
        "run_offline_avm_experiment", "--input", str(data),
        "--split-manifest", str(manifest_path),
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--freeze-only"])
    assert main() == 0
    original = manifest_path.read_bytes()
    with pytest.raises(FileExistsError):
        main()
    monkeypatch.setattr(sys, "argv", [
        *argv, "--models", "B0_global_median_unit_price",
        "--reports-dir", str(tmp_path / "reports"),
    ])
    assert main() == 0
    assert manifest_path.read_bytes() == original
    report_path = next((tmp_path / "reports").glob("*_experiment.json"))
    report = json.loads(report_path.read_text())
    assert report["split_manifest_reused"] is True
    assert report["split_sizes"] == {"train": 28, "validation": 6, "test": 6}


def test_loader_requires_explicit_quality_and_timezone(tmp_path) -> None:
    path = tmp_path / "clean.json"
    row = _rows(1)[0]
    payload = asdict(row)
    payload["observed_at"] = row.observed_at.isoformat()
    path.write_text(json.dumps([payload]), encoding="utf-8")
    assert load_experiment_rows(path) == (row,)

    payload.pop("target_quality")
    path.write_text(json.dumps([payload]), encoding="utf-8")
    with pytest.raises(ValueError, match="target_quality"):
        load_experiment_rows(path)

    payload["target_quality"] = "clean"
    payload["observed_at"] = "2026-01-01T00:00:00"
    path.write_text(json.dumps([payload]), encoding="utf-8")
    with pytest.raises(ValueError, match="timezone"):
        load_experiment_rows(path)


def test_temporal_validation_rejects_provisional_snapshot_mtime() -> None:
    rows = tuple(
        replace(row, observed_at_provenance="snapshot_file_mtime_provisional")
        for row in _rows()
    )
    with pytest.raises(ValueError, match="snapshot file mtime is provisional"):
        run_offline_experiment(rows, models=("B0_global_median_unit_price",))


def test_loader_rejects_conflicting_clusters_for_one_listing(tmp_path) -> None:
    first, second = _rows(2)
    second = replace(
        second,
        source_listing_id=first.source_listing_id,
        property_cluster_id="different-property",
    )
    payload = [asdict(first), asdict(second)]
    for item in payload:
        item["observed_at"] = item["observed_at"].isoformat()
    path = tmp_path / "conflict.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting property_cluster_id"):
        load_experiment_rows(path)


def test_parquet_loader_reads_only_the_contract_columns(tmp_path) -> None:
    row = _rows(1)[0]
    path = tmp_path / "gated.parquet"
    with duckdb.connect() as connection:
        connection.execute(
            """
            CREATE TABLE gated (
                observation_id VARCHAR, source VARCHAR, source_listing_id VARCHAR,
                property_cluster_id VARCHAR, observed_at TIMESTAMPTZ,
                avm_eligibility VARCHAR, target_quality VARCHAR,
                asking_price_vnd BIGINT, area_m2 DOUBLE, bedrooms INTEGER,
                bathrooms INTEGER, district VARCHAR, city VARCHAR,
                price_text VARCHAR
            )
            """
        )
        connection.execute(
            "INSERT INTO gated VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                row.observation_id,
                row.source,
                row.source_listing_id,
                row.property_cluster_id,
                row.observed_at,
                row.avm_eligibility,
                row.target_quality,
                row.asking_price_vnd,
                row.area_m2,
                row.bedrooms,
                row.bathrooms,
                row.district,
                row.city,
                "must not become a feature",
            ],
        )
        connection.execute(f"COPY gated TO '{path.as_posix()}' (FORMAT PARQUET)")
    assert load_experiment_rows(path) == (row,)


def test_eda_counts_unready_rows_but_model_excludes_them() -> None:
    rows = (
        _rows(6)
        + (replace(_rows(1)[0], observation_id="proxy", avm_eligibility="proxy"),)
        + (replace(_rows(1)[0], observation_id="missing", bedrooms=None),)
    )
    eda = eda_report(rows)
    assert eda["rows"] == 8
    assert eda["clean_candidates"] == 7
    assert eda["model_ready_rows"] == 6
    assert eda["missing_core_among_clean"]["bedrooms"] == 1
    assert eda["price_per_m2_vnd"]["count"] == 6
    assert eda["clusters_with_multiple_observations"] >= 1
    assert len(prepare_model_rows(rows)) == 6


def test_clean_rows_require_clusters_and_one_city() -> None:
    rows = _rows(8)
    with pytest.raises(ValueError, match="property_cluster_id"):
        prepare_model_rows((replace(rows[0], property_cluster_id=None), *rows[1:]))
    with pytest.raises(ValueError, match="single-city"):
        prepare_model_rows((replace(rows[0], city="Da Nang"), *rows[1:]))


def test_temporal_split_purges_clusters_from_earlier_partitions() -> None:
    rows = list(_rows())
    rows[0] = replace(rows[0], property_cluster_id=rows[-1].property_cluster_id)
    rows[29] = replace(rows[29], property_cluster_id=rows[30].property_cluster_id)
    split = temporal_cluster_split(tuple(rows))
    clusters = {
        part: {row.property_cluster_id for row in split[part]}
        for part in ("train", "validation", "test")
    }
    assert not clusters["train"] & clusters["validation"]
    assert not clusters["train"] & clusters["test"]
    assert not clusters["validation"] & clusters["test"]
    assert max(row.observed_at for row in split["train"]) < split["validation_start"]
    assert max(row.observed_at for row in split["validation"]) < split["test_start"]
    assert split["purged_train_rows"] >= 1


def test_temporal_split_rejects_single_timestamp() -> None:
    rows = _rows(10)
    frozen = tuple(replace(row, observed_at=rows[0].observed_at) for row in rows)
    with pytest.raises(ValueError, match="Distinct"):
        temporal_cluster_split(frozen)


def test_experiment_selects_on_validation_and_tests_once() -> None:
    rows = _rows()
    report, split = run_offline_experiment(rows, seed=7)
    changed = tuple(
        replace(row, asking_price_vnd=row.asking_price_vnd * 2)
        if row.observation_id in split["test_ids"]
        else row
        for row in rows
    )
    changed_report, _ = run_offline_experiment(changed, seed=7)
    assert report["selected_model"] == changed_report["selected_model"]
    assert report["validation_models"] == changed_report["validation_models"]
    assert report["test_evaluations"] == 1
    assert (
        report["test_metrics_selected_model_only"]
        != changed_report["test_metrics_selected_model_only"]
    )
    assert set(split["train_ids"]).isdisjoint(split["test_ids"])


def test_random_forest_and_mlp_are_evaluated_on_same_split() -> None:
    report, _ = run_offline_experiment(
        _rows(), models=("B4_random_forest", "B8_sklearn_mlp")
    )
    assert set(report["validation_models"]) == {"B4_random_forest", "B8_sklearn_mlp"}
    assert report["selected_model"] in report["validation_models"]
    assert report["test_evaluations"] == 1


def test_only_selected_model_receives_test_rows(monkeypatch) -> None:
    calls = []
    predict = offline_experiment._predict_named

    def recorded(name, train, holdout, *, seed):
        calls.append((name, tuple(row.source_listing_id for row in holdout)))
        return predict(name, train, holdout, seed=seed)

    monkeypatch.setattr(offline_experiment, "_predict_named", recorded)
    report, split = run_offline_experiment(
        _rows(), models=("B0_global_median_unit_price", "B1_district_median_unit_price")
    )
    test_ids = tuple(split["test_ids"])
    assert [name for name, ids in calls if ids == test_ids] == [
        report["selected_model"]
    ]


def test_optional_models_are_reported_when_unavailable(monkeypatch) -> None:
    actual_find_spec = model_adapters.importlib.util.find_spec

    def find_spec(name):
        if name in {"xgboost", "lightgbm", "catboost", "torch"}:
            return None
        return actual_find_spec(name)

    monkeypatch.setattr(model_adapters.importlib.util, "find_spec", find_spec)
    report, _ = run_offline_experiment(
        _rows(),
        models=(
            "B0_global_median_unit_price",
            "B5_xgboost",
            "B6_lightgbm",
            "B7_catboost",
            "B9_pytorch_mlp",
        ),
    )
    assert report["evaluated_models"] == ["B0_global_median_unit_price"]
    assert set(report["model_status"]) == set(report["requested_models"])
    assert all(
        report["model_status"][name]["status"] == "unavailable"
        for name in ("B5_xgboost", "B6_lightgbm", "B7_catboost", "B9_pytorch_mlp")
    )
    with pytest.raises(ValueError, match="No requested model is available"):
        run_offline_experiment(_rows(), models=("B9_pytorch_mlp",))


def test_unknown_and_duplicate_model_requests_fail() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        run_offline_experiment(_rows(), models=("not_a_model",))
    with pytest.raises(ValueError, match="distinct model"):
        run_offline_experiment(_rows(), models=("B0_global_median_unit_price",) * 2)


def test_cli_writes_eda_experiment_and_split(tmp_path, monkeypatch) -> None:
    payload = [asdict(row) for row in _rows()]
    for item in payload:
        item["observed_at"] = item["observed_at"].isoformat()
    source = tmp_path / "gated.json"
    source.write_text(json.dumps({"records": payload}), encoding="utf-8")
    reports = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_offline_avm_experiment.py",
            "--input",
            str(source),
            "--reports-dir",
            str(reports),
        ],
    )
    assert main() == 0
    outputs = list(reports.glob("*.json"))
    assert len(outputs) == 3
    experiment = json.loads(next(reports.glob("*_experiment.json")).read_text())
    assert experiment["input_sha256"]
    assert experiment["test_evaluations"] == 1
