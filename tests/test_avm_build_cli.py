"""Build CLIs pass candidate-scoped artifacts through to build_dataset."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n", encoding="utf-8")
    return path


def test_national_dataset_cli_passes_project_coordinates_and_output(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script("build_batdongsan_national_avm_dataset.py")
    values = {
        "raw_path": _touch(tmp_path / "raw.json"),
        "quality_listing_path": _touch(tmp_path / "quality_listing.json"),
        "quality_observation_path": _touch(tmp_path / "quality_observation.json"),
        "candidates_path": _touch(tmp_path / "candidates.json"),
        "project_records_path": _touch(tmp_path / "project_records.json"),
        "project_coordinates_path": _touch(tmp_path / "coordinates.json"),
        "output_dir": tmp_path / "candidate_root",
        "geo_cache_path": _touch(tmp_path / "geo.sqlite"),
        "identity_review_path": _touch(tmp_path / "identity.json"),
        "timestamp_evidence_path": _touch(tmp_path / "timestamps.json"),
        "observed_at": None,
    }
    captured: dict = {}
    monkeypatch.setattr(
        module, "build_dataset", lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(module.ROOT / "scripts/build_batdongsan_national_avm_dataset.py"),
            "--raw",
            str(values["raw_path"]),
            "--quality-listing",
            str(values["quality_listing_path"]),
            "--quality-observation",
            str(values["quality_observation_path"]),
            "--project-candidates",
            str(values["candidates_path"]),
            "--project-records",
            str(values["project_records_path"]),
            "--project-coordinates",
            str(values["project_coordinates_path"]),
            "--output-dir",
            str(values["output_dir"]),
            "--geo-cache",
            str(values["geo_cache_path"]),
            "--identity-review",
            str(values["identity_review_path"]),
            "--timestamp-evidence",
            str(values["timestamp_evidence_path"]),
        ],
    )

    assert module.main() == 0
    assert captured == values


def test_pipeline_cli_passes_candidate_roots_and_skips_workbench(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script("build_batdongsan_avm_pipeline.py")
    snapshot = tmp_path / "quality_snapshot"
    snapshot.mkdir()
    paths = {
        "project_records": _touch(tmp_path / "project_records.json"),
        "project_coordinates": _touch(tmp_path / "project_coordinates.json"),
        "project_candidates": _touch(tmp_path / "project_candidates.json"),
        "identity_review": _touch(tmp_path / "identity_review.json"),
        "geo_cache": _touch(tmp_path / "geo_cache.sqlite"),
        "timestamp_evidence": _touch(tmp_path / "timestamp_evidence.json"),
        "output_dir": tmp_path / "candidate_output",
    }
    captured: dict = {}
    monkeypatch.setattr(
        module,
        "build_dataset",
        lambda **kwargs: captured.update(kwargs)
        or {"output_dir": str(tmp_path / "candidate_output" / "dataset")},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(module.ROOT / "scripts/build_batdongsan_avm_pipeline.py"),
            "--quality-snapshot",
            str(snapshot),
            "--project-candidates",
            str(paths["project_candidates"]),
            "--project-records",
            str(paths["project_records"]),
            "--project-coordinates",
            str(paths["project_coordinates"]),
            "--identity-review",
            str(paths["identity_review"]),
            "--output-dir",
            str(paths["output_dir"]),
            "--geo-cache",
            str(paths["geo_cache"]),
            "--timestamp-evidence",
            str(paths["timestamp_evidence"]),
            "--skip-analysis",
        ],
    )

    assert module.main() == 0
    assert captured["project_coordinates_path"] == paths["project_coordinates"]
    assert captured["output_dir"] == paths["output_dir"]
    assert captured["geo_cache_path"] == paths["geo_cache"]
    assert captured["timestamp_evidence_path"] == paths["timestamp_evidence"]
    assert captured["identity_review_path"] == paths["identity_review"]
    assert captured["project_records_path"] == paths["project_records"]
