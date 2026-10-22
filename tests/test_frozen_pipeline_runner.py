"""Offline runner accepts both compact and pretty printed step reports."""

from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).parents[1] / "scripts/run_frozen_batdongsan_pipeline.py"
SPEC = importlib.util.spec_from_file_location("frozen_pipeline_runner", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_last_json_accepts_pretty_report(tmp_path: Path) -> None:
    log = tmp_path / "report.log"
    log.write_text('{\n  "output": "snapshot-x",\n  "counts": {"records": 2}\n}\n')

    assert MODULE._last_json(log)["counts"]["records"] == 2


def test_last_json_uses_final_pipeline_result(tmp_path: Path) -> None:
    log = tmp_path / "pipeline.log"
    log.write_text('step started\n{"output": "intermediate"}\n'
                   '{"output_dir": "final"}\n')

    assert MODULE._last_json(log)["output_dir"] == "final"


def test_last_json_accepts_pretty_result_after_status_line(tmp_path: Path) -> None:
    log = tmp_path / "pipeline.log"
    log.write_text(
        'modeling_dataset=dataset\\modeling_dataset.json\n'
        '{\n  "output_dir": "final",\n  "rows": 2\n}\n'
    )

    assert MODULE._last_json(log) == {"output_dir": "final", "rows": 2}


def test_pipeline_command_passes_candidate_cache_and_output_roots(
    tmp_path: Path,
) -> None:
    paths = {
        "quality": tmp_path / "quality",
        "candidates": tmp_path / "candidates.json",
        "records": tmp_path / "project_records.json",
        "coordinates": tmp_path / "project_coordinates.json",
        "output": tmp_path / "candidate_root",
        "cache": tmp_path / "geo_cache.sqlite",
        "identity": tmp_path / "identity.json",
        "timestamps": tmp_path / "timestamps.json",
    }
    command = MODULE._pipeline_command(
        quality_snapshot=paths["quality"],
        project_candidates=paths["candidates"],
        project_records=paths["records"],
        project_coordinates=paths["coordinates"],
        output_dir=paths["output"],
        geo_cache=paths["cache"],
        identity_review=paths["identity"],
        timestamp_evidence=paths["timestamps"],
    )

    for flag, value in (
        ("--quality-snapshot", paths["quality"]),
        ("--project-candidates", paths["candidates"]),
        ("--project-records", paths["records"]),
        ("--project-coordinates", paths["coordinates"]),
        ("--output-dir", paths["output"]),
        ("--geo-cache", paths["cache"]),
        ("--identity-review", paths["identity"]),
        ("--timestamp-evidence", paths["timestamps"]),
    ):
        assert command[command.index(flag) + 1] == str(value)
    assert "--skip-analysis" in command
