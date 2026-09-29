from __future__ import annotations

import hashlib
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from avm.parsing.batdongsan import PARSER_VERSION, BatdongsanDetailParser
from avm.parsing.listing_replay import SCHEMA_VERSION as LISTING_REVISION_SCHEMA
from avm.parsing.listing_replay import SNAPSHOT_ID

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests/fixtures/batdongsan_listing_replay_primary.html"
sys.path.insert(0, str(ROOT / "scripts"))
national_quality = importlib.import_module("build_batdongsan_national_quality")
pipeline = importlib.import_module("build_batdongsan_avm_pipeline")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _revision_setup(tmp_path: Path) -> dict:
    project_root = tmp_path / "project"
    snapshot_relative = Path("data/quality/national_quality") / SNAPSHOT_ID
    snapshot_dir = project_root / snapshot_relative
    ids = ("12345678", "87654321")
    raw_rows = []
    parsed_rows = []
    parser = BatdongsanDetailParser()
    fixture_body = FIXTURE.read_bytes()

    for index, listing_id in enumerate(ids):
        relative_html = Path("data/raw/detail_html") / f"{listing_id}.html"
        html_path = project_root / relative_html
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_bytes(fixture_body)
        url = f"https://batdongsan.com.vn/mau-pr{listing_id}"
        raw = {
            "listing_id": listing_id,
            "url": url,
            "_snapshot_path": relative_html.as_posix(),
            "parser_version": "old-parser-v0",
            "title": "stale parsed title",
            "district": "stale parsed district",
            "asking_price_vnd": 1,
        }
        if index == 0:
            raw["crawl_time"] = "2026-09-20T10:30:00+07:00"
        raw_rows.append(raw)
        parsed = asdict(parser.parse(fixture_body, url=url))
        parsed_rows.append(
            {
                "listing_id": listing_id,
                "status": "parsed",
                "record": parsed,
                "failure_reason": None,
                "provenance": {
                    "snapshot_id": SNAPSHOT_ID,
                    "snapshot_path": relative_html.as_posix(),
                    "snapshot_sha256": _sha256(html_path),
                    "acquired_at_utc": None,
                    "acquisition_timestamp_source": None,
                    "acquisition_timestamp_status": "not_recorded_in_frozen_inputs",
                },
            }
        )

    raw_path = snapshot_dir / "raw.json"
    checkpoint_path = snapshot_dir / "checkpoint.json"
    _write_json(raw_path, {"records": raw_rows})
    _write_json(
        checkpoint_path,
        {
            "records": raw_rows,
            "global_parser_success_ids": list(ids),
            "partitions": {
                "market-hanoi": {
                    "market": "Hanoi",
                    "discovered_listing_ids": list(ids),
                }
            },
        },
    )
    _write_json(snapshot_dir / "quality_listing.json", {"records": []})
    _write_json(snapshot_dir / "quality_observation.json", {"records": []})
    declared_sources = {"raw": "a" * 64, "checkpoint": "b" * 64}
    _write_json(
        snapshot_dir / "report.json",
        {"input_sha256": declared_sources},
    )

    snapshot_files = {
        name: {
            "path": (snapshot_relative / name).as_posix(),
            "sha256": _sha256(snapshot_dir / name),
        }
        for name in (
            "raw.json",
            "checkpoint.json",
            "quality_listing.json",
            "quality_observation.json",
            "report.json",
        )
    }
    revision = {
        "schema_version": LISTING_REVISION_SCHEMA,
        "revision_id": f"{SNAPSHOT_ID}__{PARSER_VERSION}",
        "snapshot_id": SNAPSHOT_ID,
        "parser_version": PARSER_VERSION,
        "network_used": False,
        "provenance": {
            "snapshot_path": snapshot_relative.as_posix(),
            "snapshot_files": snapshot_files,
            "quality_report_declared_source_sha256": declared_sources,
        },
        "coverage": {
            "requested_listings": len(ids),
            "revision_rows": len(ids),
            "parsed": len(ids),
            "parse_failed": 0,
        },
        "records": parsed_rows,
    }
    revision_path = project_root / "data/processed/listing-revision.json"
    _write_json(revision_path, revision)
    revision, revision_sha256 = national_quality._stable(revision_path)
    raw, raw_sha256 = national_quality._stable(raw_path)
    checkpoint, checkpoint_sha256 = national_quality._stable(checkpoint_path)
    return {
        "project_root": project_root,
        "snapshot_dir": snapshot_dir,
        "raw": raw,
        "raw_sha256": raw_sha256,
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "revision": revision,
        "revision_sha256": revision_sha256,
    }


def _validate_setup(setup: dict, revision: dict | None = None) -> dict:
    return national_quality._listing_revision_records(
        revision or setup["revision"],
        revision_sha256=setup["revision_sha256"],
        raw_sha256=setup["raw_sha256"],
        checkpoint_sha256=setup["checkpoint_sha256"],
        records=setup["raw"]["records"],
        project_root=setup["project_root"],
    )


def test_listing_revision_merge_replaces_parser_fields_and_keeps_source_provenance(
    tmp_path: Path,
) -> None:
    setup = _revision_setup(tmp_path)
    parsed_by_id = _validate_setup(setup)
    merged = national_quality._merge_listing_revision(
        setup["raw"]["records"], parsed_by_id
    )

    first, second = merged
    assert first["title"] != "stale parsed title"
    assert first["asking_price_vnd"] == parsed_by_id["12345678"]["record"][
        "asking_price_vnd"
    ]
    assert first["parser_version"] == PARSER_VERSION
    assert first["district"] == "Quận Cầu Giấy"
    assert first["crawl_time"] == "2026-09-20T10:30:00+07:00"
    assert "crawl_time" not in second
    assert first["_snapshot_path"] == setup["raw"]["records"][0]["_snapshot_path"]
    assert first["_listing_revision_provenance"]["revision_sha256"] == setup[
        "revision_sha256"
    ]
    assert first["_listing_revision_provenance"]["acquired_at_utc"] is None
    assert national_quality._quality_version(
        setup["raw_sha256"], setup["checkpoint_sha256"]
    ) != national_quality._quality_version(
        setup["raw_sha256"],
        setup["checkpoint_sha256"],
        setup["revision_sha256"],
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda value: value.update(parser_version="old-parser-v0"),
            "parser_version",
        ),
        (
            lambda value: value.update(snapshot_id="snapshot-other"),
            "snapshot",
        ),
        (
            lambda value: value["coverage"].update(parse_failed=1),
            "parse_failed",
        ),
        (
            lambda value: value["records"][0]["provenance"].update(
                snapshot_path="data/raw/detail_html/other.html"
            ),
            "source path",
        ),
    ],
)
def test_listing_revision_contract_fails_closed(
    tmp_path: Path, mutate, message: str
) -> None:
    setup = _revision_setup(tmp_path)
    changed = json.loads(json.dumps(setup["revision"]))
    mutate(changed)

    with pytest.raises(ValueError, match=message):
        _validate_setup(setup, changed)


def test_listing_revision_rejects_input_hash_mismatch(tmp_path: Path) -> None:
    setup = _revision_setup(tmp_path)

    with pytest.raises(ValueError, match="--raw does not match"):
        national_quality._listing_revision_records(
            setup["revision"],
            revision_sha256=setup["revision_sha256"],
            raw_sha256="0" * 64,
            checkpoint_sha256=setup["checkpoint_sha256"],
            records=setup["raw"]["records"],
            project_root=setup["project_root"],
        )


def test_partial_quality_output_is_rejected_instead_of_reused(
    tmp_path: Path,
) -> None:
    partial = tmp_path / "snapshot-partial"
    partial.mkdir()
    _write_json(partial / "raw.json", {"records": []})

    with pytest.raises(RuntimeError, match="Incomplete quality output"):
        national_quality._validate_existing_output(
            partial,
            input_sha256={"raw": "a" * 64, "checkpoint": "b" * 64},
            listing_revision_sha256=None,
            expected_listings=1,
            expected_observations=1,
        )


def test_one_command_pipeline_passes_project_records_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    snapshot = tmp_path / "quality-snapshot"
    candidates = tmp_path / "candidates.json"
    project_records = tmp_path / "project-records-v0.2.0.json"
    project_records.write_text("{}", encoding="utf-8")
    captured: dict = {}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_batdongsan_avm_pipeline.py",
            "--quality-snapshot",
            str(snapshot),
            "--project-candidates",
            str(candidates),
            "--project-records",
            str(project_records),
        ],
    )

    def build_dataset(**kwargs):
        captured.update(kwargs)
        return {"output_dir": str(tmp_path / "dataset")}

    monkeypatch.setattr(pipeline, "build_dataset", build_dataset)
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *args, **kwargs: None)

    assert pipeline.main() == 0
    assert captured["project_records_path"] == project_records
    assert "modeling_dataset=" in capsys.readouterr().out
