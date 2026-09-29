import hashlib
import json
from pathlib import Path

import pytest

from avm.parsing import listing_replay

FIXTURES = Path(__file__).parent / "fixtures"
URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-mau-pr12345678"
SNAPSHOT_ID = listing_replay.SNAPSHOT_ID


def _snapshot(
    tmp_path: Path,
    body: bytes | None = None,
    *,
    raw_crawl_time: str | None = None,
    checkpoint_crawl_time: str | None = None,
    snapshot_id: str = SNAPSHOT_ID,
) -> tuple[Path, Path]:
    project_root = tmp_path / "project"
    snapshot_dir = (
        project_root / "data" / "quality" / "national_quality" / snapshot_id
    )
    html_path = project_root / "data" / "raw" / "detail_html" / "12345678.html"
    snapshot_dir.mkdir(parents=True)
    html_path.parent.mkdir(parents=True)
    html_path.write_bytes(
        body
        if body is not None
        else (FIXTURES / "batdongsan_listing_replay_primary.html").read_bytes()
    )
    raw_row = {
        "listing_id": "12345678",
        "url": URL,
        "_snapshot_path": "data\\raw\\detail_html\\12345678.html",
        "parser_version": "batdongsan-detail-prototype-v0.1.1",
    }
    if raw_crawl_time is not None:
        raw_row["crawl_time"] = raw_crawl_time
    checkpoint = {
        "records": [
            {
                **raw_row,
                **(
                    {"crawl_time": checkpoint_crawl_time}
                    if checkpoint_crawl_time is not None
                    else {}
                ),
            }
        ],
        "global_parser_success_ids": ["12345678"],
        "detail_attempts": [
            {
                "listing_id": "12345678",
                "url": URL,
                "snapshot_path": raw_row["_snapshot_path"],
                "parse_success": True,
            }
        ],
    }
    (snapshot_dir / "raw.json").write_text(
        json.dumps({"records": [raw_row]}), encoding="utf-8"
    )
    (snapshot_dir / "checkpoint.json").write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )
    (snapshot_dir / "quality_listing.json").write_text(
        json.dumps({"records": [{"listing_id": "12345678", "city": "Hanoi"}]}),
        encoding="utf-8",
    )
    (snapshot_dir / "quality_observation.json").write_text(
        json.dumps({"records": [{"listing_id": "12345678", "observation_id": "1"}]}),
        encoding="utf-8",
    )
    (snapshot_dir / "report.json").write_text(
        json.dumps(
            {
                "schema_version": "batdongsan-national-quality-v5",
                "listing_rows": 1,
                "observation_rows": 1,
                "input_sha256": {
                    "raw": "a" * 64,
                    "checkpoint": "b" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    return project_root, snapshot_dir


def test_replay_writes_deterministic_revision_with_source_coverage(tmp_path) -> None:
    project_root, snapshot_dir = _snapshot(tmp_path)
    output = project_root / "data" / "processed" / "revision.json"

    first = listing_replay.replay_listing_snapshot(
        snapshot_dir,
        project_root=project_root,
        output_path=output,
        expected_listing_count=1,
        expected_observation_count=1,
    )
    first_bytes = output.read_bytes()
    first_mtime = output.stat().st_mtime_ns
    second = listing_replay.replay_listing_snapshot(
        snapshot_dir,
        project_root=project_root,
        output_path=output,
        expected_listing_count=1,
        expected_observation_count=1,
    )

    assert first == second
    assert output.read_bytes() == first_bytes
    assert output.stat().st_mtime_ns == first_mtime
    assert first["coverage"]["requested_listings"] == 1
    assert first["coverage"]["parsed"] == 1
    assert first["coverage"]["parse_failed"] == 0
    assert first["records"][0]["record"]["asking_price_vnd"] == 5_000_000_000
    provenance = first["records"][0]["provenance"]
    assert (
        provenance["snapshot_sha256"]
        == hashlib.sha256(
            (
                project_root / "data" / "raw" / "detail_html" / "12345678.html"
            ).read_bytes()
        ).hexdigest()
    )
    assert provenance["acquired_at_utc"] is None
    assert provenance["acquisition_timestamp_status"] == "not_recorded_in_frozen_inputs"
    assert first["reconciliation"]["acquisition_timestamp_missing"] == 1
    assert first["network_used"] is False


def test_replay_accepts_new_frozen_snapshot_and_derives_output(tmp_path) -> None:
    snapshot_id = "snapshot-560db145ae73"
    project_root, snapshot_dir = _snapshot(tmp_path, snapshot_id=snapshot_id)

    artifact = listing_replay.replay_listing_snapshot(
        snapshot_dir, project_root=project_root
    )

    assert artifact["snapshot_id"] == snapshot_id
    assert artifact["revision_id"].startswith(f"{snapshot_id}__")
    assert artifact["records"][0]["provenance"]["snapshot_id"] == snapshot_id
    assert (
        project_root
        / "data"
        / "processed"
        / "batdongsan_listing_revisions"
        / f"{listing_replay.SCHEMA_VERSION}__{artifact['revision_id']}.json"
    ).is_file()


def test_parser_failure_remains_a_covered_failure_row(tmp_path) -> None:
    project_root, snapshot_dir = _snapshot(
        tmp_path, b"<html><body>not a listing</body></html>"
    )
    output = project_root / "data" / "processed" / "revision.json"

    artifact = listing_replay.replay_listing_snapshot(
        snapshot_dir,
        project_root=project_root,
        output_path=output,
        expected_listing_count=1,
        expected_observation_count=1,
    )

    assert artifact["coverage"]["revision_rows"] == 1
    assert artifact["coverage"]["parsed"] == 0
    assert artifact["coverage"]["parse_failed"] == 1
    assert artifact["records"][0]["status"] == "parse_failed"
    assert artifact["records"][0]["record"] is None
    assert (
        "primary listing container not found"
        in artifact["records"][0]["failure_reason"]
    )


def test_replay_preserves_per_listing_crawl_time_and_rejects_conflicts(
    tmp_path,
) -> None:
    project_root, snapshot_dir = _snapshot(
        tmp_path / "timestamp",
        raw_crawl_time="2026-09-20T23:30:00+07:00",
    )
    output = project_root / "data" / "processed" / "revision.json"
    artifact = listing_replay.replay_listing_snapshot(
        snapshot_dir,
        project_root=project_root,
        output_path=output,
        expected_listing_count=1,
        expected_observation_count=1,
    )

    provenance = artifact["records"][0]["provenance"]
    assert provenance["acquired_at_utc"] == "2026-09-20T16:30:00+00:00"
    assert provenance["acquisition_timestamp_source"] == "raw.crawl_time"
    assert artifact["reconciliation"]["acquisition_timestamp_recorded"] == 1
    assert artifact["reconciliation"]["acquisition_timestamp_missing"] == 0

    project_root, snapshot_dir = _snapshot(
        tmp_path / "checkpoint_time",
        checkpoint_crawl_time="2026-09-20T23:30:00+07:00",
    )
    artifact = listing_replay.replay_listing_snapshot(
        snapshot_dir,
        project_root=project_root,
        output_path=project_root / "data" / "processed" / "recovered.json",
        expected_listing_count=1,
        expected_observation_count=1,
    )
    provenance = artifact["records"][0]["provenance"]
    assert provenance["acquired_at_utc"] == "2026-09-20T16:30:00+00:00"
    assert provenance["acquisition_timestamp_source"] == "checkpoint.records.crawl_time"
    assert artifact["reconciliation"]["acquisition_timestamp_checkpoint_recovered"] == 1

    project_root, snapshot_dir = _snapshot(
        tmp_path / "conflict",
        raw_crawl_time="2026-09-20T23:30:00+07:00",
        checkpoint_crawl_time="2026-09-21T00:00:00+07:00",
    )
    with pytest.raises(
        ValueError, match="Conflicting per-listing acquisition timestamps"
    ):
        listing_replay.replay_listing_snapshot(
            snapshot_dir,
            project_root=project_root,
            output_path=project_root / "data" / "processed" / "conflict.json",
            expected_listing_count=1,
            expected_observation_count=1,
        )


def test_replay_fails_closed_on_missing_html_or_layer_mismatch(tmp_path) -> None:
    project_root, snapshot_dir = _snapshot(tmp_path)
    html_path = project_root / "data" / "raw" / "detail_html" / "12345678.html"
    html_path.unlink()
    with pytest.raises(FileNotFoundError):
        listing_replay.replay_listing_snapshot(
            snapshot_dir,
            project_root=project_root,
            output_path=project_root / "data" / "processed" / "missing.json",
            expected_listing_count=1,
            expected_observation_count=1,
        )

    project_root, snapshot_dir = _snapshot(tmp_path / "second")
    listing_path = snapshot_dir / "quality_listing.json"
    listing_path.write_text(
        json.dumps({"records": [{"listing_id": "87654321", "city": "Hanoi"}]}),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="raw listing IDs disagree with quality_listing IDs"
    ):
        listing_replay.replay_listing_snapshot(
            snapshot_dir,
            project_root=project_root,
            output_path=project_root / "data" / "processed" / "mismatch.json",
            expected_listing_count=1,
            expected_observation_count=1,
        )
