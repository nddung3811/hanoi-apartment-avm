import json
from pathlib import Path

import pytest

from avm.acquisition import project_replay


def _manifest(tmp_path: Path, entries: list[dict]) -> tuple[Path, Path]:
    root = tmp_path / "snapshots"
    root.mkdir()
    (root / "directory.html").write_text("<html>directory</html>", encoding="utf-8")
    (root / "detail.html").write_text("<html>detail</html>", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": project_replay.MANIFEST_SCHEMA_VERSION,
                "snapshots": entries,
            }
        ),
        encoding="utf-8",
    )
    return manifest, root


def _entry(kind: str, filename: str, url: str) -> dict:
    return {
        "kind": kind,
        "source_url": url,
        "snapshot_path": filename,
        "fetched_at_utc": "2026-09-20T07:00:00+07:00",
    }


def test_replay_outputs_provenance_and_is_idempotent(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        project_replay,
        "parse_project_directory",
        lambda html, url: [
            {
                "source_project_id": "123",
                "source_url": "https://batdongsan.com.vn/du-an-can-ho/vi-du-pj123",
            }
        ],
    )
    monkeypatch.setattr(
        project_replay,
        "parse_project_detail",
        lambda html, url: {
            "source_project_id": "123",
            "source_url": url,
            "name": "Example",
        },
    )
    manifest, root = _manifest(
        tmp_path,
        [
            _entry(
                "directory",
                "directory.html",
                "https://batdongsan.com.vn/du-an-bat-dong-san",
            ),
            _entry(
                "detail",
                "detail.html",
                "https://batdongsan.com.vn/du-an-can-ho/vi-du-pj123",
            ),
        ],
    )
    output = tmp_path / "project_records.json"
    report_path = tmp_path / "project_report.json"
    first = project_replay.replay_project_snapshots(manifest, root, output, report_path)
    before = output.stat().st_mtime_ns
    second = project_replay.replay_project_snapshots(
        manifest, root, output, report_path
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert first == second
    assert output.stat().st_mtime_ns == before
    assert first["distinct_detail_project_ids"] == 1
    assert payload["detail_records"][0]["provenance"]["snapshot_sha256"]
    assert payload["detail_records"][0]["provenance"]["fetched_at_utc"].endswith(
        "+00:00"
    )
    assert payload["directory_records"][0]["source_project_id"] == "123"


def test_replay_rejects_path_escape_and_naive_time(tmp_path) -> None:
    manifest, root = _manifest(
        tmp_path,
        [
            _entry(
                "detail",
                "../manifest.json",
                "https://batdongsan.com.vn/du-an-can-ho/a-pj123",
            )
        ],
    )
    with pytest.raises(ValueError, match="under snapshot_root"):
        project_replay.replay_project_snapshots(
            manifest, root, tmp_path / "out.json", tmp_path / "report.json"
        )
    entry = _entry(
        "detail", "detail.html", "https://batdongsan.com.vn/du-an-can-ho/a-pj123"
    )
    entry["fetched_at_utc"] = "2026-09-20T07:00:00"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": project_replay.MANIFEST_SCHEMA_VERSION,
                "snapshots": [entry],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="timezone"):
        project_replay.replay_project_snapshots(
            manifest, root, tmp_path / "out.json", tmp_path / "report.json"
        )


def test_replay_refuses_to_overwrite_unrelated_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        project_replay,
        "parse_project_detail",
        lambda html, url: {"source_project_id": "123", "source_url": url},
    )
    manifest, root = _manifest(
        tmp_path,
        [
            _entry(
                "detail",
                "detail.html",
                "https://batdongsan.com.vn/du-an-can-ho/a-pj123",
            )
        ],
    )
    output = tmp_path / "existing.json"
    output.write_text(
        json.dumps({"schema_version": "listing-checkpoint"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        project_replay.replay_project_snapshots(
            manifest, root, output, tmp_path / "report.json"
        )
    assert (
        json.loads(output.read_text(encoding="utf-8"))["schema_version"]
        == "listing-checkpoint"
    )


def test_replay_rejects_offsite_url_and_wrong_project_id(tmp_path, monkeypatch) -> None:
    manifest, root = _manifest(
        tmp_path,
        [_entry("detail", "detail.html", "https://example.com/du-an/a-pj123")],
    )
    with pytest.raises(ValueError, match="Batdongsan project page"):
        project_replay.replay_project_snapshots(
            manifest, root, tmp_path / "out.json", tmp_path / "report.json"
        )
    entry = _entry("detail", "detail.html", "https://batdongsan.com.vn/du-an/a-pj123")
    manifest.write_text(
        json.dumps(
            {
                "schema_version": project_replay.MANIFEST_SCHEMA_VERSION,
                "snapshots": [entry],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        project_replay,
        "parse_project_detail",
        lambda html, url: {
            "source_project_id": "999",
            "source_url": "https://batdongsan.com.vn/du-an/a-pj999",
        },
    )
    with pytest.raises(ValueError, match="Detail project ID disagrees"):
        project_replay.replay_project_snapshots(
            manifest, root, tmp_path / "out.json", tmp_path / "report.json"
        )
