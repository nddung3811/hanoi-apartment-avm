"""Offline Batdongsan project-link discovery tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from avm.acquisition.project_candidates import (
    SCHEMA_VERSION,
    discover_project_candidates,
)


def test_discovers_exact_project_anchors_and_preserves_evidence(
    tmp_path: Path,
) -> None:
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()
    body = b"""
    <html><body>
      <a href="https://batdongsan.com.vn/du-an-can-ho-ha-noi/alpha-pj123">
        Alpha 0901234567
      </a>
      <a href="https://www.batdongsan.com.vn/du-an-can-ho-ha-noi/alpha-renamed-pj123?utm=1#top">
        Alpha alias
      </a>
      <a href="https://batdongsan.com.vn/du-an-can-ho-ha-noi/beta-pj456/">Beta</a>
      <a href="http://batdongsan.com.vn/du-an-can-ho-ha-noi/http-pj999">HTTP</a>
      <a href="https://evil.example/du-an-can-ho-ha-noi/evil-pj999">External</a>
      <a href="https://batdongsan.com.vn/ban-can-ho-ha-noi/listing-pr999">Listing</a>
      <a href="https://batdongsan.com.vn.evil/du-an-can-ho-ha-noi/evil-pj998">Host</a>
      <a href="javascript:https://batdongsan.com.vn/du-an/x-pj997">Script</a>
    </body></html>
    """
    snapshot = snapshot_dir / "a.html"
    snapshot.write_bytes(body)
    output = tmp_path / "projects.json"

    report = discover_project_candidates(snapshot_dir, output)

    assert report["schema_version"] == SCHEMA_VERSION
    assert report["mode"] == "offline_replay"
    assert report["counts"] == {
        "snapshot_files_found": 1,
        "snapshots_scanned": 1,
        "snapshots_with_project_anchor": 1,
        "snapshot_read_failures": 0,
        "valid_project_anchor_occurrences": 3,
        "unique_project_ids": 2,
        "unique_canonical_urls": 3,
        "unique_url_aliases": 3,
    }
    assert [row["source_project_id"] for row in report["candidates"]] == [
        "123",
        "456",
    ]
    alpha = report["candidates"][0]
    assert alpha["source_project_key"] == "pj123"
    assert alpha["preferred_source_url"] == (
        "https://batdongsan.com.vn/du-an-can-ho-ha-noi/alpha-pj123"
    )
    assert len(alpha["url_aliases"]) == 2
    assert len(alpha["evidence"]) == 2
    assert "0901234567" not in json.dumps(alpha, ensure_ascii=False)
    assert all(item["snapshot_path"] == "a.html" for item in alpha["evidence"])
    assert all(
        item["snapshot_sha256"] == hashlib.sha256(body).hexdigest()
        for item in alpha["evidence"]
    )
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_limit_scans_sorted_snapshot_files_and_order_is_deterministic(
    tmp_path: Path,
) -> None:
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()
    (snapshot_dir / "z.html").write_text(
        '<a href="https://batdongsan.com.vn/du-an-foo/z-pj2">z</a>',
        encoding="utf-8",
    )
    (snapshot_dir / "a.html").write_text(
        '<a href="https://batdongsan.com.vn/du-an-foo/a-pj1">a</a>',
        encoding="utf-8",
    )

    limited = discover_project_candidates(
        snapshot_dir,
        tmp_path / "limited.json",
        limit=1,
    )
    full = discover_project_candidates(snapshot_dir, tmp_path / "full.json")

    assert limited["counts"]["snapshot_files_found"] == 2
    assert limited["counts"]["snapshots_scanned"] == 1
    assert [row["source_project_id"] for row in limited["candidates"]] == ["1"]
    assert [row["source_project_id"] for row in full["candidates"]] == ["1", "2"]
    assert full["candidates"][0]["evidence"][0]["snapshot_path"] == "a.html"


def test_refuses_unrelated_existing_schema_and_invalid_limits(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()
    (snapshot_dir / "a.html").write_text(
        '<a href="https://batdongsan.com.vn/du-an-foo/a-pj1">a</a>',
        encoding="utf-8",
    )
    output = tmp_path / "existing.json"
    output.write_text(
        json.dumps({"schema_version": "some-other-artifact-v1"}),
        encoding="utf-8",
    )
    before = output.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="unrelated output"):
        discover_project_candidates(snapshot_dir, output)
    assert output.read_text(encoding="utf-8") == before

    output.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "artifact_type": "unrelated-artifact",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unrelated output"):
        discover_project_candidates(snapshot_dir, output)

    with pytest.raises(ValueError, match="positive integer"):
        discover_project_candidates(snapshot_dir, tmp_path / "zero.json", limit=0)


def test_scans_only_frozen_snapshot_paths(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()
    for name, project_id in (("frozen.html", "1"), ("later.html", "2")):
        (snapshot_dir / name).write_text(
            f'<a href="https://batdongsan.com.vn/du-an-foo/x-pj{project_id}">x</a>',
            encoding="utf-8",
        )
    report = discover_project_candidates(
        snapshot_dir,
        tmp_path / "selected.json",
        snapshot_paths=[snapshot_dir / "frozen.html"],
    )
    assert report["counts"]["snapshots_scanned"] == 1
    assert [row["source_project_id"] for row in report["candidates"]] == ["1"]
    with pytest.raises(ValueError, match="outside directory"):
        discover_project_candidates(
            snapshot_dir,
            tmp_path / "rejected.json",
            snapshot_paths=[tmp_path / "other.html"],
        )
