"""Bounded, offline-safe Batdongsan project-detail collection tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from avm.acquisition import project_collection
from avm.acquisition.project_candidates import ARTIFACT_TYPE, SCHEMA_VERSION
from avm.acquisition.project_replay import MANIFEST_SCHEMA_VERSION


class FakeResponse:
    """Small response double matching the collector's fetch contract."""

    def __init__(self, body: bytes, *, status: int, url: str) -> None:
        self.body = body
        self.status = status
        self.url = url
        self.headers = {"content-type": "text/html"}
        self.history = []


def _candidate_url(project_id: str) -> str:
    return f"https://batdongsan.com.vn/du-an-can-ho-ha-noi/demo-pj{project_id}"


def _write_candidates(path: Path, project_ids: list[str]) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "mode": "offline_replay",
        "candidates": [
            {
                "source_project_id": project_id,
                "preferred_source_url": _candidate_url(project_id),
                "evidence": [{"snapshot_path": "listing.html"}],
            }
            for project_id in project_ids
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "checkpoint_path": tmp_path / "checkpoint.json",
        "raw_dir": tmp_path / "raw",
        "manifest_path": tmp_path / "manifest.json",
        "output_path": tmp_path / "source_records.json",
        "replay_report_path": tmp_path / "replay_report.json",
        "collection_report_path": tmp_path / "collection_report.json",
        "diagnostics_path": tmp_path / "diagnostics.json",
        "lock_path": tmp_path / "collector.lock",
    }


def _collect(
    candidates_path: Path,
    paths: dict[str, Path],
    *,
    fetch,
    max_details: int = 1,
    sleep=None,
    skip_fetch_errors: bool = False,
    defer_replay: bool = False,
    include_project_ids: set[str] | None = None,
    recheck_invalid: bool = False,
) -> dict:
    kwargs = dict(paths)
    kwargs.update(
        {
            "candidates_path": candidates_path,
            "max_details": max_details,
            "delay_seconds": project_collection.MIN_DELAY_SECONDS,
            "fetch": fetch,
            "skip_fetch_errors": skip_fetch_errors,
            "defer_replay": defer_replay,
            "include_project_ids": include_project_ids,
            "recheck_invalid": recheck_invalid,
        }
    )
    if sleep is not None:
        kwargs["sleep"] = sleep
    return project_collection.collect_project_details(**kwargs)


def test_valid_response_persists_immutable_snapshot_and_replay_outputs(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101"])
    paths = _paths(tmp_path)
    body = (
        b"<html><head><title>Demo Project 101</title></head><body>"
        b"<h1>Demo Project 101</h1><div data-field='location'>Hanoi</div>"
        b"</body></html>"
    )
    url = _candidate_url("101")
    calls: list[str] = []

    def fetch(requested_url: str) -> FakeResponse:
        calls.append(requested_url)
        return FakeResponse(body, status=200, url=requested_url)

    report = _collect(candidates_path, paths, fetch=fetch)

    assert calls == [url]
    assert report["attempted_this_run"] == 1
    assert report["successful_total"] == 1
    assert report["stop_reason"] == "all_candidates_completed"
    diagnostics = json.loads(paths["diagnostics_path"].read_text(encoding="utf-8"))
    assert diagnostics["raw_html_retained"] is False
    assert diagnostics["attempts"][0]["html_size_bytes"] == len(body)
    assert diagnostics["attempts"][0]["response_headers"] == {
        "content-type": "text/html"
    }

    snapshots = sorted(paths["raw_dir"].glob("*.html"))
    assert len(snapshots) == 1
    assert snapshots[0].read_bytes() == body
    assert hashlib.sha256(body).hexdigest() in paths["checkpoint_path"].read_text(
        encoding="utf-8"
    )

    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["snapshots"] == [
        {
            "kind": "detail",
            "source_url": url,
            "snapshot_path": snapshots[0].name,
            "fetched_at_utc": manifest["snapshots"][0]["fetched_at_utc"],
        }
    ]

    records = json.loads(paths["output_path"].read_text(encoding="utf-8"))
    assert records["detail_records"][0]["source_project_id"] == "101"
    assert records["detail_records"][0]["provenance"]["snapshot_sha256"] == (
        hashlib.sha256(body).hexdigest()
    )
    replay_report = json.loads(paths["replay_report_path"].read_text(encoding="utf-8"))
    assert replay_report["detail_records"] == 1

    before = snapshots[0].stat().st_mtime_ns
    second = _collect(candidates_path, paths, fetch=fetch)
    assert second["attempted_this_run"] == 0
    assert calls == [url]
    assert snapshots[0].stat().st_mtime_ns == before


def test_defer_replay_keeps_snapshot_and_manifest_without_rewriting_source_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101"])
    paths = _paths(tmp_path)
    body = (
        b"<html><head><title>Demo Project 101</title></head><body>"
        b"<h1>Demo Project 101</h1>"
        b"<div data-field='location'>Hanoi</div></body></html>"
    )

    def fail_if_replayed(*args, **kwargs):
        pytest.fail("project replay must be deferred")

    monkeypatch.setattr(
        project_collection, "replay_project_snapshots", fail_if_replayed
    )
    report = _collect(
        candidates_path,
        paths,
        fetch=lambda requested_url: FakeResponse(
            body, status=200, url=requested_url
        ),
        defer_replay=True,
    )

    snapshots = list(paths["raw_dir"].glob("*.html"))
    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    assert len(snapshots) == 1
    assert snapshots[0].read_bytes() == body
    assert len(manifest["snapshots"]) == 1
    assert report["replay_deferred"] is True
    assert report["replay_detail_records"] is None
    assert not paths["output_path"].exists()
    assert not paths["replay_report_path"].exists()


def test_batch_finalizer_skips_replay_when_manifest_and_parser_are_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from avm.parsing.batdongsan_project import PARSER_VERSION
    from scripts import run_batdongsan_project_batches as batch_runner

    quality_dir = tmp_path / "data/quality"
    processed_dir = tmp_path / "data/processed"
    quality_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    monkeypatch.setattr(batch_runner, "ROOT", tmp_path)
    collection_report_path = quality_dir / "batdongsan_project_collection_report.json"
    monkeypatch.setattr(
        batch_runner, "REPORT", collection_report_path
    )
    manifest_path = quality_dir / "batdongsan_project_snapshot_manifest.json"
    manifest_path.write_text(
        '{"schema_version":"test","snapshots":[]}', encoding="utf-8"
    )
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (processed_dir / "batdongsan_project_source_records.json").write_text(
        json.dumps(
            {"manifest_sha256": manifest_sha, "parser_version": PARSER_VERSION}
        ),
        encoding="utf-8",
    )
    (quality_dir / "batdongsan_project_replay_report.json").write_text(
        json.dumps({"manifest_sha256": manifest_sha, "detail_records": 7}),
        encoding="utf-8",
    )
    batch_runner.REPORT.write_text(
        json.dumps({"replay_deferred": True, "replay_detail_records": None}),
        encoding="utf-8",
    )

    def fail_if_replayed(*args, **kwargs):
        pytest.fail("current replay artifacts should be reused")

    monkeypatch.setattr(batch_runner, "replay_project_snapshots", fail_if_replayed)
    batch_runner._finalize_replay()

    finalized = json.loads(batch_runner.REPORT.read_text(encoding="utf-8"))
    assert finalized["replay_deferred"] is False
    assert finalized["final_replay_completed"] is True
    assert finalized["replay_detail_records"] == 7


def test_resume_skips_successful_project_and_fetches_only_pending_id(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101", "202"])
    paths = _paths(tmp_path)
    bodies = {
        "101": (
            b"<html><title>Demo Project 101</title><h1>Demo Project 101</h1>"
            b"<div data-field='location'>Hanoi</div></html>"
        ),
        "202": (
            b"<html><title>Demo Project 202</title><h1>Demo Project 202</h1>"
            b"<div data-field='location'>Hanoi</div></html>"
        ),
    }
    calls: list[str] = []

    def fetch(requested_url: str) -> FakeResponse:
        calls.append(requested_url)
        project_id = requested_url.rsplit("-pj", 1)[1]
        return FakeResponse(bodies[project_id], status=200, url=requested_url)

    first = _collect(candidates_path, paths, fetch=fetch, max_details=1)
    assert first["successful_total"] == 1

    second = _collect(candidates_path, paths, fetch=fetch, max_details=2)

    assert calls == [_candidate_url("101"), _candidate_url("202")]
    assert second["attempted_this_run"] == 1
    assert second["successful_total"] == 2
    checkpoint = json.loads(paths["checkpoint_path"].read_text(encoding="utf-8"))
    assert [row["source_project_id"] for row in checkpoint["successful"]] == [
        "101",
        "202",
    ]
    assert len(list(paths["raw_dir"].glob("*.html"))) == 2


def test_fetch_error_is_deferred_while_other_projects_continue_and_retry_once(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101", "202", "303"])
    paths = _paths(tmp_path)
    calls: list[str] = []

    def fetch(url: str) -> FakeResponse:
        calls.append(url)
        if url.endswith("pj101") and calls.count(url) == 1:
            raise TimeoutError("navigation timed out")
        project_id = url.rsplit("-pj", 1)[1]
        body = (
            f"<html><title>Demo Project {project_id}</title>"
            f"<h1>Demo Project {project_id}</h1>"
            "<div data-field='location'>Hanoi</div></html>"
        ).encode()
        return FakeResponse(body, status=200, url=url)

    first = _collect(
        candidates_path,
        paths,
        fetch=fetch,
        max_details=3,
        sleep=lambda _: None,
    )

    assert calls == [
        _candidate_url("101"),
        _candidate_url("202"),
        _candidate_url("303"),
    ]
    assert first["attempted_this_run"] == 3
    assert first["successful_total"] == 2
    assert first["stop_reason"] == "fetch_error_deferred"
    assert first["deferred_fetch_error_project_ids"] == ["101"]

    primary_plan = project_collection.preview_project_collection(
        candidates_path,
        paths["checkpoint_path"],
        max_details=3,
        skip_fetch_errors=True,
    )
    retry_plan = project_collection.preview_project_collection(
        candidates_path,
        paths["checkpoint_path"],
        max_details=3,
        include_project_ids={"101"},
    )
    assert primary_plan["next_project_ids"] == []
    assert primary_plan["fetch_error_project_ids"] == ["101"]
    assert retry_plan["next_project_ids"] == ["101"]

    second = _collect(
        candidates_path,
        paths,
        fetch=fetch,
        include_project_ids={"101"},
    )
    assert second["successful_total"] == 3
    assert second["deferred_fetch_error_count"] == 0
    assert calls[-1] == _candidate_url("101")


def test_watchdog_deferral_records_retryable_error_without_fetching(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101", "202"])
    paths = _paths(tmp_path)

    deferred = project_collection.defer_project_fetch_errors(
        candidates_path,
        paths["checkpoint_path"],
        lock_path=paths["lock_path"],
        diagnostics_path=paths["diagnostics_path"],
        project_ids={"101"},
    )

    assert deferred == ["101"]
    plan = project_collection.preview_project_collection(
        candidates_path,
        paths["checkpoint_path"],
        max_details=2,
        skip_fetch_errors=True,
    )
    assert plan["next_project_ids"] == ["202"]
    assert plan["fetch_error_project_ids"] == ["101"]
    checkpoint = json.loads(paths["checkpoint_path"].read_text(encoding="utf-8"))
    assert checkpoint["attempts"][-1]["source_project_id"] == "101"
    assert checkpoint["attempts"][-1]["classification"] == "FETCH_ERROR"
    assert checkpoint["attempts"][-1]["reason"] == "watchdog_no_progress"
    diagnostics = json.loads(paths["diagnostics_path"].read_text(encoding="utf-8"))
    assert diagnostics["attempts"][-1]["evidence_available"] is False


def test_three_consecutive_fetch_errors_safe_stop_the_batch(tmp_path: Path) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101", "202", "303", "404"])
    paths = _paths(tmp_path)
    calls: list[str] = []

    def fetch(url: str) -> FakeResponse:
        calls.append(url)
        raise TimeoutError("navigation timed out")

    report = _collect(
        candidates_path,
        paths,
        fetch=fetch,
        max_details=4,
        sleep=lambda _: None,
    )

    assert len(calls) == 3
    assert report["attempted_this_run"] == 3
    assert report["stop_reason"] == "consecutive_fetch_errors"
    checkpoint = json.loads(paths["checkpoint_path"].read_text(encoding="utf-8"))
    assert [row["classification"] for row in checkpoint["attempts"]] == [
        "FETCH_ERROR",
        "FETCH_ERROR",
        "FETCH_ERROR",
    ]


def test_blocked_challenge_safe_stops_without_raw_snapshot(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["303", "404"])
    paths = _paths(tmp_path)
    calls: list[str] = []

    def fetch(requested_url: str) -> FakeResponse:
        calls.append(requested_url)
        return FakeResponse(
            b"<html><title>Just a moment...</title>"
            b"<div id='challenge-form'>challenge</div></html>",
            status=403,
            url=requested_url,
        )

    report = _collect(candidates_path, paths, fetch=fetch, max_details=2)

    assert calls == [_candidate_url("303")]
    assert report["stop_reason"] == "blocked"
    assert report["attempted_this_run"] == 1
    assert report["successful_total"] == 0
    assert not paths["raw_dir"].exists()
    assert (
        json.loads(paths["manifest_path"].read_text(encoding="utf-8"))["snapshots"]
        == []
    )
    assert (
        json.loads(paths["output_path"].read_text(encoding="utf-8"))["detail_records"]
        == []
    )
    checkpoint = json.loads(paths["checkpoint_path"].read_text(encoding="utf-8"))
    assert checkpoint["attempts"][0]["classification"] == "BLOCKED"
    assert checkpoint["successful"] == []
    diagnostics = json.loads(paths["diagnostics_path"].read_text(encoding="utf-8"))
    assert diagnostics["attempts"][0]["marker_groups"]["challenge"]
    plan = project_collection.preview_project_collection(
        candidates_path, paths["checkpoint_path"], max_details=1
    )
    assert plan["blocked_pending_review"] is True
    assert plan["next_project_ids"] == []
    with pytest.raises(RuntimeError, match="access review required"):
        _collect(
            candidates_path,
            paths,
            fetch=lambda url: pytest.fail(f"Unexpected re-fetch: {url}"),
        )


def test_skip_reviewed_blocked_continues_other_id_without_retry(tmp_path: Path) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["303", "404"])
    paths = _paths(tmp_path)
    denied = FakeResponse(
        b"<html><title>Just a moment...</title></html>",
        status=403,
        url=_candidate_url("303"),
    )
    first = _collect(candidates_path, paths, fetch=lambda url: denied)
    assert first["stop_reason"] == "blocked"
    plan = project_collection.preview_project_collection(
        candidates_path,
        paths["checkpoint_path"],
        max_details=2,
        skip_reviewed_blocked=True,
    )
    assert plan["next_project_ids"] == ["404"]
    assert plan["blocked_project_count"] == 1
    calls = []

    def fetch(url: str) -> FakeResponse:
        calls.append(url)
        return FakeResponse(
            b"<html><title>Demo</title><h1>Demo</h1>"
            b"<div data-field='location'>Hanoi</div></html>",
            status=200,
            url=url,
        )

    second = project_collection.collect_project_details(
        candidates_path,
        **paths,
        max_details=2,
        delay_seconds=project_collection.MIN_DELAY_SECONDS,
        fetch=fetch,
        skip_reviewed_blocked=True,
    )
    assert calls == [_candidate_url("404")]
    assert second["successful_total"] == 1
    assert second["stop_reason"] == "invalid_pending_review"


def test_skip_reviewed_blocked_continues_after_new_block_in_same_batch(
    tmp_path: Path,
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["303", "404"])
    paths = _paths(tmp_path)
    calls: list[str] = []

    def fetch(url: str) -> FakeResponse:
        calls.append(url)
        if url.endswith("pj303"):
            return FakeResponse(
                b"<html><title>Just a moment...</title></html>",
                status=403,
                url=url,
            )
        return FakeResponse(
            b"<html><title>Demo</title><h1>Demo</h1>"
            b"<div data-field='location'>Hanoi</div></html>",
            status=200,
            url=url,
        )

    report = project_collection.collect_project_details(
        candidates_path,
        **paths,
        max_details=2,
        delay_seconds=project_collection.MIN_DELAY_SECONDS,
        fetch=fetch,
        skip_reviewed_blocked=True,
    )
    assert calls == [_candidate_url("303"), _candidate_url("404")]
    assert report["successful_total"] == 1
    assert report["attempt_status_counts"]["BLOCKED"] == 1


def test_invalid_project_is_quarantined_on_next_batch(tmp_path: Path) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101", "202"])
    paths = _paths(tmp_path)
    calls: list[str] = []

    def fetch(url: str) -> FakeResponse:
        calls.append(url)
        if url.endswith("pj101"):
            return FakeResponse(
                b"<html><h1>Unrelated page</h1></html>", status=200, url=url
            )
        return FakeResponse(
            b"<html><h1>Demo Project 202</h1>"
            b"<div data-field='location'>Hanoi</div></html>",
            status=200,
            url=url,
        )

    first = _collect(candidates_path, paths, fetch=fetch, max_details=2)
    assert first["stop_reason"] == "invalid_response"
    invalid_files = list((paths["raw_dir"] / "invalid").glob("*.html"))
    assert len(invalid_files) == 1
    assert b"Unrelated page" in invalid_files[0].read_bytes()
    plan = project_collection.preview_project_collection(
        candidates_path, paths["checkpoint_path"], max_details=2
    )
    assert plan["next_project_ids"] == ["202"]
    assert plan["invalid_pending_review"] == 1
    second = _collect(candidates_path, paths, fetch=fetch, max_details=2)
    assert second["successful_total"] == 1
    assert second["stop_reason"] == "invalid_pending_review"
    assert calls == [_candidate_url("101"), _candidate_url("202")]


def test_invalid_project_can_be_rechecked_once(tmp_path: Path) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101"])
    paths = _paths(tmp_path)
    invalid = FakeResponse(
        b"<html><h1>Shell only</h1></html>",
        status=200,
        url=_candidate_url("101"),
    )
    first = _collect(candidates_path, paths, fetch=lambda _: invalid)
    assert first["stop_reason"] == "invalid_response"

    valid = FakeResponse(
        b"<html><title>Demo</title><body><h1>Demo</h1>"
        b"<div data-field='location'>Hanoi</div></body></html>",
        status=200,
        url=_candidate_url("101"),
    )
    second = _collect(
        candidates_path,
        paths,
        fetch=lambda _: valid,
        max_details=1,
        include_project_ids={"101"},
        recheck_invalid=True,
    )
    assert second["successful_total"] == 1
    assert second["invalid_pending_review"] == 0


def test_load_candidates_rejects_invalid_project_urls_and_ids(tmp_path: Path) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101"])

    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    payload["candidates"][0]["preferred_source_url"] = (
        "http://batdongsan.com.vn/du-an-can-ho-ha-noi/demo-pj101"
    )
    candidates_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid project candidate URL"):
        project_collection.load_project_candidates(candidates_path)

    payload["candidates"][0]["preferred_source_url"] = _candidate_url("999")
    candidates_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid project candidate URL"):
        project_collection.load_project_candidates(candidates_path)


@pytest.mark.parametrize(
    ("max_details", "delay_seconds"),
    [
        (0, project_collection.MIN_DELAY_SECONDS),
        (
            project_collection.MAX_DETAILS_PER_RUN + 1,
            project_collection.MIN_DELAY_SECONDS,
        ),
        (1, project_collection.MIN_DELAY_SECONDS - 0.01),
        (1, float("nan")),
        (1, float("inf")),
    ],
)
def test_collection_budget_is_bounded(
    tmp_path: Path, max_details: int, delay_seconds: float
) -> None:
    candidates_path = tmp_path / "candidates.json"
    _write_candidates(candidates_path, ["101"])
    with pytest.raises(ValueError, match="max_details|delay_seconds"):
        project_collection.collect_project_details(
            candidates_path,
            **_paths(tmp_path),
            max_details=max_details,
            delay_seconds=delay_seconds,
            fetch=lambda _: pytest.fail("fetch must not run for invalid budget"),
        )


def test_access_gate_requires_current_project_scope(tmp_path: Path) -> None:
    from scripts.collect_batdongsan_projects import _require_current_access_gate

    allowed = tmp_path / "allowed.md"
    allowed.write_text(
        "# Current decision: **GO_WITH_CONSTRAINTS**\n### Apartment project pages\n",
        encoding="utf-8",
    )
    _require_current_access_gate(allowed)

    blocked = tmp_path / "blocked.md"
    blocked.write_text(
        "# Current decision: **NO-GO**\n### Apartment project pages\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="GO_WITH_CONSTRAINTS"):
        _require_current_access_gate(blocked)

    listing_only = tmp_path / "listing-only.md"
    listing_only.write_text(
        "# Current decision: **GO_WITH_CONSTRAINTS**\n"
        "### Individual apartment listing pages\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="project pages"):
        _require_current_access_gate(listing_only)
