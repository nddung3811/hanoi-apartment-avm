"""Bounded project-detail acquisition, isolated from the listing crawler."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from avm.acquisition.project_candidates import ARTIFACT_TYPE, SCHEMA_VERSION
from avm.acquisition.project_page_health import (
    classify_project_response,
    inspect_project_response,
)
from avm.acquisition.project_replay import (
    MANIFEST_SCHEMA_VERSION,
    replay_project_snapshots,
)
from avm.acquisition.single_instance import SingleInstanceLock

CHECKPOINT_SCHEMA = "batdongsan-project-collection-checkpoint-v1"
REPORT_SCHEMA = "batdongsan-project-collection-report-v1"
DIAGNOSTIC_SCHEMA = "batdongsan-project-access-diagnostics-v1"
_PROJECT_ID = re.compile(r"-pj(?P<id>[0-9]+)/?$", re.IGNORECASE)
MAX_DETAILS_PER_RUN = 20
MIN_DELAY_SECONDS = 5.0


def load_project_candidates(path: Path) -> tuple[str, list[dict[str, str | int]]]:
    """Validate a frozen candidate artifact and rank high-support projects first."""

    body = path.read_bytes()
    payload = json.loads(body)
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("artifact_type") != ARTIFACT_TYPE
        or not isinstance(payload.get("candidates"), list)
    ):
        raise ValueError("Input is not a project-candidates artifact")
    candidates: list[dict[str, str | int]] = []
    seen: set[str] = set()
    for index, record in enumerate(payload["candidates"]):
        if not isinstance(record, dict):
            raise ValueError(f"Candidate {index} must be an object")
        project_id = str(record.get("source_project_id", ""))
        url = record.get("preferred_source_url")
        if not project_id.isdigit() or not isinstance(url, str):
            raise ValueError(f"Candidate {index} lacks project ID or URL")
        _validate_project_url(url, project_id)
        if project_id in seen:
            raise ValueError(f"Duplicate source_project_id: {project_id}")
        seen.add(project_id)
        evidence = record.get("evidence", [])
        if not isinstance(evidence, list):
            raise ValueError(f"Candidate {index} evidence must be a list")
        candidates.append(
            {
                "source_project_id": project_id,
                "source_url": url,
                "support": len(evidence),
            }
        )
    candidates.sort(
        key=lambda row: (-int(row["support"]), int(row["source_project_id"]))
    )
    return hashlib.sha256(body).hexdigest(), candidates


def preview_project_collection(
    candidates_path: Path,
    checkpoint_path: Path,
    *,
    max_details: int,
    skip_reviewed_blocked: bool = False,
    skip_fetch_errors: bool = False,
    include_project_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Show a bounded read-only plan, without opening a browser or writing state."""

    _validate_budget(max_details, MIN_DELAY_SECONDS)
    if skip_fetch_errors and include_project_ids is not None:
        raise ValueError("skip_fetch_errors and include_project_ids are exclusive")
    candidate_sha, candidates = load_project_candidates(candidates_path)
    checkpoint = _load_checkpoint(checkpoint_path, candidate_sha)
    completed = {row["source_project_id"] for row in checkpoint["successful"]}
    invalid_ids = _invalid_project_ids(checkpoint)
    blocked_ids = _blocked_project_ids(checkpoint) if skip_reviewed_blocked else set()
    fetch_error_ids = _fetch_error_project_ids(checkpoint)
    pending = [
        row
        for row in candidates
        if row["source_project_id"] not in completed
        and row["source_project_id"] not in invalid_ids
        and row["source_project_id"] not in blocked_ids
    ]
    eligible = [
        row
        for row in pending
        if (not skip_fetch_errors or row["source_project_id"] not in fetch_error_ids)
        and (
            include_project_ids is None
            or row["source_project_id"] in include_project_ids
        )
    ]
    pending_fetch_errors = [
        row for row in pending if row["source_project_id"] in fetch_error_ids
    ]
    blocked = _blocked_pending_review(checkpoint)
    return {
        "candidate_count": len(candidates),
        "successful_count": len(completed),
        "pending_count": len(pending),
        "eligible_pending_count": len(eligible),
        "fetch_error_project_ids": [
            row["source_project_id"] for row in pending_fetch_errors
        ],
        "fetch_error_pending_count": len(pending_fetch_errors),
        "invalid_pending_review": len(invalid_ids - completed),
        "blocked_pending_review": blocked and not skip_reviewed_blocked,
        "blocked_project_count": len(_blocked_project_ids(checkpoint) - completed),
        "next_project_ids": []
        if blocked and not skip_reviewed_blocked
        else [row["source_project_id"] for row in eligible[:max_details]],
    }


def defer_project_fetch_errors(
    candidates_path: Path,
    checkpoint_path: Path,
    *,
    lock_path: Path,
    diagnostics_path: Path | None,
    project_ids: set[str],
    reason: str = "watchdog_no_progress",
) -> list[str]:
    """Record watchdog-deferred IDs without opening a browser or changing raw data."""

    if not project_ids or any(not project_id.isdigit() for project_id in project_ids):
        raise ValueError("project_ids must contain one or more numeric IDs")
    if reason != "watchdog_no_progress":
        raise ValueError("Unsupported fetch-error deferral reason")
    candidate_sha, candidates = load_project_candidates(candidates_path)
    candidate_by_id = {str(row["source_project_id"]): row for row in candidates}
    unknown_ids = project_ids - candidate_by_id.keys()
    if unknown_ids:
        raise ValueError(f"Unknown project IDs: {', '.join(sorted(unknown_ids))}")

    deferred_at = datetime.now(UTC).isoformat()
    with SingleInstanceLock(lock_path):
        checkpoint = _load_checkpoint(checkpoint_path, candidate_sha)
        completed = {row["source_project_id"] for row in checkpoint["successful"]}
        invalid_ids = _invalid_project_ids(checkpoint)
        blocked_ids = _blocked_project_ids(checkpoint)
        ineligible = project_ids & (completed | invalid_ids | blocked_ids)
        if ineligible:
            raise ValueError(
                "Cannot defer completed, invalid, or blocked projects: "
                f"{', '.join(sorted(ineligible))}"
            )

        diagnostics = _load_diagnostics(diagnostics_path)
        for project_id in sorted(project_ids, key=int):
            url = str(candidate_by_id[project_id]["source_url"])
            checkpoint["attempts"].append(
                _attempt(
                    project_id,
                    url,
                    deferred_at,
                    "FETCH_ERROR",
                    reason,
                )
            )
            diagnostics.append(
                {
                    "source_project_id": project_id,
                    "source_url": url,
                    "fetched_at_utc": deferred_at,
                    "transport_error": "WatchdogNoProgress",
                    "evidence_available": False,
                }
            )
        _write_diagnostics(diagnostics_path, diagnostics)
        _write_json_atomic(checkpoint_path, checkpoint, CHECKPOINT_SCHEMA)
    return sorted(project_ids, key=int)


def collect_project_details(
    candidates_path: Path,
    *,
    checkpoint_path: Path,
    raw_dir: Path,
    manifest_path: Path,
    output_path: Path,
    replay_report_path: Path,
    collection_report_path: Path,
    lock_path: Path,
    max_details: int,
    delay_seconds: float,
    fetch: Callable[[str], Any],
    sleep: Callable[[float], None] = time.sleep,
    recheck_blocked: bool = False,
    recheck_invalid: bool = False,
    skip_reviewed_blocked: bool = False,
    skip_fetch_errors: bool = False,
    defer_replay: bool = False,
    include_project_ids: set[str] | None = None,
    diagnostics_path: Path | None = None,
) -> dict[str, Any]:
    """Fetch a bounded batch, deferring individual fetch errors for a retry pass."""

    _validate_budget(max_details, delay_seconds)
    if skip_fetch_errors and include_project_ids is not None:
        raise ValueError("skip_fetch_errors and include_project_ids are exclusive")
    if recheck_blocked and max_details != 1:
        raise ValueError("Blocked recheck must request exactly one project")
    if recheck_invalid and (
        max_details != 1
        or include_project_ids is None
        or len(include_project_ids) != 1
    ):
        raise ValueError("Invalid recheck must request exactly one project")
    candidate_sha, candidates = load_project_candidates(candidates_path)
    with SingleInstanceLock(lock_path):
        checkpoint = _load_checkpoint(checkpoint_path, candidate_sha)
        diagnostics = _load_diagnostics(diagnostics_path)
        if _blocked_pending_review(checkpoint) and not (
            recheck_blocked or skip_reviewed_blocked
        ):
            raise RuntimeError("Project collection blocked; access review required")
        known_invalid_ids = _invalid_project_ids(checkpoint)
        if recheck_invalid and not include_project_ids.issubset(known_invalid_ids):
            raise ValueError(
                "Invalid recheck requires a project pending invalid review"
            )
        _write_json_atomic(checkpoint_path, checkpoint, CHECKPOINT_SCHEMA)
        completed = {row["source_project_id"] for row in checkpoint["successful"]}
        invalid_ids = set() if recheck_invalid else known_invalid_ids
        blocked_ids = (
            _blocked_project_ids(checkpoint) if skip_reviewed_blocked else set()
        )
        fetch_error_ids = _fetch_error_project_ids(checkpoint)
        pending = [
            row
            for row in candidates
            if row["source_project_id"] not in completed
            and row["source_project_id"] not in invalid_ids
            and row["source_project_id"] not in blocked_ids
            and (
                not skip_fetch_errors
                or row["source_project_id"] not in fetch_error_ids
            )
            and (
                include_project_ids is None
                or row["source_project_id"] in include_project_ids
            )
        ]
        attempted_this_run = 0
        stop_reason = "budget_exhausted"
        consecutive_fetch_errors = 0
        if not pending and _unresolved_fetch_error_ids(
            checkpoint, completed, invalid_ids, _blocked_project_ids(checkpoint)
        ):
            stop_reason = "fetch_error_deferred"
        elif not pending and (invalid_ids | blocked_ids) - completed:
            stop_reason = "unresolved_pending_review"
        for candidate in pending[:max_details]:
            if attempted_this_run:
                sleep(delay_seconds)
            attempted_this_run += 1
            project_id = candidate["source_project_id"]
            url = candidate["source_url"]
            attempted_at = datetime.now(UTC).isoformat()
            try:
                response = fetch(url)
            except Exception as error:
                diagnostics.append(
                    {
                        "source_project_id": project_id,
                        "source_url": url,
                        "fetched_at_utc": attempted_at,
                        "transport_error": type(error).__name__,
                        "evidence_available": False,
                    }
                )
                _write_diagnostics(diagnostics_path, diagnostics)
                checkpoint["attempts"].append(
                    _attempt(
                        project_id,
                        url,
                        attempted_at,
                        "FETCH_ERROR",
                        type(error).__name__,
                    )
                )
                _write_json_atomic(checkpoint_path, checkpoint, CHECKPOINT_SCHEMA)
                consecutive_fetch_errors += 1
                stop_reason = "fetch_error_deferred"
                if consecutive_fetch_errors >= 3:
                    stop_reason = "consecutive_fetch_errors"
                    break
                continue
            consecutive_fetch_errors = 0
            fetched_at = datetime.now(UTC).isoformat()
            status = getattr(response, "status", None)
            final_url = str(getattr(response, "url", "") or url)
            body = getattr(response, "body", b"")
            if not isinstance(body, bytes | bytearray):
                checkpoint["attempts"].append(
                    _attempt(project_id, url, fetched_at, "INVALID", "non_bytes_body")
                )
                _write_json_atomic(checkpoint_path, checkpoint, CHECKPOINT_SCHEMA)
                stop_reason = "invalid_response"
                break
            html = bytes(body).decode("utf-8", errors="replace")
            diagnostic = inspect_project_response(
                html,
                status=status if isinstance(status, int) else None,
                expected_project_id=project_id,
                final_url=final_url,
            )
            diagnostic.update(
                {
                    "source_project_id": project_id,
                    "source_url": url,
                    "fetched_at_utc": fetched_at,
                    "evidence_available": True,
                    "response_headers": _selected_response_headers(response),
                    "redirect_chain": _redirect_chain(response),
                }
            )
            diagnostics.append(diagnostic)
            _write_diagnostics(diagnostics_path, diagnostics)
            try:
                health = classify_project_response(
                    html,
                    status=status if isinstance(status, int) else None,
                    expected_project_id=project_id,
                    final_url=final_url,
                )
            except Exception as error:
                checkpoint["attempts"].append(
                    _attempt(
                        project_id,
                        url,
                        fetched_at,
                        "CLASSIFIER_ERROR",
                        type(error).__name__,
                        http_status=status if isinstance(status, int) else None,
                        final_url=final_url,
                    )
                )
                _write_json_atomic(checkpoint_path, checkpoint, CHECKPOINT_SCHEMA)
                stop_reason = "classifier_error"
                break
            classification = health["classification"]
            checkpoint["attempts"].append(
                _attempt(
                    project_id,
                    url,
                    fetched_at,
                    classification,
                    health["reason"],
                    http_status=status if isinstance(status, int) else None,
                    final_url=final_url,
                )
            )
            if (
                classification == "INVALID"
                and status == 200
                and not any(
                    diagnostic["marker_groups"][group]
                    for group in ("challenge", "access_denied", "captcha")
                )
            ):
                invalid_snapshot = _persist_immutable(
                    raw_dir / "invalid", project_id, bytes(body)
                )
                checkpoint["attempts"][-1]["invalid_snapshot_path"] = str(
                    invalid_snapshot.relative_to(raw_dir)
                )
                checkpoint["attempts"][-1]["invalid_snapshot_sha256"] = hashlib.sha256(
                    bytes(body)
                ).hexdigest()
            if classification in {"VALID", "VALID_WITH_HTTP_WARNING"}:
                snapshot = _persist_immutable(raw_dir, project_id, bytes(body))
                checkpoint["successful"].append(
                    {
                        "source_project_id": project_id,
                        "source_url": url,
                        "final_url": final_url,
                        "fetched_at_utc": fetched_at,
                        "http_status": status,
                        "classification": classification,
                        "snapshot_path": snapshot.name,
                        "snapshot_sha256": hashlib.sha256(bytes(body)).hexdigest(),
                    }
                )
                completed.add(project_id)
            elif classification == "BLOCKED":
                stop_reason = "blocked"
            else:
                stop_reason = "invalid_response"
            _write_json_atomic(checkpoint_path, checkpoint, CHECKPOINT_SCHEMA)
            if classification == "BLOCKED" and skip_reviewed_blocked:
                # Quarantine this URL and keep crawling the remaining batch.
                stop_reason = "budget_exhausted"
                continue
            if classification not in {"VALID", "VALID_WITH_HTTP_WARNING"}:
                break
        else:
            if len(pending) <= max_details:
                unresolved_fetch_errors = _unresolved_fetch_error_ids(
                    checkpoint,
                    completed,
                    invalid_ids,
                    _blocked_project_ids(checkpoint),
                )
                if unresolved_fetch_errors:
                    stop_reason = "fetch_error_deferred"
                elif (invalid_ids | blocked_ids) - completed:
                    stop_reason = "invalid_pending_review"
                else:
                    stop_reason = "all_candidates_completed"

        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "snapshots": [
                {
                    "kind": "detail",
                    "source_url": row["source_url"],
                    "snapshot_path": row["snapshot_path"],
                    "fetched_at_utc": row["fetched_at_utc"],
                }
                for row in checkpoint["successful"]
            ],
        }
        _write_json_atomic(manifest_path, manifest, MANIFEST_SCHEMA_VERSION)
        replay = None
        if not defer_replay:
            replay = replay_project_snapshots(
                manifest_path, raw_dir, output_path, replay_report_path
            )
        deferred_fetch_errors = _unresolved_fetch_error_ids(
            checkpoint,
            completed,
            _invalid_project_ids(checkpoint),
            _blocked_project_ids(checkpoint),
        )
        report = {
            "schema_version": REPORT_SCHEMA,
            "candidate_sha256": candidate_sha,
            "attempted_this_run": attempted_this_run,
            "successful_total": len(checkpoint["successful"]),
            "remaining": sum(
                row["source_project_id"] not in completed for row in candidates
            ),
            "invalid_pending_review": len(known_invalid_ids - completed),
            "deferred_fetch_error_count": len(deferred_fetch_errors),
            "deferred_fetch_error_project_ids": sorted(
                deferred_fetch_errors, key=int
            ),
            "stop_reason": stop_reason,
            "attempt_status_counts": dict(
                sorted(
                    Counter(
                        row["classification"] for row in checkpoint["attempts"]
                    ).items()
                )
            ),
            "replay_detail_records": replay["detail_records"] if replay else None,
            "replay_deferred": defer_replay,
            "diagnostics_records": len(diagnostics),
        }
        _write_json_atomic(collection_report_path, report, REPORT_SCHEMA)
        return report


def _load_checkpoint(path: Path, candidate_sha: str) -> dict[str, Any]:
    if not path.exists():
        return {
            "schema_version": CHECKPOINT_SCHEMA,
            "candidate_sha256": candidate_sha,
            "attempts": [],
            "successful": [],
            "candidate_sha256_history": [candidate_sha],
        }
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema_version") != CHECKPOINT_SCHEMA
        or not isinstance(checkpoint.get("attempts"), list)
        or not isinstance(checkpoint.get("successful"), list)
    ):
        raise ValueError("Project checkpoint does not match frozen candidates")
    ids = [row["source_project_id"] for row in checkpoint["successful"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate successful project ID in checkpoint")
    if checkpoint.get("candidate_sha256") != candidate_sha:
        history = checkpoint.setdefault("candidate_sha256_history", [])
        if not isinstance(history, list):
            raise ValueError("Invalid candidate SHA history in checkpoint")
        if candidate_sha not in history:
            history.append(candidate_sha)
        checkpoint["candidate_sha256"] = candidate_sha
    return checkpoint


def _validate_project_url(url: str, project_id: str) -> None:
    parsed = urlparse(url)
    match = _PROJECT_ID.search(parsed.path)
    if (
        parsed.scheme != "https"
        or parsed.netloc not in {"batdongsan.com.vn", "www.batdongsan.com.vn"}
        or not parsed.path.startswith("/du-an")
        or match is None
        or int(match.group("id")) != int(project_id)
    ):
        raise ValueError(f"Invalid project candidate URL for {project_id}")


def _blocked_pending_review(checkpoint: dict[str, Any]) -> bool:
    attempts = checkpoint["attempts"]
    return bool(attempts and attempts[-1].get("classification") == "BLOCKED")


def _blocked_project_ids(checkpoint: dict[str, Any]) -> set[str]:
    """Keep denied URLs in review without retrying them in another batch."""

    return {
        str(row["source_project_id"])
        for row in checkpoint["attempts"]
        if row.get("classification") == "BLOCKED"
    }


def _invalid_project_ids(checkpoint: dict[str, Any]) -> set[str]:
    """Quarantine failed pages so a later batch cannot hammer the same URL."""

    return {
        str(row["source_project_id"])
        for row in checkpoint["attempts"]
        if row.get("classification") in {"INVALID", "CLASSIFIER_ERROR"}
    }


def _fetch_error_project_ids(checkpoint: dict[str, Any]) -> set[str]:
    """Keep transport failures retryable without treating them as successful."""

    return {
        str(row["source_project_id"])
        for row in checkpoint["attempts"]
        if row.get("classification") == "FETCH_ERROR"
    }


def _unresolved_fetch_error_ids(
    checkpoint: dict[str, Any],
    completed: set[str],
    invalid_ids: set[str],
    blocked_ids: set[str],
) -> set[str]:
    return (
        _fetch_error_project_ids(checkpoint)
        - completed
        - invalid_ids
        - blocked_ids
    )


def _validate_budget(max_details: int, delay_seconds: float) -> None:
    if not 1 <= max_details <= MAX_DETAILS_PER_RUN:
        raise ValueError(f"max_details must be between 1 and {MAX_DETAILS_PER_RUN}")
    if not math.isfinite(delay_seconds) or delay_seconds < MIN_DELAY_SECONDS:
        raise ValueError(f"delay_seconds must be >= {MIN_DELAY_SECONDS}")


def _attempt(
    project_id: str,
    url: str,
    fetched_at: str,
    classification: str,
    reason: str,
    *,
    http_status: int | None = None,
    final_url: str | None = None,
) -> dict[str, Any]:
    return {
        "source_project_id": project_id,
        "source_url": url,
        "fetched_at_utc": fetched_at,
        "classification": classification,
        "reason": reason,
        "http_status": http_status,
        "final_url": final_url,
    }


def _load_diagnostics(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != DIAGNOSTIC_SCHEMA
        or not isinstance(payload.get("attempts"), list)
    ):
        raise ValueError("Project diagnostics do not match the expected schema")
    return [row for row in payload["attempts"] if isinstance(row, dict)]


def _write_diagnostics(path: Path | None, attempts: list[dict[str, Any]]) -> None:
    if path is None:
        return
    _write_json_atomic(
        path,
        {
            "schema_version": DIAGNOSTIC_SCHEMA,
            "attempts": attempts,
            "raw_html_retained": False,
            "notes": [
                "Bounded metadata only; response HTML and browser state are "
                "not retained.",
                "Visible-text preview is truncated for audit and may contain "
                "challenge text.",
            ],
        },
        DIAGNOSTIC_SCHEMA,
    )


def _selected_response_headers(response: Any) -> dict[str, str]:
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "items"):
        return {}
    wanted = {
        "content-length",
        "content-type",
        "cf-mitigated",
        "location",
        "retry-after",
        "server",
        "x-cache",
    }
    selected: dict[str, str] = {}
    for key, value in headers.items():
        name = str(key).casefold()
        if name in wanted:
            selected[name] = str(value)[:300]
    return selected


def _redirect_chain(response: Any) -> list[dict[str, Any]]:
    chain = getattr(response, "history", None)
    if chain is None:
        chain = getattr(response, "redirect_chain", None)
    if not isinstance(chain, (list, tuple)):
        return []
    result: list[dict[str, Any]] = []
    for item in chain[:10]:
        if isinstance(item, str):
            result.append({"url": item})
            continue
        url = getattr(item, "url", None)
        status = getattr(item, "status", None)
        record: dict[str, Any] = {}
        if url:
            record["url"] = str(url)
        if isinstance(status, int):
            record["status"] = status
        if record:
            result.append(record)
    return result


def _persist_immutable(raw_dir: Path, project_id: str, body: bytes) -> Path:
    digest = hashlib.sha256(body).hexdigest()
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"pj{project_id}-{digest[:16]}.html"
    try:
        with path.open("xb") as handle:
            handle.write(body)
    except FileExistsError:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Project snapshot hash collision") from None
    return path


def _write_json_atomic(path: Path, payload: dict[str, Any], schema: str) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict) or existing.get("schema_version") != schema:
            raise ValueError(f"Refusing to overwrite unrelated artifact: {path}")
        if existing == payload:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
