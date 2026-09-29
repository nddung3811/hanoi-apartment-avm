"""Build an offline access-review report for the bounded project preflight."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data/processed/batdongsan_project_candidates.json"
CHECKPOINT = ROOT / "data/quality/batdongsan_project_collection_checkpoint.json"
DIAGNOSTICS = ROOT / "data/quality/batdongsan_project_access_diagnostics.json"
WARMUP_DIAGNOSTICS = (
    ROOT / "data/quality/batdongsan_project_warmup_diagnostics.json"
)
LISTING_CHECKPOINT = (
    ROOT / "data/quality/batdongsan_full_current_snapshot_checkpoint.json"
)
OUTPUT = ROOT / "data/quality/batdongsan_project_access_review.json"
COLLECTION_REPORT = ROOT / "data/quality/batdongsan_project_collection_report.json"


def main() -> int:
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    diagnostics = json.loads(DIAGNOSTICS.read_text(encoding="utf-8"))
    warmup = _load_optional(WARMUP_DIAGNOSTICS)
    listing = _load_optional(LISTING_CHECKPOINT)
    collection = _load_optional(COLLECTION_REPORT) or {}
    rows = candidates["candidates"]
    url_audit = _audit_urls(rows)
    latest_attempt = checkpoint["attempts"][-1]
    latest_success = latest_attempt["classification"] == "VALID"
    probe = (
        {
            "request_url": latest_attempt["source_url"],
            "final_url": latest_attempt["final_url"],
            "http_status": latest_attempt["http_status"],
            "original_classification": "VALID",
            "health_reason": latest_attempt["reason"],
            "raw_snapshot_retained": True,
            "previous_blocked_probes": len(
                [a for a in checkpoint["attempts"] if a["classification"] == "BLOCKED"]
            ),
        }
        if latest_success
        else _latest_probe(checkpoint, diagnostics)
    )
    report: dict[str, Any] = {
        "schema_version": "batdongsan-project-access-review-v1",
        "mode": "offline_audit_plus_bounded_live_preflight",
        "candidate_discovery": {
            "snapshot_files_found": candidates["counts"]["snapshot_files_found"],
            "snapshots_scanned": candidates["counts"]["snapshots_scanned"],
            "valid_project_anchor_occurrences": candidates["counts"][
                "valid_project_anchor_occurrences"
            ],
            "unique_project_ids": candidates["counts"]["unique_project_ids"],
            "unique_canonical_urls": candidates["counts"]["unique_canonical_urls"],
        },
        "url_discovery_audit": url_audit,
        "pj6639": {
            "source_project_id": "6639",
            "source_href": _candidate(rows, "6639")["preferred_source_url"],
            "canonical_url": _candidate(rows, "6639")["canonical_urls"][0],
            "source_href_used_for_fetch": True,
            "synthetic_url_used": False,
        },
        "access_diagnosis": probe,
        "latest_category_warmup": _latest_warmup(warmup),
        "acquisition_comparison": {
            "listing_runner": {
                "session": "reused StealthySession",
                "headless": False,
                "real_chrome": True,
                "solve_cloudflare": True,
                "warm_category_navigation": True,
                "rendered_dom_state_capture": True,
                "google_search": True,
                "timeout_ms": 60000,
                "retries": 1,
                "locale": "vi-VN",
                "timezone": "Asia/Ho_Chi_Minh",
                "observed_artifact": str(LISTING_CHECKPOINT.relative_to(ROOT)),
            },
            "project_runner": {
                "session": "isolated StealthySession",
                "headless": False,
                "real_chrome": True,
                "solve_cloudflare": True,
                "warm_category_navigation": True,
                "rendered_dom_state_capture": True,
                "google_search": True,
                "timeout_ms": 60000,
                "retries": 1,
                "locale": "vi-VN",
                "timezone": "Asia/Ho_Chi_Minh",
            },
            "differences_relevant_to_failure": [
                "Project runner keeps a separate project checkpoint/raw boundary.",
                "Project category warmup now uses the listing runner's direct "
                "page navigation and waits for a valid rendered listing DOM.",
            ],
            "listing_crawler_changed_or_restarted": False,
            "listing_checkpoint_summary": _listing_summary(listing),
        },
        "live_pilot": {
            "requests_made": 2 if latest_success else 1,
            "concurrency": 1,
            "category_warmup_requests": 1,
            "project_detail_requests": collection.get("attempted_this_run", 0),
            "project_ids": ["6639"] if latest_success else [],
            "status_by_project": {"6639": "VALID"} if latest_success else {},
            "raw_snapshots_saved": len(checkpoint.get("successful", [])),
            "parser_detail_records": collection.get("replay_detail_records", 0),
            "bulk_collection_started": False,
            "stopped_before_detail_after_warmup_block": not latest_success,
            "previous_detail_probe_status_by_project": {"6639": "BLOCKED"},
        },
        "verdict": (
            "BOUNDED_LIVE_SUCCESS_NOT_BULK"
            if latest_success
            else "EXTERNAL_BLOCK_REMAINS"
        ),
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


def _candidate(rows: list[dict[str, Any]], project_id: str) -> dict[str, Any]:
    return next(row for row in rows if str(row["source_project_id"]) == project_id)


def _audit_urls(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bad_id = 0
    alias_mismatch = 0
    ids: set[str] = set()
    urls: set[str] = set()
    duplicate_ids = 0
    duplicate_urls = 0
    sample_invalid = 0
    for index, row in enumerate(rows):
        project_id = str(row["source_project_id"])
        parsed = urlparse(row["preferred_source_url"])
        match = re.search(r"-pj(\d+)(?:/)?$", parsed.path, re.IGNORECASE)
        if match is None or match.group(1) != project_id:
            bad_id += 1
            if index < 20:
                sample_invalid += 1
        if project_id in ids:
            duplicate_ids += 1
        ids.add(project_id)
        url = str(row["preferred_source_url"])
        if url in urls:
            duplicate_urls += 1
        urls.add(url)
        if (
            len(row.get("canonical_urls", [])) != 1
            or len(row.get("url_aliases", [])) != 1
            or row["canonical_urls"][0] != url
            or row["url_aliases"][0] != url
        ):
            alias_mismatch += 1
    return {
        "candidate_count": len(rows),
        "invalid_project_id_in_url_count": bad_id,
        "duplicate_project_id_count": duplicate_ids,
        "duplicate_preferred_url_count": duplicate_urls,
        "canonical_or_alias_mismatch_count": alias_mismatch,
        "sample_size": min(20, len(rows)),
        "sample_invalid_count": sample_invalid,
    }


def _latest_probe(
    checkpoint: dict[str, Any], diagnostics: dict[str, Any]
) -> dict[str, Any]:
    attempt = checkpoint["attempts"][-1]
    evidence = diagnostics["attempts"][-1]
    markers = evidence["marker_groups"]
    true_challenge = (
        attempt["classification"] == "BLOCKED"
        and evidence["http_status"] == 403
        and bool(markers["challenge"])
        and not any(evidence["selector_presence"].values())
        and evidence["visible_text_length"] == 0
    )
    return {
        "request_url": attempt["source_url"],
        "final_url": attempt["final_url"],
        "http_status": attempt["http_status"],
        "final_title": evidence["title"],
        "dom_size_bytes": evidence["html_size_bytes"],
        "dom_sha256": evidence["html_sha256"],
        "visible_text_length": evidence["visible_text_length"],
        "visible_text_preview": evidence["visible_text_preview"],
        "challenge_indicators": markers["challenge"],
        "access_denied_indicators": markers["access_denied"],
        "captcha_indicators": markers["captcha"],
        "expected_project_selector_count": sum(
            bool(value) for value in evidence["selector_presence"].values()
        ),
        "parser_fields_present": evidence["parser_fields"],
        "response_headers": evidence["response_headers"],
        "redirect_chain": evidence["redirect_chain"],
        "original_classification": attempt["classification"],
        "health_reason": attempt["reason"],
        "root_cause": (
            "true_visible_external_cloudflare_challenge"
            if true_challenge
            else "insufficient_evidence_needs_review"
        ),
        "full_raw_html_retained": False,
    }


def _latest_warmup(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload or not payload.get("attempts"):
        return {"available": False}
    attempt = payload["attempts"][-1]
    return {
        "available": True,
        "classification": attempt.get("classification"),
        "reason": attempt.get("reason"),
        "http_status": attempt.get("http_status"),
        "final_url": attempt.get("final_url"),
        "title": attempt.get("title"),
        "dom_size_bytes": attempt.get("dom_size_bytes"),
        "visible_text_length": attempt.get("visible_text_length"),
        "listing_url_count": attempt.get("listing_url_count"),
        "challenge_markers": attempt.get("challenge_markers", []),
        "response_headers": attempt.get("response_headers", {}),
    }


def _load_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _listing_summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    if payload is None:
        return {"available": False}
    return {
        "available": True,
        "schema_version": payload.get("schema_version"),
        "current_phase": payload.get("current_phase"),
        "stop_reason": payload.get("stop_reason"),
        "global_discovered_listing_count": len(
            payload.get("global_discovered_listing_ids", [])
        ),
        "global_detail_attempted_count": len(
            payload.get("global_detail_attempted_ids", [])
        ),
        "global_detail_success_count": len(
            payload.get("global_detail_success_ids", [])
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
