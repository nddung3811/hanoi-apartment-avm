"""Preview or manually collect a bounded batch of apartment project pages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from avm.acquisition.project_browser import (
    PROJECT_CATEGORY_URL,
    PROJECT_SESSION_CONFIG,
    capture_rendered_state,
    classify_category_warmup,
    fetch_category_direct,
    project_id_from_url,
    rendered_response,
    selected_response_headers,
)
from avm.acquisition.project_collection import (
    MAX_DETAILS_PER_RUN,
    MIN_DELAY_SECONDS,
    collect_project_details,
    defer_project_fetch_errors,
    preview_project_collection,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "data/processed/batdongsan_project_candidates.json",
    )
    parser.add_argument("--max-details", type=int, default=1)
    parser.add_argument("--delay-seconds", type=float, default=8.0)
    parser.add_argument(
        "--live", action="store_true", help="Explicitly enable bounded network fetches."
    )
    parser.add_argument(
        "--recheck-blocked",
        action="store_true",
        help="After a documented access review, make at most one blocked recheck.",
    )
    parser.add_argument(
        "--recheck-invalid",
        action="store_true",
        help="Recheck at most one project currently pending INVALID review.",
    )
    parser.add_argument(
        "--skip-reviewed-blocked",
        action="store_true",
        help="Leave previously denied project IDs for review; stop on any new block.",
    )
    parser.add_argument(
        "--skip-fetch-errors",
        action="store_true",
        help="Defer previous FETCH_ERROR IDs until unattempted candidates are done.",
    )
    parser.add_argument(
        "--defer-replay",
        action="store_true",
        help="Keep raw/checkpoint current but defer parsing until batches finish.",
    )
    parser.add_argument(
        "--include-project-ids",
        nargs="+",
        help="Restrict this bounded batch to these project IDs (used for retries).",
    )
    parser.add_argument(
        "--defer-fetch-error",
        nargs="+",
        metavar="PROJECT_ID",
        help="Record a confirmed no-progress watchdog deferral without network access.",
    )
    args = parser.parse_args()
    if not 1 <= args.max_details <= MAX_DETAILS_PER_RUN:
        parser.error(f"--max-details must be between 1 and {MAX_DETAILS_PER_RUN}")
    checkpoint = ROOT / "data/quality/batdongsan_project_collection_checkpoint.json"
    if args.defer_fetch_error:
        if args.live or args.include_project_ids or args.recheck_blocked:
            parser.error("--defer-fetch-error cannot be combined with live/retry flags")
        deferred = defer_project_fetch_errors(
            args.candidates,
            checkpoint,
            lock_path=ROOT / "data/metadata/batdongsan_project_collection.lock",
            diagnostics_path=ROOT
            / "data/quality/batdongsan_project_access_diagnostics.json",
            project_ids=set(args.defer_fetch_error),
        )
        print(f"deferred_fetch_errors={len(deferred)}")
        print(f"project_ids={','.join(deferred)}")
        print("network_requests=0")
        return 0

    plan = preview_project_collection(
        args.candidates,
        checkpoint,
        max_details=args.max_details,
        skip_reviewed_blocked=args.skip_reviewed_blocked,
        skip_fetch_errors=args.skip_fetch_errors,
        include_project_ids=(
            set(args.include_project_ids) if args.include_project_ids else None
        ),
    )
    if not args.live:
        print(f"candidate_count={plan['candidate_count']}")
        print(f"successful_count={plan['successful_count']}")
        print(f"pending_count={plan['pending_count']}")
        print(f"eligible_pending_count={plan['eligible_pending_count']}")
        print(f"fetch_error_pending_count={plan['fetch_error_pending_count']}")
        print(f"blocked_pending_review={plan['blocked_pending_review']}")
        print(f"next_project_ids={','.join(plan['next_project_ids'])}")
        if plan["blocked_pending_review"]:
            print("live_fetches=0 (blocked; access review required)")
        else:
            print("live_fetches=0 (pass --live to collect)")
        return 0

    if args.delay_seconds < MIN_DELAY_SECONDS:
        parser.error(f"--delay-seconds must be >= {MIN_DELAY_SECONDS}")
    if plan["blocked_pending_review"] and not args.recheck_blocked:
        parser.error("Project stream is BLOCKED; review access before recheck")
    if args.recheck_blocked and args.max_details != 1:
        parser.error("--recheck-blocked requires --max-details 1")
    if args.recheck_invalid:
        if (
            args.max_details != 1
            or not args.include_project_ids
            or len(args.include_project_ids) != 1
        ):
            parser.error(
                "--recheck-invalid requires --max-details 1 and one "
                "--include-project-ids value"
            )
        if args.recheck_blocked:
            parser.error("--recheck-invalid cannot be combined with --recheck-blocked")
    _require_current_access_gate(ROOT / "docs/research/source_access_batdongsan.md")
    from scrapling.fetchers import StealthySession

    with StealthySession(
        **PROJECT_SESSION_CONFIG,
    ) as session:
        warmup_runtime: dict[str, object] = {}
        warmup_response, warmup_runtime = fetch_category_direct(
            session, PROJECT_CATEGORY_URL
        )
        warmup = classify_category_warmup(
            str(warmup_runtime.get("rendered_html") or ""),
            status=getattr(warmup_response, "status", None),
            final_url=str(
                warmup_runtime.get("browser_final_url")
                or getattr(warmup_response, "url", "")
                or ""
            ),
            headers=selected_response_headers(warmup_response),
        )
        warmup["selector_error"] = warmup_runtime.get("selector_error")
        warmup["content_poll_count"] = warmup_runtime.get("content_poll_count")
        warmup["main_document_responses"] = warmup_runtime.get(
            "main_document_responses", []
        )
        _append_warmup_diagnostic(warmup)
        print(
            "warmup_classification="
            f"{warmup['classification']} reason={warmup['reason']} "
            f"listing_url_count={warmup['listing_url_count']}"
        )
        if warmup["classification"] not in {
            "VALID",
            "VALID_WITH_HTTP_WARNING",
        }:
            _write_warmup_stop_report(plan, warmup)
            print("attempted_this_run=0")
            print("successful_total=0")
            print(f"remaining={plan['pending_count']}")
            print("stop_reason=warmup_blocked")
            return 3

        def fetch_project(url: str):
            runtime: dict[str, object] = {}
            response = session.fetch(
                url,
                google_search=False,
                page_action=capture_rendered_state(
                    runtime, expected_id=project_id_from_url(url)
                ),
            )
            return rendered_response(response, runtime)

        report = collect_project_details(
            args.candidates,
            checkpoint_path=checkpoint,
            raw_dir=ROOT / "data/raw/project_html",
            manifest_path=ROOT
            / "data/quality/batdongsan_project_snapshot_manifest.json",
            output_path=ROOT / "data/processed/batdongsan_project_source_records.json",
            replay_report_path=ROOT
            / "data/quality/batdongsan_project_replay_report.json",
            collection_report_path=ROOT
            / "data/quality/batdongsan_project_collection_report.json",
            lock_path=ROOT / "data/metadata/batdongsan_project_collection.lock",
            diagnostics_path=ROOT
            / "data/quality/batdongsan_project_access_diagnostics.json",
            max_details=args.max_details,
            delay_seconds=args.delay_seconds,
            fetch=fetch_project,
            recheck_blocked=args.recheck_blocked,
            recheck_invalid=args.recheck_invalid,
            skip_reviewed_blocked=args.skip_reviewed_blocked,
            skip_fetch_errors=args.skip_fetch_errors,
            defer_replay=args.defer_replay,
            include_project_ids=(
                set(args.include_project_ids) if args.include_project_ids else None
            ),
        )
    print(f"attempted_this_run={report['attempted_this_run']}")
    print(f"successful_total={report['successful_total']}")
    print(f"remaining={report['remaining']}")
    print(f"stop_reason={report['stop_reason']}")
    return (
        0
        if report["stop_reason"]
        in {"budget_exhausted", "all_candidates_completed", "fetch_error_deferred"}
        else 3
    )


def _append_warmup_diagnostic(diagnostic: dict[str, object]) -> None:
    path = ROOT / "data/quality/batdongsan_project_warmup_diagnostics.json"
    payload: dict[str, object]
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "batdongsan-project-warmup-v1":
            raise RuntimeError("Warmup diagnostics have an unexpected schema")
    else:
        payload = {
            "schema_version": "batdongsan-project-warmup-v1",
            "attempts": [],
        }
    attempts = payload.get("attempts")
    if not isinstance(attempts, list):
        raise RuntimeError("Warmup diagnostics attempts must be a list")
    attempts.append(diagnostic)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_warmup_stop_report(
    plan: dict[str, object], warmup: dict[str, object]
) -> None:
    """Make the collection report reflect a warmup stop without touching state."""

    path = ROOT / "data/quality/batdongsan_project_collection_report.json"
    checkpoint_path = (
        ROOT / "data/quality/batdongsan_project_collection_checkpoint.json"
    )
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    existing: dict[str, object] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    report = {
        "schema_version": "batdongsan-project-collection-report-v1",
        "candidate_sha256": checkpoint.get("candidate_sha256"),
        "attempted_this_run": 0,
        "successful_total": plan.get("successful_count", 0),
        "remaining": plan.get("pending_count", 0),
        "stop_reason": "warmup_blocked",
        "attempt_status_counts": {
            str(row.get("classification")): sum(
                1
                for attempt in checkpoint.get("attempts", [])
                if attempt.get("classification") == row.get("classification")
            )
            for row in checkpoint.get("attempts", [])
        },
        "replay_detail_records": existing.get("replay_detail_records", 0),
        "diagnostics_records": existing.get("diagnostics_records", 0),
        "warmup_classification": warmup.get("classification"),
        "warmup_reason": warmup.get("reason"),
    }
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _require_current_access_gate(path: Path) -> None:
    document = path.read_text(encoding="utf-8")
    current = document.split("# Historical access reviews", 1)[0]
    if "Current decision: **GO_WITH_CONSTRAINTS**" not in current:
        raise RuntimeError("Batdongsan project access gate is not GO_WITH_CONSTRAINTS")
    if "### Apartment project pages" not in current:
        raise RuntimeError("Batdongsan project pages are outside current access gate")


if __name__ == "__main__":
    raise SystemExit(main())
