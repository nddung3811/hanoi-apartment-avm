"""Resume bounded project batches until complete or a review gate is reached."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from avm.acquisition.project_collection import preview_project_collection
from avm.acquisition.project_replay import replay_project_snapshots
from avm.parsing.batdongsan_project import PARSER_VERSION

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data/processed/batdongsan_project_candidates.json"
CHECKPOINT = ROOT / "data/quality/batdongsan_project_collection_checkpoint.json"
REPORT = ROOT / "data/quality/batdongsan_project_collection_report.json"
LOG = ROOT / "data/quality/batdongsan_project_batches.log"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-batches", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--delay-seconds", type=float, default=8.0)
    parser.add_argument("--skip-reviewed-blocked", action="store_true")
    parser.add_argument(
        "--defer-replay",
        action="store_true",
        help=(
            "Skip replay after each batch; run replay_batdongsan_projects.py "
            "once after collection."
        ),
    )
    args = parser.parse_args()
    args.candidates = args.candidates.resolve()
    if not 1 <= args.max_batches <= 40:
        parser.error("--max-batches must be between 1 and 40")
    if not args.live:
        print(
            preview_project_collection(
                args.candidates,
                CHECKPOINT,
                max_details=args.batch_size,
                skip_reviewed_blocked=args.skip_reviewed_blocked,
            )
        )
        return 0

    try:
        return _run_live_batches(args)
    finally:
        if args.defer_replay:
            _finalize_replay()


def _run_live_batches(args: argparse.Namespace) -> int:
    batch_index = 0
    for _ in range(args.max_batches):
        before = preview_project_collection(
            args.candidates,
            CHECKPOINT,
            max_details=args.batch_size,
            skip_reviewed_blocked=args.skip_reviewed_blocked,
            skip_fetch_errors=True,
        )
        if before["blocked_pending_review"]:
            print("stop=blocked_pending_review")
            return 3
        if not before["next_project_ids"]:
            return _retry_deferred_errors(
                args,
                batch_index=batch_index,
                max_batches=args.max_batches,
                deferred_ids=before["fetch_error_project_ids"],
            )

        result, report = _run_batch(
            args,
            batch_index=batch_index + 1,
            skip_fetch_errors=True,
        )
        batch_index += 1
        after = preview_project_collection(
            args.candidates,
            CHECKPOINT,
            max_details=args.batch_size,
            skip_reviewed_blocked=args.skip_reviewed_blocked,
            skip_fetch_errors=True,
        )
        _print_batch_result(batch_index, report, after)
        if _is_fatal_stop(report["stop_reason"]):
            return 3
        if (
            report["attempted_this_run"] == 0
            or after["eligible_pending_count"]
            >= before["eligible_pending_count"]
        ):
            return 3
        if result.returncode not in {0, 3}:
            return result.returncode
    print("stop=batch_budget_exhausted")
    return 3


def _finalize_replay() -> None:
    manifest_path = ROOT / "data/quality/batdongsan_project_snapshot_manifest.json"
    source_records_path = ROOT / "data/processed/batdongsan_project_source_records.json"
    replay_report_path = ROOT / "data/quality/batdongsan_project_replay_report.json"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    source_records = (
        json.loads(source_records_path.read_text(encoding="utf-8"))
        if source_records_path.exists()
        else {}
    )
    current_replay_report = (
        json.loads(replay_report_path.read_text(encoding="utf-8"))
        if replay_report_path.exists()
        else {}
    )
    if (
        source_records.get("manifest_sha256") == manifest_sha
        and source_records.get("parser_version") == PARSER_VERSION
        and current_replay_report.get("manifest_sha256") == manifest_sha
    ):
        replay_report = current_replay_report
        print("final_replay_skipped=already_current", flush=True)
    else:
        replay_report = replay_project_snapshots(
            manifest_path,
            ROOT / "data/raw/project_html",
            source_records_path,
            replay_report_path,
        )
    collection_report = json.loads(REPORT.read_text(encoding="utf-8"))
    collection_report["replay_detail_records"] = replay_report["detail_records"]
    collection_report["replay_deferred"] = False
    collection_report["final_replay_completed"] = True
    REPORT.write_text(
        json.dumps(collection_report, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"final_replay_detail_records={replay_report['detail_records']}", flush=True
    )


def _run_batch(
    args: argparse.Namespace,
    *,
    batch_index: int,
    skip_fetch_errors: bool = False,
    include_project_ids: list[str] | None = None,
) -> tuple[subprocess.CompletedProcess[bytes], dict[str, object]]:
    command = [
        sys.executable,
        str(ROOT / "scripts/collect_batdongsan_projects.py"),
        "--candidates",
        str(args.candidates),
        "--live",
        "--max-details",
        str(args.batch_size),
        "--delay-seconds",
        str(args.delay_seconds),
    ]
    if args.skip_reviewed_blocked:
        command.append("--skip-reviewed-blocked")
    if args.defer_replay:
        command.append("--defer-replay")
    if skip_fetch_errors:
        command.append("--skip-fetch-errors")
    if include_project_ids:
        command.append("--include-project-ids")
        command.extend(include_project_ids)
    with LOG.open("a", encoding="utf-8") as handle:
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    return result, report


def _retry_deferred_errors(
    args: argparse.Namespace,
    *,
    batch_index: int,
    max_batches: int,
    deferred_ids: list[str],
) -> int:
    if not deferred_ids:
        final = preview_project_collection(
            args.candidates,
            CHECKPOINT,
            max_details=args.batch_size,
            skip_reviewed_blocked=args.skip_reviewed_blocked,
        )
        print(
            "stop=complete_or_invalid_pending_review "
            f"pending={final['pending_count']} "
            f"invalid_review={final['invalid_pending_review']}"
        )
        return 0 if final["invalid_pending_review"] == 0 else 3

    retry_batches = [
        deferred_ids[offset : offset + args.batch_size]
        for offset in range(0, len(deferred_ids), args.batch_size)
    ]
    for ids in retry_batches:
        if batch_index >= max_batches:
            print("stop=batch_budget_exhausted_before_retry")
            return 3
        before = preview_project_collection(
            args.candidates,
            CHECKPOINT,
            max_details=args.batch_size,
            skip_reviewed_blocked=args.skip_reviewed_blocked,
            include_project_ids=set(ids),
        )
        if not before["next_project_ids"]:
            continue
        result, report = _run_batch(
            args,
            batch_index=batch_index + 1,
            include_project_ids=before["next_project_ids"],
        )
        batch_index += 1
        after = preview_project_collection(
            args.candidates,
            CHECKPOINT,
            max_details=args.batch_size,
            skip_reviewed_blocked=args.skip_reviewed_blocked,
            include_project_ids=set(ids),
        )
        _print_batch_result(batch_index, report, after)
        if _is_fatal_stop(report["stop_reason"]):
            return 3
        if result.returncode not in {0, 3}:
            return result.returncode

    final = preview_project_collection(
        args.candidates,
        CHECKPOINT,
        max_details=args.batch_size,
        skip_reviewed_blocked=args.skip_reviewed_blocked,
    )
    print(
        "stop=retry_pass_complete "
        f"deferred_fetch_errors={final['fetch_error_pending_count']} "
        f"pending={final['pending_count']} "
        f"invalid_review={final['invalid_pending_review']}"
    )
    return 0 if final["invalid_pending_review"] == 0 else 3


def _print_batch_result(
    batch_index: int, report: dict[str, object], after: dict[str, object]
) -> None:
    print(
        f"batch={batch_index} success={report['successful_total']} "
        f"pending={after['pending_count']} "
        f"fetch_error_deferred={after['fetch_error_pending_count']} "
        f"invalid_review={after['invalid_pending_review']} "
        f"stop={report['stop_reason']}",
        flush=True,
    )


def _is_fatal_stop(stop_reason: str) -> bool:
    return stop_reason in {
        "blocked",
        "classifier_error",
        "consecutive_fetch_errors",
        "invalid_response",
        "warmup_blocked",
    }


if __name__ == "__main__":
    raise SystemExit(main())
