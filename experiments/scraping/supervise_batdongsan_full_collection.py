"""Bounded, single-instance controller for the existing nationwide worker.

Each worker handles one category page in one browser session. A stalled worker
is terminated with its browser children; the next worker resumes the same
checkpoint. Access-blocked partitions are never automatically requeued.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batdongsan_nationwide_planner import load_plan, write_json_atomic  # noqa: E402
from run_batdongsan_full_current_snapshot import (  # noqa: E402
    CHECKPOINT,
    LOCK,
    pilot,
)

from avm.acquisition.process_tree import terminate_process_tree  # noqa: E402
from avm.acquisition.single_instance import (  # noqa: E402
    SingleInstanceLock,
    _pid_is_running,
)

SUPERVISOR_LOCK = ROOT / "data/metadata/batdongsan_full_supervisor.lock"
STATE = ROOT / "data/quality/batdongsan_full_supervisor.json"
LOG_DIR = ROOT / "data/quality/batdongsan_full_worker_logs"
WORKER = Path(__file__).with_name("run_batdongsan_full_current_snapshot.py")
RUNNABLE = {"PENDING", "RUNNING", "SAFE_STOPPED"}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _redact_worker_log(path: Path) -> None:
    """Remove contact-like values from browser/library output before retention."""

    try:
        original = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    redacted = pilot.redact_contact_text(original)
    if redacted != original:
        path.write_text(redacted, encoding="utf-8")


def _checkpoint() -> dict:
    value = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("partitions"), dict):
        raise ValueError("invalid full-collection checkpoint")
    attempted = value["global_detail_attempted_ids"]
    parsed = value["global_parser_success_ids"]
    if not set(parsed) <= set(attempted):
        raise ValueError("inconsistent parsed IDs in checkpoint")
    if len(parsed) != len(value["global_snapshots"]):
        raise ValueError("snapshot/parsed count mismatch in checkpoint")
    if len(parsed) != len(value["records"]):
        raise ValueError("record/parsed count mismatch in checkpoint")
    return value


def _duplicate_counts(checkpoint: dict) -> tuple[int, int]:
    attempted = checkpoint["global_detail_attempted_ids"]
    parsed = checkpoint["global_parser_success_ids"]
    return len(attempted) - len(set(attempted)), len(parsed) - len(set(parsed))


def _runnable(checkpoint: dict) -> bool:
    return bool(_planned_new_partitions(checkpoint)) or any(
        str(part.get("status", "PENDING")).upper() in RUNNABLE
        for part in checkpoint["partitions"].values()
    )


def _planned_new_partitions(checkpoint: dict) -> list[str]:
    existing = checkpoint["partitions"]
    return [
        str(partition["partition_id"])
        for partition in load_plan()["partitions"]
        if str(partition["partition_id"]) not in existing
    ]


def _partition_counts(checkpoint: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for state in checkpoint["partitions"].values():
        status = str(state.get("status") or "PENDING").upper()
        counts[status] = counts.get(status, 0) + 1
    return counts


def _signature(checkpoint: dict) -> tuple:
    return (
        len(checkpoint["global_discovered_listing_ids"]),
        len(checkpoint["global_detail_attempted_ids"]),
        len(checkpoint["global_parser_success_ids"]),
        tuple(
            sorted(
                (
                    pid,
                    state.get("status"),
                    checkpoint.get("next_page_by_partition", {}).get(pid),
                )
                for pid, state in checkpoint["partitions"].items()
            )
        ),
    )


def _active_worker_pid() -> int | None:
    try:
        owner = json.loads(LOCK.read_text(encoding="utf-8"))
        pid = int(owner["pid"])
    except (FileNotFoundError, OSError, ValueError, KeyError, TypeError):
        return None
    return pid if _pid_is_running(pid) else None


def _stop_owned_worker(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    terminate_process_tree(process.pid)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=15)
    # The killed worker cannot execute its lock context manager's finally.
    # SingleInstanceLock will remove this file only after verifying its PID
    # is no longer running.
    if LOCK.exists():
        with SingleInstanceLock(LOCK):
            pass


def _monitor(
    process: subprocess.Popen,
    *,
    idle_timeout: float,
    shutdown_grace: float,
    poll_seconds: float,
) -> str:
    last_mtime = CHECKPOINT.stat().st_mtime_ns
    last_write = time.monotonic()
    while process.poll() is None:
        time.sleep(poll_seconds)
        try:
            mtime = CHECKPOINT.stat().st_mtime_ns
        except FileNotFoundError:
            mtime = last_mtime
        if mtime != last_mtime:
            last_mtime = mtime
            last_write = time.monotonic()
        now = time.monotonic()
        elapsed = now - last_write
        if elapsed >= shutdown_grace:
            try:
                phase = _checkpoint().get("current_phase")
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                phase = None
            if phase in {"batch_complete", "partial", "completed", "safe_stopped"}:
                _stop_owned_worker(process)
                return "shutdown_timeout"
        if elapsed >= idle_timeout:
            _stop_owned_worker(process)
            return "idle_timeout"
    return "exited"


def _save_state(state: dict) -> None:
    state["updated_at_utc"] = _now()
    write_json_atomic(STATE, state)


def supervise(
    *,
    max_pages_per_worker: int = 1,
    max_launches: int | None = None,
    idle_timeout: float = 300,
    shutdown_grace: float = 60,
    max_recoveries: int = 2,
    poll_seconds: float = 5,
    dry_run: bool = False,
) -> dict:
    if min(max_pages_per_worker, idle_timeout, shutdown_grace, poll_seconds) <= 0:
        raise ValueError("page and timeout options must be positive")
    if max_recoveries < 0:
        raise ValueError("max_recoveries must be nonnegative")
    if max_launches is not None and max_launches < 1:
        raise ValueError("max_launches must be positive")
    with SingleInstanceLock(SUPERVISOR_LOCK):
        owner = _active_worker_pid()
        if owner is not None:
            raise RuntimeError(f"existing collection worker is active: PID {owner}")
        checkpoint = _checkpoint()
        historical_duplicates = _duplicate_counts(checkpoint)
        state = {
            "schema_version": "batdongsan-full-supervisor-v1",
            "started_at_utc": _now(),
            "checkpoint_run_id": checkpoint.get("run_id"),
            "supervisor_pid": os.getpid(),
            "launches": 0,
            "recoveries": 0,
            "historical_duplicate_occurrences": {
                "attempted": historical_duplicates[0],
                "parsed": historical_duplicates[1],
            },
            "events": [],
            "status": "dry_run" if dry_run else "starting",
            "partition_counts": _partition_counts(checkpoint),
        }
        if dry_run:
            state["planned_new_partitions"] = _planned_new_partitions(checkpoint)
            state["runnable_partitions"] = sum(
                str(part.get("status", "PENDING")).upper() in RUNNABLE
                for part in checkpoint["partitions"].values()
            ) + len(state["planned_new_partitions"])
            state["network_requests"] = 0
            return state
        _save_state(state)
        no_progress = 0
        while _runnable(checkpoint):
            if max_launches is not None and state["launches"] >= max_launches:
                state["status"] = "launch_limit"
                break
            before = _signature(checkpoint)
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = LOG_DIR / (
                f"worker-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-"
                f"{state['launches'] + 1:04d}.log"
            )
            with log_path.open("xb") as log:
                command = [
                    sys.executable,
                    "-X",
                    "utf8",
                    str(WORKER),
                    "--max-pages-per-run",
                    str(max_pages_per_worker),
                ]
                kwargs = {"cwd": ROOT, "stdout": log, "stderr": subprocess.STDOUT}
                if sys.platform != "win32":
                    kwargs["start_new_session"] = True
                process = subprocess.Popen(command, **kwargs)
                state["launches"] += 1
                state["worker_pid"] = process.pid
                state["worker_log"] = str(log_path)
                state["status"] = "worker_running"
                _save_state(state)
                try:
                    outcome = _monitor(
                        process,
                        idle_timeout=idle_timeout,
                        shutdown_grace=shutdown_grace,
                        poll_seconds=poll_seconds,
                    )
                except BaseException:
                    _stop_owned_worker(process)
                    raise
            _redact_worker_log(log_path)
            checkpoint = _checkpoint()
            current_duplicates = _duplicate_counts(checkpoint)
            if current_duplicates != historical_duplicates:
                state["status"] = "duplicate_history_changed"
                state["events"].append(
                    {
                        "at_utc": _now(),
                        "worker_pid": process.pid,
                        "duplicate_counts": current_duplicates,
                    }
                )
                _save_state(state)
                break
            progressed = _signature(checkpoint) != before
            no_progress = 0 if progressed else no_progress + 1
            event = {
                "at_utc": _now(),
                "worker_pid": process.pid,
                "exit_code": process.returncode,
                "outcome": outcome,
                "phase": checkpoint.get("current_phase"),
                "partition": checkpoint.get("current_partition"),
                "page": checkpoint.get("current_page"),
                "last_attempted_id": (
                    checkpoint["global_detail_attempted_ids"][-1]
                    if checkpoint["global_detail_attempted_ids"]
                    else None
                ),
                "last_error": checkpoint.get("last_error"),
                "progressed": progressed,
                "log": str(log_path),
            }
            state["events"].append(event)
            state.pop("worker_pid", None)
            _save_state(state)
            if outcome != "exited" or process.returncode != 0 or (
                checkpoint.get("current_phase") == "safe_stopped"
            ):
                state["recoveries"] += 1
                _save_state(state)
                if state["recoveries"] > max_recoveries:
                    state["status"] = "recovery_limit"
                    break
            if no_progress >= 2:
                state["status"] = "no_progress_limit"
                break
        else:
            state["status"] = (
                "completed"
                if checkpoint.get("current_phase") == "completed"
                and all(
                    p.get("status") == "EXHAUSTED"
                    for p in checkpoint["partitions"].values()
                )
                else "paused_no_runnable_partitions"
            )
        state["finished_at_utc"] = _now()
        state["checkpoint_phase"] = checkpoint.get("current_phase")
        state["partition_counts"] = _partition_counts(checkpoint)
        _save_state(state)
        return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-pages-per-worker", type=int, default=1)
    parser.add_argument("--max-launches", type=int)
    parser.add_argument("--idle-timeout", type=float, default=300)
    parser.add_argument("--shutdown-grace", type=float, default=60)
    parser.add_argument("--max-recoveries", type=int, default=2)
    args = parser.parse_args()
    try:
        result = supervise(
            dry_run=args.dry_run,
            max_pages_per_worker=args.max_pages_per_worker,
            max_launches=args.max_launches,
            idle_timeout=args.idle_timeout,
            shutdown_grace=args.shutdown_grace,
            max_recoveries=args.max_recoveries,
        )
    except BaseException as error:
        if not args.dry_run:
            try:
                previous = json.loads(STATE.read_text(encoding="utf-8"))
            except (FileNotFoundError, OSError, ValueError):
                previous = {}
            previous.update(
                {
                    "status": "supervisor_exception",
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(limit=12),
                }
            )
            _save_state(
                previous
            )
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
