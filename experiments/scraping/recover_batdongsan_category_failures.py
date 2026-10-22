"""Safely requeue category partitions stopped by a previous runtime exception."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/scraping"))

from batdongsan_nationwide_planner import write_json_atomic  # noqa: E402

CHECKPOINT = ROOT / "data/quality/batdongsan_full_current_snapshot_checkpoint.json"
LOCK = ROOT / "data/metadata/batdongsan_full_current_snapshot.lock"
BACKUP_DIR = ROOT / "data/quality/checkpoint_recovery_backups"


def recover(checkpoint_path: Path = CHECKPOINT, *, dry_run: bool = False) -> dict:
    stale_lock = False
    if LOCK.exists():
        try:
            lock_owner = json.loads(LOCK.read_text(encoding="utf-8"))
            owner = __import__("subprocess").run(
                ["tasklist", "/FI", f"PID eq {int(lock_owner['pid'])}"],
                capture_output=True,
                text=True,
                check=False,
            )
            stale_lock = str(lock_owner["pid"]) not in owner.stdout
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            stale_lock = True
        if not stale_lock:
            raise RuntimeError("collection lock is present; do not recover a live run")

    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    recovered: list[dict] = []
    for partition_id, state in payload.get("partitions", {}).items():
        if state.get("status") != "FAILED":
            continue
        entry = {
            "recovered_at_utc": datetime.now(UTC).isoformat(),
            "previous_status": "FAILED",
            "category_attempts": state.get("category_attempts", 0),
            "category_valid": state.get("category_valid", 0),
            "next_page": payload.get("next_page_by_partition", {}).get(partition_id, 1),
            "reason": (
                "requeue after previous category "
                "runtime exception; fresh session"
            ),
        }
        state.setdefault("recovery_history", []).append(entry)
        state["status"] = "PENDING"
        state["recovery_attempts"] = int(state.get("recovery_attempts", 0)) + 1
        state["recovery_reason"] = entry["reason"]
        recovered.append({"partition_id": partition_id, **entry})

    result = {
        "schema_version": "batdongsan-category-failure-recovery-v1",
        "checkpoint": str(checkpoint_path),
        "dry_run": dry_run,
        "recovered_count": len(recovered),
        "recovered": recovered,
        "completed_ids_preserved": len(payload.get("global_detail_success_ids", [])),
        "global_attempted_ids_preserved": len(
            payload.get("global_detail_attempted_ids", [])
        ),
        "stale_lock_detected": stale_lock,
    }
    if dry_run or not recovered:
        return result

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_path = BACKUP_DIR / f"{checkpoint_path.stem}.{stamp}.json"
    shutil.copy2(checkpoint_path, backup_path)
    payload["current_phase"] = "category_recovery_prepared"
    payload["stop_reason"] = "category_failures_requeued"
    payload["last_error"] = (
        f"requeued {len(recovered)} category partitions after prior runtime failure"
    )
    payload["last_category_recovery_backup"] = str(backup_path)
    write_json_atomic(checkpoint_path, payload)
    result["backup_path"] = str(backup_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(recover(args.checkpoint, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
