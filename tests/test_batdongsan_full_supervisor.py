"""Offline coverage for the bounded nationwide controller."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "scraping"))

import supervise_batdongsan_full_collection as supervisor  # noqa: E402


def _payload(*, status="RUNNING", page=1, phase="collection"):
    return {
        "run_id": "fixture-run",
        "current_phase": phase,
        "partitions": {"market_test": {"status": status}},
        "next_page_by_partition": {"market_test": page},
        "global_discovered_listing_ids": ["1"],
        "global_detail_attempted_ids": ["1"],
        "global_parser_success_ids": ["1"],
        "global_snapshots": ["snapshot-1"],
        "records": [{"listing_id": "1"}],
    }


def _paths(monkeypatch, tmp_path, payload):
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(supervisor, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(supervisor, "STATE", tmp_path / "supervisor.json")
    monkeypatch.setattr(supervisor, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(supervisor, "SUPERVISOR_LOCK", tmp_path / "supervisor.lock")
    monkeypatch.setattr(supervisor, "LOCK", tmp_path / "worker.lock")
    monkeypatch.setattr(
        supervisor,
        "load_plan",
        lambda: {
            "partitions": [
                {"partition_id": partition_id}
                for partition_id in payload["partitions"]
            ]
        },
    )
    return checkpoint


def test_worker_log_redacts_contact_like_values(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text(
        "Fetched https://batdongsan.com.vn/listing-lh-0912345678-pr1 "
        "and agent@example.test\n",
        encoding="utf-8",
    )

    supervisor._redact_worker_log(log)

    value = log.read_text(encoding="utf-8")
    assert "0912345678" not in value
    assert "agent@example.test" not in value
    assert "Fetched" in value


def test_dry_run_does_not_start_worker(monkeypatch, tmp_path):
    _paths(monkeypatch, tmp_path, _payload())
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)
    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("dry-run started a worker"),
    )

    result = supervisor.supervise(dry_run=True)

    assert result["network_requests"] == 0
    assert result["runnable_partitions"] == 1
    assert not supervisor.SUPERVISOR_LOCK.exists()


def test_historical_duplicate_attempts_are_preserved(monkeypatch, tmp_path):
    payload = _payload()
    payload["global_detail_attempted_ids"].append("1")
    payload["global_parser_success_ids"].append("1")
    payload["global_snapshots"].append("snapshot-2")
    payload["records"].append({"listing_id": "1"})
    _paths(monkeypatch, tmp_path, payload)
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)

    result = supervisor.supervise(dry_run=True)

    assert result["historical_duplicate_occurrences"] == {
        "attempted": 1,
        "parsed": 1,
    }


def test_existing_worker_is_rejected_before_launch(monkeypatch, tmp_path):
    _paths(monkeypatch, tmp_path, _payload())
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: 42)
    with pytest.raises(RuntimeError, match="PID 42"):
        supervisor.supervise(dry_run=True)
    assert not supervisor.SUPERVISOR_LOCK.exists()


def test_blocked_partition_does_not_start_worker(monkeypatch, tmp_path):
    _paths(monkeypatch, tmp_path, _payload(status="BLOCKED_PENDING_RETRY"))
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)
    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("blocked partition was requeued"),
    )

    result = supervisor.supervise()

    assert result["status"] == "paused_no_runnable_partitions"
    assert result["launches"] == 0


def test_new_plan_partition_is_reported_without_requeuing_blocked_one(
    monkeypatch, tmp_path
):
    _paths(monkeypatch, tmp_path, _payload(status="BLOCKED_PENDING_RETRY"))
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)
    monkeypatch.setattr(
        supervisor,
        "load_plan",
        lambda: {
            "partitions": [
                {"partition_id": "market_test"},
                {"partition_id": "market_hcm_quan-7"},
            ]
        },
    )

    result = supervisor.supervise(dry_run=True)

    assert result["planned_new_partitions"] == ["market_hcm_quan-7"]
    assert result["runnable_partitions"] == 1
    assert result["partition_counts"] == {"BLOCKED_PENDING_RETRY": 1}
    assert result["network_requests"] == 0


def test_worker_rotates_and_preserves_checkpoint(monkeypatch, tmp_path):
    checkpoint = _paths(monkeypatch, tmp_path, _payload())
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)

    class FakeWorker:
        pid = 123
        returncode = 0

    commands = []

    def spawn(command, **kwargs):
        commands.append(command)
        return FakeWorker()

    def finish(*args, **kwargs):
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        if len(commands) == 1:
            payload["current_phase"] = "batch_complete"
            payload["next_page_by_partition"]["market_test"] = 2
        else:
            payload["current_phase"] = "completed"
            payload["partitions"]["market_test"]["status"] = "EXHAUSTED"
        checkpoint.write_text(json.dumps(payload), encoding="utf-8")
        return "exited"

    monkeypatch.setattr(supervisor.subprocess, "Popen", spawn)
    monkeypatch.setattr(supervisor, "_monitor", finish)

    result = supervisor.supervise()

    assert result["status"] == "completed"
    assert result["launches"] == 2
    assert result["recoveries"] == 0
    assert all("--max-pages-per-run" in cmd for cmd in commands)
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["records"] == [
        {"listing_id": "1"}
    ]


def test_pilot_limit_stops_after_one_worker(monkeypatch, tmp_path):
    checkpoint = _paths(monkeypatch, tmp_path, _payload())
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)

    class FakeWorker:
        pid = 123
        returncode = 0

    launches = []

    def spawn(command, **kwargs):
        launches.append(command)
        return FakeWorker()

    def finish(*args, **kwargs):
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        payload["current_phase"] = "batch_complete"
        payload["next_page_by_partition"]["market_test"] = 2
        checkpoint.write_text(json.dumps(payload), encoding="utf-8")
        return "exited"

    monkeypatch.setattr(supervisor.subprocess, "Popen", spawn)
    monkeypatch.setattr(supervisor, "_monitor", finish)

    result = supervisor.supervise(max_launches=1)

    assert result["status"] == "launch_limit"
    assert result["launches"] == 1
    assert len(launches) == 1
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["partitions"][
        "market_test"
    ]["status"] == "RUNNING"


def test_watchdog_stops_exact_owned_worker(monkeypatch, tmp_path):
    _paths(monkeypatch, tmp_path, _payload())

    class FakeWorker:
        pid = 123
        stopped = False

        def poll(self):
            return -9 if self.stopped else None

    worker = FakeWorker()
    ticks = iter(range(100))
    monkeypatch.setattr(supervisor.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: None)

    def stop(process):
        assert process is worker
        process.stopped = True

    monkeypatch.setattr(supervisor, "_stop_owned_worker", stop)

    assert (
        supervisor._monitor(
            worker, idle_timeout=3, shutdown_grace=2, poll_seconds=1
        )
        == "idle_timeout"
    )
    assert worker.stopped


def test_repeated_stall_has_bounded_recovery(monkeypatch, tmp_path):
    _paths(monkeypatch, tmp_path, _payload())
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)

    class FakeWorker:
        pid = 123
        returncode = -9

    monkeypatch.setattr(supervisor.subprocess, "Popen", lambda *a, **kw: FakeWorker())
    monkeypatch.setattr(supervisor, "_monitor", lambda *a, **kw: "idle_timeout")

    result = supervisor.supervise(max_recoveries=1)

    assert result["status"] == "recovery_limit"
    assert result["launches"] == 2
    assert result["recoveries"] == 2


def test_inconsistent_checkpoint_is_rejected(monkeypatch, tmp_path):
    payload = _payload()
    payload["global_snapshots"] = []
    _paths(monkeypatch, tmp_path, payload)
    monkeypatch.setattr(supervisor, "_active_worker_pid", lambda: None)

    with pytest.raises(ValueError, match="snapshot/parsed count"):
        supervisor.supervise(dry_run=True)


def test_category_network_failure_requires_fresh_worker():
    from run_batdongsan_full_current_snapshot import _session_failure

    assert _session_failure(RuntimeError("net::ERR_INTERNET_DISCONNECTED"))
    assert not _session_failure(ValueError("bad card selector"))
