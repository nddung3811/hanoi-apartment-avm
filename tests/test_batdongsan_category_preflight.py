from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).parents[1]
    / "experiments/scraping/run_batdongsan_category_preflight.py"
)
SPEC = importlib.util.spec_from_file_location(
    "run_batdongsan_category_preflight", MODULE_PATH
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_preflight_result_is_persisted_as_utf8_and_console_safe(tmp_path: Path) -> None:
    path = tmp_path / "preflight.json"
    payload = {"title": "Mua bán căn hộ Hà Nội", "healthy": False}

    MODULE.persist_result(path, payload)

    assert json.loads(path.read_text(encoding="utf-8")) == payload
    console = MODULE.console_text(payload)
    console.encode("ascii")
    assert "\\u0103" in console


def test_blocked_partition_state_keeps_last_valid_page(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "checkpoint.json"
    evidence_path = tmp_path / "evidence.json"
    checkpoint = {
        "partitions": {
            "market_hanoi": {
                "status": "pending",
                "category_diagnostics": [
                    {"page": 126, "healthy": True},
                    {"page": 127, "healthy": False},
                ],
            }
        }
    }
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False), encoding="utf-8"
    )
    evidence_path.write_text("{}", encoding="utf-8")

    MODULE._mark_blocked_partition(
        checkpoint_path=checkpoint_path,
        partition_id="market_hanoi",
        page=127,
        evidence_path=evidence_path,
    )

    saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    state = saved["partitions"]["market_hanoi"]
    assert state["status"] == "BLOCKED_PENDING_RETRY"
    assert state["blocked_page"] == 127
    assert state["last_valid_page"] == 126


def test_healthy_preflight_requeues_exact_cursor_with_backup(
    tmp_path: Path, monkeypatch
) -> None:
    checkpoint_path = tmp_path / "checkpoint.json"
    evidence_path = tmp_path / "evidence.json"
    monkeypatch.setattr(MODULE, "WORKER_LOCK", tmp_path / "worker.lock")
    monkeypatch.setattr(MODULE, "SUPERVISOR_LOCK", tmp_path / "supervisor.lock")
    monkeypatch.setattr(MODULE, "BACKUP_DIR", tmp_path / "backups")
    checkpoint = {
        "partitions": {
            "market_quang-nam": {
                "status": "BLOCKED_PENDING_RETRY",
                "category_url": "https://batdongsan.com.vn/ban-can-ho-chung-cu-quang-nam",
            }
        },
        "next_page_by_partition": {"market_quang-nam": 1},
        "global_parser_success_ids": ["old-id"],
    }
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    evidence_path.write_text(
        json.dumps(
            {
                "healthy": True,
                "classification": "VALID_WITH_HTTP_WARNING",
                "partition_id": "market_quang-nam",
                "page": 1,
                "url": checkpoint["partitions"]["market_quang-nam"]["category_url"],
                "primary_card_container_count": 3,
                "primary_card_url_count": 3,
                "visible_blocking_challenge": False,
                "visible_access_denied": False,
            }
        ),
        encoding="utf-8",
    )

    backup = MODULE._requeue_healthy_partition(
        checkpoint_path=checkpoint_path,
        partition_id="market_quang-nam",
        page=1,
        evidence_path=evidence_path,
    )

    saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    prior = json.loads(backup.read_text(encoding="utf-8"))
    assert prior == checkpoint
    assert saved["partitions"]["market_quang-nam"]["status"] == "PENDING"
    assert saved["global_parser_success_ids"] == ["old-id"]


def test_unhealthy_preflight_never_requeues(tmp_path: Path, monkeypatch) -> None:
    checkpoint_path = tmp_path / "checkpoint.json"
    evidence_path = tmp_path / "evidence.json"
    monkeypatch.setattr(MODULE, "WORKER_LOCK", tmp_path / "worker.lock")
    monkeypatch.setattr(MODULE, "SUPERVISOR_LOCK", tmp_path / "supervisor.lock")
    monkeypatch.setattr(MODULE, "BACKUP_DIR", tmp_path / "backups")
    checkpoint = {
        "partitions": {"market_test": {"status": "BLOCKED_PENDING_RETRY"}},
        "next_page_by_partition": {"market_test": 1},
    }
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    evidence_path.write_text(json.dumps({"healthy": False}), encoding="utf-8")

    try:
        MODULE._requeue_healthy_partition(
            checkpoint_path=checkpoint_path,
            partition_id="market_test",
            page=1,
            evidence_path=evidence_path,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("unhealthy preflight was accepted")
    assert json.loads(checkpoint_path.read_text(encoding="utf-8")) == checkpoint


def test_idle_check_recovers_stale_but_rejects_live_lock(
    tmp_path: Path, monkeypatch
) -> None:
    worker_lock = tmp_path / "worker.lock"
    monkeypatch.setattr(MODULE, "WORKER_LOCK", worker_lock)
    monkeypatch.setattr(MODULE, "SUPERVISOR_LOCK", tmp_path / "supervisor.lock")
    worker_lock.write_text(json.dumps({"pid": 99999999}), encoding="utf-8")

    MODULE.ensure_collector_idle()

    assert not worker_lock.exists()
    worker_lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="already active"):
        MODULE.ensure_collector_idle()
