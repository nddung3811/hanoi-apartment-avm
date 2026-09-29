"""The blocked-partition gate is sequential and does not fetch details."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "scraping"))

import recheck_batdongsan_blocked_partitions as recheck  # noqa: E402


def _prepare(monkeypatch, tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "run_id": "fixture",
                "partitions": {
                    "market_a": {
                        "status": "BLOCKED_PENDING_RETRY",
                        "category_url": "https://example.test/a",
                    },
                    "market_b": {
                        "status": "BLOCKED_PENDING_RETRY",
                        "category_url": "https://example.test/b",
                    },
                    "market_done": {"status": "EXHAUSTED"},
                },
                "next_page_by_partition": {"market_a": 2, "market_b": 1},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(recheck, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(recheck, "REPORT", tmp_path / "report.json")
    monkeypatch.setattr(recheck, "OUTPUT_DIR", tmp_path / "preflights")
    monkeypatch.setattr(recheck, "ensure_collector_idle", lambda: None)


def test_recheck_only_blocked_partitions_with_no_details(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)
    calls = []

    def fake_preflight(**kwargs):
        calls.append((kwargs["partition_id"], kwargs["page"]))
        return {
            "healthy": True,
            "classification": "VALID_WITH_HTTP_WARNING",
            "primary_card_container_count": 2,
            "listing_url_count": 2,
            "checkpoint_backup": "backup.json",
        }

    monkeypatch.setattr(recheck, "run_preflight", fake_preflight)

    result = recheck.run(max_partitions=2, delay_seconds=0)

    assert calls == [("market_a", 2), ("market_b", 1)]
    assert result["requeued_count"] == 2
    assert result["detail_requests"] == 0
    assert json.loads(Path(result["report_path"]).read_text())["results"] == (
        result["results"]
    )


def test_visible_challenge_stops_other_partitions(monkeypatch, tmp_path):
    _prepare(monkeypatch, tmp_path)
    calls = []

    def fake_preflight(**kwargs):
        calls.append(kwargs["partition_id"])
        return {
            "healthy": False,
            "classification": "BLOCKED",
            "visible_blocking_challenge": True,
        }

    monkeypatch.setattr(recheck, "run_preflight", fake_preflight)

    result = recheck.run(max_partitions=2, delay_seconds=0)

    assert calls == ["market_a"]
    assert result["stop_reason"] == "visible_access_block"
