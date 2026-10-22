import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "scraping"))

import run_batdongsan_full_current_snapshot as runner  # noqa: E402


def _item(listing_id: str) -> dict[str, str]:
    return {
        "listing_id": listing_id,
        "url": f"https://example.test/pr{listing_id}",
    }


def test_checkpoint_url_sanitization_migrates_nested_metadata() -> None:
    checkpoint = {
        "global_listing_urls": {
            "12345678": (
                "https://batdongsan.com.vn/ban-can-ho/lh-0912345678-"
                "pr12345678?phone=0912345678"
            )
        },
        "records": [
            {
                "listing_id": "12345678",
                "url": (
                    "https://batdongsan.com.vn/ban-can-ho/lh-0912345678-"
                    "pr12345678"
                ),
                "title": "Can ho hai phong ngu",
            }
        ],
        "detail_attempts": [
            {
                "url": (
                    "https://batdongsan.com.vn/ban-can-ho/lh-0912345678-"
                    "pr12345678"
                ),
                "exception_message": "failed at 0912345678",
            }
        ],
        "partitions": {
            "market_test": {
                "category_diagnostics": [
                    {"final_url": "https://batdongsan.com.vn/category"}
                ]
            }
        },
    }

    runner._sanitize_checkpoint_metadata(checkpoint)

    url = checkpoint["global_listing_urls"]["12345678"]
    assert "0912345678" not in url
    assert "?" not in url
    assert url.endswith("-pr12345678")
    assert "0912345678" not in checkpoint["records"][0]["url"]
    assert checkpoint["detail_attempts"][0]["exception_message"].endswith(
        "[CONTACT REDACTED]"
    )


def test_checkpoint_save_is_compact_atomic_and_redacted(monkeypatch, tmp_path) -> None:
    path = tmp_path / "checkpoint.json"
    monkeypatch.setattr(runner, "CHECKPOINT", path)
    checkpoint = {
        "global_listing_urls": {
            "12345678": (
                "https://batdongsan.com.vn/ban-can-ho/lh-0912345678-"
                "pr12345678?phone=0912345678"
            )
        },
        "records": [],
        "detail_attempts": [{"exception_message": "failed at 0912345678"}],
    }

    runner._save(checkpoint)
    stored = path.read_text(encoding="utf-8")
    assert json.loads(stored) == checkpoint
    assert "0912345678" not in stored
    assert "\n" not in stored

    checkpoint["records"].append(
        {
            "url": "https://batdongsan.com.vn/ban-can-ho/lh-0987654321-pr87654321",
            "listing_id": "87654321",
        }
    )
    runner._save(checkpoint)
    assert "0987654321" not in path.read_text(encoding="utf-8")


def test_pending_item_repeated_by_category_is_scheduled_once() -> None:
    found = [_item("pending-1"), _item("pending-1"), _item("new-1")]

    fresh, duplicates = runner._select_fresh_discovery_items(
        found,
        pending_ids={"pending-1"},
        discovered_ids={"pending-1"},
        attempted_ids=set(),
    )

    assert [item["listing_id"] for item in fresh] == ["pending-1", "new-1"]
    assert duplicates == 1


def test_completed_item_is_never_scheduled_again() -> None:
    fresh, duplicates = runner._select_fresh_discovery_items(
        [_item("done-1"), _item("new-1")],
        pending_ids=set(),
        discovered_ids={"done-1"},
        attempted_ids={"done-1"},
    )

    assert [item["listing_id"] for item in fresh] == ["new-1"]
    assert duplicates == 1


def test_category_progress_uses_local_ids_and_does_not_double_count_replay() -> None:
    state = {"discovered_listing_ids": [], "no_new_page_streak": 0}
    cards = [_item("already-known-globally")]

    assert runner._record_category_progress(state, cards, 1) == 0
    assert runner._record_category_progress(state, cards, 2) == 1
    assert runner._record_category_progress(state, cards, 2) == 1
    assert runner._record_category_progress(state, cards, 3) == 2
    assert state["category_seen_listing_ids"] == ["already-known-globally"]
    assert runner._partition_state({"status": "PAGINATION_STALLED"}) == (
        "PAGINATION_STALLED"
    )


def test_duplicate_new_cards_are_counted_without_duplicate_scheduling() -> None:
    fresh, duplicates = runner._select_fresh_discovery_items(
        [_item("new-1"), _item("new-1")],
        pending_ids=set(),
        discovered_ids=set(),
        attempted_ids=set(),
    )

    assert [item["listing_id"] for item in fresh] == ["new-1"]
    assert duplicates == 1


def test_no_running_event_loop_is_a_driver_lifecycle_failure() -> None:
    error = RuntimeError("no running event loop")

    assert runner.pilot.is_driver_lifecycle_error(error) is True


def test_safe_stopped_partition_is_resumable() -> None:
    assert runner._partition_state({"status": "SAFE_STOPPED"}) == "RUNNING"


def test_repeated_healthy_cards_pause_for_review_not_exhaustion(monkeypatch) -> None:
    checkpoint = {
        "partitions": {
            "market_test": {
                "market": "Test",
                "status": "PENDING",
                "category_url": "https://example.test/category",
                "category_attempts": 0,
                "category_valid": 0,
                "discovered_listing_ids": ["1"],
                "detail_attempted_ids": ["1"],
                "no_new_page_streak": 0,
            }
        },
        "next_page_by_partition": {"market_test": 1},
        "global_discovered_listing_ids": ["1"],
        "global_listing_urls": {"1": "https://example.test/pr1"},
        "global_detail_attempted_ids": ["1"],
        "global_detail_success_ids": [],
        "global_parser_success_ids": [],
        "global_snapshots": [],
        "records": [],
        "detail_attempts": [],
        "duplicates_removed": 0,
        "batch_size": 0,
        "batch_started_at_utc": None,
    }
    plan = {
        "partitions": [
            {
                "partition_id": "market_test",
                "market": "Test",
                "category_url": "https://example.test/category",
            }
        ]
    }

    class FakeSession:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(runner, "load_plan", lambda: plan)
    monkeypatch.setattr(runner, "_baseline_seed", lambda: checkpoint)
    monkeypatch.setattr(runner, "merge_plan_into_checkpoint", lambda *args: None)
    monkeypatch.setattr(runner, "_save", lambda value: None)
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        runner.pilot,
        "_live_dependencies",
        lambda: (FakeSession, None, None, None),
    )
    monkeypatch.setattr(runner.pilot, "close_category_pages", lambda session: None)
    monkeypatch.setattr(
        runner.pilot,
        "fetch_category_direct_response",
        lambda session, url: (SimpleNamespace(status=200), {}),
    )
    monkeypatch.setattr(runner.pilot, "category_records", lambda html: [_item("1")])
    monkeypatch.setattr(runner.pilot, "category_is_healthy", lambda *args: True)
    monkeypatch.setattr(runner.pilot, "_selected_response_headers", lambda r: {})
    monkeypatch.setattr(
        runner,
        "_write_artifacts",
        lambda value: (_ for _ in ()).throw(AssertionError("partial run wrote raw")),
    )

    result = runner.run()

    assert result["current_phase"] == "partial"
    assert checkpoint["stop_reason"] == "partial_unresolved_partitions"
    assert checkpoint["partitions"]["market_test"]["status"] == (
        "PAGINATION_STALLED"
    )
    assert checkpoint["partitions"]["market_test"]["stalled_page"] == 2
    assert checkpoint["next_page_by_partition"]["market_test"] == 3


def test_one_page_pilot_stops_after_first_blocked_category(monkeypatch) -> None:
    partitions = {
        name: {
            "market": "Ho Chi Minh City",
            "status": "PENDING",
            "category_url": f"https://example.test/{name}",
            "category_attempts": 0,
            "discovered_listing_ids": [],
        }
        for name in ("market_hcm_quan-7", "market_hcm_quan-2")
    }
    checkpoint = {
        "partitions": partitions,
        "next_page_by_partition": {name: 1 for name in partitions},
        "global_discovered_listing_ids": [],
        "global_listing_urls": {},
        "global_detail_attempted_ids": [],
        "global_detail_success_ids": [],
        "global_parser_success_ids": [],
        "global_snapshots": [],
        "records": [],
        "detail_attempts": [],
        "duplicates_removed": 0,
        "batch_size": 0,
        "batch_started_at_utc": None,
    }
    plan = {
        "partitions": [
            {
                "partition_id": name,
                "market": state["market"],
                "category_url": state["category_url"],
            }
            for name, state in partitions.items()
        ]
    }
    requested = []

    class FakeSession:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(runner, "load_plan", lambda: plan)
    monkeypatch.setattr(runner, "_baseline_seed", lambda: checkpoint)
    monkeypatch.setattr(runner, "merge_plan_into_checkpoint", lambda *args: None)
    monkeypatch.setattr(runner, "_save", lambda value: None)
    monkeypatch.setattr(
        runner.pilot,
        "_live_dependencies",
        lambda: (FakeSession, None, None, None),
    )
    monkeypatch.setattr(runner.pilot, "close_category_pages", lambda session: None)

    def blocked(session, url):
        requested.append(url)
        return SimpleNamespace(status=403), {}

    monkeypatch.setattr(runner.pilot, "fetch_category_direct_response", blocked)
    monkeypatch.setattr(runner.pilot, "category_records", lambda html: [])
    monkeypatch.setattr(runner.pilot, "category_is_healthy", lambda *args: False)
    monkeypatch.setattr(runner.pilot, "_selected_response_headers", lambda r: {})

    result = runner.run(max_pages_per_run=1)

    assert result["current_phase"] == "batch_complete"
    assert requested == ["https://example.test/market_hcm_quan-7"]
    assert partitions["market_hcm_quan-7"]["status"] == (
        "BLOCKED_PENDING_RETRY"
    )
    assert partitions["market_hcm_quan-2"]["status"] == "PENDING"


def test_report_aggregates_hcm_child_partitions(monkeypatch) -> None:
    checkpoint = {
        "partitions": {
            "market_hcm": {
                "market": "Ho Chi Minh City",
                "status": "EXHAUSTED",
                "discovered_listing_ids": ["1"],
                "category_attempts": 1,
            },
            "market_hcm_quan-7": {
                "market": "Ho Chi Minh City",
                "status": "EXHAUSTED",
                "discovered_listing_ids": ["2"],
                "category_attempts": 2,
            },
        },
        "next_page_by_partition": {"market_hcm": 2, "market_hcm_quan-7": 3},
        "records": [{"listing_id": "1"}, {"listing_id": "2"}],
        "detail_attempts": [],
        "global_detail_attempted_ids": ["1", "2"],
        "global_detail_success_ids": ["1", "2"],
        "global_parser_success_ids": ["1", "2"],
        "global_discovered_listing_ids": ["1", "2"],
        "global_snapshots": ["one", "two"],
        "baseline_reference": {},
        "batches": [],
        "stop_reason": "scope_exhausted",
    }
    monkeypatch.setattr(runner, "_two_layer", lambda value: ([], []))

    report = runner._report(checkpoint, {})

    assert report["cities"]["Ho Chi Minh City"]["discovered"] == 2
    assert report["cities"]["Ho Chi Minh City"]["parsed"] == 2
    assert report["cities"]["Ho Chi Minh City"]["category_pages"] == 3


def test_one_page_worker_checkpoints_before_next_page(monkeypatch) -> None:
    checkpoint = {
        "partitions": {},
        "next_page_by_partition": {"market_test": 1},
        "global_discovered_listing_ids": [],
        "global_listing_urls": {},
        "global_detail_attempted_ids": [],
        "global_detail_success_ids": [],
        "global_parser_success_ids": [],
        "global_snapshots": [],
        "records": [],
        "detail_attempts": [],
        "duplicates_removed": 0,
        "batch_size": 0,
        "batch_started_at_utc": None,
    }
    plan = {
        "partitions": [
            {
                "partition_id": "market_test",
                "market": "Test",
                "category_url": "https://example.test/category",
            }
        ]
    }
    monkeypatch.setattr(runner, "load_plan", lambda: plan)
    monkeypatch.setattr(runner, "_baseline_seed", lambda: checkpoint)
    monkeypatch.setattr(runner, "merge_plan_into_checkpoint", lambda *args: None)
    monkeypatch.setattr(runner, "_save", lambda value: None)
    monkeypatch.setattr(
        runner, "_write_artifacts", lambda value: (_ for _ in ()).throw(
            AssertionError("batch must not materialize final artifacts")
        )
    )

    class FakeSession:
        category_urls = []

        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def fetch(self, url, *, page_action, **kwargs):
            assert checkpoint["next_page_by_partition"]["market_test"] == 1
            page_action(None)
            return SimpleNamespace(status=200)

    def capture_state(runtime, **kwargs):
        def action(page):
            runtime["rendered_html"] = "detail"

        return action

    def category_response(session, url):
        session.category_urls.append(url)
        return SimpleNamespace(status=200), {"rendered_html": "category"}

    monkeypatch.setattr(
        runner.pilot,
        "_live_dependencies",
        lambda: (
            FakeSession,
            capture_state,
            lambda html: b"redacted primary",
            lambda listing_id, body: (
                runner.ROOT / "data/raw/detail_html/1.html",
                False,
            ),
        ),
    )
    monkeypatch.setattr(runner.pilot, "close_category_pages", lambda session: None)
    monkeypatch.setattr(
        runner.pilot, "fetch_category_direct_response", category_response
    )
    monkeypatch.setattr(runner.pilot, "category_records", lambda html: [_item("1")])
    monkeypatch.setattr(runner.pilot, "category_is_healthy", lambda *args: True)
    monkeypatch.setattr(
        runner.pilot, "_selected_response_headers", lambda response: {}
    )
    monkeypatch.setattr(runner.pilot, "driver_is_healthy", lambda session: True)
    monkeypatch.setattr(runner.pilot, "is_challenge", lambda runtime: False)
    monkeypatch.setattr(
        runner.pilot, "detail_dom_is_primary", lambda runtime, listing_id: True
    )
    monkeypatch.setattr(runner.pilot, "record_payload", lambda parsed: {})
    monkeypatch.setattr(runner, "BatdongsanDetailParser", lambda: SimpleNamespace(
        parse=lambda body, url: {}
    ))

    result = runner.run(max_pages_per_run=1)

    assert result["current_phase"] == "batch_complete"
    assert FakeSession.category_urls == ["https://example.test/category"]
    assert checkpoint["next_page_by_partition"]["market_test"] == 2
    assert checkpoint["partitions"]["market_test"]["status"] == "RUNNING"
    assert checkpoint["global_parser_success_ids"] == ["1"]
