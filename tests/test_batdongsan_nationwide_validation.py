from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

MODULE_PATH = (
    Path(__file__).parents[1]
    / "experiments/scraping/run_batdongsan_nationwide_validation.py"
)
SPEC = importlib.util.spec_from_file_location(
    "run_batdongsan_nationwide_validation", MODULE_PATH
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _capture(runtime: dict, expected_listing_id: str | None = None) -> object:
    runtime["expected_listing_id"] = expected_listing_id
    return object()


def test_network_changed_retries_once_after_closing_completed_tab() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.calls = 0
            self.closed_pages = 0

        def fetch(self, url: str, **kwargs: object) -> SimpleNamespace:
            del url, kwargs
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Page.goto: net::ERR_NETWORK_CHANGED")
            return SimpleNamespace(status=200)

        def close_pages(self) -> None:
            self.closed_pages += 1

    session = FakeSession()
    response, runtime, retries = MODULE.fetch_detail_with_bounded_retry(
        session, "https://batdongsan.com.vn/x-pr1", _capture, "1"
    )

    assert response.status == 200
    assert runtime["expected_listing_id"] == "1"
    assert retries == 1
    assert session.calls == 2
    assert session.closed_pages == 1


def test_non_transient_detail_failure_is_not_retried() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.calls = 0

        def fetch(self, url: str, **kwargs: object) -> SimpleNamespace:
            del url, kwargs
            self.calls += 1
            raise RuntimeError("unexpected parser setup failure")

    session = FakeSession()
    try:
        MODULE.fetch_detail_with_bounded_retry(
            session, "https://batdongsan.com.vn/x-pr1", _capture, "1"
        )
    except RuntimeError as error:
        assert "unexpected parser setup failure" in str(error)
    else:
        raise AssertionError("expected non-transient failure")
    assert session.calls == 1


def test_detail_only_reuses_valid_category_candidates_without_discovery() -> None:
    checkpoint = {
        "partitions": {
            "market_hcm": {
                "status": "valid",
                "detail_candidates": [{"listing_id": "1", "url": "u"}],
            },
            "market_danang": {
                "status": "valid",
                "detail_candidates": [{"listing_id": "2", "url": "v"}],
            },
            "market_haiphong": {
                "status": "failed",
                "detail_candidates": [],
            },
        }
    }
    partitions = [
        {"partition_id": "market_hcm"},
        {"partition_id": "market_danang"},
        {"partition_id": "market_haiphong"},
    ]

    result = MODULE.reusable_detail_candidates(checkpoint, partitions)

    assert result == {
        "market_hcm": [{"listing_id": "1", "url": "u"}],
        "market_danang": [{"listing_id": "2", "url": "v"}],
    }
