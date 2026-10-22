import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "scraping"))

import revalidate_detail_parser as detail_revalidation  # noqa: E402
import run_batdongsan_category_live_smoke as category_smoke  # noqa: E402
import run_batdongsan_pilot as pilot  # noqa: E402

from avm.acquisition import process_tree  # noqa: E402
from avm.acquisition.pilot_checkpoint import (  # noqa: E402
    CheckpointValidationError,
    PilotCheckpoint,
    load_checkpoint,
    write_checkpoint,
)


def test_listing_url_redacts_contact_values_and_keeps_listing_id() -> None:
    value = (
        "https://batdongsan.com.vn/ban-can-ho/lh-0912345678-"
        "agent@example.com-pr12345678?phone=0912345678"
    )

    result = pilot.safe_url(value)

    assert "0912345678" not in result
    assert "agent@example.com" not in result
    assert "?" not in result
    assert result.endswith("-pr12345678")
    assert pilot.LISTING_URL_RE.search(result).group("id") == "12345678"


def test_primary_snapshot_redacts_contact_from_jsonld_title() -> None:
    html = """
    <html><head>
      <script type="application/ld+json">
        {"@type":"RealEstateListing","name":"Can ho lien he 0912345678"}
      </script>
    </head><body>
      <div class="re__pr-container"><h1>Can ho</h1></div>
    </body></html>
    """

    saved = detail_revalidation.replayable_primary_html(html).decode("utf-8")

    assert "0912345678" not in saved
    assert "[CONTACT REDACTED]" in saved


def options(**overrides: object) -> SimpleNamespace:
    values = {
        "source": "batdongsan",
        "max_pages": 2,
        "max_details": 5,
        "delay": 0.0,
        "category_hard_timeout": 5.0,
        "category_only": False,
        "resume": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def checkpoint(**overrides: object) -> PilotCheckpoint:
    value = PilotCheckpoint.new(config={"source": "batdongsan"})
    for key, item in overrides.items():
        setattr(value, key, item)
    return value


def test_interruption_state_is_persisted_for_category_and_detail(
    tmp_path: Path,
) -> None:
    path = tmp_path / "checkpoint.json"
    value = checkpoint(
        current_phase="category_in_progress",
        current_category_page=2,
        category_pages_attempted=[1, 2],
        discovered_listing_ids=["101"],
        discovered_listing_urls=["https://batdongsan.com.vn/x-pr101"],
        active_operation={
            "kind": "category",
            "identifier": "2",
            "started_at": datetime.now(UTC).isoformat(),
            "deadline_at": (datetime.now(UTC) + timedelta(seconds=30)).isoformat(),
        },
        last_error="KeyboardInterrupt",
    )
    write_checkpoint(path, value)
    loaded = load_checkpoint(path)
    assert loaded.discovered_listing_ids == ["101"]
    assert loaded.active_operation["kind"] == "category"

    loaded.current_phase = "detail_in_progress"
    loaded.detail_attempted_ids = ["101"]
    loaded.active_operation = {
        "kind": "detail",
        "identifier": "101",
        "started_at": datetime.now(UTC).isoformat(),
        "deadline_at": (datetime.now(UTC) + timedelta(seconds=30)).isoformat(),
    }
    write_checkpoint(path, loaded)
    assert load_checkpoint(path).detail_attempted_ids == ["101"]


def test_interruption_after_accepted_ids_keeps_discovery_evidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "checkpoint.json"
    value = checkpoint(
        current_phase="category_discovery",
        category_pages_attempted=[1],
        category_pages_valid=[1],
        discovered_listing_ids=["1", "2"],
        discovered_listing_urls=["u1", "u2"],
    )
    write_checkpoint(path, value)
    loaded = load_checkpoint(path)
    assert loaded.category_pages_valid == [1]
    assert loaded.discovered_listing_ids == ["1", "2"]


def test_resume_selection_skips_every_previously_attempted_detail() -> None:
    value = checkpoint(
        discovered_listing_ids=["1", "2", "3"],
        discovered_listing_urls=["u1", "u2", "u3"],
        detail_attempted_ids=["1", "3"],
        category_observations=[
            {"listing_id": "1", "url": "u1"},
            {"listing_id": "2", "url": "u2"},
            {"listing_id": "3", "url": "u3"},
        ],
    )
    assert [item["listing_id"] for item in pilot._select_detail_items(value, 5)] == [
        "2"
    ]


def test_inconsistent_checkpoint_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    value = checkpoint(
        discovered_listing_ids=["1"],
        discovered_listing_urls=[],
    )
    path.write_text(json.dumps(value.__dict__), encoding="utf-8")
    with pytest.raises(CheckpointValidationError, match="paired"):
        load_checkpoint(path)


def test_atomic_write_keeps_previous_checkpoint_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.json"
    first = checkpoint(last_error="old")
    write_checkpoint(path, first)
    second = checkpoint(last_error="new")

    def fail_replace(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("simulated replace interruption")

    monkeypatch.setattr(pilot.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace"):
        write_checkpoint(path, second)
    assert load_checkpoint(path).last_error == "old"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_retries_transient_permission_error_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.json"
    calls = 0
    real_replace = pilot.os.replace

    def flaky_replace(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("simulated transient sharing violation")
        real_replace(source, destination)

    monkeypatch.setattr(pilot.os, "replace", flaky_replace)
    write_checkpoint(path, checkpoint(last_error="new"))

    assert calls == 3
    assert load_checkpoint(path).last_error == "new"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_preserves_old_file_on_permanent_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.json"
    write_checkpoint(path, checkpoint(last_error="old"))

    def fail_replace(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise PermissionError("simulated permanent sharing violation")

    monkeypatch.setattr(pilot.os, "replace", fail_replace)
    with pytest.raises(PermissionError, match="permanent"):
        write_checkpoint(path, checkpoint(last_error="new"))

    assert load_checkpoint(path).last_error == "old"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_preserves_old_file_on_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.json"
    write_checkpoint(path, checkpoint(last_error="old"))

    def interrupt_replace(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(pilot.os, "replace", interrupt_replace)
    with pytest.raises(KeyboardInterrupt):
        write_checkpoint(path, checkpoint(last_error="new"))

    assert load_checkpoint(path).last_error == "old"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_removes_old_stale_temp_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    stale = tmp_path / ".checkpoint.json.123.stale.tmp"
    stale.write_text("stale", encoding="utf-8")
    os.utime(stale, (0, 0))

    write_checkpoint(path, checkpoint(last_error="new"))

    assert not stale.exists()
    assert load_checkpoint(path).last_error == "new"


def test_atomic_checkpoint_stress_remains_loadable_without_network(
    tmp_path: Path,
) -> None:
    path = tmp_path / "checkpoint.json"

    for index in range(50):
        write_checkpoint(path, checkpoint(last_error=f"write-{index}"))
        assert load_checkpoint(path).last_error == f"write-{index}"

    assert not list(tmp_path.glob("*.tmp"))


def test_record_payload_normalizes_semantic_sequences() -> None:
    @dataclass
    class ParsedRecord:
        multi_unit_evidence: tuple[str, ...]
        parser_warnings: tuple[str, ...]

    payload = pilot.record_payload(
        ParsedRecord(("multiple_distinct_areas",), ("multi_unit_uncertain",))
    )

    assert payload == {
        "multi_unit_evidence": ["multiple_distinct_areas"],
        "parser_warnings": ["multi_unit_uncertain"],
    }


def test_driver_health_and_single_bounded_restart() -> None:
    class Browser:
        def __init__(self) -> None:
            self.connected = False

        def is_connected(self) -> bool:
            return self.connected

    class Session:
        _is_alive = True

        def __init__(self) -> None:
            self.browser = Browser()
            self.context = type("Context", (), {"pages": []})()
            self.restarts = 0

        def close(self) -> None:
            self._is_alive = False

        def start(self) -> None:
            self.restarts += 1
            self.browser.connected = True
            self._is_alive = True

    session = Session()
    assert pilot.driver_is_healthy(session) is False
    assert pilot.restart_dead_driver(session) is True
    assert session.restarts == 1
    assert pilot.driver_is_healthy(session) is True


def test_snapshot_success_state_is_valid_and_immutable_on_second_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_path = tmp_path / "checkpoint.json"
    snapshot_path = tmp_path / "snapshot.html"
    value = checkpoint(detail_attempted_ids=["101"])
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", checkpoint_path)
    stored = {"body": b"first"}

    def fake_persist(listing_id: str, body: bytes) -> tuple[Path, bool]:
        assert listing_id == "101"
        if snapshot_path.exists():
            return snapshot_path, True
        snapshot_path.write_bytes(body)
        return snapshot_path, False

    pilot._persist_detail_snapshot(value, "101", stored["body"], fake_persist)
    assert value.snapshot_ids == ["101"]
    assert value.detail_success_ids == ["101"]
    assert load_checkpoint(checkpoint_path).detail_success_ids == ["101"]

    pilot._persist_detail_snapshot(value, "101", b"replacement", fake_persist)
    assert snapshot_path.read_bytes() == b"first"
    value.parser_failed_ids.append("101")
    write_checkpoint(checkpoint_path, value)
    loaded = load_checkpoint(checkpoint_path)
    assert loaded.detail_success_ids == ["101"]
    assert loaded.detail_failed_ids == []
    assert loaded.parser_failed_ids == ["101"]


def test_watchdog_terminates_expired_category_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_path = tmp_path / "checkpoint.json"
    value = checkpoint(
        current_phase="category_in_progress",
        current_category_page=2,
        category_pages_attempted=[2],
        active_operation={
            "kind": "category",
            "identifier": "2",
            "started_at": (datetime.now(UTC) - timedelta(seconds=20)).isoformat(),
            "deadline_at": (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
        },
    )
    write_checkpoint(checkpoint_path, value)
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(pilot, "WATCHDOG_POLL_SECONDS", 0)

    class FakeProcess:
        pid = 4242
        returncode = None

        def poll(self) -> None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr(pilot, "terminate_process_tree", lambda pid: None)
    assert pilot.monitor_worker(FakeProcess(), options()) == 124
    saved = load_checkpoint(checkpoint_path)
    assert saved.current_phase == "interrupted"
    assert saved.category_pages_failed == [2]
    assert saved.category_diagnostics[-1]["failure_type"] == "timeout"


def test_healthy_dom_with_too_few_cards_is_structure_error() -> None:
    runtime = {
        "document_title": "Hanoi apartment listings",
        "rendered_html": "x" * 20_000,
    }
    found = [{"listing_id": str(index), "url": f"u{index}"} for index in range(4)]
    assert pilot._classify_category_failure(runtime, found, 200) == "structure_error"


def _category_fixture(*, cards: int = 6, script: str = "") -> str:
    card_html = "".join(
        f'<div class="js__card js__card-listing">'
        f'<a href="/listing-{i}-pr{i}">Listing {i}</a></div>'
        for i in range(1, cards + 1)
    )
    return (
        "<html><head><title>Mua Ban Can Ho Chung Cu Ha Noi</title></head>"
        f"<body><main class='re__srp-page'>{card_html}{script}"
        f"<p>{'category content ' * 2000}</p></main></body></html>"
    )


def _category_found(count: int = 6) -> list[dict[str, str]]:
    return [
        {"listing_id": str(i), "url": f"https://batdongsan.com.vn/x-pr{i}"}
        for i in range(1, count + 1)
    ]


def test_category_classifier_rejects_pure_challenge_shell() -> None:
    runtime = {
        "document_title": "Just a moment...",
        "rendered_html": (
            "<html><head><title>Just a moment...</title></head>"
            "<body><div id='challenge-form'>Performing security verification</div>"
            + ("x" * 20_000)
            + "</body></html>"
        ),
    }
    assert pilot.classify_category_response(runtime, [], 200) == "BLOCKED"


def test_category_classifier_accepts_genuine_dom_without_metadata() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(),
    }
    assert (
        pilot.classify_category_response(runtime, _category_found(), 200)
        == "VALID"
    )
    assert runtime["category_classification"]["visible_blocking_challenge"] is False


def test_category_classifier_accepts_stale_challenge_metadata() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(
            script="<script>window.challenge-platform='loaded';</script>"
        ),
    }
    result = pilot.classify_category_response(
        runtime,
        _category_found(),
        200,
        {"cf-mitigated": "challenge"},
    )
    assert result == "VALID_WITH_CHALLENGE_METADATA"
    assert runtime["category_classification"]["challenge_metadata_present"] is True
    assert runtime["category_classification"]["visible_blocking_challenge"] is False


def test_category_classifier_accepts_403_only_with_genuine_final_dom() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(),
    }
    result = pilot.classify_category_response(
        runtime, _category_found(), 403, {"cf-mitigated": "challenge"}
    )
    assert result == "VALID_WITH_HTTP_WARNING"
    assert runtime["category_classification"]["http_status_warning"] is True
    assert pilot.category_is_healthy(runtime, _category_found(), 403) is True


def test_category_classifier_accepts_small_genuine_market_with_stale_403() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Quang Nam",
        "rendered_html": _category_fixture(cards=3),
    }

    assert (
        pilot.classify_category_response(
            runtime, _category_found(3), 403, {"cf-mitigated": "challenge"}
        )
        == "VALID_WITH_HTTP_WARNING"
    )
    assert runtime["category_classification"]["card_count"] == 3
    assert runtime["category_classification"]["card_listing_urls"] == 3


@pytest.mark.parametrize(
    ("title", "html", "found"),
    [
        ("Just a moment...", _category_fixture(), _category_found()),
        ("Access denied", _category_fixture(), _category_found()),
        ("Mua Ban Can Ho Chung Cu Ha Noi", "", []),
    ],
    ids=["visible-challenge", "access-denied", "empty-dom"],
)
def test_category_classifier_blocks_403_with_final_block_or_missing_dom(
    title: str, html: str, found: list[dict[str, str]]
) -> None:
    runtime = {"document_title": title, "rendered_html": html}
    assert pilot.classify_category_response(runtime, found, 403) == "BLOCKED"


def test_category_classifier_blocks_429_even_with_genuine_dom() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(),
    }
    assert (
        pilot.classify_category_response(runtime, _category_found(), 429)
        == "BLOCKED"
    )


def test_category_classifier_ignores_hidden_challenge_text() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(
            script=(
                "<script>window.challenge-platform='loaded';</script>"
                "<div id='challenge-form' hidden>Performing security verification</div>"
            )
        ),
    }
    result = pilot.classify_category_response(
        runtime,
        _category_found(),
        200,
        {"cf-mitigated": "challenge"},
    )
    assert result == "VALID_WITH_CHALLENGE_METADATA"
    assert runtime["category_classification"]["visible_blocking_challenge"] is False


def test_category_classifier_handles_valueless_html_attributes() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(
            script=(
                "<div aria-hidden class id style>unrelated content</div>"
                "<script>window.challenge-platform='loaded';</script>"
            )
        ),
    }
    result = pilot.classify_category_response(
        runtime,
        _category_found(),
        200,
        {"cf-mitigated": "challenge"},
    )
    assert result == "VALID_WITH_CHALLENGE_METADATA"
    assert runtime["category_classification"]["visible_blocking_challenge"] is False


def test_category_classifier_blocks_visible_overlay_with_cards() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(
            script=(
                "<div id='challenge-stage'>"
                "Performing security verification</div>"
            )
        ),
    }
    assert (
        pilot.classify_category_response(runtime, _category_found(), 200)
        == "BLOCKED"
    )
    assert runtime["category_classification"]["visible_blocking_challenge"] is True


def test_category_classifier_rejects_empty_http_200() -> None:
    runtime = {"document_title": "", "rendered_html": ""}
    assert pilot.classify_category_response(runtime, [], 200) == "INVALID"


def test_category_classifier_rejects_partial_invalid_response() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(cards=2)[:9000],
    }
    assert (
        pilot.classify_category_response(runtime, _category_found(2), 200)
        == "INVALID"
    )


def test_category_classifier_accepts_valid_dom_with_http_403_warning() -> None:
    runtime = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(),
    }
    result = pilot.classify_category_response(
        runtime, _category_found(), 403, {"cf-mitigated": "challenge"}
    )
    assert result == "VALID_WITH_HTTP_WARNING"
    assert runtime["category_classification"]["http_status_warning"] is True


def test_category_classifier_blocks_403_challenge_and_access_denied() -> None:
    challenge = {
        "document_title": "Just a moment...",
        "rendered_html": _category_fixture(
            script="<div id='challenge-form'>Performing security verification</div>"
        ),
    }
    denied = {
        "document_title": "Access denied",
        "rendered_html": _category_fixture(),
    }
    assert (
        pilot.classify_category_response(challenge, _category_found(), 403)
        == "BLOCKED"
    )
    assert (
        pilot.classify_category_response(denied, _category_found(), 403)
        == "BLOCKED"
    )


def test_category_classifier_blocks_403_empty_and_429_valid_dom() -> None:
    empty = {"document_title": "", "rendered_html": ""}
    valid = {
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "rendered_html": _category_fixture(),
    }
    assert pilot.classify_category_response(empty, [], 403) == "BLOCKED"
    assert pilot.classify_category_response(valid, _category_found(), 429) == "BLOCKED"


def test_category_helper_uses_final_response_without_page_action() -> None:
    calls: list[dict] = []

    class TitleNodes:
        def get(self) -> str:
            return "Mua Ban Can Ho Chung Cu Ha Noi"

    class FakeResponse:
        body = _category_fixture().encode("utf-8")
        url = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
        headers = {"cf-mitigated": "challenge"}
        status = 200

        def css(self, selector: str) -> TitleNodes:
            assert selector == "title::text"
            return TitleNodes()

    class FakeSession:
        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            calls.append({"url": url, **kwargs})
            return FakeResponse()

    response, runtime = pilot.fetch_category_response(
        FakeSession(), "https://batdongsan.com.vn/category"
    )
    assert response.status == 200
    assert runtime["document_title"] == "Mua Ban Can Ho Chung Cu Ha Noi"
    assert runtime["browser_final_url"].endswith("tp-ha-noi")
    assert runtime["rendered_html"].startswith("<html>")
    assert calls == [
        {"url": "https://batdongsan.com.vn/category", "google_search": True}
    ]


def test_category_content_retries_only_same_page_navigation_race() -> None:
    class FakePage:
        def __init__(self) -> None:
            self.reads = 0
            self.waits = []

        def content(self) -> str:
            self.reads += 1
            if self.reads < 3:
                raise RuntimeError(
                    "Page.content: Unable to retrieve content because the page "
                    "is navigating and changing the content."
                )
            return "<html>ready</html>"

        def title(self) -> str:
            return "Ready"

        def wait_for_timeout(self, ms: int) -> None:
            self.waits.append(ms)

    page = FakePage()
    assert pilot._stable_category_document(page) == ("<html>ready</html>", "Ready")
    assert page.reads == 3
    assert page.waits == [500, 500]


def test_category_content_does_not_retry_unrelated_error() -> None:
    class FakePage:
        def content(self) -> str:
            raise RuntimeError("browser closed")

        def wait_for_timeout(self, ms: int) -> None:
            raise AssertionError("unrelated error must not wait")

    with pytest.raises(RuntimeError, match="browser closed"):
        pilot._stable_category_document(FakePage())


def test_category_content_navigation_retry_is_bounded() -> None:
    class FakePage:
        def __init__(self) -> None:
            self.reads = 0
            self.waits = 0

        def content(self) -> str:
            self.reads += 1
            raise RuntimeError("page is navigating and changing the content")

        def wait_for_timeout(self, ms: int) -> None:
            assert ms == 500
            self.waits += 1

    page = FakePage()
    with pytest.raises(RuntimeError, match="navigating and changing"):
        pilot._stable_category_document(page)
    assert page.reads == 3
    assert page.waits == 2


def test_category_helper_can_disable_resources_without_changing_default() -> None:
    calls: list[dict] = []

    class FakeResponse:
        body = _category_fixture().encode("utf-8")
        url = "https://batdongsan.com.vn/category"
        headers = {}
        status = 200

    class FakeSession:
        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            calls.append({"url": url, **kwargs})
            return FakeResponse()

    pilot.fetch_category_response(FakeSession(), "https://example.test/default")
    pilot.fetch_category_response(
        FakeSession(), "https://example.test/limited", disable_resources=True
    )
    assert calls == [
        {"url": "https://example.test/default", "google_search": True},
        {
            "url": "https://example.test/limited",
            "google_search": True,
            "disable_resources": True,
        },
    ]


def test_detail_warmup_uses_validated_category_fetch_on_same_session() -> None:
    calls: list[dict[str, object]] = []
    assert pilot.PILOT_SESSION_CONFIG["wait"] == 0

    class FakeSession:
        def fetch(self, url: str, **kwargs: object) -> object:
            calls.append({"url": url, **kwargs})
            return object()

    def fake_capture_state(runtime: dict) -> object:
        runtime["created"] = True
        return "page-action"

    pilot.warm_detail_session(FakeSession(), fake_capture_state)

    assert calls == [
        {
            "url": pilot.CATEGORY_URL,
            "google_search": True,
            "page_action": "page-action",
            "wait": 0,
        }
    ]


def test_warmup_accepts_healthy_category_with_stale_challenge_metadata() -> None:
    runtime = {
        "category_classification": {
            "challenge_metadata_present": True,
            "visible_blocking_challenge": False,
            "visible_access_denied": False,
        }
    }

    assert pilot.warmup_category_is_ready(runtime, True) is True


def test_warmup_rejects_visible_category_challenge() -> None:
    runtime = {
        "category_classification": {
            "challenge_metadata_present": False,
            "visible_blocking_challenge": True,
            "visible_access_denied": False,
        }
    }

    assert pilot.warmup_category_is_ready(runtime, True) is False


def test_detail_challenge_ignores_stale_cf_mitigated_metadata() -> None:
    runtime = {
        "document_title": "Căn hộ Hà Nội",
        "rendered_html": (
            "<script>window.cf_mitigated='challenge';</script>"
            "<div class='re__pr-container'>listing 46306189</div>"
        ),
    }

    assert pilot.is_challenge(runtime) is False


def test_detail_challenge_detects_challenge_shell() -> None:
    runtime = {
        "document_title": "Just a moment...",
        "rendered_html": (
            "<html><title>Just a moment...</title>"
            "<body>Performing security verification</body></html>"
        ),
    }

    assert pilot.is_challenge(runtime) is True


def test_detail_dom_primary_matches_historical_snapshot_structure() -> None:
    runtime = {
        "rendered_html": (
            '<div class="re__pr-container pr-details">'
            '<div class="re__pr-info" id="product-detail-web" '
            'prid="46155039">listing 46155039</div>'
            "</div>"
        )
    }

    assert pilot.detail_dom_is_primary(runtime, "46155039") is True


def test_detail_dom_primary_rejects_missing_primary_container() -> None:
    runtime = {"rendered_html": '<div class="re__pr-info">listing 46155039</div>'}

    assert pilot.detail_dom_is_primary(runtime, "46155039") is False


def test_failed_detail_warmup_stops_before_detail_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeResponse:
        def __init__(self, status: int) -> None:
            self.status = status
            self.headers = {}

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            calls.append((url, kwargs))
            if url == pilot.CATEGORY_URL and "wait" in kwargs:
                return FakeResponse(403)
            return FakeResponse(200)

    item = {
        "listing_id": "101",
        "url": "https://example.test/x-pr101",
        "rank": 1,
    }
    checkpoint_path = tmp_path / "checkpoint.json"
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(pilot, "OUTPUT_PATH", tmp_path / "pilot.json")
    monkeypatch.setattr(pilot, "REPORT_PATH", tmp_path / "report.json")
    monkeypatch.setattr(pilot, "safe_path", lambda path: str(path))
    monkeypatch.setattr(pilot, "category_records", lambda html: [item])
    monkeypatch.setattr(
        pilot,
        "category_is_healthy",
        lambda runtime, found, status, *args: status == 200,
    )
    monkeypatch.setattr(
        pilot,
        "_live_dependencies",
        lambda: (
            FakeSession,
            lambda runtime, expected_listing_id=None: lambda page: None,
            None,
            None,
        ),
    )
    monkeypatch.setattr(
        pilot,
        "fetch_category_direct_response",
        lambda session, url: pilot.fetch_category_response(session, url),
    )

    pilot.run_pilot(options(max_pages=1, max_details=1))

    assert [url for url, _ in calls] == [pilot.CATEGORY_URL, pilot.CATEGORY_URL]
    assert calls[1][1] == {
        "google_search": True,
        "page_action": calls[1][1]["page_action"],
        "wait": 0,
    }
    saved = load_checkpoint(checkpoint_path)
    assert saved.stop_reason == "detail_warmup_failed"
    assert saved.detail_attempts == []
    assert saved.warmup_diagnostic["status"] == "failed"


def test_category_pages_are_closed_between_navigations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_calls: list[str] = []
    fetch_calls: list[str] = []

    class FakeResponse:
        status = 200
        body = _category_fixture().encode("utf-8")
        url = pilot.CATEGORY_URL
        headers = {}

        def css(self, selector: str) -> object:
            class Title:
                def get(self) -> str:
                    return "Mua Ban Can Ho Chung Cu Ha Noi"

            return Title()

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def close_pages(self) -> None:
            close_calls.append("close")

        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            assert "page_action" not in kwargs
            fetch_calls.append(url)
            return FakeResponse()

    checkpoint_path = tmp_path / "checkpoint.json"
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(pilot, "OUTPUT_PATH", tmp_path / "pilot.json")
    monkeypatch.setattr(pilot, "REPORT_PATH", tmp_path / "report.json")
    monkeypatch.setattr(
        pilot, "CATEGORY_VALIDATION_PATH", tmp_path / "category-validation.json"
    )
    monkeypatch.setattr(pilot, "safe_path", lambda path: str(path))
    monkeypatch.setattr(pilot, "category_records", lambda html: _category_found())
    monkeypatch.setattr(pilot, "category_is_healthy", lambda *args: True)
    monkeypatch.setattr(
        pilot,
        "_live_dependencies",
        lambda: (FakeSession, object(), None, None),
    )
    monkeypatch.setattr(
        pilot,
        "fetch_category_direct_response",
        lambda session, url: pilot.fetch_category_response(session, url),
    )
    pilot.run_pilot(options(category_only=True, max_pages=2, max_details=0))
    assert fetch_calls == [pilot.CATEGORY_URL, pilot.category_url(2)]
    assert close_calls == ["close"]


def test_detail_fetch_retains_page_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page_actions: list[object] = []

    class FakeResponse:
        status = 200

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            del url
            if "page_action" in kwargs:
                page_actions.append(kwargs["page_action"])
            return FakeResponse()

    item = {
        "listing_id": "101",
        "url": "https://batdongsan.com.vn/x-pr101",
        "rank": 1,
    }
    checkpoint_path = tmp_path / "checkpoint.json"
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(pilot, "OUTPUT_PATH", tmp_path / "pilot.json")
    monkeypatch.setattr(pilot, "REPORT_PATH", tmp_path / "report.json")
    monkeypatch.setattr(
        pilot, "CATEGORY_VALIDATION_PATH", tmp_path / "category-validation.json"
    )
    monkeypatch.setattr(pilot, "safe_path", lambda path: str(path))
    monkeypatch.setattr(pilot, "category_records", lambda html: [item])
    monkeypatch.setattr(pilot, "category_is_healthy", lambda *args: True)
    monkeypatch.setattr(pilot, "detail_dom_is_primary", lambda *args: False)
    monkeypatch.setattr(
        pilot,
        "_live_dependencies",
        lambda: (FakeSession, lambda *args, **kwargs: object(), None, None),
    )
    monkeypatch.setattr(
        pilot,
        "fetch_category_direct_response",
        lambda session, url: pilot.fetch_category_response(session, url),
    )
    pilot.run_pilot(options(max_pages=1, max_details=1))
    assert len(page_actions) == 2


def test_category_smoke_has_exact_three_attempt_limit_without_network(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    class FakeResponse:
        status = 200
        body = _category_fixture().encode("utf-8")
        url = pilot.CATEGORY_URL
        headers = {}

        def css(self, selector: str) -> object:
            class Title:
                def get(self) -> str:
                    return "Mua Ban Can Ho Chung Cu Ha Noi"

            return Title()

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["retries"] == 1

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def close_pages(self) -> None:
            pass

        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            assert kwargs == {"google_search": True}
            calls.append(url)
            return FakeResponse()

    payload = category_smoke.run_smoke(
        session_factory=FakeSession,
        output_path=tmp_path / "smoke.json",
        delay_seconds=0,
    )
    assert len(calls) == 3
    assert payload["summary"]["attempts"] == 3
    assert payload["summary"]["detail_requests"] == 0
    assert (tmp_path / "smoke.json").exists()


def test_category_smoke_default_output_preserves_legacy_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_path = tmp_path / "batdongsan_category_live_smoke.json"
    legacy_path.write_text("prior", encoding="utf-8")
    monkeypatch.setattr(category_smoke, "OUTPUT_DIR", tmp_path)

    class FakeResponse:
        status = 200
        body = _category_fixture().encode("utf-8")
        url = pilot.CATEGORY_URL
        headers = {}

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["retries"] == 1

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def close_pages(self) -> None:
            pass

        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            assert kwargs == {"google_search": True}
            return FakeResponse()

    payload = category_smoke.run_smoke(
        session_factory=FakeSession,
        delay_seconds=0,
    )
    generated_path = Path(payload["output_path"])
    assert generated_path != legacy_path
    assert generated_path.exists()
    assert legacy_path.read_text(encoding="utf-8") == "prior"


def test_process_tree_uses_validated_windows_taskkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict]] = []

    def fake_run(command: list[str], **kwargs: object) -> None:
        calls.append((command, kwargs))

    monkeypatch.setattr(process_tree.sys, "platform", "win32")
    monkeypatch.setattr(process_tree.subprocess, "run", fake_run)
    process_tree.terminate_process_tree(4242)
    assert calls[0][0] == ["taskkill", "/PID", "4242", "/T", "/F"]
    with pytest.raises(ValueError):
        process_tree.terminate_process_tree(0)


def test_direct_worker_requires_controller_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pilot, "LOCK_PATH", tmp_path / "missing.lock")
    monkeypatch.delenv(pilot.WORKER_TOKEN_ENV, raising=False)
    monkeypatch.delenv(pilot.CONTROLLER_PID_ENV, raising=False)
    with pytest.raises(SystemExit, match="controller-issued token"):
        pilot._validate_worker_invocation()


def test_category_only_fake_run_sends_zero_detail_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_path = tmp_path / "checkpoint.json"
    output_path = tmp_path / "pilot.json"
    report_path = tmp_path / "report.json"
    validation_path = tmp_path / "category-validation.json"
    calls: list[str] = []
    output_path.write_bytes(b"existing-pilot-output")
    report_path.write_bytes(b"existing-pilot-report")

    class FakeResponse:
        status = 200

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            calls.append(url)
            callback = kwargs.get("page_action")
            if callback:
                callback(None)
            return FakeResponse()

    fake_records = [
        {
            "listing_id": str(index),
            "url": f"https://example.test/x-pr{index}",
            "rank": index,
        }
        for index in range(1, 6)
    ]
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(pilot, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(pilot, "REPORT_PATH", report_path)
    monkeypatch.setattr(pilot, "CATEGORY_VALIDATION_PATH", validation_path)
    monkeypatch.setattr(pilot, "safe_path", lambda path: str(path))
    monkeypatch.setattr(pilot, "category_records", lambda html: fake_records)
    monkeypatch.setattr(
        pilot, "category_is_healthy", lambda runtime, found, status, *args: True
    )
    monkeypatch.setattr(
        pilot,
        "_live_dependencies",
        lambda: (FakeSession, lambda runtime: lambda page: None, None, None),
    )
    monkeypatch.setattr(
        pilot,
        "fetch_category_direct_response",
        lambda session, url: pilot.fetch_category_response(session, url),
    )

    pilot.run_pilot(options(category_only=True, max_details=0, max_pages=1))
    assert len(calls) == 1
    assert calls[0] == pilot.CATEGORY_URL
    saved = load_checkpoint(checkpoint_path)
    assert saved.detail_attempted_ids == []
    assert saved.discovered_listing_ids == ["1", "2", "3", "4", "5"]
    assert output_path.read_bytes() == b"existing-pilot-output"
    assert report_path.read_bytes() == b"existing-pilot-report"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    assert validation["run_id"] == saved.run_id
    assert validation["discovered_listing_count"] == 5
    assert validation["detail_requests"] == 0


def test_preflight_writes_unique_artifact_and_ids_only_for_valid_category(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_path = tmp_path / "preflight.json"
    legacy_path.write_text("prior", encoding="utf-8")

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

    response = type(
        "Response",
        (),
        {"status": 200, "headers": {}, "url": pilot.CATEGORY_URL},
    )()
    runtime = {
        "rendered_html": _category_fixture(),
        "document_title": "Mua Ban Can Ho Chung Cu Ha Noi",
        "browser_final_url": pilot.CATEGORY_URL,
        "response_headers": {},
    }
    monkeypatch.setattr(pilot, "PREFLIGHT_PATH", legacy_path)
    monkeypatch.setattr(
        pilot,
        "_live_dependencies",
        lambda: (FakeSession, object(), None, None),
    )
    monkeypatch.setattr(
        pilot,
        "fetch_category_direct_response",
        lambda session, url: (response, runtime),
    )

    assert pilot.run_preflight() is True
    generated = list(tmp_path.glob("preflight_*.json"))
    assert len(generated) == 1
    assert legacy_path.read_text(encoding="utf-8") == "prior"
    saved = json.loads(generated[0].read_text(encoding="utf-8"))
    assert saved["discovered_listing_ids"] == [str(index) for index in range(1, 7)]
    assert saved["diagnostic"]["detail_requests"] == 0


def test_preflight_invalid_category_does_not_persist_listing_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_path = tmp_path / "preflight.json"
    legacy_path.write_text("prior", encoding="utf-8")

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

    response = type(
        "Response",
        (),
        {"status": 200, "headers": {}, "url": pilot.CATEGORY_URL},
    )()
    runtime = {
        "rendered_html": "<html><head><title>partial</title></head></html>",
        "document_title": "partial",
        "browser_final_url": pilot.CATEGORY_URL,
        "response_headers": {},
    }
    monkeypatch.setattr(pilot, "PREFLIGHT_PATH", legacy_path)
    monkeypatch.setattr(
        pilot,
        "_live_dependencies",
        lambda: (FakeSession, object(), None, None),
    )
    monkeypatch.setattr(
        pilot,
        "fetch_category_direct_response",
        lambda session, url: (response, runtime),
    )

    assert pilot.run_preflight() is False
    generated = list(tmp_path.glob("preflight_*.json"))
    assert len(generated) == 1
    saved = json.loads(generated[0].read_text(encoding="utf-8"))
    assert saved["diagnostic"]["category_valid"] is False
    assert saved["discovered_listing_ids"] == []


def test_parser_failure_after_snapshot_keeps_access_success_and_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_path = tmp_path / "checkpoint.json"
    output_path = tmp_path / "pilot.json"
    report_path = tmp_path / "report.json"
    snapshot_path = tmp_path / "101.html"
    calls: list[str] = []

    class FakeResponse:
        status = 200

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def fetch(self, url: str, **kwargs: object) -> FakeResponse:
            calls.append(url)
            callback = kwargs.get("page_action")
            if callback:
                callback(None)
            return FakeResponse()

    class FailingParser:
        def parse(self, body: bytes, *, url: str) -> object:
            del body, url
            raise ValueError("synthetic parser failure")

    item = {
        "listing_id": "101",
        "url": "https://example.test/x-pr101",
        "rank": 1,
    }

    def fake_persist(listing_id: str, body: bytes) -> tuple[Path, bool]:
        assert listing_id == "101"
        snapshot_path.write_bytes(body)
        return snapshot_path, False

    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(pilot, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(pilot, "REPORT_PATH", report_path)
    monkeypatch.setattr(pilot, "safe_path", lambda path: str(path))
    monkeypatch.setattr(pilot, "BatdongsanDetailParser", FailingParser)
    monkeypatch.setattr(pilot, "category_records", lambda html: [item])
    monkeypatch.setattr(
        pilot, "category_is_healthy", lambda runtime, found, status, *args: True
    )
    monkeypatch.setattr(
        pilot, "detail_dom_is_primary", lambda runtime, listing_id: True
    )
    monkeypatch.setattr(
        pilot,
        "_live_dependencies",
        lambda: (
            FakeSession,
            lambda runtime, expected_listing_id=None: lambda page: None,
            lambda html: b"<html>primary</html>",
            fake_persist,
        ),
    )
    monkeypatch.setattr(
        pilot,
        "fetch_category_direct_response",
        lambda session, url: pilot.fetch_category_response(session, url),
    )

    pilot.run_pilot(options(max_pages=1, max_details=1))
    assert calls == [pilot.CATEGORY_URL, pilot.CATEGORY_URL, item["url"]]
    saved = load_checkpoint(checkpoint_path)
    attempt = saved.detail_attempts[0]
    assert attempt["access_success"] is True
    assert attempt["parse_success"] is False
    assert attempt["failure_type"] == "parser_failure"
    assert saved.detail_success_ids == ["101"]
    assert saved.snapshot_ids == ["101"]
    assert saved.parser_failed_ids == ["101"]
    assert saved.detail_failed_ids == []


def test_controller_creates_posix_process_group_for_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakeProcess:
        pid = 1234

    def fake_popen(command: list[str], **kwargs: object) -> FakeProcess:
        captured["command"] = command
        captured.update(kwargs)
        return FakeProcess()

    monkeypatch.setattr(pilot.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(pilot, "monitor_worker", lambda process, opts: 0)
    monkeypatch.setattr(pilot.sys, "platform", "linux")
    lock = pilot.SingleInstanceLock(tmp_path / "pilot.lock")
    lock.acquire()
    try:
        pilot.run_controller(options(), lock)
    finally:
        lock.release()
    assert captured["start_new_session"] is True


def test_category_only_command_has_zero_detail_limit() -> None:
    command = pilot._worker_command(options(category_only=True, max_details=0))
    assert "--category-only" in command
    assert command[command.index("--max-details") + 1] == "0"


def test_second_run_does_not_replace_unfinished_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.json"
    value = checkpoint(current_phase="interrupted")
    write_checkpoint(path, value)
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", path)
    with pytest.raises(CheckpointValidationError, match="use --resume"):
        pilot._prepare_checkpoint(options())


def test_resume_completed_checkpoint_with_pending_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.json"
    value = checkpoint(
        current_phase="completed",
        config={
            "source": "batdongsan",
            "max_pages": 2,
            "max_details": 5,
            "delay": 0.0,
            "category_hard_timeout": 5.0,
            "max_category_retries": pilot.MAX_CATEGORY_RETRIES,
            "category_only": False,
        },
        discovered_listing_ids=["101", "102"],
        discovered_listing_urls=["u101", "u102"],
        detail_attempted_ids=["101"],
        category_observations=[
            {"listing_id": "101", "url": "u101"},
            {"listing_id": "102", "url": "u102"},
        ],
    )
    write_checkpoint(path, value)
    monkeypatch.setattr(pilot, "CHECKPOINT_PATH", path)

    resumed = pilot._prepare_checkpoint(options(resume=True))

    assert resumed.run_id == value.run_id
    assert [
        item["listing_id"] for item in pilot._select_detail_items(resumed, 5)
    ] == ["102"]
