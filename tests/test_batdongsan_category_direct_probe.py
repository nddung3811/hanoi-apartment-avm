import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "scraping"))

import run_batdongsan_category_direct_probe as probe  # noqa: E402


def _html(title: str = "Mua Bán Căn Hộ, Chung Cư Hà Nội") -> str:
    links = "".join(
        f'<div class="js__card js__card-listing">'
        f'<a href="/can-ho-{index}-pr{index}">listing</a></div>'
        for index in range(1, 7)
    )
    return (
        f"<html><head><title>{title}</title></head>"
        f"<body>{links}{'x' * 10000}</body></html>"
    )


class FakeNavigationResponse:
    headers = {"cf-mitigated": "challenge", "set-cookie": "secret=omit"}

    def __init__(self, status: int, frame: object) -> None:
        self.status = status
        self.url = probe.CATEGORY_URL
        self.request = FakeRequest(frame)


class FakeRequest:
    resource_type = "document"

    def __init__(self, frame: object) -> None:
        self.frame = frame

    def is_navigation_request(self) -> bool:
        return True


class FakeLocator:
    def __init__(self, error: Exception | None = None) -> None:
        self.first = self
        self.error = error

    def wait_for(self, **kwargs: object) -> None:
        assert kwargs == {"state": "attached", "timeout": 10_000}
        if self.error:
            raise self.error


class FakePage:
    def __init__(
        self,
        html: str,
        *,
        title: str = "Mua Bán Căn Hộ, Chung Cư Hà Nội",
        goto_error: Exception | None = None,
        selector_error: Exception | None = None,
        navigation_status: int = 200,
        document_statuses: tuple[int, ...] = (),
    ) -> None:
        self.html = html
        self.page_title = title
        self.goto_error = goto_error
        self.selector_error = selector_error
        self.navigation_status = navigation_status
        self.document_statuses = document_statuses
        self.url = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
        self.main_frame = self
        self.closed = False
        self.goto_kwargs: dict[str, object] = {}
        self.response_handler = None

    def on(self, event: str, handler: object) -> None:
        assert event == "response"
        self.response_handler = handler

    def goto(self, url: str, **kwargs: object) -> FakeNavigationResponse:
        self.goto_kwargs = {"url": url, **kwargs}
        if self.goto_error:
            raise self.goto_error
        response = FakeNavigationResponse(self.navigation_status, self.main_frame)
        if self.response_handler:
            self.response_handler(response)
            for status in self.document_statuses:
                self.response_handler(FakeNavigationResponse(status, self.main_frame))
        return response

    def locator(self, selector: str) -> FakeLocator:
        assert selector == probe.CATEGORY_SELECTOR
        return FakeLocator(self.selector_error)

    def content(self) -> str:
        return self.html

    def title(self) -> str:
        return self.page_title

    def close(self) -> None:
        self.closed = True


class FakeContext:
    def __init__(self, page: FakePage) -> None:
        self.page = page

    def new_page(self) -> FakePage:
        return self.page


class FakeSession:
    def __init__(self, page: FakePage, **kwargs: object) -> None:
        self.context = FakeContext(page)
        self.kwargs = kwargs

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: object) -> None:
        del args


def session_factory_for(page: FakePage):
    return lambda **kwargs: FakeSession(page, **kwargs)


def test_direct_probe_uses_domcontentloaded_google_referer_and_no_details(
    tmp_path: Path,
) -> None:
    page = FakePage(_html())
    payload = probe.run_probe(
        session_factory=session_factory_for(page),
        output_path=tmp_path / "probe.json",
        delay_seconds=0,
    )
    assert payload["summary"]["valid_attempts"] == probe.MAX_ATTEMPTS
    assert payload["summary"]["detail_requests"] == 0
    assert page.goto_kwargs == {
        "url": probe.CATEGORY_URL,
        "referer": "https://www.google.com/",
        "wait_until": "domcontentloaded",
        "timeout": 60_000,
    }
    assert payload["attempts"][0]["classifier_result"] == (
        "VALID_WITH_CHALLENGE_METADATA"
    )
    assert payload["attempts"][0]["dom_length"] > 10_000
    assert payload["attempts"][0]["navigation_status"] == 200
    assert payload["attempts"][0]["navigation_challenge_metadata"] is True
    assert payload["attempts"][0]["final_main_document_status"] == 200
    assert "set-cookie" not in json.dumps(payload)


def test_direct_probe_records_intermediate_403_and_final_200(tmp_path: Path) -> None:
    page = FakePage(_html(), navigation_status=403, document_statuses=(200,))
    payload = probe.run_probe(
        session_factory=session_factory_for(page),
        output_path=tmp_path / "response-chain.json",
        delay_seconds=0,
    )
    first = payload["attempts"][0]
    assert first["goto_status"] == 403
    assert first["final_main_document_status"] == 200
    assert [item["status"] for item in first["main_document_responses"]] == [403, 200]
    assert first["classifier_result"] == "VALID_WITH_HTTP_WARNING"
    assert payload["summary"]["detail_requests"] == 0


def test_direct_probe_stops_on_blocked_page(tmp_path: Path) -> None:
    page = FakePage(_html("Just a moment..."), title="Just a moment...")
    payload = probe.run_probe(
        session_factory=session_factory_for(page),
        output_path=tmp_path / "blocked.json",
        delay_seconds=0,
    )
    assert len(payload["attempts"]) == 1
    assert payload["attempts"][0]["classifier_result"] == "BLOCKED"
    assert payload["summary"]["detail_requests"] == 0


def test_direct_probe_classifies_incomplete_dom_without_details(tmp_path: Path) -> None:
    page = FakePage(
        "<html><head><title>Hanoi apartments</title></head><body>partial</body></html>",
        selector_error=TimeoutError("selector timeout"),
    )
    payload = probe.run_probe(
        session_factory=session_factory_for(page),
        output_path=tmp_path / "incomplete.json",
        delay_seconds=0,
    )
    assert all(item["classifier_result"] == "INVALID" for item in payload["attempts"])
    assert payload["summary"]["detail_requests"] == 0


@pytest.mark.parametrize(
    "error", [TimeoutError("navigation timeout"), RuntimeError("empty")]
)
def test_direct_probe_bounds_failed_attempts_and_saves_artifact(
    tmp_path: Path, error: Exception
) -> None:
    page = FakePage(_html(), goto_error=error)
    output = tmp_path / "failed.json"
    payload = probe.run_probe(
        session_factory=session_factory_for(page),
        output_path=output,
        delay_seconds=0,
    )
    assert len(payload["attempts"]) == probe.MAX_ATTEMPTS
    assert payload["summary"]["detail_requests"] == 0
    assert output.exists()
