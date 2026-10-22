from types import SimpleNamespace

from avm.acquisition.project_browser import (
    capture_rendered_state,
    classify_category_warmup,
    fetch_category_direct,
    project_id_from_url,
    rendered_response,
)


def _category_html() -> str:
    links = "".join(
        f"<a href='https://batdongsan.com.vn/x-pr{i}'>Listing {i}</a>"
        for i in range(1, 6)
    )
    return (
        "<html><head><title>Bán căn hộ chung cư Hà Nội</title></head>"
        f"<body><main><p>Danh sách căn hộ đang bán tại Hà Nội.</p>"
        f"{links}</main></body></html>"
    )


def test_category_warmup_accepts_403_with_usable_dom() -> None:
    result = classify_category_warmup(
        _category_html(),
        status=403,
        final_url="https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi",
        headers={"cf-mitigated": "challenge"},
    )
    assert result["classification"] == "VALID_WITH_HTTP_WARNING"
    assert result["listing_url_count"] == 5


def test_category_warmup_blocks_visible_challenge() -> None:
    result = classify_category_warmup(
        "<html><title>Just a moment...</title><body></body></html>",
        status=403,
        final_url="https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi",
    )
    assert result["classification"] == "BLOCKED"
    assert result["challenge_markers"] == ["just a moment"]


def test_category_warmup_ignores_hidden_challenge_text() -> None:
    result = classify_category_warmup(
        _category_html().replace(
            "</main>", "<div hidden>Just a moment...</div></main>"
        ),
        status=200,
        final_url="https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi",
    )
    assert result["classification"] == "VALID"
    assert result["challenge_markers"] == []


def test_rendered_response_uses_page_action_dom() -> None:
    raw = SimpleNamespace(
        status=200,
        url="https://batdongsan.com.vn/du-an/demo-pj101",
        headers={"content-type": "text/html"},
        history=[],
        body=b"network-body",
    )
    wrapped = rendered_response(
        raw,
        {
            "rendered_html": "<html><h1>Rendered</h1></html>",
            "browser_final_url": raw.url,
        },
    )
    assert wrapped.body == b"<html><h1>Rendered</h1></html>"
    assert wrapped.status == 200


def test_project_id_from_url_requires_project_suffix() -> None:
    assert project_id_from_url(
        "https://batdongsan.com.vn/du-an/demo-pj101"
    ) == "101"


def test_direct_category_capture_keeps_403_and_final_rendered_dom() -> None:
    class Page:
        url = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"

        def __init__(self) -> None:
            self.closed = False
            self.goto_args = None

        def on(self, *_args) -> None:
            return None

        def goto(self, url, **kwargs):
            self.goto_args = (url, kwargs)
            return SimpleNamespace(status=403, headers={"cf-mitigated": "challenge"})

        def locator(self, _selector):
            return SimpleNamespace(first=SimpleNamespace(wait_for=lambda **_: None))

        def content(self):
            return _category_html()

        def title(self):
            return "Bán căn hộ chung cư Hà Nội"

        def close(self):
            self.closed = True

    page = Page()
    session = SimpleNamespace(context=SimpleNamespace(new_page=lambda: page))
    response, runtime = fetch_category_direct(session, page.url)
    assert response.status == 403
    assert runtime["rendered_html"] == _category_html()
    assert page.goto_args[1]["wait_until"] == "domcontentloaded"
    assert page.closed is True


def test_direct_category_waits_for_late_listing_links_without_renavigating() -> None:
    class Page:
        url = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"

        def __init__(self) -> None:
            self.navigations = 0
            self.waits = 0
            self.closed = False

        def on(self, *_args) -> None:
            pass

        def goto(self, *_args, **_kwargs):
            self.navigations += 1
            return SimpleNamespace(status=403, headers={"cf-mitigated": "challenge"})

        def locator(self, _selector):
            def timeout(**_kwargs):
                raise TimeoutError

            return SimpleNamespace(first=SimpleNamespace(wait_for=timeout))

        def content(self):
            if self.waits < 2:
                return "<html><title>Loading</title><body>Loading</body></html>"
            return _category_html()

        def wait_for_timeout(self, duration):
            assert duration == 2_000
            self.waits += 1

        def title(self):
            return "Category"

        def close(self):
            self.closed = True

    page = Page()
    session = SimpleNamespace(context=SimpleNamespace(new_page=lambda: page))
    response, runtime = fetch_category_direct(session, page.url)
    result = classify_category_warmup(
        runtime["rendered_html"], status=response.status, final_url=page.url
    )
    assert result["classification"] == "VALID_WITH_HTTP_WARNING"
    assert runtime["selector_error"] == "TimeoutError"
    assert runtime["content_poll_count"] == 3
    assert (page.navigations, page.waits, page.closed) == (1, 2, True)


def test_direct_category_stops_waiting_at_challenge() -> None:
    class Page:
        url = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"

        def on(self, *_args) -> None:
            pass

        def goto(self, *_args, **_kwargs):
            return SimpleNamespace(status=403, headers={})

        def locator(self, _selector):
            return SimpleNamespace(first=SimpleNamespace(wait_for=lambda **_: None))

        def content(self):
            return (
                "<html><title>Just a moment...</title>"
                "<body>Checking your browser</body></html>"
            )

        def wait_for_timeout(self, _duration):
            raise AssertionError("Must not wait after a visible challenge")

        def title(self):
            return "Just a moment..."

        def close(self):
            pass

    page = Page()
    session = SimpleNamespace(context=SimpleNamespace(new_page=lambda: page))
    response, runtime = fetch_category_direct(session, page.url)
    result = classify_category_warmup(
        runtime["rendered_html"], status=response.status, final_url=page.url
    )
    assert result["classification"] == "BLOCKED"
    assert runtime["content_poll_count"] == 1


def test_direct_category_incomplete_dom_has_bounded_wait() -> None:
    class Page:
        url = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"

        def __init__(self) -> None:
            self.reads = 0
            self.waits = 0

        def on(self, *_args) -> None:
            pass

        def goto(self, *_args, **_kwargs):
            return SimpleNamespace(status=403, headers={})

        def locator(self, _selector):
            return SimpleNamespace(first=SimpleNamespace(wait_for=lambda **_: None))

        def content(self):
            self.reads += 1
            return "<html><title>Loading</title><body>Loading</body></html>"

        def wait_for_timeout(self, duration):
            assert duration == 2_000
            self.waits += 1

        def title(self):
            return "Loading"

        def close(self):
            pass

    page = Page()
    session = SimpleNamespace(context=SimpleNamespace(new_page=lambda: page))
    response, runtime = fetch_category_direct(session, page.url)
    result = classify_category_warmup(
        runtime["rendered_html"], status=response.status, final_url=page.url
    )
    assert result["classification"] == "BLOCKED"
    assert runtime["content_poll_count"] == page.reads == 11
    assert page.waits == 10


def test_project_capture_waits_for_metadata_after_initial_shell() -> None:
    class Page:
        url = "https://batdongsan.com.vn/du-an/demo-pj2250"

        def __init__(self) -> None:
            self.reads = 0
            self.waits = 0

        def content(self):
            self.reads += 1
            if self.waits < 2:
                return (
                    "<html><body><h1>Demo</h1>"
                    "<a href='/du-an/demo-pj2250'>x</a></body></html>"
                )
            return (
                "<html><body><h1>Demo</h1>"
                "<a href='/du-an/demo-pj2250'>x</a>"
                "<div class='re__project-main-content'>Địa chỉ: Hà Nội</div>"
                "</body></html>"
            )

        def title(self):
            return "Demo"

        def wait_for_timeout(self, duration):
            assert duration == 2_000
            self.waits += 1

    page = Page()
    runtime = {}
    capture_rendered_state(runtime, expected_id="2250")(page)
    assert page.waits == 2
    assert "re__project-main-content" in runtime["rendered_html"]
