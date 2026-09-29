"""One bundled-browser baseline and one installed-Chrome comparison."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scrapling.fetchers import StealthyFetcher


CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
LISTING_RE = re.compile(r"-pr\d+(?:\.html)?/?$", re.IGNORECASE)


def run(label: str, **fetch_kwargs) -> dict:
    state: dict = {}

    def capture(page) -> None:
        state["browser_type"] = page.context.browser.browser_type.name
        state["browser_version"] = page.context.browser.version
        state["browser_executable"] = page.context.browser.browser_type.executable_path
        state["title"] = page.title()
        state["body_text"] = page.locator("body").inner_text()
        state["listing_anchors"] = sum(
            1
            for anchor in page.locator("a[href]").all()
            if LISTING_RE.search(anchor.get_attribute("href") or "")
        )

    page = StealthyFetcher.fetch(
        CATEGORY_URL,
        headless=False,
        solve_cloudflare=True,
        timeout=60_000,
        google_search=False,
        page_action=capture,
        **fetch_kwargs,
    )
    headers = {str(k).lower(): str(v) for k, v in page.headers.items()}
    body_text = str(state.get("body_text", ""))
    title = str(state.get("title", ""))
    challenge = (
        headers.get("cf-mitigated", "").casefold() == "challenge"
        or "just a moment" in title.casefold()
        or "security verification" in body_text.casefold()
        or "performing security verification" in body_text.casefold()
    )
    return {
        "label": label,
        "configured_executable": fetch_kwargs.get("executable_path"),
        "browser_type": state.get("browser_type"),
        "browser_version": state.get("browser_version"),
        "browser_executable": state.get("browser_executable"),
        "final_url": page.url,
        "title": state.get("title"),
        "http_status": page.status,
        "challenge_present": challenge,
        "cf_mitigated": headers.get("cf-mitigated"),
        "normal_listing_dom_reached": bool(state.get("listing_anchors")) and not challenge,
        "listing_anchors": state.get("listing_anchors", 0),
    }


def main() -> None:
    results = {
        "bundled_browser": run("bundled browser", real_chrome=False),
        "installed_chrome": run("installed Chrome", executable_path=CHROME_PATH),
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
