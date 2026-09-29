"""Bounded live revalidation of the corrected Batdongsan detail parser."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString
from lxml import html as lxml_html
from scrapling.fetchers import StealthySession

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detail_feasibility_10 import (  # noqa: E402
    CATEGORY_URL,
    LISTING_URL_RE,
    clean,
    safe_url,
)
from detail_same_session_probe import (  # noqa: E402
    LOCAL_CHALLENGE_MARKERS,
    SESSION_CONFIG,
    capture_state,
)

from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402

HTML_DIR = ROOT / "data" / "raw" / "detail_html"
OUTPUT_PATH = ROOT / "data" / "raw" / "detail_parser_revalidation.json"
MAX_DETAIL_ATTEMPTS = 15
TARGET_SUCCESSES = 12
DELAY_SECONDS = 4

_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){8,11}(?!\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_CONTACT_RE = re.compile(
    r"(?i)\b(?:liên\s*hệ|hotline|zalo|lh)\b\s*:?.{0,120}"
)
_COORDINATE_PATTERNS = (
    re.compile(
        r'["\'](?:lat|latitude)["\']\s*[:=]\s*'
        r"(-?\d{1,3}(?:\.\d+)?)"
        r".{0,180}?"
        r'["\'](?:lng|lon|longitude)["\']\s*[:=]\s*'
        r"(-?\d{1,3}(?:\.\d+)?)",
        re.I | re.S,
    ),
    re.compile(
        r"[?&]q=(-?\d{1,3}(?:\.\d+)?),"
        r"(-?\d{1,3}(?:\.\d+)?)",
        re.I,
    ),
)


def category_records(runtime: dict) -> list[dict]:
    html_text = runtime.get("rendered_html", "")
    document = lxml_html.fromstring(html_text) if html_text.strip() else None
    records: list[dict] = []
    seen: set[str] = set()
    if document is None:
        return records
    for rank, link in enumerate(document.cssselect("a[href]"), 1):
        url = safe_url(link.get("href"))
        if url and not url.startswith("http"):
            url = safe_url(f"https://batdongsan.com.vn{url}")
        match = LISTING_URL_RE.search(url or "")
        if not match or not url or url in seen:
            continue
        seen.add(url)
        records.append(
            {
                "listing_id": match.group("id"),
                "url": url,
                "category_rank": rank,
            }
        )
    return records


def challenge_detected(runtime: dict) -> bool:
    title = str(runtime.get("document_title") or "")
    html = str(runtime.get("rendered_html") or "")
    folded = f"{title} {html}".casefold()
    return any(marker in folded for marker in LOCAL_CHALLENGE_MARKERS)


def _redact_contact_text(value: str) -> str:
    value = _EMAIL_RE.sub("[CONTACT REDACTED]", value)
    value = _PHONE_RE.sub("[CONTACT REDACTED]", value)
    return _CONTACT_RE.sub("[CONTACT REDACTED]", value)


def replayable_primary_html(rendered_html: str) -> bytes:
    """Build a PII-redacted snapshot containing no recommendation/sidebar DOM."""

    source = BeautifulSoup(rendered_html, "html.parser")
    container = source.select_one(".re__pr-container")
    if container is None:
        raise ValueError("primary listing container not found before persistence")
    primary = BeautifulSoup(str(container), "html.parser")
    for node in primary.select(
        "script, style, [class*='contact'], [class*='phone'], "
        "[class*='broker'], [class*='seller'], [class*='agent']"
    ):
        node.decompose()
    for node in primary.find_all(True):
        for attribute in tuple(node.attrs):
            lowered = attribute.lower()
            value = node.attrs.get(attribute)
            if (
                lowered in {"raw", "onclick"}
                or "phone" in lowered
                or "contact" in lowered
                or lowered.startswith("data-marked-product-info")
                or (
                    lowered == "href"
                    and isinstance(value, str)
                    and value.lower().startswith(("tel:", "mailto:"))
                )
            ):
                del node.attrs[attribute]
    for text_node in tuple(primary.find_all(string=True)):
        if not isinstance(text_node, NavigableString):
            continue
        sanitized = _redact_contact_text(str(text_node))
        if sanitized != str(text_node):
            text_node.replace_with(sanitized)

    metadata: list[str] = []
    for node in source.select('script[type="application/ld+json"]'):
        try:
            value = json.loads(node.get_text(strip=True))
        except (TypeError, json.JSONDecodeError):
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not isinstance(item, dict) or item.get("@type") != "RealEstateListing":
                continue
            safe_item = {
                "@context": item.get("@context"),
                "@type": "RealEstateListing",
                "@name": clean(
                    _redact_contact_text(
                        str(item.get("@name") or item.get("name") or "")
                    )
                ),
                "@datePublished": item.get("@datePublished")
                or item.get("datePublished"),
                "@dateModified": item.get("@dateModified")
                or item.get("dateModified"),
            }
            metadata.append(
                '<script type="application/ld+json">'
                + json.dumps(safe_item, ensure_ascii=False)
                + "</script>"
            )
    coordinates = _coordinate_pairs(rendered_html)
    if coordinates:
        metadata.append(
            '<script type="application/json" data-avm-coordinate-evidence>'
            + json.dumps(
                [
                    {"latitude": latitude, "longitude": longitude}
                    for latitude, longitude in coordinates
                ]
            )
            + "</script>"
        )
    html = (
        "<!doctype html><html lang=\"vi\"><head>"
        + "".join(metadata)
        + "</head><body>"
        + str(primary)
        + "</body></html>"
    )
    return html.encode("utf-8")


def _coordinate_pairs(html: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for pattern in _COORDINATE_PATTERNS:
        for match in pattern.finditer(html):
            pair = (float(match.group(1)), float(match.group(2)))
            if (
                -90 <= pair[0] <= 90
                and -180 <= pair[1] <= 180
                and pair not in pairs
            ):
                pairs.append(pair)
    return pairs


def persist_immutable(listing_id: str, body: bytes) -> tuple[Path, bool]:
    """Write once; reuse identical bytes or use a hash suffix for a new version."""

    HTML_DIR.mkdir(parents=True, exist_ok=True)
    target = HTML_DIR / f"{listing_id}.html"
    if target.exists():
        if target.read_bytes() == body:
            return target, True
        digest = hashlib.sha256(body).hexdigest()[:12]
        target = HTML_DIR / f"{listing_id}-{digest}.html"
        if target.exists():
            if target.read_bytes() != body:
                raise RuntimeError("hash-addressed HTML collision")
            return target, True
    with target.open("xb") as handle:
        handle.write(body)
    return target, False


def completeness(records: list[dict]) -> dict[str, int]:
    fields = (
        "title",
        "asking_price_vnd",
        "area_m2",
        "bedrooms",
        "bathrooms",
        "project",
        "district",
        "ward",
        "floor",
        "building_tower",
        "legal_status",
        "furniture",
        "house_orientation",
        "balcony_orientation",
        "description",
        "posting_date",
        "latitude",
        "longitude",
    )
    return {
        field: sum(record.get(field) is not None for record in records)
        for field in fields
    }


def offline_main() -> None:
    """Reparse persisted primary HTML without opening a browser session."""

    payload = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    parser = BatdongsanDetailParser()
    records: list[dict] = []
    replay_failures: list[dict] = []
    for attempt in payload.get("attempts", []):
        relative_path = attempt.get("html_path")
        if not relative_path:
            continue
        path = ROOT / relative_path
        try:
            first = asdict(parser.parse(path.read_bytes(), url=attempt["url"]))
            second = asdict(parser.parse(path.read_bytes(), url=attempt["url"]))
            if first != second:
                raise RuntimeError("non-deterministic offline parse")
        except Exception as error:
            replay_failures.append(
                {
                    "html_path": relative_path,
                    "error_type": type(error).__name__,
                    "error": clean(str(error), 300),
                }
            )
            attempt["outcome"] = "OFFLINE_REPLAY_FAILURE"
        else:
            records.append(first)
            attempt.update(
                {
                    "outcome": "PARSED",
                    "parser_warnings": list(first["parser_warnings"]),
                    "multi_unit_listing": first["multi_unit_listing"],
                    "source_fields": first["source_fields"],
                }
            )
    warning_counts = Counter(
        warning for record in records for warning in record["parser_warnings"]
    )
    multi_counts = Counter(
        "uncertain" if record["multi_unit_listing"] is None
        else str(record["multi_unit_listing"]).lower()
        for record in records
    )
    payload.update(
        {
            "offline_revalidated_at_utc": datetime.now(UTC).isoformat(),
            "successfully_parsed": len(records),
            "fatal_failures": len(replay_failures),
            "offline_replay_successes": len(records),
            "offline_replay_failures": replay_failures,
            "field_completeness": completeness(records),
            "warning_counts": dict(warning_counts),
            "warning_occurrences": sum(warning_counts.values()),
            "records_with_warnings": sum(
                bool(record["parser_warnings"]) for record in records
            ),
            "multi_unit_counts": dict(multi_counts),
            "records": records,
        }
    )
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "mode": "offline",
                "successfully_parsed": len(records),
                "fatal_failures": len(replay_failures),
                "output": str(OUTPUT_PATH),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    logging.getLogger("scrapling").setLevel(logging.CRITICAL)
    parser = BatdongsanDetailParser()
    category_runtime: dict = {}
    attempts: list[dict] = []
    records: list[dict] = []
    replay_inputs: list[tuple[Path, str, dict]] = []
    started = datetime.now(UTC)
    stop_reason = "max_detail_attempts"

    with StealthySession(**SESSION_CONFIG) as session:
        category_response = session.fetch(
            CATEGORY_URL,
            page_action=capture_state(category_runtime),
        )
        discovered = category_records(category_runtime)
        category_challenge = challenge_detected(category_runtime)
        if category_response.status >= 400 or category_challenge or not discovered:
            stop_reason = "category_not_ready"
        else:
            for index, item in enumerate(discovered[1 : MAX_DETAIL_ATTEMPTS + 1]):
                if index:
                    time.sleep(DELAY_SECONDS)
                runtime: dict = {}
                attempt = {
                    "listing_id": item["listing_id"],
                    "url": item["url"],
                    "category_rank": item["category_rank"],
                }
                try:
                    response = session.fetch(
                        item["url"],
                        google_search=False,
                        page_action=capture_state(
                            runtime, expected_listing_id=item["listing_id"]
                        ),
                    )
                    challenged = challenge_detected(runtime)
                    attempt.update(
                        {
                            "http_status": response.status,
                            "challenge_detected": challenged,
                            "dom_length": len(
                                runtime.get("rendered_html", "").encode("utf-8")
                            ),
                        }
                    )
                    if response.status in {403, 429} or challenged:
                        attempt["outcome"] = "BLOCK_OR_CHALLENGE"
                        attempts.append(attempt)
                        stop_reason = "block_or_challenge"
                        break

                    saved_body = replayable_primary_html(
                        runtime.get("rendered_html", "")
                    )
                    saved_path, reused = persist_immutable(
                        item["listing_id"], saved_body
                    )
                    attempt.update(
                        {
                            "html_path": str(saved_path.relative_to(ROOT)),
                            "html_sha256": hashlib.sha256(saved_body).hexdigest(),
                            "html_reused": reused,
                        }
                    )
                    record = parser.parse(saved_path.read_bytes(), url=item["url"])
                    parsed = asdict(record)
                    records.append(parsed)
                    replay_inputs.append((saved_path, item["url"], parsed))
                    attempt.update(
                        {
                            "outcome": "PARSED",
                            "parser_warnings": list(record.parser_warnings),
                            "multi_unit_listing": record.multi_unit_listing,
                            "source_fields": record.source_fields,
                        }
                    )
                except Exception as error:  # browser/parser failures are evidence
                    attempt.update(
                        {
                            "outcome": "FAILURE",
                            "challenge_detected": False,
                            "error_type": type(error).__name__,
                            "error": clean(str(error), 300),
                        }
                    )
                attempts.append(attempt)
                if len(records) >= TARGET_SUCCESSES:
                    stop_reason = "target_successes_reached"
                    break

    replayed = 0
    replay_failures: list[dict] = []
    for path, url, expected in replay_inputs:
        try:
            actual = asdict(parser.parse(path.read_bytes(), url=url))
        except Exception as error:
            replay_failures.append(
                {
                    "html_path": str(path.relative_to(ROOT)),
                    "error_type": type(error).__name__,
                    "error": clean(str(error), 300),
                }
            )
        else:
            if actual == expected:
                replayed += 1
            else:
                replay_failures.append(
                    {
                        "html_path": str(path.relative_to(ROOT)),
                        "error_type": "NonDeterministicParse",
                    }
                )

    warning_counts = Counter(
        warning for record in records for warning in record["parser_warnings"]
    )
    multi_counts = Counter(
        "uncertain" if record["multi_unit_listing"] is None
        else str(record["multi_unit_listing"]).lower()
        for record in records
    )
    payload = {
        "experiment": "batdongsan_detail_parser_revalidation",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "method": "StealthySession warm-up and same-context sequential details",
        "configuration": SESSION_CONFIG,
        "delay_seconds": DELAY_SECONDS,
        "max_detail_attempts": MAX_DETAIL_ATTEMPTS,
        "target_successes": TARGET_SUCCESSES,
        "category_status": getattr(category_response, "status", None),
        "category_challenge": category_challenge,
        "category_urls_discovered": len(discovered),
        "category_runtime": {
            "title": clean(str(category_runtime.get("document_title") or "")),
            "dom_length": len(
                str(category_runtime.get("rendered_html") or "").encode("utf-8")
            ),
            "timing_samples": category_runtime.get("timing_samples", []),
        },
        "detail_attempts": len(attempts),
        "successfully_parsed": len(records),
        "fatal_failures": sum(item.get("outcome") == "FAILURE" for item in attempts),
        "challenged_or_blocked": sum(
            item.get("outcome") == "BLOCK_OR_CHALLENGE" for item in attempts
        ),
        "stop_reason": stop_reason,
        "persisted_html_files": len({str(path) for path, _, _ in replay_inputs}),
        "offline_replay_successes": replayed,
        "offline_replay_failures": replay_failures,
        "field_completeness": completeness(records),
        "warning_counts": dict(warning_counts),
        "warning_occurrences": sum(warning_counts.values()),
        "records_with_warnings": sum(
            bool(record["parser_warnings"]) for record in records
        ),
        "multi_unit_counts": dict(multi_counts),
        "attempts": attempts,
        "records": records,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "detail_attempts": len(attempts),
                "successfully_parsed": len(records),
                "fatal_failures": payload["fatal_failures"],
                "persisted_html_files": payload["persisted_html_files"],
                "offline_replay_successes": replayed,
                "stop_reason": stop_reason,
                "output": str(OUTPUT_PATH),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    if "--offline" in sys.argv:
        offline_main()
    else:
        main()
