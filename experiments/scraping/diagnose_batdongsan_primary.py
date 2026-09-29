"""Inspect one Batdongsan primary-listing DOM without persisting raw HTML."""

# JavaScript diagnostics below intentionally retain readable browser expressions.
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path

from detail_feasibility_10 import clean
from detail_same_session_probe import (
    CATEGORY_URL,
    SESSION_CONFIG,
    capture_state,
    category_summary,
)
from scrapling.fetchers import StealthySession

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "raw" / "batdongsan_primary_structure.json"


def _sanitize(value):
    if isinstance(value, str):
        return clean(value, 800)
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    return value


def main() -> None:
    category_runtime: dict = {}
    detail_runtime: dict = {}
    structure: dict = {}
    with StealthySession(**SESSION_CONFIG) as session:
        category_response = session.fetch(
            CATEGORY_URL,
            page_action=capture_state(category_runtime),
        )
        category, records = category_summary(category_response, category_runtime)
        if not category["normal_category_dom"] or not records:
            raise RuntimeError("Category warm-up did not reach the listing DOM")
        # The first card has repeatedly timed out at the browser load event.
        # Use the next discovered listing for this one-page structural probe.
        record = records[1]

        def inspect(page) -> None:
            capture_state(
                detail_runtime,
                expected_listing_id=str(record["listing_id"]),
            )(page)
            structure.update(
                page.evaluate(
                    """() => {
                        const compact = (node) => ({
                            tag: node.tagName.toLowerCase(),
                            id: node.id || null,
                            classes: [...node.classList],
                            text: (node.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 500),
                            attributes: Object.fromEntries(
                                [...node.attributes]
                                    .filter(a => a.name.startsWith('data-') || a.name === 'itemprop')
                                    .map(a => [a.name, a.value.slice(0, 200)])
                            ),
                        });
                        const h1 = document.querySelector('h1');
                        const ancestors = [];
                        for (let node = h1; node && ancestors.length < 8; node = node.parentElement) {
                            ancestors.push(compact(node));
                        }
                        const primaryNodes = [...document.querySelectorAll(
                            '[class*="re__pr-"], [data-testid*="listing"], [class*="product-detail"]'
                        )].slice(0, 120).map(compact);
                        const headings = [...document.querySelectorAll('h1,h2,h3,h4')]
                            .map(compact).filter(x => x.text).slice(0, 80);
                        const jsonLd = [...document.querySelectorAll('script[type="application/ld+json"]')]
                            .map(node => {
                                try { return JSON.parse(node.textContent); }
                                catch (_) { return {parse_error: true}; }
                            });
                        return {
                            title: document.title,
                            url: location.href,
                            h1_ancestors: ancestors,
                            primary_nodes: primaryNodes,
                            headings,
                            json_ld: jsonLd,
                        };
                    }""",
                    isolated_context=False,
                )
            )

        response = session.fetch(
            record["url"],
            google_search=False,
            page_action=inspect,
        )
    payload = {
        "listing_id": record["listing_id"],
        "url": record["url"],
        "http_status": response.status,
        "structure": _sanitize(structure),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(OUTPUT), "listing_id": record["listing_id"]}))


if __name__ == "__main__":
    main()
