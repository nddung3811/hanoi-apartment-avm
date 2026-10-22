"""Offline planner and checkpoint primitives for apartment-sale collection."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "data/quality/batdongsan_nationwide_plan.json"
CHECKPOINT_PATH = ROOT / "data/quality/batdongsan_nationwide_checkpoint.json"
BASE_URL = "https://batdongsan.com.vn"
SALE_CATEGORY_PREFIX = "/ban-can-ho-chung-cu-"
ATOMIC_REPLACE_ATTEMPTS = 5
ATOMIC_REPLACE_DELAY_SECONDS = 0.1
STALE_TEMP_AGE_SECONDS = 3600

# These are URL-structure seeds, not collection quotas. Navigation discovery
# may add other current apartment-sale markets in their natural document order.
KNOWN_MARKETS = (
    ("hanoi", "tp-ha-noi", "Hanoi"),
    ("hcm", "tp-ho-chi-minh", "Ho Chi Minh City"),
    ("danang", "tp-da-nang", "Da Nang"),
    ("haiphong", "tp-hai-phong", "Hai Phong"),
)

# These location pages are separate apartment-sale categories on Batdongsan.
# They are discovery branches of HCM, not additional cities or a claim that
# the old districts remain current administrative units. Keep the source slugs.
HCM_SUBMARKET_SLUGS = (
    "quan-7",
    "quan-2",
    "quan-9",
    "thu-duc",
    "quan-1",
    "quan-3",
    "quan-4",
    "quan-5",
    "quan-6",
    "quan-8",
    "quan-10",
    "quan-11",
    "quan-12",
    "binh-tan",
    "binh-thanh",
    "go-vap",
    "phu-nhuan",
    "tan-binh",
    "tan-phu",
    "binh-chanh",
    "can-gio",
    "cu-chi",
    "hoc-mon",
    "nha-be",
)
HCM_SUBMARKET_SET = set(HCM_SUBMARKET_SLUGS)

# The navigation page exposes a few non-geographic or alias URLs alongside
# the canonical market categories. Keep one partition per geographic market.
PARTITION_ALIASES = {
    "market_ha-noi": "market_hanoi",
    "market_tp-hcm": "market_hcm",
    "market_da-nang": "market_danang",
    "market_hai-phong": "market_haiphong",
}
NON_GEOGRAPHIC_PARTITIONS = {"market_mini"}

_CATEGORY_RE = re.compile(
    r"^/ban-can-ho-chung-cu-(?P<slug>[a-z0-9-]+?)(?:/p\d+)?/?$",
    re.IGNORECASE,
)


def _safe_category_url(value: str) -> str | None:
    parsed = urlparse(urljoin(BASE_URL, value))
    if parsed.netloc not in {"batdongsan.com.vn", "www.batdongsan.com.vn"}:
        return None
    match = _CATEGORY_RE.match(parsed.path)
    if not match or parsed.query or parsed.fragment:
        return None
    return f"{BASE_URL}/ban-can-ho-chung-cu-{match.group('slug').lower()}"


def discover_category_urls(navigation_html: str) -> list[dict[str, str]]:
    """Extract current apartment-sale category URLs without following links."""

    from lxml import html as lxml_html

    if not navigation_html.strip():
        return []
    document = lxml_html.fromstring(navigation_html)
    discovered: list[dict[str, str]] = []
    seen: set[str] = set()
    for link in document.cssselect("a[href]"):
        url = _safe_category_url(str(link.get("href") or ""))
        if not url or url in seen:
            continue
        seen.add(url)
        slug = _CATEGORY_RE.match(urlparse(url).path).group("slug")
        is_hcm_submarket = slug in HCM_SUBMARKET_SET
        partition_id = (
            f"market_hcm_{slug}" if is_hcm_submarket else f"market_{slug}"
        )
        if partition_id in NON_GEOGRAPHIC_PARTITIONS:
            continue
        if partition_id in PARTITION_ALIASES:
            continue
        item = {
            "partition_id": partition_id,
            "market": "Ho Chi Minh City"
            if is_hcm_submarket
            else slug.replace("-", " ").title(),
            "category_url": url,
            "discovery_source": "navigation_html",
        }
        if is_hcm_submarket:
            item["parent_partition_id"] = "market_hcm"
        discovered.append(item)
    return discovered


def build_plan(navigation_html: str = "") -> dict[str, Any]:
    discovered = discover_category_urls(navigation_html)
    by_url = {item["category_url"]: item for item in discovered}
    for partition_id, slug, market in KNOWN_MARKETS:
        url = f"{BASE_URL}{SALE_CATEGORY_PREFIX}{slug}"
        by_url.setdefault(
            url,
            {
                "partition_id": f"market_{partition_id}",
                "market": market,
                "category_url": url,
                "discovery_source": "known_url_structure",
            },
        )
    partitions = list(by_url.values())
    return _canonicalize_plan({
        "schema_version": "batdongsan-nationwide-plan-v1",
        "scope": "current_apartments_for_sale",
        "base_url": BASE_URL,
        "partition_strategy": "navigation_then_known_url_structure",
        "distribution_policy": "natural_partition_distribution_no_artificial_quota",
        "partitions": partitions,
    })


def load_plan() -> dict[str, Any]:
    """Load the persisted partition plan, falling back to the four seeds."""

    if PLAN_PATH.exists():
        payload = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("partitions"):
            return _canonicalize_plan(payload)
    return build_plan()


def _canonicalize_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Remove navigation aliases/non-geographic entries from a saved plan."""

    canonical: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in plan.get("partitions", []):
        item = dict(raw)
        raw_id = str(item.get("partition_id", ""))
        if raw_id in NON_GEOGRAPHIC_PARTITIONS:
            continue
        url = str(item.get("category_url") or "")
        match = _CATEGORY_RE.match(urlparse(url).path)
        slug = match.group("slug") if match else None
        if slug in HCM_SUBMARKET_SET:
            partition_id = f"market_hcm_{slug}"
            item["market"] = "Ho Chi Minh City"
            item["parent_partition_id"] = "market_hcm"
        else:
            partition_id = PARTITION_ALIASES.get(raw_id, raw_id)
        if not partition_id or partition_id in seen:
            continue
        item["partition_id"] = partition_id
        seen.add(partition_id)
        canonical.append(item)
    for slug in HCM_SUBMARKET_SLUGS:
        partition_id = f"market_hcm_{slug}"
        if partition_id in seen:
            continue
        canonical.append(
            {
                "partition_id": partition_id,
                "market": "Ho Chi Minh City",
                "category_url": f"{BASE_URL}{SALE_CATEGORY_PREFIX}{slug}",
                "parent_partition_id": "market_hcm",
                "discovery_source": "verified_hcm_location_category_20260924",
            }
        )
        seen.add(partition_id)
    result = dict(plan)
    result["partitions"] = canonical
    result["hcm_submarket_seed_version"] = "2026-09-24-v1"
    result["partition_strategy"] = "navigation_then_known_markets_and_hcm_submarkets"
    return result


def _empty_partition_state(partition: dict[str, str]) -> dict[str, Any]:
    return {
        "market": partition["market"],
        "category_url": partition["category_url"],
        "status": "PENDING",
        "category_attempts": 0,
        "category_valid": 0,
        "discovered_listing_ids": [],
        "detail_attempted_ids": [],
        "detail_success_ids": [],
        "parser_success_ids": [],
        "detail_attempts": [],
        "challenge_count": 0,
        "timeout_count": 0,
        "other_failure_count": 0,
        "category_diagnostics": [],
        "no_new_page_streak": 0,
    }


def merge_plan_into_checkpoint(
    checkpoint: dict[str, Any], plan: dict[str, Any]
) -> list[str]:
    """Add newly discovered partitions without changing existing progress."""

    added: list[str] = []
    checkpoint.setdefault("partitions", {})
    checkpoint.setdefault("next_page_by_partition", {})
    registry = checkpoint.setdefault("partition_registry", [])
    for partition in plan.get("partitions", []):
        partition_id = str(partition["partition_id"])
        if partition_id not in checkpoint["partitions"]:
            checkpoint["partitions"][partition_id] = _empty_partition_state(
                partition
            )
            checkpoint["next_page_by_partition"][partition_id] = 1
            added.append(partition_id)
        if partition_id not in registry:
            registry.append(partition_id)
    plan_json = json.dumps(plan, ensure_ascii=False, sort_keys=True).encode("utf-8")
    checkpoint["plan_sha256"] = hashlib.sha256(plan_json).hexdigest()
    checkpoint["partition_registry"] = registry
    checkpoint["plan_scope"] = plan.get("scope", checkpoint.get("scope"))
    return added


def new_checkpoint(plan: dict[str, Any]) -> dict[str, Any]:
    plan_json = json.dumps(plan, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {
        "schema_version": "batdongsan-nationwide-checkpoint-v1",
        "run_id": uuid.uuid4().hex,
        "plan_sha256": hashlib.sha256(plan_json).hexdigest(),
        "current_phase": "initialized",
        "partitions": {
            partition["partition_id"]: _empty_partition_state(partition)
            for partition in plan["partitions"]
        },
        "next_page_by_partition": {
            partition["partition_id"]: 1 for partition in plan["partitions"]
        },
        "partition_registry": [
            partition["partition_id"] for partition in plan["partitions"]
        ],
        "global_discovered_listing_ids": [],
        "global_listing_urls": {},
        "global_detail_attempted_ids": [],
        "global_detail_success_ids": [],
        "global_parser_success_ids": [],
        "global_snapshots": [],
        "stop_reason": None,
    }


def merge_discovery(
    checkpoint: dict[str, Any], partition_id: str, records: list[dict[str, str]]
) -> list[dict[str, str]]:
    """Merge one partition's cards while deduping globally by listing_id."""

    partition = checkpoint["partitions"][partition_id]
    global_ids = set(checkpoint["global_discovered_listing_ids"])
    fresh: list[dict[str, str]] = []
    for record in records:
        listing_id = str(record["listing_id"])
        if listing_id not in partition["discovered_listing_ids"]:
            partition["discovered_listing_ids"].append(listing_id)
        if listing_id in global_ids:
            continue
        global_ids.add(listing_id)
        checkpoint["global_discovered_listing_ids"].append(listing_id)
        checkpoint["global_listing_urls"][listing_id] = record["url"]
        fresh.append(record)
    return fresh


def write_json_atomic(
    path: Path, payload: dict[str, Any], *, compact: bool = False
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stale_cutoff = time.time() - STALE_TEMP_AGE_SECONDS
    stale_pattern = f".{path.name}.*.tmp"
    for stale in path.parent.glob(stale_pattern):
        try:
            if stale.stat().st_mtime < stale_cutoff:
                stale.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            # A temp file held by another process must not block this write.
            pass
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=None if compact else 2,
                    separators=(",", ":") if compact else None,
                ).encode("utf-8")
            )
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(ATOMIC_REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt + 1 == ATOMIC_REPLACE_ATTEMPTS:
                    raise
                time.sleep(ATOMIC_REPLACE_DELAY_SECONDS)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    plan = build_plan()
    write_json_atomic(PLAN_PATH, plan)
    write_json_atomic(CHECKPOINT_PATH, new_checkpoint(plan))
    print(json.dumps(plan, ensure_ascii=False, indent=2))
