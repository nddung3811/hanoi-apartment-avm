"""Discover Batdongsan apartment-sale partitions from one navigation page."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_batdongsan_pilot as pilot  # noqa: E402
from batdongsan_nationwide_planner import (  # noqa: E402
    BASE_URL,
    PLAN_PATH,
    build_plan,
    discover_category_urls,
    load_plan,
    write_json_atomic,
)

DISCOVERY_URL = f"{BASE_URL}/ban-can-ho-chung-cu"
DISCOVERY_REPORT = ROOT / "data/quality/batdongsan_partition_discovery.json"


def _merge_plans(existing: dict, discovered: dict) -> dict:
    by_id = {
        str(item["partition_id"]): dict(item)
        for item in existing.get("partitions", [])
    }
    for item in discovered.get("partitions", []):
        by_id.setdefault(str(item["partition_id"]), dict(item))
    merged = dict(discovered)
    merged["partition_strategy"] = (
        "navigation_then_persisted_partition_registry_then_known_url_structure"
    )
    merged["partitions"] = list(by_id.values())
    return merged


def run(discovery_url: str = DISCOVERY_URL) -> dict:
    StealthySession, capture_state, *_ = pilot._live_dependencies()
    started = datetime.now(UTC).isoformat()
    with StealthySession(**pilot.PILOT_SESSION_CONFIG) as session:
        response, runtime = pilot.fetch_category_direct_response(session, discovery_url)
    html = str(runtime.get("rendered_html") or "")
    links = discover_category_urls(html)
    existing = load_plan()
    discovered = build_plan(html)
    plan = _merge_plans(existing, discovered)
    write_json_atomic(PLAN_PATH, plan)
    result = {
        "schema_version": "batdongsan-partition-discovery-v1",
        "discovery_url": discovery_url,
        "started_at_utc": started,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "status": getattr(response, "status", None),
        "final_url": runtime.get("browser_final_url"),
        "document_title": runtime.get("document_title"),
        "dom_length": len(html),
        "classification": runtime.get("category_classification_result"),
        "category_links_found": len(links),
        "partitions_added": [
            item["partition_id"]
            for item in links
            if item["partition_id"] not in {
                p["partition_id"] for p in existing.get("partitions", [])
            }
        ],
        "partition_registry": plan["partitions"],
    }
    write_json_atomic(DISCOVERY_REPORT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DISCOVERY_URL)
    args = parser.parse_args()
    print(json.dumps(run(args.url), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
