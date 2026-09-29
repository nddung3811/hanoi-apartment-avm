"""Small bounded Hai Phong category/detail pilot using the validated flow."""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_batdongsan_pilot as pilot  # noqa: E402
from batdongsan_nationwide_planner import write_json_atomic  # noqa: E402
from run_batdongsan_nationwide_collection import (  # noqa: E402
    build_current_two_layer,
)

from avm.acquisition.single_instance import SingleInstanceLock  # noqa: E402
from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402

CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-hai-phong"
CHECKPOINT = ROOT / "data/quality/batdongsan_haiphong_pilot_checkpoint.json"
REPORT = ROOT / "data/quality/batdongsan_haiphong_pilot_report.json"
MAX_DETAILS = 3
DELAY_SECONDS = 4.0
LOCK = ROOT / "data/metadata/batdongsan_haiphong_pilot.lock"


def main() -> None:
    started = datetime.now(UTC).isoformat()
    state = {
        "schema_version": "batdongsan-haiphong-pilot-v1",
        "market": "Hai Phong",
        "category_url": CATEGORY_URL,
        "started_at_utc": started,
        "category": {},
        "candidates": [],
        "attempts": [],
        "records": [],
        "snapshots": [],
        "stop_reason": None,
    }
    StealthySession, capture_state, replayable_primary_html, persist_immutable = (
        pilot._live_dependencies()
    )
    parser = BatdongsanDetailParser()
    with StealthySession(**pilot.PILOT_SESSION_CONFIG) as session:
        pilot.close_category_pages(session)
        response, runtime = pilot.fetch_category_direct_response(session, CATEGORY_URL)
        found = pilot.category_records(str(runtime.get("rendered_html") or ""))
        headers = pilot._selected_response_headers(response)
        healthy = pilot.category_is_healthy(
            runtime, found, getattr(response, "status", None), headers
        )
        classification = runtime.get("category_classification_result")
        state["category"] = {
            "http_status": getattr(response, "status", None),
            "classification": classification,
            "healthy": healthy,
            "card_count": len(found),
            "listing_urls": len(found),
            "visible_challenge": bool(
                (runtime.get("category_classification") or {}).get(
                    "visible_blocking_challenge"
                )
            ),
        }
        if not healthy:
            state["stop_reason"] = "category_invalid_or_blocked"
        else:
            state["candidates"] = found[:MAX_DETAILS]
            for index, item in enumerate(state["candidates"]):
                if index:
                    time.sleep(DELAY_SECONDS)
                listing_id = str(item["listing_id"])
                attempt = {
                    "listing_id": listing_id,
                    "url": item["url"],
                    "retry_count": 0,
                }
                runtime_detail: dict = {}
                try:
                    detail_response = session.fetch(
                        item["url"],
                        google_search=False,
                        page_action=capture_state(
                            runtime_detail, expected_listing_id=listing_id
                        ),
                    )
                    html = str(runtime_detail.get("rendered_html") or "")
                    challenge = pilot.is_challenge(runtime_detail)
                    genuine = pilot.detail_dom_is_primary(runtime_detail, listing_id)
                    attempt.update(
                        {
                            "http_status": getattr(detail_response, "status", None),
                            "challenge": challenge,
                            "genuine_dom": genuine,
                        }
                    )
                    if (
                        challenge
                        or not genuine
                        or getattr(detail_response, "status", 0) >= 400
                    ):
                        attempt["failure_type"] = "blocked_or_invalid_detail"
                    else:
                        body = replayable_primary_html(html)
                        path, _ = persist_immutable(listing_id, body)
                        parsed = parser.parse(body, url=item["url"])
                        record = pilot.record_payload(parsed)
                        record.update(
                            {
                                "listing_id": listing_id,
                                "url": item["url"],
                                "_snapshot_path": str(path.relative_to(ROOT)),
                                "market": "Hai Phong",
                            }
                        )
                        state["records"].append(record)
                        state["snapshots"].append(str(path.relative_to(ROOT)))
                        attempt.update(
                            {"access_success": True, "parse_success": True}
                        )
                except Exception as error:
                    attempt.update(
                        {
                            "access_success": False,
                            "parse_success": False,
                            "failure_type": type(error).__name__,
                            "exception_message": str(error)[:1000],
                        }
                    )
                state["attempts"].append(attempt)
                write_json_atomic(CHECKPOINT, state)
            state["stop_reason"] = "max_details"
    state["finished_at_utc"] = datetime.now(UTC).isoformat()
    state["replay_success"] = len(state["records"])
    listing_layer, observation_layer = build_current_two_layer(state["records"])
    report = {
        "schema_version": "batdongsan-haiphong-pilot-report-v1",
        "market": "Hai Phong",
        "category": state["category"],
        "category_requests": 1,
        "detail_attempts": len(state["attempts"]),
        "detail_access_successes": sum(
            a.get("access_success") is True for a in state["attempts"]
        ),
        "parser_successes": len(state["records"]),
        "snapshots": len(state["snapshots"]),
        "attempts": state["attempts"],
        "field_completeness": {
            field: {
                "present": sum(row.get(field) is not None for row in state["records"]),
                "total": len(state["records"]),
            }
            for field in (
                "asking_price_vnd",
                "area_m2",
                "bedrooms",
                "bathrooms",
                "project",
                "district",
                "ward",
                "posting_date",
                "latitude",
                "longitude",
            )
        },
        "two_layer": {
            "listing_rows": len(listing_layer),
            "observation_rows": len(observation_layer),
            "eligibility_listing_level": {
                value: sum(
                    row.get("avm_eligibility") == value for row in listing_layer
                )
                for value in ("clean", "proxy", "quarantine")
            },
            "observation_source": {
                value: sum(
                    row.get("observation_type") == value
                    for row in observation_layer
                )
                for value in (
                    "confirmed_unit",
                    "extracted_unit",
                    "listing_form_proxy",
                    "uncertain_form_proxy",
                )
            },
        },
        "stop_reason": state["stop_reason"],
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
    }
    write_json_atomic(CHECKPOINT, state)
    write_json_atomic(REPORT, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with SingleInstanceLock(LOCK):
        main()
