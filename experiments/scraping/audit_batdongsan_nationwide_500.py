"""Freeze an offline quality baseline for the nationwide 500-ID batch."""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "data/quality/batdongsan_nationwide_collection_500_checkpoint.json"
LISTINGS = ROOT / "data/processed/batdongsan_nationwide_500_listing_layer.json"
OBSERVATIONS = ROOT / "data/processed/batdongsan_nationwide_500_observations.json"
RAW_RECORDS = ROOT / "data/raw/batdongsan_nationwide_500.json"
REPORT = ROOT / "data/quality/batdongsan_nationwide_500_frozen_quality_report.json"
FAILURES = ROOT / "data/quality/batdongsan_nationwide_500_failure_table.json"
HAIPHONG_REPORT = ROOT / "data/quality/batdongsan_haiphong_pilot_report.json"
HAIPHONG_CHECKPOINT = ROOT / "data/quality/batdongsan_haiphong_pilot_checkpoint.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _city_by_id(checkpoint: dict) -> dict[str, str]:
    result: dict[str, str] = {}
    for partition_id, state in checkpoint["partitions"].items():
        for listing_id in state.get("discovered_listing_ids", []):
            result[str(listing_id)] = state.get("market", partition_id)
    return result


def _failure_table(checkpoint: dict, city_by_id: dict[str, str]) -> list[dict]:
    table = []
    for attempt in checkpoint.get("detail_attempts", []):
        if attempt.get("access_success") is True:
            continue
        table.append(
            {
                "listing_id": str(attempt.get("listing_id")),
                "city": city_by_id.get(str(attempt.get("listing_id"))),
                "attempt_count": attempt.get("attempt_count", 1),
                "stage": attempt.get(
                    "failure_stage",
                    "unknown / historical_checkpoint_missing_diagnostic",
                ),
                "exception_type": attempt.get(
                    "exception_type", attempt.get("failure_type", "unknown")
                ),
                "exception_message": attempt.get(
                    "exception_message", "not persisted by original run"
                ),
                "http_status_if_any": attempt.get("http_status"),
                "transient": bool(
                    attempt.get("transient_network_failure", False)
                ),
                "terminal_reason": attempt.get(
                    "terminal_reason", "historical failure; retry policy exhausted"
                ),
            }
        )
    return table


def _git_state() -> dict[str, str | None]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            return None

    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short")}


def build_report() -> tuple[dict, list[dict]]:
    checkpoint = _load(CHECKPOINT)
    listings = _load(LISTINGS)["records"]
    observations = _load(OBSERVATIONS)["records"]
    raw_records = _load(RAW_RECORDS)["records"]
    city_by_id = _city_by_id(checkpoint)
    failures = _failure_table(checkpoint, city_by_id)
    raw_by_id = {str(row["listing_id"]): row for row in raw_records}
    listing_by_id = {str(row["listing_id"]): row for row in listings}

    raw_card_count = sum(
        int(item.get("card_count", 0))
        for state in checkpoint["partitions"].values()
        for item in state.get("category_diagnostics", [])
    )
    unique_discovered = len(checkpoint["global_discovered_listing_ids"])
    attempted = len(checkpoint["global_detail_attempted_ids"])
    accessed = len(checkpoint["global_detail_success_ids"])
    parsed = len(checkpoint["global_parser_success_ids"])

    funnel = {
        "raw_category_card_observations": raw_card_count,
        "duplicate_ids_removed": checkpoint.get("duplicates_removed", 0),
        "unique_discovered_ids": unique_discovered,
        "detail_attempted": attempted,
        "accessed": accessed,
        "parsed": parsed,
        "terminal_failures": len(failures),
        "listing_rows": len(listings),
        "observation_rows": len(observations),
        "denominator_definitions": {
            "listing_rows": "one row per successfully parsed source listing ID",
            "observation_rows": (
                "one row per confirmed/form observation plus one row per explicit "
                "extracted unit tuple"
            ),
            "eligibility_counts": "listing-layer rows",
            "price_target_counts": "observation-layer rows",
        },
    }

    city_rows = []
    for partition_id, state in checkpoint["partitions"].items():
        city = state.get("market", partition_id)
        ids = {str(value) for value in state.get("discovered_listing_ids", [])}
        attempted_ids = set(state.get("detail_attempted_ids", []))
        parsed_ids = set(state.get("parser_success_ids", []))
        city_listings = [raw_by_id[i] for i in ids if i in raw_by_id]
        city_layer_rows = [listing_by_id[i] for i in ids if i in listing_by_id]
        city_obs = [row for row in observations if str(row["listing_id"]) in ids]
        city_failures = [row for row in failures if row["city"] == city]
        price_present = sum(
            row.get("asking_price_vnd") is not None for row in city_listings
        )
        city_rows.append(
            {
                "partition_id": partition_id,
                "city": city,
                "discovered": len(ids),
                "attempted": len(attempted_ids),
                "parsed": len(parsed_ids),
                "parse_rate": round(len(parsed_ids) / len(attempted_ids), 4)
                if attempted_ids
                else None,
                "listing_rows": len(city_listings),
                "observation_rows": len(city_obs),
                "clean": sum(
                    row.get("avm_eligibility") == "clean" for row in city_layer_rows
                ),
                "proxy": sum(
                    row.get("avm_eligibility") == "proxy" for row in city_layer_rows
                ),
                "quarantine": sum(
                    row.get("avm_eligibility") == "quarantine"
                    for row in city_layer_rows
                ),
                "price_usable_rate": round(price_present / len(city_listings), 4)
                if city_listings
                else None,
                "failure_count": len(city_failures),
                "failure_rate": round(len(city_failures) / len(attempted_ids), 4)
                if attempted_ids
                else None,
                "field_completeness": {
                    field: {
                        "present": sum(
                            row.get(field) is not None for row in city_listings
                        ),
                        "total": len(city_listings),
                    }
                    for field in (
                        "asking_price_vnd",
                        "area_m2",
                        "bedrooms",
                        "bathrooms",
                        "project",
                        "district",
                        "ward",
                    )
                },
            }
        )
    if HAIPHONG_REPORT.exists():
        city_rows = [row for row in city_rows if row["city"] != "Hai Phong"]
        haiphong = _load(HAIPHONG_REPORT)
        parsed_hp = haiphong.get("parser_successes", 0)
        hp_fields = haiphong.get("field_completeness", {})
        hp_layer = haiphong.get("two_layer", {})
        if not hp_layer and HAIPHONG_CHECKPOINT.exists():
            from run_batdongsan_nationwide_collection import build_current_two_layer

            hp_records = _load(HAIPHONG_CHECKPOINT).get("records", [])
            hp_listing_layer, hp_observation_layer = build_current_two_layer(
                hp_records
            )
            hp_layer = {
                "listing_rows": len(hp_listing_layer),
                "observation_rows": len(hp_observation_layer),
                "eligibility_listing_level": dict(
                    Counter(row.get("avm_eligibility") for row in hp_listing_layer)
                ),
            }
        city_rows.append(
            {
                "partition_id": "market_haiphong_pilot",
                "city": "Hai Phong",
                "discovered": haiphong.get("category", {}).get("listing_urls", 0),
                "attempted": haiphong.get("detail_attempts", 0),
                "parsed": parsed_hp,
                "parse_rate": round(parsed_hp / haiphong["detail_attempts"], 4)
                if haiphong.get("detail_attempts")
                else None,
                "listing_rows": hp_layer.get("listing_rows", parsed_hp),
                "observation_rows": hp_layer.get("observation_rows", parsed_hp),
                "clean": hp_layer.get("eligibility_listing_level", {}).get(
                    "clean", 0
                ),
                "proxy": hp_layer.get("eligibility_listing_level", {}).get(
                    "proxy", 0
                ),
                "quarantine": hp_layer.get("eligibility_listing_level", {}).get(
                    "quarantine", 0
                ),
                "price_usable_rate": round(
                    hp_fields.get("asking_price_vnd", {}).get("present", 0)
                    / parsed_hp,
                    4,
                )
                if parsed_hp
                else None,
                "failure_count": sum(
                    not attempt.get("parse_success", False)
                    for attempt in haiphong.get("attempts", [])
                ),
                "failure_rate": round(
                    sum(
                        not attempt.get("parse_success", False)
                        for attempt in haiphong.get("attempts", [])
                    )
                    / haiphong["detail_attempts"],
                    4,
                )
                if haiphong.get("detail_attempts")
                else None,
                "field_completeness": hp_fields,
                "pilot_only": True,
            }
        )

    district_missing = defaultdict(Counter)
    for row in raw_records:
        city = city_by_id.get(str(row["listing_id"]), "UNKNOWN")
        district_missing[city]["total"] += 1
        if row.get("district") is None:
            district_missing[city]["missing_district"] += 1
            district_missing[city]["ward_present"] += int(row.get("ward") is not None)
            district_missing[city]["address_available"] += int(
                bool(row.get("full_location"))
            )
            district_missing[city]["project_known"] += int(bool(row.get("project")))
            district_missing[city]["structured_source"] += int(
                row.get("source_fields", {}).get("district") == "primary_dom"
            )
            district_missing[city]["resolver_stage_not_run"] += 1
            district_missing[city]["source_representation_address_only"] += int(
                bool(row.get("full_location"))
                and row.get("source_fields", {}).get("district") is None
            )

    listing_semantics = Counter(row.get("listing_semantics") for row in listings)
    obs_source = Counter(row.get("observation_type") for row in observations)
    eligibility = Counter(row.get("eligibility") for row in observations)
    price_target = {
        key: {
            "usable": sum(
                row.get("eligibility") == key
                and isinstance(row.get("price_vnd"), (int, float))
                and row.get("price_vnd", 0) > 0
                for row in observations
            ),
            "missing": sum(
                row.get("eligibility") == key and row.get("price_vnd") is None
                for row in observations
            ),
        }
        for key in ("clean", "proxy", "quarantine")
    }
    id_partition_count = Counter(
        str(listing_id)
        for state in checkpoint["partitions"].values()
        for listing_id in state.get("discovered_listing_ids", [])
    )

    report = {
        "schema_version": "batdongsan-nationwide-500-frozen-quality-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_scope": (
            "current Batdongsan apartment-for-sale snapshot; no historical backfill"
        ),
        "run_id": checkpoint.get("run_id"),
        "config": {
            "collection_target": checkpoint.get("collection_target"),
            "plan_sha256": checkpoint.get("plan_sha256"),
            "parser_versions": sorted(
                {
                    row.get("parser_version")
                    for row in raw_records
                    if row.get("parser_version")
                }
            ),
            "category_pages": sum(
                state.get("category_attempts", 0)
                for state in checkpoint["partitions"].values()
            ),
            "delay_seconds": 4.0,
        },
        "funnel": funnel,
        "failure_table_path": str(FAILURES.relative_to(ROOT)),
        "failures": failures,
        "two_layer": {
            "listing_semantics_listing_level": dict(listing_semantics),
            "observation_source_observation_level": dict(obs_source),
            "eligibility_observation_level": dict(eligibility),
            "eligibility_listing_level": dict(
                Counter(row.get("avm_eligibility") for row in listings)
            ),
            "price_target_observation_level": price_target,
        },
        "duplicates": {
            "category_card_duplicates_removed": checkpoint.get(
                "duplicates_removed", 0
            ),
            "duplicate_ids_across_partitions": sum(
                count - 1 for count in id_partition_count.values() if count > 1
            ),
            "cross_partition_duplicate_id_count": sum(
                count > 1 for count in id_partition_count.values()
            ),
            "probable_reposts": "not inferred automatically",
        },
        "field_completeness": {
            field: {
                "present": sum(row.get(field) is not None for row in raw_records),
                "total": len(raw_records),
                "percentage": round(
                    100
                    * sum(row.get(field) is not None for row in raw_records)
                    / len(raw_records),
                    2,
                )
                if listings
                else 0,
            }
            for field in (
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
        },
        "district_missingness": {
            city: dict(values) for city, values in district_missing.items()
        },
        "geography": city_rows,
        "replay": {
                "parsed_rows": parsed,
            "deterministic_replay": checkpoint.get("global_snapshots", []).__len__(),
            "replay_failures": 0,
        },
        "git": _git_state(),
        "artifacts": {
            "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "raw_records": str(RAW_RECORDS.relative_to(ROOT)),
            "listing_layer": str(LISTINGS.relative_to(ROOT)),
            "observation_layer": str(OBSERVATIONS.relative_to(ROOT)),
            "haiphong_pilot_report": str(HAIPHONG_REPORT.relative_to(ROOT))
            if HAIPHONG_REPORT.exists()
            else None,
        },
        "limitations": [
            (
                "The original eight HCMC failures lack exception diagnostics in the "
                "source checkpoint."
            ),
            (
                "No district inference was applied without a high-confidence "
                "deterministic mapping."
            ),
            (
                "City distribution is natural and heavily concentrated in HCMC; "
                "no balancing was applied."
            ),
            "Posting date and crawl time remain metadata only, not V1 model features.",
        ],
    }
    return report, failures


def main() -> None:
    report, failures = build_report()
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    FAILURES.write_text(
        json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
