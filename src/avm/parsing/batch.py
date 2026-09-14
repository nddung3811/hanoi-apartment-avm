"""Build versioned interim datasets and quality reports from replayed snapshots."""

from __future__ import annotations

import csv
import hashlib
import json
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from avm.acquisition.raw_store import RawPayloadStore
from avm.parsing.models import (
    AreaSemantics,
    ComparisonResult,
    ListingSemanticClass,
    ParsedListing,
    PriceSemantics,
)
from avm.parsing.mogi import PARSER_VERSION, parse_mogi_snapshot
from avm.parsing.quality import (
    AREA_ABSOLUTE_TOLERANCE_M2,
    AREA_RELATIVE_TOLERANCE,
)

MAX_BATCH_LISTINGS = 800


@dataclass(frozen=True, slots=True)
class SnapshotInput:
    """Minimum replay metadata required for one semantic parse."""

    snapshot_id: str
    payload_sha256: str
    body_storage_path: str
    source_listing_id: str | None
    url: str
    crawl_timestamp: datetime
    run_id: str | None
    acquisition_mode: str | None


@dataclass(frozen=True, slots=True)
class SemanticBatchResult:
    """Paths and counts produced by one deterministic parser run."""

    batch_id: str
    raw_listings: int
    parsed_listings: int
    parse_errors: int
    parquet_path: Path
    report_path: Path
    audit_sample_path: Path


def build_mogi_semantic_batch(
    *,
    database_path: Path | str,
    raw_store: RawPayloadStore,
    interim_dir: Path | str = Path("data/interim"),
    reports_dir: Path | str = Path("reports"),
    max_listings: int = 200,
    audit_sample_size: int = 75,
    batch_id: str | None = None,
    baseline_report_path: Path | str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> SemanticBatchResult:
    """Replay latest valid snapshots into Parquet, report, and audit CSV."""

    if not 1 <= max_listings <= MAX_BATCH_LISTINGS:
        raise ValueError(f"max_listings must be between 1 and {MAX_BATCH_LISTINGS}")
    if not 1 <= audit_sample_size <= 100:
        raise ValueError("audit_sample_size must be between 1 and 100")
    now = clock or (lambda: datetime.now(UTC))
    created_at = _utc(now())
    active_batch_id = batch_id or (
        created_at.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    )
    candidates = load_valid_snapshot_candidates(database_path)

    parsed: list[ParsedListing] = []
    parse_errors: list[dict[str, str]] = []
    snapshots: list[SnapshotInput] = []
    seen_identities: set[str] = set()
    excluded_fixture_snapshots = 0
    for snapshot in candidates:
        if len(snapshots) >= max_listings:
            break
        identity = snapshot.source_listing_id or snapshot.url
        if identity in seen_identities:
            continue
        try:
            body = raw_store.read(snapshot.body_storage_path)
            if (
                snapshot.acquisition_mode == "offline_fixture"
                or _is_known_fixture_payload(body)
            ):
                excluded_fixture_snapshots += 1
                continue
            seen_identities.add(identity)
            snapshots.append(snapshot)
            parsed.append(
                parse_mogi_snapshot(
                    body,
                    snapshot_id=snapshot.snapshot_id,
                    payload_sha256=snapshot.payload_sha256,
                    source_listing_id=snapshot.source_listing_id,
                    url=snapshot.url,
                    crawl_timestamp=snapshot.crawl_timestamp,
                )
            )
        except (OSError, ValueError) as error:
            seen_identities.add(identity)
            snapshots.append(snapshot)
            parse_errors.append(
                {
                    "snapshot_id": snapshot.snapshot_id,
                    "error_type": type(error).__name__,
                }
            )

    interim = Path(interim_dir)
    reports = Path(reports_dir)
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    parquet_path = interim / f"mogi_semantic_{active_batch_id}.parquet"
    report_path = reports / f"mogi_semantic_{active_batch_id}.json"
    audit_path = reports / f"mogi_manual_audit_{active_batch_id}.csv"
    write_parquet(parsed, parquet_path)
    sample = select_manual_audit_sample(parsed, audit_sample_size)
    write_manual_audit_csv(sample, audit_path)

    metrics = build_semantic_metrics(
        raw_listings=len(snapshots), parsed=parsed, parse_errors=parse_errors
    )
    source_run_ids = sorted(
        {snapshot.run_id for snapshot in snapshots if snapshot.run_id is not None}
    )
    comparison = (
        build_before_after_comparison(
            baseline_report_path=baseline_report_path,
            current_metrics=metrics,
            current_parsed=parsed,
        )
        if baseline_report_path is not None
        else None
    )
    report = {
        "batch_id": active_batch_id,
        "created_at_utc": created_at.isoformat(),
        "source": "mogi",
        "parser_version": PARSER_VERSION,
        "parser_parameters": {
            "area_absolute_tolerance_m2": AREA_ABSOLUTE_TOLERANCE_M2,
            "area_relative_tolerance": AREA_RELATIVE_TOLERANCE,
            "potential_bedroom_phrases": [
                "có thể cải tạo thành",
                "có thể làm thành",
                "có thể chuyển thành",
                "gần",
            ],
        },
        "input_policy": (
            "latest valid non-fixture payload per source listing ID"
        ),
        "excluded_fixture_snapshots": excluded_fixture_snapshots,
        "source_run_ids": source_run_ids,
        "acquisition_runs": load_acquisition_run_manifests(
            database_path, source_run_ids
        ),
        "snapshot_ids": [snapshot.snapshot_id for snapshot in snapshots],
        "metrics": metrics,
        "before_after_comparison": comparison,
        "required_case_checks": build_required_case_checks(parsed),
        "scope_policy": {
            "semantic_input": "title + primary structured attributes + introduction",
            "project_input": "dedicated project region or explicit -prj link",
            "location_input": "listing address + existing Google Maps embed",
            "excluded_from_semantic_input": [
                "similar properties",
                "internal discovery links",
                "project metadata",
                "broker sidebar",
                "advertising",
                "footer",
            ],
        },
        "parse_errors": parse_errors,
        "outputs": {
            "parquet": parquet_path.as_posix(),
            "manual_audit_csv": audit_path.as_posix(),
        },
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return SemanticBatchResult(
        batch_id=active_batch_id,
        raw_listings=len(snapshots),
        parsed_listings=len(parsed),
        parse_errors=len(parse_errors),
        parquet_path=parquet_path,
        report_path=report_path,
        audit_sample_path=audit_path,
    )


def load_valid_snapshot_candidates(
    database_path: Path | str,
) -> tuple[SnapshotInput, ...]:
    """Load valid candidates newest-first so fixture fallbacks remain possible."""

    with duckdb.connect(str(database_path), read_only=True) as connection:
        snapshot_columns = {
            str(row[1])
            for row in connection.execute(
                "PRAGMA table_info('snapshots')"
            ).fetchall()
        }
        run_id_expression = "s.run_id" if "run_id" in snapshot_columns else "NULL"
        table_names = {
            str(row[0]) for row in connection.execute("SHOW TABLES").fetchall()
        }
        has_runs = "acquisition_runs" in table_names and "run_id" in snapshot_columns
        join_clause = (
            "LEFT JOIN acquisition_runs AS r ON r.run_id = s.run_id"
            if has_runs
            else ""
        )
        mode_expression = (
            "json_extract_string(r.configuration_json, '$.acquisition_mode')"
            if has_runs
            else "NULL"
        )
        rows = connection.execute(
            f"""
            SELECT s.snapshot_id, s.payload_sha256, s.body_storage_path,
                   s.source_listing_id_raw, COALESCE(s.final_url, s.request_url),
                   epoch_us(s.fetched_at_utc), {run_id_expression}, {mode_expression}
            FROM snapshots AS s
            {join_clause}
            WHERE s.source = 'mogi'
              AND s.response_classification = 'valid_listing'
              AND s.payload_sha256 IS NOT NULL
              AND s.body_storage_path IS NOT NULL
            ORDER BY s.fetched_at_utc DESC, s.snapshot_id DESC
            """,
        ).fetchall()
    return tuple(
        SnapshotInput(
            snapshot_id=str(row[0]),
            payload_sha256=str(row[1]),
            body_storage_path=str(row[2]),
            source_listing_id=str(row[3]) if row[3] is not None else None,
            url=str(row[4]),
            crawl_timestamp=datetime.fromtimestamp(int(row[5]) / 1_000_000, UTC),
            run_id=str(row[6]) if row[6] is not None else None,
            acquisition_mode=str(row[7]) if row[7] is not None else None,
        )
        for row in rows
    )


def load_acquisition_run_manifests(
    database_path: Path | str, run_ids: list[str]
) -> list[dict[str, object]]:
    """Embed selected acquisition manifests in the semantic batch report."""

    if not run_ids:
        return []
    with duckdb.connect(str(database_path), read_only=True) as connection:
        if "acquisition_runs" not in {
            str(row[0]) for row in connection.execute("SHOW TABLES").fetchall()
        }:
            return []
        placeholders = ", ".join("?" for _ in run_ids)
        rows = connection.execute(
            f"""
            SELECT run_id, epoch_us(started_at_utc), epoch_us(ended_at_utc),
                   status, configuration_json, discovery_urls_json,
                   listings_discovered, details_attempted,
                   classification_counts_json
            FROM acquisition_runs
            WHERE run_id IN ({placeholders})
            ORDER BY started_at_utc, run_id
            """,
            run_ids,
        ).fetchall()
    return [
        {
            "run_id": str(row[0]),
            "started_at_utc": _epoch_us_iso(row[1]),
            "ended_at_utc": _epoch_us_iso(row[2]),
            "status": str(row[3]),
            "configuration": json.loads(row[4]),
            "discovery_urls": json.loads(row[5]),
            "listings_discovered": int(row[6]),
            "details_attempted": int(row[7]),
            "classification_counts": json.loads(row[8]),
        }
        for row in rows
    ]


def _is_known_fixture_payload(body: bytes) -> bool:
    """Prevent sanitized smoke fixtures from contaminating live batch metrics."""

    lowered = body.lower()
    return b"sanitized apartment listing fixture" in lowered


def build_semantic_metrics(
    *,
    raw_listings: int,
    parsed: list[ParsedListing],
    parse_errors: list[dict[str, str]],
) -> dict[str, object]:
    """Aggregate parser coverage and semantic quality signals."""

    total = len(parsed)
    class_counts = Counter(
        item.listing_classification.predicted_class.value for item in parsed
    )
    price_audits = Counter(item.price_text_audit.value for item in parsed)
    area_audits = Counter(item.area_text_audit.value for item in parsed)
    bedroom_audits = Counter(item.bedroom_text_audit.value for item in parsed)
    bathroom_audits = Counter(item.bathroom_text_audit.value for item in parsed)
    failures = Counter(reason for item in parsed for reason in item.failure_reasons)
    usable = sum(is_preliminarily_usable(item) for item in parsed)
    return {
        "raw_listings": raw_listings,
        "parsed_listings": total,
        "parse_success_rate": _rate(total, raw_listings),
        "parse_error_count": len(parse_errors),
        "exact_price_rate": _rate(
            sum(item.price.semantics is PriceSemantics.EXACT_TOTAL for item in parsed),
            total,
        ),
        "exact_area_rate": _rate(
            sum(item.area.semantics is AreaSemantics.EXACT for item in parsed), total
        ),
        "bedroom_coverage": _rate(
            sum(item.bedrooms is not None for item in parsed), total
        ),
        "bathroom_coverage": _rate(
            sum(item.bathrooms is not None for item in parsed), total
        ),
        "project_coverage": _rate(
            sum(item.project_name_raw is not None for item in parsed), total
        ),
        "coordinate_coverage": _rate(
            sum(item.coordinate_valid for item in parsed), total
        ),
        "gross_area_coverage": _rate(
            sum(item.area.gross_m2 is not None for item in parsed), total
        ),
        "net_area_coverage": _rate(
            sum(item.area.net_m2 is not None for item in parsed), total
        ),
        "out_of_scope_candidate_count": sum(
            item.out_of_scope_candidate for item in parsed
        ),
        "out_of_scope_candidate_rate": _rate(
            sum(item.out_of_scope_candidate for item in parsed), total
        ),
        "semantic_class_counts": _enum_counts(class_counts, ListingSemanticClass),
        "semantic_class_rates": _enum_rates(class_counts, ListingSemanticClass, total),
        "price_text_audit_counts": _enum_counts(price_audits, ComparisonResult),
        "price_text_audit_rates": _enum_rates(price_audits, ComparisonResult, total),
        "area_text_audit_counts": _enum_counts(area_audits, ComparisonResult),
        "area_text_audit_rates": _enum_rates(area_audits, ComparisonResult, total),
        "bedroom_text_audit_counts": _enum_counts(bedroom_audits, ComparisonResult),
        "bedroom_text_audit_rates": _enum_rates(
            bedroom_audits, ComparisonResult, total
        ),
        "bathroom_text_audit_counts": _enum_counts(
            bathroom_audits, ComparisonResult
        ),
        "bathroom_text_audit_rates": _enum_rates(
            bathroom_audits, ComparisonResult, total
        ),
        "top_failure_reasons": [
            {"reason": reason, "count": count}
            for reason, count in failures.most_common(10)
        ],
        "preliminarily_usable_rows": usable,
        "preliminarily_usable_rate": _rate(usable, total),
        "usable_definition": (
            "SINGLE_UNIT + EXACT_TOTAL + EXACT area + no structured/text "
            "CONFLICT or MULTIPLE_VALUES + broad plausibility checks"
        ),
    }


def is_preliminarily_usable(item: ParsedListing) -> bool:
    """Apply a transparent pre-entity-resolution semantic quality filter."""

    return (
        item.listing_classification.predicted_class
        is ListingSemanticClass.SINGLE_UNIT
        and item.price.semantics is PriceSemantics.EXACT_TOTAL
        and item.area.semantics is AreaSemantics.EXACT
        and item.price_text_audit
        not in {ComparisonResult.CONFLICT, ComparisonResult.MULTIPLE_VALUES}
        and item.area_text_audit
        not in {ComparisonResult.CONFLICT, ComparisonResult.MULTIPLE_VALUES}
        and "implausible_exact_total_price" not in item.failure_reasons
        and "implausible_exact_area" not in item.failure_reasons
    )


def select_manual_audit_sample(
    parsed: list[ParsedListing], sample_size: int
) -> tuple[ParsedListing, ...]:
    """Choose hard cases first, then a deterministic spread of normal rows."""

    def priority(item: ParsedListing) -> tuple[int, str]:
        hard = (
            item.listing_classification.predicted_class
            is not ListingSemanticClass.SINGLE_UNIT
            or item.price.semantics
            in {
                PriceSemantics.AMBIGUOUS,
                PriceSemantics.FROM_PRICE,
                PriceSemantics.PRICE_RANGE,
                PriceSemantics.NEGOTIABLE,
            }
            or item.price_text_audit
            in {ComparisonResult.CONFLICT, ComparisonResult.MULTIPLE_VALUES}
            or item.area_text_audit
            in {ComparisonResult.CONFLICT, ComparisonResult.MULTIPLE_VALUES}
            or item.project_raw is None
        )
        stable_key = hashlib.sha256(
            (item.source_listing_id or item.snapshot_id).encode()
        ).hexdigest()
        return (0 if hard else 1, stable_key)

    return tuple(sorted(parsed, key=priority)[:sample_size])


def write_parquet(parsed: list[ParsedListing], path: Path) -> None:
    """Write flattened semantic records directly with DuckDB."""

    columns = _parquet_columns()
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE parsed ("
            + ", ".join(f"{name} {kind}" for name, kind in columns)
            + ")"
        )
        if parsed:
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO parsed VALUES ({placeholders})",
                [_parquet_row(item) for item in parsed],
            )
        connection.execute(
            "COPY parsed TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(path.resolve())]
        )


def write_manual_audit_csv(parsed: tuple[ParsedListing, ...], path: Path) -> None:
    """Write a review table with intentionally blank manual-label columns."""

    fieldnames = (
        "source_listing_id",
        "url",
        "title_raw",
        "price_raw",
        "area_raw",
        "bedrooms_raw",
        "potential_bedrooms",
        "bathrooms_raw",
        "project_name_raw",
        "project_id_raw",
        "project_source",
        "latitude",
        "longitude",
        "predicted_listing_type",
        "classification_reasons",
        "price_text_audit",
        "area_text_audit",
        "manual_listing_type",
        "manual_price_valid",
        "manual_area_valid",
        "manual_notes",
    )
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for item in parsed:
            writer.writerow(
                {
                    "source_listing_id": item.source_listing_id,
                    "url": item.url,
                    "title_raw": item.title_raw,
                    "price_raw": item.price_raw,
                    "area_raw": item.area_raw,
                    "bedrooms_raw": item.bedrooms_raw,
                    "potential_bedrooms": item.potential_bedrooms,
                    "bathrooms_raw": item.bathrooms_raw,
                    "project_name_raw": item.project_name_raw,
                    "project_id_raw": item.project_id_raw,
                    "project_source": item.project_source,
                    "latitude": item.latitude,
                    "longitude": item.longitude,
                    "predicted_listing_type": (
                        item.listing_classification.predicted_class.value
                    ),
                    "classification_reasons": "|".join(
                        item.listing_classification.reason_flags
                    ),
                    "price_text_audit": item.price_text_audit.value,
                    "area_text_audit": item.area_text_audit.value,
                    "manual_listing_type": "",
                    "manual_price_valid": "",
                    "manual_area_valid": "",
                    "manual_notes": "",
                }
            )


def _parquet_columns() -> tuple[tuple[str, str], ...]:
    return (
        ("snapshot_id", "VARCHAR"),
        ("payload_sha256", "VARCHAR"),
        ("parser_version", "VARCHAR"),
        ("source", "VARCHAR"),
        ("source_listing_id", "VARCHAR"),
        ("url", "VARCHAR"),
        ("crawl_timestamp", "TIMESTAMPTZ"),
        ("published_at_raw", "VARCHAR"),
        ("title_raw", "VARCHAR"),
        ("description_raw", "VARCHAR"),
        ("main_listing_text_raw", "VARCHAR"),
        ("price_raw", "VARCHAR"),
        ("area_raw", "VARCHAR"),
        ("bedrooms_raw", "VARCHAR"),
        ("bathrooms_raw", "VARCHAR"),
        ("project_raw", "VARCHAR"),
        ("project_name_raw", "VARCHAR"),
        ("project_url", "VARCHAR"),
        ("project_id_raw", "VARCHAR"),
        ("project_source", "VARCHAR"),
        ("developer_raw", "VARCHAR"),
        ("project_location_raw", "VARCHAR"),
        ("project_year_raw", "VARCHAR"),
        ("project_attributes_json", "VARCHAR"),
        ("location_raw", "VARCHAR"),
        ("latitude", "DOUBLE"),
        ("longitude", "DOUBLE"),
        ("coordinate_source", "VARCHAR"),
        ("coordinate_valid", "BOOLEAN"),
        ("coordinate_hanoi_plausible", "BOOLEAN"),
        ("raw_attributes_json", "VARCHAR"),
        ("price_value_vnd", "BIGINT"),
        ("price_semantics", "VARCHAR"),
        ("price_range_min_vnd", "BIGINT"),
        ("price_range_max_vnd", "BIGINT"),
        ("area_m2", "DOUBLE"),
        ("area_primary_m2", "DOUBLE"),
        ("area_gross_m2", "DOUBLE"),
        ("area_net_m2", "DOUBLE"),
        ("area_semantics", "VARCHAR"),
        ("area_basis", "VARCHAR"),
        ("area_range_min_m2", "DOUBLE"),
        ("area_range_max_m2", "DOUBLE"),
        ("bedrooms", "INTEGER"),
        ("potential_bedrooms", "INTEGER"),
        ("bathrooms", "INTEGER"),
        ("predicted_listing_type", "VARCHAR"),
        ("classification_confidence", "DOUBLE"),
        ("classification_reasons_json", "VARCHAR"),
        ("out_of_scope_candidate", "BOOLEAN"),
        ("out_of_scope_reasons_json", "VARCHAR"),
        ("price_text_audit", "VARCHAR"),
        ("area_text_audit", "VARCHAR"),
        ("bedroom_text_audit", "VARCHAR"),
        ("bathroom_text_audit", "VARCHAR"),
        ("price_mentions_raw_json", "VARCHAR"),
        ("area_mentions_raw_json", "VARCHAR"),
        ("bedroom_mentions_json", "VARCHAR"),
        ("bathroom_mentions_json", "VARCHAR"),
        ("price_compatibility_reasons_json", "VARCHAR"),
        ("failure_reasons_json", "VARCHAR"),
        ("preliminarily_usable", "BOOLEAN"),
    )


def _parquet_row(item: ParsedListing) -> tuple[object, ...]:
    return (
        item.snapshot_id,
        item.payload_sha256,
        item.parser_version,
        item.source,
        item.source_listing_id,
        item.url,
        item.crawl_timestamp,
        item.published_at_raw,
        item.title_raw,
        item.description_raw,
        item.main_listing_text_raw,
        item.price_raw,
        item.area_raw,
        item.bedrooms_raw,
        item.bathrooms_raw,
        item.project_raw,
        item.project_name_raw,
        item.project_url,
        item.project_id_raw,
        item.project_source,
        item.developer_raw,
        item.project_location_raw,
        item.project_year_raw,
        json.dumps(dict(item.project_attributes), ensure_ascii=False, sort_keys=True),
        item.location_raw,
        item.latitude,
        item.longitude,
        item.coordinate_source,
        item.coordinate_valid,
        item.coordinate_hanoi_plausible,
        json.dumps(dict(item.raw_attributes), ensure_ascii=False, sort_keys=True),
        item.price.value_vnd,
        item.price.semantics.value,
        item.price.range_min_vnd,
        item.price.range_max_vnd,
        item.area.value_m2,
        item.area.value_m2,
        item.area.gross_m2,
        item.area.net_m2,
        item.area.semantics.value,
        item.area.basis.value,
        item.area.range_min_m2,
        item.area.range_max_m2,
        item.bedrooms,
        item.potential_bedrooms,
        item.bathrooms,
        item.listing_classification.predicted_class.value,
        item.listing_classification.confidence,
        json.dumps(item.listing_classification.reason_flags, ensure_ascii=False),
        item.out_of_scope_candidate,
        json.dumps(item.out_of_scope_reasons, ensure_ascii=False),
        item.price_text_audit.value,
        item.area_text_audit.value,
        item.bedroom_text_audit.value,
        item.bathroom_text_audit.value,
        json.dumps(item.price_mentions_raw, ensure_ascii=False),
        json.dumps(item.area_mentions_raw, ensure_ascii=False),
        json.dumps(item.bedroom_mentions, ensure_ascii=False),
        json.dumps(item.bathroom_mentions, ensure_ascii=False),
        json.dumps(item.price_compatibility_reasons, ensure_ascii=False),
        json.dumps(item.failure_reasons, ensure_ascii=False),
        is_preliminarily_usable(item),
    )


def build_before_after_comparison(
    *,
    baseline_report_path: Path | str,
    current_metrics: dict[str, object],
    current_parsed: list[ParsedListing],
) -> dict[str, object]:
    """Compare one prior parser artifact with the current replay of the same IDs."""

    baseline_path = Path(baseline_report_path)
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_metrics = baseline_report["metrics"]
    metric_paths = (
        ("SINGLE_UNIT", "semantic_class_counts", "SINGLE_UNIT"),
        ("MULTI_UNIT", "semantic_class_counts", "MULTI_UNIT"),
        ("PROJECT_AD", "semantic_class_counts", "PROJECT_AD"),
        ("UNCERTAIN", "semantic_class_counts", "UNCERTAIN"),
        ("price_MATCH", "price_text_audit_counts", "MATCH"),
        ("price_CONFLICT", "price_text_audit_counts", "CONFLICT"),
        ("price_MULTIPLE_VALUES", "price_text_audit_counts", "MULTIPLE_VALUES"),
        ("area_MATCH", "area_text_audit_counts", "MATCH"),
        ("area_CONFLICT", "area_text_audit_counts", "CONFLICT"),
        ("area_MULTIPLE_VALUES", "area_text_audit_counts", "MULTIPLE_VALUES"),
    )
    comparison_rows: list[dict[str, object]] = []
    for name, group, key in metric_paths:
        before = int(baseline_metrics[group][key])
        after = int(current_metrics[group][key])  # type: ignore[index]
        comparison_rows.append(
            {"metric": name, "before": before, "after": after, "delta": after - before}
        )
    for name in ("project_coverage", "coordinate_coverage"):
        before = float(baseline_metrics.get(name, 0.0))
        after = float(current_metrics.get(name, 0.0))
        comparison_rows.append(
            {"metric": name, "before": before, "after": after, "delta": after - before}
        )

    baseline_parquet = Path(baseline_report["outputs"]["parquet"])
    with duckdb.connect() as connection:
        before_rows = connection.execute(
            """
            SELECT source_listing_id, predicted_listing_type
            FROM read_parquet(?)
            """,
            [str(baseline_parquet)],
        ).fetchall()
    before_classes = {str(row[0]): str(row[1]) for row in before_rows}
    after_classes = {
        str(item.source_listing_id): item.listing_classification.predicted_class.value
        for item in current_parsed
        if item.source_listing_id is not None
    }
    changed = [
        {
            "source_listing_id": listing_id,
            "before": before_classes[listing_id],
            "after": after_classes[listing_id],
        }
        for listing_id in sorted(before_classes.keys() & after_classes.keys())
        if before_classes[listing_id] != after_classes[listing_id]
    ]
    return {
        "baseline_report": baseline_path.as_posix(),
        "baseline_parser_version": baseline_report.get("parser_version"),
        "current_parser_version": PARSER_VERSION,
        "metrics": comparison_rows,
        "classification_changes": changed,
    }


def build_required_case_checks(
    parsed: list[ParsedListing],
) -> dict[str, dict[str, object]]:
    """Record non-text regression facts for the two known live edge cases."""

    checks: dict[str, dict[str, object]] = {}
    for item in parsed:
        if item.source_listing_id not in {"22752812", "22751513"}:
            continue
        checks[item.source_listing_id] = {
            "predicted_listing_type": (
                item.listing_classification.predicted_class.value
            ),
            "price_text_audit": item.price_text_audit.value,
            "area_text_audit": item.area_text_audit.value,
            "area_primary_m2": item.area.value_m2,
            "area_gross_m2": item.area.gross_m2,
            "area_net_m2": item.area.net_m2,
            "area_basis": item.area.basis.value,
            "project_name_raw": item.project_name_raw,
            "project_id_raw": item.project_id_raw,
            "project_source": item.project_source,
            "coordinate_valid": item.coordinate_valid,
            "coordinate_hanoi_plausible": item.coordinate_hanoi_plausible,
        }
    return checks


def _enum_counts(counts: Counter[str], enum_type: object) -> dict[str, int]:
    return {item.value: counts[item.value] for item in enum_type}  # type: ignore[union-attr]


def _enum_rates(
    counts: Counter[str], enum_type: object, total: int
) -> dict[str, float]:
    return {
        item.value: _rate(counts[item.value], total)  # type: ignore[union-attr]
        for item in enum_type  # type: ignore[union-attr]
    }


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _epoch_us_iso(value: int | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value / 1_000_000, UTC).isoformat()
