"""One-pass target-free Phase 2E cohort cache for A/B adjudication."""

from __future__ import annotations

import hashlib
import json
import mmap
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from avm.diagnostics.phase2d_data import (
    _ws,
    canonical_ids_sha256,
    sha256_file,
)
from avm.diagnostics.phase2d_stages import (
    CONSUMPTION_CONTRACT_PATH,
    FIELD_ALIASES,
    SEAL_INPUTS_PATH,
    STAGE_INPUTS,
    TARGET_KEYS,
    TASK25_SOURCE,
    _read_json_object,
    iter_target_safe_records,
)

SCHEMA_VERSION = "phase2e-target-free-cohort.v1"
ROOT_REL = Path(__file__).resolve().parents[3]
OUT_REL = Path("reports/avm/phase2e_data_adjudication/run_20261011/shared")
COHORT_COUNTS = {"train": 4072, "validation": 949, "test": 1242}
FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)
ALIASES = {name: {name} for name in FIELDS}
ALIASES["listing_floor"].update({"listing_floor_claim"})
ALIASES["listing_furniture"].update({"listing_furnishing_claim"})
ALIASES["listing_legal_status_claim"].update(
    {"listing_legal_claim", "listing_legal_status"}
)
ALIASES["listing_house_orientation"].update({"listing_entrance_orientation"})
ALIASES["listing_building_tower"].update({"project_building_tower_key"})
for alias, canonical in FIELD_ALIASES.items():
    if canonical in ALIASES:
        ALIASES[canonical].add(alias)

_META_EXACT = {
    "observation_id",
    "source_listing_id",
    "property_cluster_id",
    "partition",
    "city",
    "district",
    "project_id",
    "source",
    "source_site",
    "source_name",
    "source_id",
    "source_record_id",
    "source_event_id",
    "dataset_version",
    "schema_version",
}
_META_MARKERS = (
    "timestamp",
    "_at",
    "created",
    "updated",
    "observed",
    "crawl",
    "capture",
    "ingest",
    "revision",
    "version",
    "source",
    "listing_id",
)
_SKIP_PAYLOAD_KEYS = {
    "raw_html",
    "html",
    "dom",
    "response_body",
    "snapshot_text",
}
_QUEUE_FIELDS = {
    "observation_id",
    "source_listing_id",
    "partition",
    "city",
    "district",
    "project_id",
    "property_cluster_id",
    "area_m2_recorded",
    "bedrooms",
    "bathrooms",
    "review_flags",
    "review_reasons",
    "flags",
    "queue_reasons",
    "queue_id",
    "review_group",
}


def _compact(value: Any, *, depth: int = 0) -> Any:
    """Copy pinned evidence while excluding target and raw HTML payloads."""
    if depth > 10:
        return {"truncated": True, "reason": "max_depth"}
    if isinstance(value, dict):
        return {
            str(key): _compact(item, depth=depth + 1)
            for key, item in value.items()
            if str(key).casefold() not in TARGET_KEYS
            and str(key).casefold() not in _SKIP_PAYLOAD_KEYS
        }
    if isinstance(value, list):
        return [_compact(item, depth=depth + 1) for item in value]
    return value


def _walk_metadata(value: Any, path: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            lower = str(key).casefold()
            child_path = (*path, str(key))
            if lower in _META_EXACT or any(marker in lower for marker in _META_MARKERS):
                found.append({"path": ".".join(child_path), "value": _compact(child)})
            if isinstance(child, (dict, list)):
                found.extend(_walk_metadata(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            if isinstance(child, (dict, list)):
                found.extend(_walk_metadata(child, (*path, str(index))))
    return found


def _field_traces(record: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    traces: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def visit(value: Any, path: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).casefold() in TARGET_KEYS:
                    continue
                canonical = next(
                    (
                        field
                        for field, aliases in ALIASES.items()
                        if str(key) in aliases
                    ),
                    None,
                )
                child_path = (*path, str(key))
                if canonical is not None:
                    traces[canonical].append(
                        {"path": ".".join(child_path), "evidence": _compact(child)}
                    )
                if isinstance(child, (dict, list)):
                    visit(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                if isinstance(child, (dict, list)):
                    visit(child, (*path, str(index)))

    visit(record, ())
    return {field: traces.get(field, []) for field in FIELDS}


def _row_id(record: dict[str, Any]) -> str | None:
    value = record.get("observation_id")
    return str(value).strip() if value not in (None, "") else None


def _partition(record: dict[str, Any]) -> str | None:
    value = record.get("partition")
    return str(value).strip().casefold() if value not in (None, "") else None


def _iter_safe_document(path: Path) -> tuple[Any, dict[str, int]]:
    """Read a small JSON document with the same recursive target-skip parser."""
    skipped: Counter[str] = Counter()
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        start = _ws(data, 0)
        if data[start] != ord("{"):
            raise ValueError("Expected a JSON object document")
        result, end = _read_json_object(data, start, skipped)
        if _ws(data, end) != len(data):
            raise ValueError("Trailing bytes after JSON document")
    return result, dict(sorted(skipped.items()))


def _queue_selector_map(
    queue_path: Path, cohort_ids: set[str]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    document, skipped = _iter_safe_document(queue_path)
    candidate_rows: list[dict[str, Any]] = []
    for key in ("rows", "records", "items", "queue"):
        value = document.get(key) if isinstance(document, dict) else None
        if isinstance(value, list):
            candidate_rows = [item for item in value if isinstance(item, dict)]
            break
    if not candidate_rows and isinstance(document, dict):
        for value in document.values():
            if (
                isinstance(value, list)
                and value
                and all(isinstance(x, dict) for x in value)
            ):
                candidate_rows = value
                break
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        obs_id = _row_id(row)
        if obs_id in cohort_ids:
            by_id[obs_id].append(
                {
                    key: _compact(value)
                    for key, value in row.items()
                    if key in _QUEUE_FIELDS
                }
            )
    return by_id, {
        "path": str(queue_path.relative_to(ROOT_REL)),
        "sha256": sha256_file(queue_path),
        "rows_in_source": len(candidate_rows),
        "cohort_observation_ids_with_queue_entry": len(by_id),
        "cohort_entries": sum(map(len, by_id.values())),
        "target_keys_skipped_without_decode": skipped,
        "target_values_in_cache": False,
    }


def _preflight(repo_root: Path) -> tuple[dict[str, dict[str, str]], Path, Path, Path]:
    anchor_path = repo_root / "configs/anchors/corrected_t00_20261010.toml"
    anchor = tomllib.loads(anchor_path.read_text(encoding="utf-8"))
    dataset = anchor["dataset"]
    pin_specs = {
        "structured_source_candidate": STAGE_INPUTS["structured_source_candidate"],
        "parsed_F1_candidate": STAGE_INPUTS["parsed_F1_candidate"],
        "approved_F1": STAGE_INPUTS["approved_F1"],
        "corrected_TASK24": (dataset["path"], dataset["sha256"]),
        "strict_GEO_overlay": (
            dataset["strict_geo_path"],
            dataset["strict_geo_sha256"],
        ),
        "TASK25_adapter": TASK25_SOURCE,
    }
    seal_path = repo_root / SEAL_INPUTS_PATH
    contract_path = repo_root / CONSUMPTION_CONTRACT_PATH
    pin_specs["phase0_seal_inputs"] = (
        SEAL_INPUTS_PATH,
        sha256_file(seal_path),
    )
    pin_specs["feature_consumption_contract"] = (
        CONSUMPTION_CONTRACT_PATH,
        sha256_file(contract_path),
    )
    paths: dict[str, dict[str, str]] = {}
    for name, (relative, expected) in pin_specs.items():
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Pinned input missing: {name}: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Pinned input hash mismatch: {name}")
        paths[name] = {
            "path": str(path.relative_to(repo_root)),
            "sha256": actual,
        }
    queue_path = (
        repo_root
        / "reports/avm/phase2d_data_eda/run_20261011/quality/record_review_queue.json"
    )
    if not queue_path.is_file():
        raise FileNotFoundError("Phase 2D quality queue missing")
    paths["quality_queue"] = {
        "path": str(queue_path.relative_to(repo_root)),
        "sha256": sha256_file(queue_path),
    }
    return (
        paths,
        repo_root / dataset["path"],
        repo_root / dataset["strict_geo_path"],
        queue_path,
    )


def _stage_cache_row(record: dict[str, Any], stage: str) -> dict[str, Any]:
    row = {
        "stage": stage,
        "metadata_evidence": _walk_metadata(record),
        "seven_field_traces": _field_traces(record),
    }
    if stage == "strict_GEO_overlay":
        row["full_target_free_record"] = _compact(record)
    return row


def _trace_has_value(trace: dict[str, Any]) -> bool:
    evidence = trace.get("evidence")
    if isinstance(evidence, dict):
        for key in (
            "value",
            "raw_value",
            "canonical_value",
            "normalized_value",
            "selected_value",
        ):
            if key in evidence:
                value = evidence[key]
                return value is not None and not (
                    isinstance(value, str) and not value.strip()
                )
        return False
    return evidence is not None and not (
        isinstance(evidence, str) and not evidence.strip()
    )


def _jsonl_write(path: Path, rows: Iterator[dict[str, Any]]) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        for row in rows:
            payload = (
                json.dumps(
                    row,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            stream.write(payload)
            digest.update(payload)
            count += 1
    temp.replace(path)
    return digest.hexdigest(), count


def build_phase2e_shared_cache(*, repo_root: Path = ROOT_REL) -> dict[str, Any]:
    """Create one target-free cohort cache from hash-pinned Phase 0/2D inputs."""
    root = repo_root.resolve()
    pins, corrected_path, geo_path, queue_path = _preflight(root)
    output = root / OUT_REL
    output.mkdir(parents=True, exist_ok=True)
    progress_path = output / "stage_scan_progress.json"
    stage_records: dict[str, dict[str, list[dict[str, Any]]]] = {
        "structured_source_candidate": defaultdict(list),
        "parsed_F1_candidate": defaultdict(list),
        "approved_F1": defaultdict(list),
        "corrected_TASK24": defaultdict(list),
        "strict_GEO_overlay": defaultdict(list),
    }
    skipped_counts: dict[str, dict[str, int]] = {}
    stage_stats: dict[str, Any] = {}
    cohort_meta: dict[str, dict[str, Any]] = {}
    ordered_stages = [
        "corrected_TASK24",
        "strict_GEO_overlay",
        "structured_source_candidate",
        "parsed_F1_candidate",
        "approved_F1",
    ]
    stage_paths = {
        "corrected_TASK24": corrected_path,
        "structured_source_candidate": root
        / STAGE_INPUTS["structured_source_candidate"][0],
        "parsed_F1_candidate": root / STAGE_INPUTS["parsed_F1_candidate"][0],
        "approved_F1": root / STAGE_INPUTS["approved_F1"][0],
        "strict_GEO_overlay": geo_path,
    }
    cohort_ids: set[str] = set()
    for stage in ordered_stages:
        skipped: Counter[str] = Counter()
        record_count = 0
        unique_ids: set[str] = set()
        duplicates = 0
        missing_ids = 0
        partition_counts: Counter[str] = Counter()
        for record in iter_target_safe_records(stage_paths[stage], skipped):
            record_count += 1
            obs_id = _row_id(record)
            if obs_id is None:
                missing_ids += 1
                continue
            if stage == "corrected_TASK24":
                if obs_id in unique_ids:
                    duplicates += 1
                    raise ValueError(f"Duplicate corrected observation_id: {obs_id}")
                unique_ids.add(obs_id)
                part = _partition(record)
                if part not in COHORT_COUNTS:
                    raise ValueError(f"Unexpected corrected partition: {part}")
                partition_counts[part] += 1
                cohort_meta[obs_id] = {
                    "partition": part,
                    "source_listing_id": record.get("source_listing_id"),
                    "property_cluster_id": record.get("property_cluster_id"),
                    "city": record.get("city"),
                    "district": record.get("district"),
                    "project_id": record.get("project_id"),
                    "corrected_covariates": _compact(record),
                }
                stage_records[stage][obs_id].append(_stage_cache_row(record, stage))
            elif obs_id in cohort_meta:
                if obs_id in unique_ids:
                    duplicates += 1
                unique_ids.add(obs_id)
                stage_records[stage][obs_id].append(_stage_cache_row(record, stage))
        if stage == "corrected_TASK24":
            cohort_ids = set(cohort_meta)
            if len(cohort_ids) != sum(COHORT_COUNTS.values()):
                raise ValueError("Corrected cohort does not have 6,263 unique IDs")
            if dict(partition_counts) != COHORT_COUNTS:
                raise ValueError(
                    f"Corrected partition mismatch: {dict(partition_counts)}"
                )
        overlap = unique_ids & cohort_ids
        stage_stats[stage] = {
            "path": pins[stage]["path"],
            "sha256": pins[stage]["sha256"],
            "records_scanned": record_count,
            "unique_observation_ids_scanned": len(unique_ids),
            "cohort_id_overlap": len(overlap),
            "cohort_denominator": len(cohort_ids) if cohort_ids else record_count,
            "missing_observation_id_records": missing_ids,
            "duplicate_observation_id_records": duplicates,
            "partition_counts": dict(sorted(partition_counts.items()))
            if stage == "corrected_TASK24"
            else None,
        }
        skipped_counts[stage] = dict(sorted(skipped.items()))
        progress = {
            "schema_version": "phase2e-stage-progress.v1",
            "latest_completed_stage": stage,
            "stage_coverage": stage_stats,
            "target_keys_skipped_without_decode": skipped_counts,
            "cache_complete": False,
        }
        progress_text = (
            json.dumps(progress, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        progress_path.write_text(progress_text, encoding="utf-8", newline="\n")
        print(
            f"Phase2E stage {stage}: scanned={record_count}; "
            f"cohort_overlap={len(overlap)}/{len(cohort_ids)}",
            flush=True,
        )

        if stage == "strict_GEO_overlay":
            queue_by_id, queue_audit = _queue_selector_map(queue_path, cohort_ids)

            def base_rows(
                ids: set[str] = cohort_ids,
                selectors: dict[str, list[dict[str, Any]]] = queue_by_id,
            ) -> Iterator[dict[str, Any]]:
                for obs_id in sorted(ids):
                    metadata = cohort_meta[obs_id]
                    yield {
                        "schema_version": "phase2e-target-free-base.v1",
                        "observation_id": obs_id,
                        "partition": metadata["partition"],
                        "source_listing_id": metadata["source_listing_id"],
                        "property_cluster_id": metadata["property_cluster_id"],
                        "city": metadata["city"],
                        "district": metadata["district"],
                        "project_id": metadata["project_id"],
                        "corrected_covariates": metadata["corrected_covariates"],
                        "strict_geo": [
                            row["full_target_free_record"]
                            for row in stage_records["strict_GEO_overlay"].get(
                                obs_id, []
                            )
                        ],
                        "quality_queue_selectors": selectors.get(obs_id, []),
                    }

            base_path = output / "phase2e_corrected_geo_base.jsonl"
            base_sha, base_count = _jsonl_write(base_path, base_rows())
            base_manifest = {
                "schema_version": "phase2e-target-free-base.v1",
                "cache_path": str(base_path.relative_to(root)),
                "cache_sha256": base_sha,
                "cache_rows": base_count,
                "cohort_denominator": len(cohort_ids),
                "partition_counts": dict(COHORT_COUNTS),
                "observation_ids_sha256": canonical_ids_sha256(cohort_ids),
                "pins": pins,
                "completed_stages": {
                    name: stage_stats[name]
                    for name in ("corrected_TASK24", "strict_GEO_overlay")
                },
                "target_keys_skipped_without_decode": {
                    name: skipped_counts[name]
                    for name in ("corrected_TASK24", "strict_GEO_overlay")
                },
                "quality_queue": queue_audit,
                "label_source_opened": False,
                "target_values_decoded": 0,
            }
            base_manifest_path = output / "phase2e_corrected_geo_base_manifest.json"
            base_manifest_path.write_text(
                json.dumps(
                    base_manifest,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                f"Phase2E base cache ready: {base_path.relative_to(root)} "
                f"rows={base_count}; sha256={base_sha}",
                flush=True,
            )

    queue_by_id, queue_audit = _queue_selector_map(queue_path, cohort_ids)
    adapter_sha = pins["TASK25_adapter"]["sha256"]
    contract = json.loads(
        (root / CONSUMPTION_CONTRACT_PATH).read_text(encoding="utf-8")
    )
    contract_fields = {item.get("field"): item for item in contract.get("fields", [])}

    def rows_for_cache() -> Iterator[dict[str, Any]]:
        for obs_id in sorted(cohort_ids):
            metadata = cohort_meta[obs_id]
            fields = {}
            for field in FIELDS:
                traces_by_stage = {
                    stage: stage_records[stage]
                    .get(obs_id, [{}])[0]["seven_field_traces"]
                    .get(field, [])
                    for stage in ordered_stages
                }
                known_upstream = any(
                    _trace_has_value(trace)
                    for stage, traces in traces_by_stage.items()
                    if stage != "strict_GEO_overlay"
                    for trace in traces
                )
                corrected_traces = traces_by_stage["corrected_TASK24"]
                adapter_info = contract_fields.get(field, {})
                adapter_is_unknown = (adapter_info.get("TASK25_input") or {}).get(
                    "n_nonmissing"
                ) == 0 or (adapter_info.get("TASK25_input") or {}).get(
                    "raw34_value"
                ) == "UNKNOWN"
                corrected_value_available = any(
                    _trace_has_value(trace) for trace in corrected_traces
                )
                if corrected_value_available:
                    final_reason = (
                        "LOST_IN_ADAPTER"
                        if adapter_is_unknown
                        else "CORRECTED_VALUE_AVAILABLE"
                    )
                elif not known_upstream and field == "area_basis":
                    final_reason = "STRUCTURALLY_ABSENT"
                else:
                    final_reason = "UNKNOWN_UNRESOLVED"
                fields[field] = {
                    "source_to_adapter_traces": traces_by_stage,
                    "reason": final_reason,
                    "evidence_level": (
                        "corrected_row_value_plus_pinned_adapter_contract"
                        if final_reason == "LOST_IN_ADAPTER"
                        else "corrected_row_value"
                        if final_reason == "CORRECTED_VALUE_AVAILABLE"
                        else "structured_artifact_schema_only"
                        if final_reason == "STRUCTURALLY_ABSENT"
                        else "insufficient_row_level_evidence"
                    ),
                    "adapter_evidence": {
                        "path": pins["TASK25_adapter"]["path"],
                        "sha256": adapter_sha,
                        "contract": adapter_info,
                    },
                }
            geo_rows = stage_records["strict_GEO_overlay"].get(obs_id, [])
            yield {
                "schema_version": SCHEMA_VERSION,
                "observation_id": obs_id,
                "partition": metadata["partition"],
                "source_listing_id": metadata["source_listing_id"],
                "property_cluster_id": metadata["property_cluster_id"],
                "city": metadata["city"],
                "district": metadata["district"],
                "project_id": metadata["project_id"],
                "corrected_covariates": metadata["corrected_covariates"],
                "stage_evidence": {
                    stage: stage_records[stage].get(obs_id, [])
                    for stage in ordered_stages
                    if stage != "strict_GEO_overlay"
                },
                "seven_fields": fields,
                "strict_geo": [row["full_target_free_record"] for row in geo_rows],
                "quality_queue_selectors": queue_by_id.get(obs_id, []),
            }

    cache_path = output / "phase2e_cohort.jsonl"
    cache_sha, cache_rows = _jsonl_write(cache_path, rows_for_cache())
    if cache_rows != len(cohort_ids):
        raise ValueError("Phase2E cache row count does not match cohort IDs")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "cache_path": str(cache_path.relative_to(root)),
        "cache_sha256": cache_sha,
        "cache_rows": cache_rows,
        "cohort_denominator": len(cohort_ids),
        "partition_counts": dict(COHORT_COUNTS),
        "observation_ids_sha256": canonical_ids_sha256(cohort_ids),
        "row_schema": {
            "target_keys_decoded": False,
            "target_values_in_cache": False,
            "corrected_covariates": (
                "complete corrected row after recursive target-key skip"
            ),
            "stage_evidence": (
                "ID-joined selected field trace and metadata for four pinned stages"
            ),
            "strict_geo": "ID-joined full target-free strict GEO row evidence",
            "quality_queue_selectors": (
                "IDs and review selectors only; no target values"
            ),
            "seven_field_reasons": (
                "unknown unless row value and pinned adapter evidence suffice"
            ),
        },
        "pins": pins,
        "stage_coverage": stage_stats,
        "target_keys_skipped_without_decode": skipped_counts,
        "quality_queue": queue_audit,
        "duplicate_source_listing_ids_preserved": True,
        "validation_test_target_sources_opened": False,
        "label_source_opened": False,
        "target_values_decoded": 0,
    }
    manifest_path = output / "manifest.json"
    manifest_text = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
    progress_path.write_text(
        json.dumps(
            {
                "schema_version": "phase2e-stage-progress.v1",
                "latest_completed_stage": "complete",
                "stage_coverage": stage_stats,
                "target_keys_skipped_without_decode": skipped_counts,
                "cache_complete": True,
                "cache_sha256": cache_sha,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return payload
