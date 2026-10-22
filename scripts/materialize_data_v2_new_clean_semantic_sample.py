"""Decode only the source records whitelisted by the frozen semantic sample."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from data_v2_safe_loader import index_records

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(
    "reports/avm/round2_extension/run_20261012/new_clean_semantic_audit_attempt_001"
)
MANIFEST = OUT / "sample_manifest.json"
MANIFEST_SHA = "2b274198f5940ec0dc05986bae56bb05c650575de13e8d005329d5730a7041bf"
SAFE_IDS = Path(
    "reports/avm/data_v2/run_20261012/source_scan_v1/candidate_safe_ids.jsonl"
)
SAFE_SCAN = Path(
    "reports/avm/data_v2/run_20261012/source_scan_v1/safe_scan_manifest.json"
)
PARTITIONS = Path("mentor_submission/avm_research_v1/data/contracts/partitions.json")
SEMANTIC_EXPORT = Path(
    "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/semantic_signal_dev_rows.csv"
)
FLAG_SIDECAR = Path(
    "reports/avm/data_v2/run_20261012/quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl"
)
MATERIALIZED = Path(
    "reports/avm/data_v2/run_20261012/materialization_v1/eligible_development_records.jsonl"
)
OUTPUT = OUT / "sample_semantic_evidence_rows.jsonl"
RECEIPT = OUT / "sample_materialization_receipt.json"
IDENTITY_RE = re.compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')

SEMANTIC_FIELDS = (
    "semantic_review_label",
    "semantic_review_source",
    "semantic_review_confidence",
    "semantic_review_evidence_codes",
    "semantic_rule",
    "unit_tuple",
    "bedrooms",
    "bathrooms",
    "area_m2",
    "listing_floor",
    "listing_building_tower",
    "listing_furniture",
    "listing_legal_status",
    "listing_balcony_orientation",
    "listing_house_orientation",
    "listing_full_location",
    "observation_type",
    "source",
    "project_id",
    "project_name_key",
    "project_match_method",
    "project_match_confidence",
    "quality_eligibility",
    "quality_reason",
    "price_quality",
    "identity_eligibility",
    "identity_status",
    "provenance",
    "coordinate_quality",
    "coordinate_resolution_status",
    "geo_provenance",
)
SOURCE_TEXT_FIELDS = (
    "title",
    "description",
    "content",
    "text",
    "listing_title",
    "listing_description",
    "listing_content",
    "raw_text",
)
PROTECTED_VALUE_KEYS = {
    "asking_price_vnd",
    "target_vnd",
    "prediction_vnd",
    "m0_prediction_vnd",
    "mr_prediction_vnd",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def selected_sidecar(path: Path, allowed: set[str]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            match = IDENTITY_RE.search(line)
            if match is None:
                raise ValueError(f"sidecar_identity_missing:{path.name}")
            oid = match.group(1).decode("utf-8")
            if oid not in allowed:
                continue
            if oid in result:
                raise ValueError(f"duplicate_selected_sidecar_identity:{path.name}")
            result[oid] = json.loads(line)
    return result


def selected_semantic_export(path: Path, allowed: set[str]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            oid = row.get("observation_id")
            if oid not in allowed:
                continue
            if oid in result:
                raise ValueError("duplicate_selected_semantic_export_identity")
            result[oid] = row
    return result


def main() -> None:
    if OUTPUT.exists() or RECEIPT.exists():
        raise FileExistsError("append_only_sample_materialization_exists")
    if sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("sample_manifest_hash_mismatch")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    query_rows = manifest["query_ids_and_strata"]
    control_rows = manifest["controls"]
    all_rows = query_rows + control_rows
    allowed = {row["observation_id"] for row in all_rows}
    if len(allowed) != len(all_rows) or len(query_rows) != 48:
        raise ValueError("sample_manifest_duplicate_or_query_count")

    safe_ids: dict[str, dict] = {}
    for line in (ROOT / SAFE_IDS).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        safe_ids[row["observation_id"]] = row
    if len(safe_ids) != 9299:
        raise ValueError("safe_whitelist_count_mismatch")

    partition = json.loads((ROOT / PARTITIONS).read_text(encoding="utf-8"))
    protected = {
        "observation_id": set(),
        "source_listing_id": set(),
        "property_cluster_id": set(),
    }
    for row in partition["records"]:
        if row["partition"] in {"validation", "test"}:
            for key in protected:
                protected[key].add(str(row[key]))

    scan = json.loads((ROOT / SAFE_SCAN).read_text(encoding="utf-8"))
    raw_sources: dict[str, Path] = {}
    for row in manifest["raw_source_inventory"]["source_rows"]:
        group = row["source_group"]
        source = ROOT / row["source_path"]
        if source in raw_sources.values():
            continue
        expected = scan["group_summary"][group]["source_sha256"]
        if sha(source) != expected or row["source_sha256"] != expected:
            raise ValueError(f"raw_source_hash_mismatch:{group}")
        raw_sources[group] = source

    spans = {
        r["observation_id"]: r for r in manifest["raw_source_inventory"]["source_rows"]
    }
    decoded: dict[str, dict] = {}
    for group, source in raw_sources.items():
        expected_hash = scan["group_summary"][group]["source_sha256"]
        indexes = index_records(source)
        wanted = {oid for oid, index in spans.items() if index["source_group"] == group}
        found: set[str] = set()
        with source.open("rb") as stream:
            import mmap

            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                for ordinal, item in enumerate(indexes):
                    identity = item.identity
                    oid = identity.get("observation_id")
                    if oid not in wanted:
                        continue
                    pinned = spans[oid]
                    expected_safe = safe_ids.get(oid)
                    if expected_safe is None:
                        raise ValueError(f"selected_id_missing_safe_whitelist:{oid}")
                    if (
                        item.start != pinned["byte_start"]
                        or item.end != pinned["byte_end_exclusive"]
                        or ordinal != pinned["record_ordinal_zero_based"]
                        or identity.get("source_listing_id")
                        != expected_safe["source_listing_id"]
                        or identity.get("property_cluster_id")
                        != expected_safe["property_cluster_id"]
                    ):
                        raise ValueError(f"source_offset_or_identity_changed:{oid}")
                    if any(expected_safe[key] in protected[key] for key in protected):
                        raise ValueError(
                            f"protected_identity_before_payload_decode:{oid}"
                        )
                    raw = json.loads(data[item.start : item.end])
                    if any(key in raw for key in PROTECTED_VALUE_KEYS):
                        # Validate the source target is a development record but never
                        # export the value to semantic reviewers.
                        pass
                    if raw.get("observation_id") != oid:
                        raise ValueError(f"decoded_source_id_mismatch:{oid}")
                    selected_fields = {
                        key: raw[key]
                        for key in (*SEMANTIC_FIELDS, *SOURCE_TEXT_FIELDS)
                        if key in raw
                    }
                    decoded[oid] = {
                        "identity": {
                            key: raw.get(key)
                            for key in (
                                "observation_id",
                                "source_listing_id",
                                "property_cluster_id",
                            )
                        },
                        "structured_and_legacy_fields": selected_fields,
                        "source_field_names_only": sorted(raw),
                        "source_text_keys_present": [
                            key for key in SOURCE_TEXT_FIELDS if key in raw
                        ],
                        "target_or_prediction_values_exported": False,
                    }
                    found.add(oid)
        if found != wanted or sha(source) != expected_hash:
            raise ValueError(
                f"whitelisted_source_decode_coverage_or_hash_failure:{group}"
            )

    semantic_rows = selected_semantic_export(ROOT / SEMANTIC_EXPORT, allowed)
    flag_rows = selected_sidecar(ROOT / FLAG_SIDECAR, allowed)
    materialized_rows = selected_sidecar(ROOT / MATERIALIZED, allowed)
    if (
        set(decoded) != allowed
        or not set(semantic_rows).issubset(allowed)
        or set(flag_rows) != allowed
        or set(materialized_rows) != allowed
    ):
        raise ValueError("sample_evidence_source_coverage_mismatch")

    queries = {r["observation_id"]: r for r in query_rows}
    controls = {r["observation_id"]: r for r in control_rows}
    rows_out = []
    for oid in sorted(allowed):
        role = "query" if oid in queries else "matched_control"
        manifest_row = queries.get(oid, controls.get(oid))
        sidecar = flag_rows[oid]
        materialized = materialized_rows[oid]
        source = decoded[oid]
        rows_out.append(
            {
                "observation_id": oid,
                "review_role": role,
                "selection_stratum": queries[oid]["selection_stratum"]
                if oid in queries
                else None,
                "population_group": manifest_row["population_group"],
                "fold_id": manifest_row["fold_id"],
                "identity": source["identity"],
                "source_provenance": {
                    "source_group": manifest_row["source_group"],
                    "source_path": spans[oid]["source_path"],
                    "source_sha256": spans[oid]["source_sha256"],
                    "record_ordinal_zero_based": spans[oid][
                        "record_ordinal_zero_based"
                    ],
                    "byte_start": spans[oid]["byte_start"],
                    "byte_end_exclusive": spans[oid]["byte_end_exclusive"],
                    "match_evidence": queries[oid]["matched_controls"]
                    if oid in queries
                    else None,
                },
                "source_evidence": {
                    "raw_source_fields": source["structured_and_legacy_fields"],
                    "source_text_keys_present": source["source_text_keys_present"],
                    "materialized_structured_fields": {
                        key: materialized.get(key)
                        for key in SEMANTIC_FIELDS
                        if key in materialized
                    },
                    "semantic_export": semantic_rows.get(oid, {}),
                    "quality_flag_disposition": {
                        key: value
                        for key, value in sidecar.items()
                        if key
                        not in {
                            "observation_id",
                            "source_listing_id",
                            "property_cluster_id",
                        }
                    },
                },
                "semantic_interpretation": {
                    "source_vs_structured_consistency": "PENDING_LUNA_REVIEW",
                    "legacy_flag_or_evidence_trace": "PENDING_LUNA_REVIEW",
                },
                "verdict": "UNVERIFIABLE_PENDING_SOURCE_REVIEW",
            }
        )
    OUTPUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows_out),
        encoding="utf-8",
    )
    receipt = {
        "schema_version": "avm.new-clean-semantic-sample-materialization-receipt.v1",
        "status": "SAMPLE_ONLY_WHITELISTED_RECORDS_DECODED",
        "sample_manifest_sha256": sha(MANIFEST),
        "sample_rows": len(query_rows),
        "matched_control_rows": len(control_rows),
        "decoded_record_payloads": len(decoded),
        "target_or_prediction_values_exported": False,
        "heldout_target_or_source_text_decoded": False,
        "population_raw_records_decoded": 0,
        "source_group_record_payload_counts": {
            group: sum(span["source_group"] == group for span in spans.values())
            for group in sorted(raw_sources)
        },
        "semantic_sidecar_rows_whitelisted": len(semantic_rows),
        "semantic_signal_absent_rows": len(allowed) - len(semantic_rows),
        "flag_sidecar_rows_whitelisted": len(flag_rows),
        "structured_materialized_rows_whitelisted": len(materialized_rows),
        "artifact_sha256": {
            "sample_semantic_evidence_rows.jsonl": sha(OUTPUT),
            "scripts/materialize_data_v2_new_clean_semantic_sample.py": sha(
                ROOT / "scripts/materialize_data_v2_new_clean_semantic_sample.py"
            ),
            "sample_manifest.json": sha(MANIFEST),
            "source_safe_loader.py": sha(ROOT / "scripts/data_v2_safe_loader.py"),
            "semantic_export.csv": sha(ROOT / SEMANTIC_EXPORT),
            "flag_disposition_all_dev.jsonl": sha(ROOT / FLAG_SIDECAR),
            "materialized_safe_dev_records.jsonl": sha(ROOT / MATERIALIZED),
        },
        "review_ledger_schema": [
            "selection_stratum",
            "source_evidence",
            "semantic_interpretation",
            "verdict",
        ],
    }
    RECEIPT.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "output_sha256": sha(OUTPUT),
                "receipt": str(RECEIPT),
                "receipt_sha256": sha(RECEIPT),
                "source_text_keys_by_id": {
                    oid: decoded[oid]["source_text_keys_present"]
                    for oid in sorted(decoded)
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
