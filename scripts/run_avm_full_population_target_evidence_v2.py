"""Create a whitelisted, nonheldout financial-evidence packet.

The source JSON is never materialized as Python objects. A pre-decode root gate,
an independently approved covariate mask packet, and matching scope hashes are
required before this script can decode any financial field.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import re
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v2_safe_loader import _decoded_string, _identity_value, _skip_value, _space, index_records

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
CONTRACT_SHA256 = "88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c"
SOURCE_SHA256 = "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
SCHEMA = "avm.full-population-qa.target-producer.v2"
IDENTITY = {"observation_id", "source_listing_id", "property_cluster_id"}
# Exact source keys only. All other top-level and nested fields remain lexical skips.
NUMERIC_TOP = {"asking_price_vnd", "semantic_review_confidence"}
TEXT_TOP: set[str] = set()
ENUM_TOP = {
    "price_quality", "target_quality", "price_outlier_reason", "semantic_review_label",
    "semantic_rule", "avm_eligibility", "quality_eligibility", "identity_eligibility",
}
ENUM_MAP: dict[str, str] = {}
CODE_LIST_TOP = {"quality_reason"}
TUPLE_SCALARS = {"price_vnd", "area_m2", "source_row", "extraction_method", "evidence"}
MAX_EVIDENCE_CHARS = 4096
SAFE_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._/-]{0,159}$")
FIELD_ALLOWLIST = sorted(NUMERIC_TOP | TEXT_TOP | ENUM_TOP | CODE_LIST_TOP | {"unit_tuple." + k for k in TUPLE_SCALARS})
CURRENT_VALUE_SHA256 = {
    7023: "b238ccbc36363c15271c1246bf9f9d11c20de7e594554f69f5b7aa08f4e3447d",
    1002: "020f59b858f69e1a4f93bfd83c4f13a192b146e464119dd36785a246ebec6c2f",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def decode_scalar(data: mmap.mmap, start: int, end: int) -> Any:
    # Called only for exact allowlisted keys and unmasked row instances.
    return json.loads(data[start:end], parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def select_string(data: mmap.mmap, start: int, end: int, limit: int = MAX_EVIDENCE_CHARS) -> tuple[str | None, int]:
    start = _space(data, start)
    if data[start] != ord('"'):
        return None, 0
    # Count decoded characters without constructing the string. Oversized spans
    # are skipped entirely; bounded strings are decoded only after the count pass.
    pos, char_count = start + 1, 0
    while pos < end - 1:
        byte = data[pos]
        if byte == ord('\\'):
            pos += 1
            if pos >= end - 1:
                return None, 0
            if data[pos] == ord('u'):
                pos += 5
                # A surrogate pair encodes one Unicode code point.
                if pos + 5 < end and data[pos:pos + 2] == b"\\u":
                    try:
                        second = int(bytes(data[pos + 2:pos + 6]), 16)
                    except ValueError:
                        second = 0
                    if 0xDC00 <= second <= 0xDFFF:
                        pos += 6
            else:
                pos += 1
            char_count += 1
        elif byte >= 0xF0:
            char_count += 1
            pos += 4
        elif byte >= 0xE0:
            char_count += 1
            pos += 3
        elif byte >= 0xC0:
            char_count += 1
            pos += 2
        else:
            char_count += 1
            pos += 1
    if char_count > limit:
        return None, char_count - limit
    value = decode_scalar(data, start, end)
    return (value, 0) if isinstance(value, str) else (None, 0)


def decode_code(data: mmap.mmap, start: int, end: int, *, allow_list: bool = False) -> tuple[bool, Any]:
    """Decode only short token-like codes; arbitrary strings remain lexical skips."""
    start = _space(data, start)
    if data[start:end] == b"null":
        return True, None
    if data[start] == ord('"'):
        code, _ = select_string(data, start, end, limit=160)
        return bool(code is not None and SAFE_TOKEN.fullmatch(code)), code
    if allow_list and data[start] == ord("["):
        cursor = _space(data, start + 1)
        result: list[str] = []
        if data[cursor] == ord("]"):
            return True, result
        while cursor < end:
            item_start = _space(data, cursor)
            item_end = _skip_value(data, item_start)
            code, _ = select_string(data, item_start, item_end, limit=160)
            if code is None or not SAFE_TOKEN.fullmatch(code):
                return False, None
            result.append(code)
            cursor = _space(data, item_end)
            if data[cursor] == ord("]"):
                return True, result
            if data[cursor] != ord(","):
                return False, None
            cursor = _space(data, cursor + 1)
    return False, None


def scan_unit_tuple(data: mmap.mmap, start: int, row: dict[str, Any], evidence_meta: dict[str, Any], counts: Counter[str]) -> int:
    pos = _space(data, start)
    if data[pos] != ord("{"):
        counts["unit_tuple_nonobject"] += 1
        return _skip_value(data, pos)
    pos = _space(data, pos + 1)
    seen: set[str] = set()
    if data[pos] == ord("}"):
        return pos + 1
    while True:
        key, pos = _decoded_string(data, pos)
        if key in seen:
            raise ValueError(f"duplicate_unit_tuple_key:{key}")
        seen.add(key)
        pos = _space(data, pos)
        if data[pos] != ord(":"):
            raise ValueError("unit_tuple_colon_missing")
        value_start = _space(data, pos + 1)
        value_end = _skip_value(data, value_start)
        if key in {"price_vnd", "area_m2", "source_row"}:
            value = decode_scalar(data, value_start, value_end)
            if value is None or (type(value) in (int, float) and math.isfinite(value)):
                row["unit_tuple_" + key] = value
            else:
                counts["unit_tuple_" + key + "__invalid_domain"] += 1
        elif key == "extraction_method":
            ok, value = decode_code(data, value_start, value_end)
            if ok:
                row["unit_tuple_extraction_method"] = value
        elif key == "evidence":
            snippet, truncated = select_string(data, value_start, value_end)
            if snippet is not None:
                row["unit_tuple_evidence"] = snippet
                evidence_meta["unit_tuple.evidence"] = (value_start, value_end, truncated)
                counts["unit_tuple_evidence_decoded"] += 1
            elif truncated:
                row.setdefault("evidence_oversized_fields", []).append("unit_tuple.evidence")
                row["evidence_truncated_char_count"] = row.get("evidence_truncated_char_count", 0) + truncated
                counts["unit_tuple_evidence_oversized_skipped"] += 1
            else:
                counts["unit_tuple_evidence_nonstring_skipped"] += 1
        pos = _space(data, value_end)
        if data[pos] == ord("}"):
            return pos + 1
        if data[pos] != ord(","):
            raise ValueError("unit_tuple_separator_missing")
        pos = _space(data, pos + 1)


def _mask(cov: dict[str, Any], scope: dict[str, set[str]]) -> bool:
    return any(cov.get(k) in scope[k] for k in scope)


def _span_sha(data: mmap.mmap, start: int, end: int) -> str:
    return hashlib.sha256(data[start:end]).hexdigest()


def scan_current_source(path: Path, expected_count: int, group_name: str,
                        cov_by_obs: dict[str, dict[str, Any]],
                        overlay_by_obs: dict[str, dict[str, Any]],
                        counts: Counter[str]) -> dict[str, dict[str, Any]]:
    """Identity-first JSONL reader for current source values; no whole-row decode."""
    values: dict[str, dict[str, Any]] = {}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = 0
        line_count = 0
        while start < len(data):
            end_line = data.find(b"\n", start)
            if end_line < 0:
                end_line = len(data)
            pos = _space(data, start)
            if pos >= end_line:
                start = end_line + 1
                continue
            if data[pos] != ord("{"):
                raise ValueError("current_value_row_not_object")
            # First pass: decode exactly the three identity fields, skip every value.
            identity: dict[str, Any] = {}
            cursor = _space(data, pos + 1)
            seen: set[str] = set()
            while data[cursor] != ord("}"):
                key, cursor = _decoded_string(data, cursor)
                if key in seen:
                    raise ValueError(f"duplicate_current_source_key:{key}")
                seen.add(key)
                cursor = _space(data, cursor)
                if data[cursor] != ord(":"):
                    raise ValueError("current_source_colon_missing")
                value_start = _space(data, cursor + 1)
                value_end = _skip_value(data, value_start)
                if key in IDENTITY:
                    identity[key] = _identity_value(data, value_start)[0]
                cursor = _space(data, value_end)
                if data[cursor] == ord("}"):
                    break
                if data[cursor] != ord(","):
                    raise ValueError("current_source_separator_missing")
                cursor = _space(data, cursor + 1)
            obs = identity.get("observation_id")
            cov = cov_by_obs.get(obs) if isinstance(obs, str) else None
            overlay = overlay_by_obs.get(obs) if isinstance(obs, str) else None
            if cov is None or overlay is None or cov["heldout_masked"] or overlay.get("protected") is not False:
                raise ValueError("current source row absent/protected under reviewed ID-listing-cluster mask")
            if any(identity.get(k) != cov.get(k) for k in IDENTITY):
                raise ValueError("current source identity tuple differs from canonical source row")
            if group_name == "development" and overlay.get("selected_for_development") is not True:
                raise ValueError("development source row lacks current development membership")
            if group_name == "research" and (overlay.get("selected_for_development") is not False or overlay.get("current_population_group") != "new_clean"):
                raise ValueError("research source row is not current research-only membership")
            if obs in values:
                raise ValueError("duplicate current source observation_id")

            # Second pass: after mask proof, decode only asking_price_vnd and area_m2.
            selected: dict[str, Any] = {"asking_price_vnd": None, "area_m2": None}
            cursor = _space(data, pos + 1)
            while data[cursor] != ord("}"):
                key, cursor = _decoded_string(data, cursor)
                cursor = _space(data, cursor)
                value_start = _space(data, cursor + 1)
                value_end = _skip_value(data, value_start)
                if key in selected:
                    value = decode_scalar(data, value_start, value_end)
                    if value is None or (type(value) in (int, float) and math.isfinite(value)):
                        selected[key] = value
                    else:
                        counts["current." + key + "__invalid_domain"] += 1
                cursor = _space(data, value_end)
                if data[cursor] == ord("}"):
                    break
                cursor = _space(data, cursor + 1)
            values[obs] = selected
            counts["current_" + group_name + "_rows_target_fields_decoded"] += sum(v is not None for v in selected.values())
            line_count += 1
            start = end_line + 1
    if line_count != expected_count:
        raise ValueError(f"current {group_name} row count mismatch")
    return values


def run(*, covariate_packet: Path, covariate_receipt: Path, scope_manifest: Path,
        alias_review: Path, covariate_review: Path, identity_rows: Path,
        current_overlay: Path, current_overlay_receipt: Path, current_overlay_review: Path,
        generation_gate: Path, output_packet: Path,
        output_receipt: Path) -> dict[str, Any]:
    # This is the required reviewer code-review gate. It is intentionally distinct
    # from the later independent access gate that permits decoding.
    gate = read_json(generation_gate)
    if gate.get("schema_version") != "avm.full-population-qa.access-gate.v1" or gate.get("status") != "PASS" or gate.get("phase") != "NON_HELDOUT_TARGET_EVIDENCE_GENERATION":
        raise ValueError("reviewer target evidence generation gate is not PASS")
    if gate.get("target_decode_authorized") is not True or gate.get("permitted_record_count") != 9299 or gate.get("protected_record_count") != 2196:
        raise ValueError("generation gate does not authorize exact nonheldout row scope")
    for name, path in (("covariate_packet", covariate_packet), ("covariate_receipt", covariate_receipt),
                       ("scope_manifest", scope_manifest),
                       ("protected_scope_manifest", scope_manifest), ("alias_scope_review", alias_review),
                       ("covariate_review", covariate_review), ("source_identity_rows", identity_rows),
                       ("current_state_overlay", current_overlay), ("current_state_overlay_receipt", current_overlay_receipt),
                       ("current_state_overlay_review_receipt", current_overlay_review),
                       ("partition_contract", ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"),
                       ("source_file", SOURCE), ("producer_code", Path(__file__))):
        bound = gate.get(name)
        if not isinstance(bound, dict) or bound.get("sha256") != sha(path):
            raise ValueError(f"generation gate does not bind {name}")
        if name == "source_file" and bound.get("byte_count") != path.stat().st_size:
            raise ValueError("generation gate source byte count mismatch")
    if gate.get("field_allowlist") != FIELD_ALLOWLIST or gate.get("maximum_snippet_characters") != MAX_EVIDENCE_CHARS:
        raise ValueError("generation gate allowlist or evidence bound differs from producer registry")
    if gate.get("forbidden_protected_target_decode") != 0:
        raise ValueError("generation gate does not explicitly prohibit protected target decoding")
    overlay_receipt = read_json(current_overlay_receipt)
    overlay_review = read_json(current_overlay_review)
    if (overlay_receipt.get("status") != "PASS_TARGET_FREE_IDENTITY_AND_MEMBERSHIP_ONLY"
            or overlay_receipt.get("overlay_sha256") != sha(current_overlay)
            or overlay_receipt.get("overlay_unique_observation_ids") != 8075
            or overlay_receipt.get("protected_ids") != []
            or overlay_receipt.get("target_decode_count") != 0
            or overlay_receipt.get("raw_text_or_evidence_decode_count") != 0):
        raise ValueError("current-state overlay is not a clean target-free receipt")
    if (overlay_review.get("status") != "PASS_TARGET_FREE_IDENTITY_AND_MEMBERSHIP_ONLY"
            or overlay_review.get("overlay_sha256") != sha(current_overlay)
            or overlay_review.get("receipt_sha256") != sha(current_overlay_receipt)
            or overlay_review.get("target_decode_count") != 0
            or overlay_review.get("raw_text_or_evidence_decode_count") != 0
            or overlay_review.get("protected_ids") != 0
            or overlay_review.get("unique_observation_ids") != 8075):
        raise ValueError("independent current-state overlay review is not PASS")
    if sha(SOURCE) != SOURCE_SHA256 or gate["source_file"].get("sha256") != SOURCE_SHA256:
        raise ValueError("pinned source SHA mismatch")
    receipt = read_json(covariate_receipt)
    if receipt.get("status") != "PASS" or receipt.get("phase") != "COVARIATE_ONLY" or receipt.get("source_sha256") != SOURCE_SHA256 or receipt.get("partition_contract_sha256") != CONTRACT_SHA256:
        raise ValueError("covariate receipt is not approved for this pinned source")
    if receipt.get("inventory_sha256") != sha(covariate_packet):
        raise ValueError("covariate packet hash differs from producer receipt")
    if (receipt.get("all_target_decode_count") != 0
            or receipt.get("protected_target_decode_count") != 0
            or receipt.get("all_free_text_or_evidence_decode_count") != 0
            or receipt.get("protected_raw_text_or_evidence_decode_count") != 0):
        raise ValueError("covariate packet producer previously decoded a protected field")
    alias = read_json(alias_review)
    if alias.get("status") != "PASS" or alias.get("source_sha256") != SOURCE_SHA256 or alias.get("partition_contract_sha256") != CONTRACT_SHA256:
        raise ValueError("identity alias review is not PASS for pinned source")
    reconciliation = alias.get("reconciliation", {})
    if any(reconciliation.get(key) != 0 for key in (
        "identity_row_alignment_mismatch_count", "missing_identity_count",
        "duplicate_observation_id_count", "mask_mismatch_count",
    )) or reconciliation.get("independently_recomputed_protected_source_records") != 2196:
        raise ValueError("identity alias review reconciliation is not clean")
    scope_json = read_json(scope_manifest)
    if scope_json.get("source_sha256") != SOURCE_SHA256 or scope_json.get("partition_contract_sha256") != CONTRACT_SHA256:
        raise ValueError("protected scope manifest pin mismatch")
    scope = {
        "observation_id": set(scope_json["protected_observation_ids"]),
        "source_listing_id": set(scope_json["protected_listing_ids"]),
        "property_cluster_id": set(scope_json["protected_property_cluster_ids"]),
    }
    cov_rows: dict[int, dict[str, Any]] = {}
    with covariate_packet.open(encoding="utf-8") as stream:
        for line in stream:
            cov = json.loads(line)
            idx = cov["record_index"]
            if idx in cov_rows or cov.get("source_sha256") != SOURCE_SHA256:
                raise ValueError("covariate packet has duplicate ID or source hash mismatch")
            if bool(cov.get("heldout_masked")) != _mask(cov, scope):
                raise ValueError("covariate packet mask differs from protected ID/listing/cluster union")
            cov_rows[idx] = cov
    overlay_by_obs: dict[str, dict[str, Any]] = {}
    overlay_allowed = {
        "observation_id", "source_match", "protected", "overlay_sources", "current_population_group",
        "selected_for_development", "fold_id", "current_status", "prior_population_group",
        "prior_modeling_group", "prior_decision", "prior_disposition", "quarantine_status",
        "quarantine_source_listing_id", "quarantine_source_snapshot_sha256", "applied_correction_history",
    }
    with current_overlay.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            item = json.loads(line)
            if not isinstance(item, dict) or set(item) - overlay_allowed:
                raise ValueError(f"current overlay row {line_number} contains unapproved fields")
            obs = item.get("observation_id")
            if not isinstance(obs, str) or obs in overlay_by_obs or item.get("source_match") is not True or item.get("protected") is not False:
                raise ValueError("current overlay has duplicate, unmatched, or protected ID")
            overlay_by_obs[obs] = item
    if len(overlay_by_obs) != 8075:
        raise ValueError("current overlay row count mismatch")
    records = index_records(SOURCE)
    if len(records) != len(cov_rows) or len(records) != 11495 or set(cov_rows) != set(range(len(records))):
        raise ValueError("source index and approved covariate rows do not align")
    allowed_indices = sorted(idx for idx, cov in cov_rows.items() if not cov["heldout_masked"])
    index_hash = hashlib.sha256(json.dumps(allowed_indices, separators=(",", ":")).encode("ascii")).hexdigest()
    if gate.get("permitted_row_index_set_sha256") != index_hash:
        raise ValueError("generation gate nonheldout source record index set mismatch")
    cov_by_obs = {row["observation_id"]: row for row in cov_rows.values() if row.get("observation_id")}
    if any(obs not in cov_by_obs or cov_by_obs[obs]["heldout_masked"] for obs, item in overlay_by_obs.items() if item.get("source_match") is True):
        raise ValueError("current overlay includes an absent or protected source identity")
    current_sources = gate.get("current_value_sources")
    expected_source_counts = {7023, 1002}
    if not isinstance(current_sources, list) or len(current_sources) != 2:
        raise ValueError("generation gate must bind both current-value source cohorts")
    current_values: dict[str, dict[str, Any]] = {}
    observed_counts: set[int] = set()
    current_source_hashes: dict[str, str] = {}
    current_decode_counts: Counter[str] = Counter()
    for item in current_sources:
        if not isinstance(item, dict) or item.get("count") not in expected_source_counts or item.get("allowed_field_paths") != ["observation_id", "source_listing_id", "property_cluster_id", "asking_price_vnd", "area_m2"]:
            raise ValueError("current value source count or field allowlist mismatch")
        count = item["count"]
        if count in observed_counts:
            raise ValueError("duplicate current value source count")
        observed_counts.add(count)
        path_value = item.get("path")
        if not isinstance(path_value, str):
            raise ValueError("current value source path missing")
        normalized_path = path_value.replace("\\", "/")
        expected_name = "development_rows.jsonl" if count == 7023 else "research_only_excluded_new_clean_rows.jsonl"
        if not normalized_path.endswith("/cohort/" + expected_name) or item.get("sha256") != CURRENT_VALUE_SHA256[count]:
            raise ValueError("current value source is outside the pinned development/research source set")
        source_path = Path(path_value)
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        if not source_path.is_file() or sha(source_path) != item.get("sha256"):
            raise ValueError("current value source file hash mismatch")
        group = "development" if count == 7023 else "research"
        values = scan_current_source(source_path, count, group, cov_by_obs, overlay_by_obs, current_decode_counts)
        if set(current_values) & set(values):
            raise ValueError("current value source cohorts overlap")
        current_values.update(values)
        current_source_hashes[group] = item["sha256"]
    if observed_counts != expected_source_counts or len(current_values) != 8025:
        raise ValueError("current dev/research sources do not cover exact approved membership count")
    expected_dev_ids = {obs for obs, item in overlay_by_obs.items() if item.get("selected_for_development") is True}
    expected_research_ids = {obs for obs, item in overlay_by_obs.items() if item.get("selected_for_development") is False and item.get("current_population_group") == "new_clean"}
    actual_dev_ids = {obs for obs, item in current_values.items() if overlay_by_obs[obs].get("selected_for_development") is True}
    actual_research_ids = {obs for obs, item in current_values.items() if overlay_by_obs[obs].get("selected_for_development") is False}
    if actual_dev_ids != expected_dev_ids or actual_research_ids != expected_research_ids:
        raise ValueError("current value source identity sets do not exactly match reviewed overlay memberships")
    if output_packet.exists() or output_receipt.exists():
        raise FileExistsError("target evidence output exists; refusing overwrite")

    output_packet.parent.mkdir(parents=True, exist_ok=True)
    output_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_tmp = output_packet.with_name(output_packet.name + ".tmp." + uuid.uuid4().hex)
    counts: Counter[str] = Counter()
    decoded_by_key: Counter[str] = Counter()
    protected_skipped = 0
    evidence_truncated = 0
    evidence_present = 0
    with SOURCE.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data, out_tmp.open("w", encoding="utf-8", newline="\n") as out:
        for idx, record in enumerate(records):
            cov = cov_rows[idx]
            row = {k: cov.get(k) for k in ("record_index", "observation_id", "source_listing_id", "property_cluster_id")}
            overlay = overlay_by_obs.get(cov.get("observation_id"), {})
            row.update({"source_asking_price_vnd": None, "source_price_vnd": None, "source_price_per_sqm_vnd": None,
                        "source_price_text": None, "source_area_text": None,
                        "current_asking_price_vnd": current_values.get(cov.get("observation_id"), {}).get("asking_price_vnd"),
                        "current_area_m2": current_values.get(cov.get("observation_id"), {}).get("area_m2"),
                        "current_source_group": ("development" if cov.get("observation_id") in current_values and overlay_by_obs[cov["observation_id"]].get("selected_for_development") is True else "research" if cov.get("observation_id") in current_values else None),
                        "current_population_group": overlay.get("current_population_group"),
                        "selected_for_development": overlay.get("selected_for_development"),
                        "current_status": overlay.get("current_status"),
                        "prior_population_group": overlay.get("prior_population_group"),
                        "prior_modeling_group": overlay.get("prior_modeling_group"),
                        "prior_decision": overlay.get("prior_decision"),
                        "prior_disposition": overlay.get("prior_disposition"),
                        "quarantine_status": overlay.get("quarantine_status"),
                        "applied_correction_history": overlay.get("applied_correction_history", []),
                        "unit_tuple_price_vnd": None, "unit_tuple_area_m2": None,
                        "unit_tuple_source_row": None, "unit_tuple_extraction_method": None,
                        "unit_tuple_evidence": None})
            if cov["heldout_masked"]:
                protected_skipped += 1
                counts["protected_rows_skipped_without_financial_value_decode"] += 1
                continue
            pos = _space(data, record.start + 1)
            seen: set[str] = set()
            evidence_spans: dict[str, tuple[int, int, int]] = {}
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                if key in seen:
                    raise ValueError(f"duplicate_top_level_field:{key}")
                seen.add(key)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("top_level_colon_missing")
                value_start = _space(data, pos + 1)
                if key in IDENTITY:
                    value, pos = _identity_value(data, value_start)
                    if value != row[key]:
                        raise ValueError("source identity differs from approved covariate packet")
                elif key in NUMERIC_TOP:
                    end = _skip_value(data, value_start)
                    value = decode_scalar(data, value_start, end)
                    if value is None or (type(value) in (int, float) and math.isfinite(value)):
                        output_key = {"asking_price_vnd": "source_asking_price_vnd", "price_vnd": "source_price_vnd", "price_per_sqm_vnd": "source_price_per_sqm_vnd"}.get(key, key)
                        row[output_key] = value
                        decoded_by_key[key] += 1
                    else:
                        counts[key + "__invalid_domain"] += 1
                    pos = end
                elif key in TEXT_TOP:
                    end = _skip_value(data, value_start)
                    snippet, truncated = select_string(data, value_start, end)
                    if snippet is not None:
                        row[key] = snippet
                        evidence_spans[key] = (value_start, end, truncated)
                        evidence_present += 1
                        evidence_truncated += int(truncated > 0)
                        decoded_by_key[key] += 1
                    elif truncated:
                        row.setdefault("evidence_oversized_fields", []).append(key)
                        row["evidence_truncated_char_count"] = row.get("evidence_truncated_char_count", 0) + truncated
                        counts[key + "__oversized_skipped"] += 1
                    pos = end
                elif key in ENUM_TOP:
                    end = _skip_value(data, value_start)
                    ok, value = decode_code(data, value_start, end)
                    if ok:
                        row[ENUM_MAP.get(key, key)] = value
                        decoded_by_key[key] += 1
                    else:
                        counts[key + "__invalid_domain"] += 1
                    pos = end
                elif key in CODE_LIST_TOP:
                    end = _skip_value(data, value_start)
                    ok, value = decode_code(data, value_start, end, allow_list=True)
                    if ok:
                        row[key] = value
                        decoded_by_key[key] += 1
                    else:
                        counts[key + "__invalid_domain"] += 1
                    pos = end
                elif key == "unit_tuple":
                    tuple_meta: dict[str, tuple[int, int, int]] = {}
                    pos = scan_unit_tuple(data, value_start, row, tuple_meta, counts)
                    for nested_key, span in tuple_meta.items():
                        evidence_spans[nested_key] = span
                        evidence_present += 1
                        evidence_truncated += int(span[2] > 0)
                else:
                    pos = _skip_value(data, value_start)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("top_level_separator_missing")
                pos = _space(data, pos + 1)
            if evidence_spans:
                spans = [value[:2] for value in evidence_spans.values()]
                row["source_evidence_sha256"] = hashlib.sha256(b"".join(data[a:b] for a, b in spans)).hexdigest()
                row["evidence_fields"] = sorted(evidence_spans)
                row["evidence_truncated_char_count"] = row.get("evidence_truncated_char_count", 0) + sum(v[2] for v in evidence_spans.values())
                row["source_json_path"] = f"modeling_dataset.json#/records/{idx}"
                row["source_byte_start"] = min(a for a, _ in spans)
                row["source_byte_end"] = max(b for _, b in spans)
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    out_tmp.replace(output_packet)
    result = {
        "schema_version": "avm.full-population-qa.target-evidence-access-receipt.v2", "phase": "NON_HELDOUT_TARGET_EVIDENCE_GENERATION", "status": "PASS",
        "source_sha256": SOURCE_SHA256, "partition_contract_sha256": CONTRACT_SHA256,
        "source_bytes": SOURCE.stat().st_size, "target_evidence_sha256": sha(output_packet),
        "target_rows": len(records) - protected_skipped, "protected_rows": protected_skipped,
        "protected_target_decode_count": 0, "protected_raw_text_or_evidence_decode_count": 0,
        "all_model_prediction_or_performance_decode_count": 0,
        "decoded_field_counts": dict(sorted(decoded_by_key.items())),
        "invalid_domain_field_counts": dict(sorted(counts.items())),
        "bounded_evidence_fields_decoded": evidence_present,
        "bounded_evidence_fields_truncated": evidence_truncated,
        "max_evidence_chars": MAX_EVIDENCE_CHARS,
        "scope_manifest_sha256": sha(scope_manifest), "covariate_packet_sha256": sha(covariate_packet),
        "covariate_receipt_sha256": sha(covariate_receipt), "generation_gate_sha256": sha(generation_gate),
        "target_key_allowlist": FIELD_ALLOWLIST,
        "permitted_row_index_set_sha256": index_hash,
        "protected_key_scan_decode_count": 0,
        "producer_code_sha256": sha(Path(__file__)),
        "identity_rows_sha256": sha(identity_rows), "covariate_review_sha256": sha(covariate_review),
        "alias_scope_review_sha256": sha(alias_review),
        "output_packet_path": output_packet.as_posix(),
        "current_value_source_sha256": current_source_hashes,
        "current_value_source_rows": len(current_values),
        "current_value_fields_decoded": dict(sorted(current_decode_counts.items())),
        "current_state_overlay_sha256": sha(current_overlay),
        "current_state_overlay_review_sha256": sha(current_overlay_review),
    }
    receipt_tmp = output_receipt.with_name(output_receipt.name + ".tmp." + uuid.uuid4().hex)
    receipt_tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    receipt_tmp.replace(output_receipt)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariate-packet", type=Path, required=True)
    parser.add_argument("--covariate-receipt", type=Path, required=True)
    parser.add_argument("--scope-manifest", type=Path, required=True)
    parser.add_argument("--alias-review", type=Path, required=True)
    parser.add_argument("--covariate-review", type=Path, required=True)
    parser.add_argument("--identity-rows", type=Path, required=True)
    parser.add_argument("--current-overlay", type=Path, required=True)
    parser.add_argument("--current-overlay-receipt", type=Path, required=True)
    parser.add_argument("--current-overlay-review", type=Path, required=True)
    parser.add_argument("--generation-gate", type=Path, required=True)
    parser.add_argument("--output-packet", type=Path, required=True)
    parser.add_argument("--output-receipt", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
