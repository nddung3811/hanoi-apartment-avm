"""Identity-first target evidence producer for the frozen 10,216-row QA scope.

It decodes financial values only for the exact current 8,025 IDs plus direct
validation/test IDs (949 + 1,242); alias-only protected rows remain skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import data_v2_safe_loader as identity_loader
import qa_ruleset_freeze as freeze_validator
import run_avm_full_population_target_evidence_v2 as current_base
import run_avm_full_population_heldout_target_evidence_v1 as heldout_base
from data_v2_safe_loader import _decoded_string, _identity_value, _skip_value, _space, index_records

ROOT = Path(__file__).resolve().parents[1]
SOURCE = heldout_base.SOURCE
SOURCE_SHA256 = heldout_base.SOURCE_SHA256
CONTRACT = heldout_base.PARTITION_CONTRACT
CONTRACT_SHA256 = heldout_base.CONTRACT_SHA256
IDENTITY_LOADER = Path(identity_loader.__file__).resolve()
CURRENT_BASE = Path(current_base.__file__).resolve()
HELDOUT_BASE = Path(heldout_base.__file__).resolve()
SCHEMA = "avm.full-population-qa.target-evidence-scope10216.v1"
FIELD_ALLOWLIST = heldout_base.FIELD_ALLOWLIST
MAX_EVIDENCE = heldout_base.MAX_EVIDENCE_CHARS
DEV_FILE_SHA = current_base.CURRENT_VALUE_SHA256[7023]
RESEARCH_FILE_SHA = current_base.CURRENT_VALUE_SHA256[1002]
_MISSING = object()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _hash_ids(ids: set[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode("utf-8")).hexdigest()


def _scan_current_values(path: Path, expected_count: int, expected_ids: set[str],
                         cov_by_obs: dict[str, dict[str, Any]], invalid_counts: Counter[str]) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = 0
        while start < len(data):
            end_line = data.find(b"\n", start)
            if end_line < 0:
                end_line = len(data)
            pos = _space(data, start)
            if pos >= end_line:
                start = end_line + 1
                continue
            if data[pos] != ord("{"):
                raise ValueError("current_source_row_not_object")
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
                vstart = _space(data, cursor + 1)
                vend = _skip_value(data, vstart)
                if key in {"observation_id", "source_listing_id", "property_cluster_id"}:
                    identity[key] = _identity_value(data, vstart)[0]
                cursor = _space(data, vend)
                if data[cursor] == ord("}"):
                    break
                if data[cursor] != ord(","):
                    raise ValueError("current_source_separator_missing")
                cursor = _space(data, cursor + 1)
            obs = identity.get("observation_id")
            if obs not in expected_ids or obs in values:
                raise ValueError("current_source_id_outside_or_duplicate")
            cov = cov_by_obs.get(obs)
            if cov is None or cov.get("heldout_masked") is not False:
                raise ValueError("current_source_id_absent_or_protected")
            if any(identity.get(k) != cov.get(k) for k in ("observation_id", "source_listing_id", "property_cluster_id")):
                raise ValueError("current_source_identity_tuple_mismatch")

            selected = {"asking_price_vnd": None, "area_m2": None}
            cursor = _space(data, pos + 1)
            while data[cursor] != ord("}"):
                key, cursor = _decoded_string(data, cursor)
                cursor = _space(data, cursor)
                if data[cursor] != ord(":"):
                    raise ValueError("current_source_colon_missing_second_pass")
                vstart = _space(data, cursor + 1)
                vend = _skip_value(data, vstart)
                if key in selected:
                    value = heldout_base._number_or_null(data, vstart, vend)
                    if value is heldout_base._INVALID:
                        # A malformed allowed value is retained as missing; no arbitrary decode occurs.
                        selected[key] = None
                        invalid_counts[key] += 1
                    else:
                        selected[key] = value
                cursor = _space(data, vend)
                if data[cursor] == ord("}"):
                    break
                cursor = _space(data, cursor + 1)
            values[obs] = selected
            start = end_line + 1
    if set(values) != expected_ids or len(values) != expected_count:
        raise ValueError("current_source_value_identity_coverage_mismatch")
    return values


def run(*, gate: Path, covariate_packet: Path, covariate_receipt: Path,
        covariate_review: Path, scope_manifest: Path, identity_rows: Path,
        current_overlay: Path, current_overlay_receipt: Path, current_overlay_review: Path,
        development_rows: Path, research_rows: Path, rule_freeze: Path,
        output_packet: Path, output_receipt: Path) -> dict[str, Any]:
    authorization = read_json(gate)
    if (authorization.get("schema_version") != "avm.full-population-qa.access-gate.v1"
            or authorization.get("status") != "PASS"
            or authorization.get("phase") != "FINAL_SCOPE10216_TARGET_EVIDENCE_GENERATION"
            or authorization.get("authorization_state") != "ROOT_GO"
            or authorization.get("target_decode_authorized") is not True):
        raise ValueError("scope10216_generation_gate_not_pass")
    if (authorization.get("permitted_record_count") != 10216
            or authorization.get("protected_record_count") != 2196
            or authorization.get("current_record_count") != 8025
            or authorization.get("validation_record_count") != 949
            or authorization.get("test_record_count") != 1242):
        raise ValueError("scope10216_generation_gate_count_mismatch")
    pins = {
        "producer_code": Path(__file__), "identity_loader_code": IDENTITY_LOADER,
        "current_target_base_code": CURRENT_BASE, "heldout_target_base_code": HELDOUT_BASE,
        "source_file": SOURCE, "partition_contract": CONTRACT,
        "covariate_packet": covariate_packet, "covariate_receipt": covariate_receipt,
        "covariate_review": covariate_review, "protected_scope_manifest": scope_manifest,
        "source_identity_rows": identity_rows, "current_state_overlay": current_overlay,
        "current_state_overlay_receipt": current_overlay_receipt,
        "current_state_overlay_review": current_overlay_review,
        "development_value_source": development_rows, "research_value_source": research_rows,
        "rule_freeze_manifest": rule_freeze,
    }
    for key, path in pins.items():
        pin = authorization.get(key)
        if not isinstance(pin, dict) or pin.get("sha256") != sha(path):
            raise ValueError(f"scope10216_generation_pin_mismatch:{key}")
        if key == "source_file" and pin.get("byte_count") != path.stat().st_size:
            raise ValueError("source_file_byte_count_mismatch")
    if (sha(SOURCE) != SOURCE_SHA256 or sha(CONTRACT) != CONTRACT_SHA256
            or authorization.get("source_sha256") != SOURCE_SHA256
            or authorization.get("partition_contract_sha256") != CONTRACT_SHA256):
        raise ValueError("scope10216_source_or_contract_hash_mismatch")
    if authorization.get("field_allowlist") != FIELD_ALLOWLIST or authorization.get("maximum_snippet_characters") != MAX_EVIDENCE:
        raise ValueError("scope10216_target_field_allowlist_mismatch")
    if authorization.get("protected_target_decode_authorized") is not False or authorization.get("outside_scope_target_decode_count") != 0:
        raise ValueError("scope10216_protected_or_outside_scope_guard_missing")

    freeze = freeze_validator.validate_freeze(rule_freeze)
    if (freeze.get("source_sha256") != SOURCE_SHA256
            or freeze.get("partition_contract_sha256") != CONTRACT_SHA256
            or freeze.get("final_scope_observation_ids_sha256") != authorization.get("final_scope_observation_ids_sha256")
            or authorization.get("qa_ruleset_sha256") != freeze.get("ruleset_sha256")):
        raise ValueError("frozen_scope_ruleset_mismatch")

    covreceipt = read_json(covariate_receipt)
    covreview = read_json(covariate_review)
    if (covreceipt.get("status") != "PASS" or covreceipt.get("phase") != "COVARIATE_ONLY"
            or covreceipt.get("inventory_sha256") != sha(covariate_packet)
            or covreceipt.get("source_sha256") != SOURCE_SHA256
            or covreceipt.get("partition_contract_sha256") != CONTRACT_SHA256
            or covreceipt.get("all_target_decode_count") != 0
            or covreceipt.get("all_free_text_or_evidence_decode_count") != 0
            or covreview.get("status") != "PASS"
            or covreview.get("pins", {}).get("covariate_inventory_sha256") != sha(covariate_packet)):
        raise ValueError("covariate_inputs_not_independently_passed")
    manifest = read_json(scope_manifest)
    if manifest.get("source_sha256") != SOURCE_SHA256 or manifest.get("partition_contract_sha256") != CONTRACT_SHA256:
        raise ValueError("protected_scope_manifest_hash_mismatch")
    contract = read_json(CONTRACT)
    partition_by_obs: dict[str, str] = {}
    for row in contract.get("records", []):
        obs, partition = row.get("observation_id"), row.get("partition")
        if not isinstance(obs, str) or partition not in {"train", "validation", "test"} or obs in partition_by_obs:
            raise ValueError("partition_contract_identity_invalid")
        partition_by_obs[obs] = partition
    heldout_ids = {obs for obs, p in partition_by_obs.items() if p in {"validation", "test"}}
    val_ids = {obs for obs, p in partition_by_obs.items() if p == "validation"}
    test_ids = {obs for obs, p in partition_by_obs.items() if p == "test"}
    if len(heldout_ids) != 2191 or len(val_ids) != 949 or len(test_ids) != 1242:
        raise ValueError("partition_contract_counts_invalid")
    if authorization.get("heldout_direct_observation_ids_sha256") != _hash_ids(heldout_ids):
        raise ValueError("generation_gate_direct_heldout_identity_hash_mismatch")

    cov_rows: dict[int, dict[str, Any]] = {}
    cov_by_obs: dict[str, dict[str, Any]] = {}
    with covariate_packet.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            cov = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            idx, obs = cov.get("record_index"), cov.get("observation_id")
            if not isinstance(idx, int) or isinstance(idx, bool) or idx in cov_rows or not isinstance(obs, str) or obs in cov_by_obs:
                raise ValueError(f"covariate_identity_or_index_invalid:{line_number}")
            if cov.get("source_sha256") != SOURCE_SHA256:
                raise ValueError("covariate_source_hash_mismatch")
            cov_rows[idx], cov_by_obs[obs] = cov, cov
    if len(cov_rows) != 11495:
        raise ValueError("covariate_population_row_count_mismatch")
    currentoverlay = read_json(current_overlay_receipt)
    currentreview = read_json(current_overlay_review)
    if (currentoverlay.get("overlay_sha256") != sha(current_overlay)
            or currentreview.get("status") != "PASS_TARGET_FREE_IDENTITY_AND_MEMBERSHIP_ONLY"
            or currentreview.get("overlay_sha256") != sha(current_overlay)
            or currentreview.get("receipt_sha256") != sha(current_overlay_receipt)):
        raise ValueError("current_overlay_not_reviewed_pass")
    overlay: dict[str, dict[str, Any]] = {}
    allowed_overlay_keys = {"observation_id", "source_match", "protected", "overlay_sources", "current_population_group",
                            "selected_for_development", "fold_id", "current_status", "prior_population_group",
                            "prior_modeling_group", "prior_decision", "prior_disposition", "quarantine_status",
                            "quarantine_source_listing_id", "quarantine_source_snapshot_sha256", "applied_correction_history"}
    with current_overlay.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            item = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            obs = item.get("observation_id") if isinstance(item, dict) else None
            if not isinstance(obs, str) or obs in overlay or set(item) - allowed_overlay_keys:
                raise ValueError(f"overlay_row_schema_or_identity_invalid:{line_number}")
            if item.get("source_match") is not True or item.get("protected") is not False:
                raise ValueError("overlay_identity_proof_invalid")
            overlay[obs] = item
    current_ids = {obs for obs, item in overlay.items()
                   if item.get("selected_for_development") is True
                   or (item.get("selected_for_development") is False and item.get("current_population_group") == "new_clean")}
    if len(current_ids) != 8025 or not current_ids <= set(cov_by_obs):
        raise ValueError("current_membership_not_exact_8025")
    if current_ids & heldout_ids:
        raise ValueError("current_membership_overlaps_heldout_partitions")
    action_ids = current_ids | heldout_ids
    if len(action_ids) != 10216 or _hash_ids(action_ids) != freeze.get("final_scope_observation_ids_sha256"):
        raise ValueError("final_action_scope_id_union_mismatch")
    direct_protected = set(manifest.get("protected_observation_ids", []))
    if direct_protected != heldout_ids:
        raise ValueError("protected_manifest_direct_heldout_ids_mismatch")
    masked_ids = {obs for obs, row in cov_by_obs.items() if row.get("heldout_masked") is True}
    if len(masked_ids) != 2196 or not heldout_ids <= masked_ids or len(masked_ids - heldout_ids) != 5:
        raise ValueError("protected_alias_mask_expected_2196_direct2191_alias5")
    if any(cov_by_obs[obs].get("heldout_masked") is not False for obs in current_ids):
        raise ValueError("current_membership_must_be_unprotected")

    dev_ids = {obs for obs in current_ids if overlay[obs].get("selected_for_development") is True}
    research_ids = current_ids - dev_ids
    if len(dev_ids) != 7023 or len(research_ids) != 1002:
        raise ValueError("current_dev_research_counts_mismatch")
    current_invalid: Counter[str] = Counter()
    dev_values = _scan_current_values(development_rows, 7023, dev_ids, cov_by_obs, current_invalid)
    research_values = _scan_current_values(research_rows, 1002, research_ids, cov_by_obs, current_invalid)
    current_values = {**dev_values, **research_values}
    if len(current_values) != 8025 or sha(development_rows) != DEV_FILE_SHA or sha(research_rows) != RESEARCH_FILE_SHA:
        raise ValueError("current_value_files_not_exact_reviewed_cohorts")

    records = index_records(SOURCE)
    if len(records) != 11495 or set(cov_rows) != set(range(11495)):
        raise ValueError("source_identity_index_population_mismatch")
    identity_by_index: dict[int, dict[str, Any]] = {}
    with identity_rows.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            index = row.get("record_index")
            if not isinstance(index, int) or isinstance(index, bool) or index in identity_by_index:
                raise ValueError(f"identity_index_invalid:{line_number}")
            identity_by_index[index] = row
    if set(identity_by_index) != set(range(11495)):
        raise ValueError("identity_rows_not_full_population")
    selected: dict[int, str] = {}
    for index, record in enumerate(records):
        cov = cov_rows[index]
        if record.identity != {k: cov.get(k) for k in ("observation_id", "source_listing_id", "property_cluster_id")}:
            raise ValueError(f"source_identity_covariate_mismatch:{index}")
        ident = identity_by_index[index]
        if any(ident.get(k) != cov.get(k) for k in ("observation_id", "source_listing_id", "property_cluster_id")):
            raise ValueError(f"identity_packet_mismatch:{index}")
        if ident.get("heldout_masked") != cov.get("heldout_masked"):
            raise ValueError(f"identity_mask_mismatch:{index}")
        obs = cov.get("observation_id")
        if obs in action_ids:
            selected[index] = obs
    if len(selected) != 10216 or set(selected.values()) != action_ids:
        raise ValueError("source_identity_index_scope_mismatch")
    index_set_hash = hashlib.sha256(json.dumps(sorted(selected), separators=(",", ":")).encode("ascii")).hexdigest()
    if authorization.get("permitted_row_index_set_sha256") != index_set_hash:
        raise ValueError("generation_gate_selected_index_hash_mismatch")
    if output_packet.exists() or output_receipt.exists():
        raise FileExistsError("scope10216 target packet or receipt already exists")

    output_packet.parent.mkdir(parents=True, exist_ok=True)
    output_receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_packet.with_name(output_packet.name + ".tmp." + uuid.uuid4().hex)
    decoded: Counter[str] = Counter()
    present: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    evidence_spans_count = 0
    evidence_oversized_count = 0
    try:
        with SOURCE.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data, temporary.open("w", encoding="utf-8", newline="\n") as out:
            for index, obs in sorted(selected.items()):
                cov = cov_rows[index]
                overlay_item = overlay.get(obs, {})
                current = current_values.get(obs)
                row: dict[str, Any] = {
                    "record_index": index, "observation_id": obs,
                    "source_listing_id": cov.get("source_listing_id"), "property_cluster_id": cov.get("property_cluster_id"),
                    "partition": partition_by_obs.get(obs, "current"), "target_origin": "historical_source_record",
                    "current_population_group": overlay_item.get("current_population_group"),
                    "selected_for_development": overlay_item.get("selected_for_development"),
                    "current_status": overlay_item.get("current_status"),
                    "applied_correction_history": overlay_item.get("applied_correction_history", []),
                    "current_asking_price_vnd": current.get("asking_price_vnd") if current else None,
                    "current_area_m2": current.get("area_m2") if current else None,
                    "source_asking_price_vnd": None, "semantic_review_confidence": None,
                    "unit_tuple_price_vnd": None, "unit_tuple_area_m2": None, "unit_tuple_source_row": None,
                    "unit_tuple_extraction_method": None, "unit_tuple_evidence": None,
                }
                evidence_meta: dict[str, tuple[int, int, int]] = {}
                row_present: Counter[str] = Counter()
                pos = _space(data, records[index].start + 1)
                seen: set[str] = set()
                while data[pos] != ord("}"):
                    key, pos = _decoded_string(data, pos)
                    if key in seen:
                        raise ValueError(f"duplicate_source_top_level_key:{index}:{key}")
                    seen.add(key)
                    pos = _space(data, pos)
                    if data[pos] != ord(":"):
                        raise ValueError("source_top_level_colon_missing")
                    value_start = _space(data, pos + 1)
                    if key in {"observation_id", "source_listing_id", "property_cluster_id"}:
                        value, pos = _identity_value(data, value_start)
                        if value != row[key]:
                            raise ValueError(f"source_identity_mismatch:{index}:{key}")
                    elif key in heldout_base.NUMERIC_TOP:
                        end = _skip_value(data, value_start)
                        value = heldout_base._number_or_null(data, value_start, end)
                        row_present[key] += 1
                        if value is not heldout_base._INVALID:
                            output_key = "semantic_review_confidence" if key == "semantic_review_confidence" else "source_asking_price_vnd"
                            row[output_key] = value
                            decoded[key] += 1
                        else:
                            invalid[key] += 1
                        pos = end
                    elif key in heldout_base.ENUM_TOP or key in heldout_base.CODE_LIST_TOP:
                        end = _skip_value(data, value_start)
                        row_present[key] += 1
                        ok, value = heldout_base.decode_code(data, value_start, end, allow_list=key in heldout_base.CODE_LIST_TOP)
                        if ok:
                            row[key] = value
                            decoded[key] += 1
                        else:
                            invalid[key] += 1
                        pos = end
                    elif key == "unit_tuple":
                        pos = heldout_base._scan_unit_tuple(data, value_start, row, evidence_meta, row_present, decoded, invalid)
                        evidence_oversized_count += len(row.get("evidence_oversized_fields", []))
                    else:
                        pos = _skip_value(data, value_start)
                    pos = _space(data, pos)
                    if data[pos] == ord("}"):
                        break
                    if data[pos] != ord(","):
                        raise ValueError("source_top_level_separator_missing")
                    pos = _space(data, pos + 1)
                row["source_json_path"] = f"modeling_dataset.json#/records/{index}"
                row["source_byte_start"] = records[index].start
                row["source_byte_end"] = records[index].end
                row["source_record_sha256"] = heldout_base._span_sha(data, records[index].start, records[index].end)
                row["evidence_fields"] = sorted(evidence_meta)
                row["evidence_spans"] = {k: {"byte_start": a, "byte_end": b, "slice_sha256": heldout_base._span_sha(data, a, b)}
                                         for k, (a, b, _) in sorted(evidence_meta.items())}
                row["field_coverage"] = {k: ("PRESENT" if k in row_present else "NOT_PRESENT") for k in FIELD_ALLOWLIST}
                row["scope_membership"] = "CURRENT" if obs in current_ids else "HELDOUT_" + partition_by_obs[obs].upper()
                row["current_target_status"] = "AVAILABLE" if current else "NOT_IN_CURRENT_VALUE_COHORT"
                row["historical_test_label_status"] = "NO_PRIOR_SEALED_TEST_TARGET_FOUND" if partition_by_obs.get(obs) == "test" else None
                evidence_spans_count += len(evidence_meta)
                present.update(row_present)
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        receipt = {
            "schema_version": "avm.full-population-qa.scope10216-target-evidence-receipt.v1",
            "status": "PASS", "phase": "FINAL_SCOPE10216_TARGET_EVIDENCE_GENERATION",
            "source_sha256": SOURCE_SHA256, "partition_contract_sha256": CONTRACT_SHA256,
            "producer_code_sha256": sha(Path(__file__)), "identity_loader_code_sha256": sha(IDENTITY_LOADER),
            "current_target_base_code_sha256": sha(CURRENT_BASE), "heldout_target_base_code_sha256": sha(HELDOUT_BASE),
            "rule_freeze_manifest_sha256": sha(rule_freeze), "generation_gate_sha256": sha(gate),
            "covariate_packet_sha256": sha(covariate_packet), "covariate_receipt_sha256": sha(covariate_receipt),
            "scope_manifest_sha256": sha(scope_manifest), "identity_rows_sha256": sha(identity_rows),
            "current_overlay_sha256": sha(current_overlay), "development_source_sha256": sha(development_rows),
            "research_source_sha256": sha(research_rows), "permitted_record_count": 10216,
            "current_record_count": 8025, "validation_record_count": 949, "test_record_count": 1242,
            "protected_alias_record_count": 5, "protected_financial_value_decode_count": 0,
            "outside_scope_target_decode_count": 0, "prediction_or_performance_decode_count": 0,
            "selected_direct_observation_ids_sha256": authorization["heldout_direct_observation_ids_sha256"],
            "final_scope_observation_ids_sha256": _hash_ids(action_ids), "selected_row_index_set_sha256": index_set_hash,
            "decoded_source_field_counts": dict(sorted(decoded.items())), "field_presence_counts": dict(sorted(present.items())),
            "invalid_domain_field_counts": {**dict(sorted(invalid.items())), **{"current."+k: v for k, v in sorted(current_invalid.items())}}, "bounded_evidence_count": evidence_spans_count,
            "oversized_evidence_skipped_count": evidence_oversized_count,
            "output_packet_path": output_packet.relative_to(ROOT).as_posix(), "output_packet_sha256": sha(temporary),
            "output_rows": 10216,
        }
        tmp = output_receipt.with_name(output_receipt.name + ".tmp." + uuid.uuid4().hex)
        tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        temporary.replace(output_packet)
        tmp.replace(output_receipt)
        return receipt
    except BaseException:
        for partial in (temporary, locals().get("tmp"), output_packet, output_receipt):
            if partial is not None:
                Path(partial).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gate", "covariate-packet", "covariate-receipt", "covariate-review", "scope-manifest", "identity-rows",
                 "current-overlay", "current-overlay-receipt", "current-overlay-review", "development-rows",
                 "research-rows", "rule-freeze", "output-packet", "output-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(**{key.replace("-", "_"): value for key, value in vars(args).items()}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
