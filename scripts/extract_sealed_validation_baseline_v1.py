"""Identity-first extraction of frozen validation labels for QA comparison only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import data_v2_safe_loader as identity_loader
from data_v2_safe_loader import _decoded_string, _identity_value, _skip_value, _space, index_records

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "mentor_submission/avm_research_v1/data/upstream/core_train_validation.json"
PARTITION_CONTRACT = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
IDENTITY_LOADER_CODE = Path(identity_loader.__file__).resolve()
BASELINE_SHA256 = "ae15338180021bb444371a67ceafed958e5836553927db2396f247bfb9eebbbd"
PARTITION_SHA256 = "88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c"
ALLOWED_FIELDS = ["asking_price_vnd", "area_m2"]
JSON_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
INVALID = object()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def number_or_null(data: mmap.mmap, start: int, end: int) -> int | float | None | object:
    while start < end and data[start] in b" \t\r\n":
        start += 1
    while end > start and data[end - 1] in b" \t\r\n":
        end -= 1
    size = end - start
    if size == 4 and data[start:end] == b"null":
        return None
    if size < 1 or size > 128:
        return INVALID
    token = bytes(data[start:end])
    if not JSON_NUMBER.fullmatch(token):
        return INVALID
    try:
        if b"." not in token and b"e" not in token.lower():
            return int(token)
        value = float(token)
    except (ValueError, OverflowError):
        return INVALID
    return value if math.isfinite(value) else INVALID


def _heldout_ids(partitions: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    validation = {r["observation_id"] for r in partitions if r.get("partition") == "validation"}
    test = {r["observation_id"] for r in partitions if r.get("partition") == "test"}
    if len(validation) != 949 or len(test) != 1242 or validation & test:
        raise ValueError("frozen_partition_identity_scope_mismatch")
    return validation, test


def run(*, gate_path: Path, rule_freeze: Path, output_packet: Path, output_receipt: Path) -> dict[str, Any]:
    gate = read_json(gate_path)
    if (gate.get("schema_version") != "avm.full-population-qa.access-gate.v1"
            or gate.get("status") != "PASS"
            or gate.get("phase") != "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION"
            or gate.get("target_decode_authorized") is not True):
        raise ValueError("sealed_validation_baseline_gate_not_pass")
    if gate.get("permitted_record_count") != 949 or gate.get("test_baseline_decode_authorized") is not False:
        raise ValueError("baseline_gate_scope_invalid")
    for key, path in (("producer_code", Path(__file__)), ("identity_loader_code", IDENTITY_LOADER_CODE),
                      ("baseline_file", BASELINE), ("partition_contract", PARTITION_CONTRACT),
                      ("rule_freeze_manifest", rule_freeze)):
        pin = gate.get(key)
        if not isinstance(pin, dict) or pin.get("sha256") != sha(path):
            raise ValueError(f"baseline_gate_pin_mismatch:{key}")
        if key == "baseline_file" and pin.get("byte_count") != path.stat().st_size:
            raise ValueError("baseline_file_size_mismatch")
    if sha(BASELINE) != BASELINE_SHA256 or sha(PARTITION_CONTRACT) != PARTITION_SHA256:
        raise ValueError("baseline_source_hash_mismatch")
    if gate.get("allowed_field_paths") != ALLOWED_FIELDS:
        raise ValueError("baseline_allowed_fields_mismatch")
    frozen = read_json(rule_freeze)
    if (frozen.get("schema_version") != "avm.full-population-qa.rule-freeze.v1"
            or frozen.get("status") != "PASS"
            or frozen.get("phase") != "FROZEN_BEFORE_HELDOUT_TARGET_DECODE"
            or frozen.get("baseline_validation_source_sha256") != BASELINE_SHA256
            or frozen.get("baseline_validation_decode_count") != 949
            or frozen.get("test_baseline_decode_count") != 0):
        raise ValueError("rule_freeze_does_not_bind_validation_baseline_scope")
    contract = read_json(PARTITION_CONTRACT)
    validation_ids, test_ids = _heldout_ids(contract["records"])
    ids_hash = hashlib.sha256(("\n".join(sorted(validation_ids)) + "\n").encode("utf-8")).hexdigest()
    if gate.get("validation_observation_ids_sha256") != ids_hash or frozen.get("validation_observation_ids_sha256") != ids_hash:
        raise ValueError("validation_direct_id_hash_mismatch")

    indexed = index_records(BASELINE)
    baseline_by_id: dict[str, int] = {}
    for index, record in enumerate(indexed):
        obs = record.identity.get("observation_id")
        if not isinstance(obs, str) or obs in baseline_by_id:
            raise ValueError("sealed_baseline_duplicate_or_missing_identity")
        if obs in validation_ids:
            baseline_by_id[obs] = index
    if len(indexed) != 5021 or set(baseline_by_id) != validation_ids:
        raise ValueError("sealed_validation_baseline_identity_coverage_mismatch")
    index_hash = hashlib.sha256(json.dumps(sorted(baseline_by_id.values()), separators=(",", ":")).encode("ascii")).hexdigest()
    if gate.get("permitted_row_index_set_sha256") != index_hash:
        raise ValueError("baseline_gate_row_index_set_mismatch")
    if output_packet.exists() or output_receipt.exists():
        raise FileExistsError("sealed baseline output exists; refusing overwrite")

    output_packet.parent.mkdir(parents=True, exist_ok=True)
    output_receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_packet.with_name(output_packet.name + ".tmp." + uuid.uuid4().hex)
    decoded: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    with BASELINE.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data, tmp.open("w", encoding="utf-8", newline="\n") as out:
        for obs, index in sorted(baseline_by_id.items()):
            record = indexed[index]
            row = {"observation_id": obs, "partition": "validation", "baseline_source_path": BASELINE.relative_to(ROOT).as_posix(),
                   "baseline_source_sha256": BASELINE_SHA256, "baseline_record_index": index,
                   "baseline_asking_price_vnd": None, "baseline_area_m2": None}
            seen: set[str] = set()
            pos = _space(data, record.start + 1)
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                if key in seen:
                    raise ValueError(f"sealed_baseline_duplicate_key:{index}:{key}")
                seen.add(key)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("sealed_baseline_top_level_colon_missing")
                value_start = _space(data, pos + 1)
                if key == "observation_id":
                    value, pos = _identity_value(data, value_start)
                    if value != obs:
                        raise ValueError("sealed_baseline_observation_identity_mismatch")
                elif key in ALLOWED_FIELDS:
                    end = _skip_value(data, value_start)
                    value = number_or_null(data, value_start, end)
                    out_key = "baseline_asking_price_vnd" if key == "asking_price_vnd" else "baseline_area_m2"
                    if value is INVALID:
                        missing[key + "__invalid"] += 1
                    else:
                        row[out_key] = value
                        decoded[key] += 1
                    pos = end
                else:
                    pos = _skip_value(data, value_start)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("sealed_baseline_top_level_separator_missing")
                pos = _space(data, pos + 1)
            for field, key in (("asking_price_vnd", "baseline_asking_price_vnd"), ("area_m2", "baseline_area_m2")):
                if field not in seen:
                    missing[field + "__not_present"] += 1
            row["field_coverage"] = {field: ("PRESENT" if field in seen else "NOT_PRESENT") for field in ALLOWED_FIELDS}
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(output_packet)
    result = {
        "schema_version": "avm.full-population-qa.sealed-validation-baseline-receipt.v1",
        "status": "PASS", "phase": "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION",
        "baseline_source_sha256": BASELINE_SHA256, "partition_contract_sha256": PARTITION_SHA256,
        "producer_code_sha256": sha(Path(__file__)), "identity_loader_code_sha256": sha(IDENTITY_LOADER_CODE),
        "rule_freeze_manifest_sha256": sha(rule_freeze), "generation_gate_sha256": sha(gate_path),
        "validation_baseline_rows": 949, "test_baseline_rows": 0, "test_targets_decoded": 0,
        "decoded_field_counts": dict(sorted(decoded.items())), "missing_or_invalid_field_counts": dict(sorted(missing.items())),
        "validation_observation_ids_sha256": ids_hash, "selected_row_index_set_sha256": index_hash,
        "output_packet_path": output_packet.as_posix(), "output_packet_sha256": sha(output_packet),
        "free_text_or_unknown_field_decode_count": 0, "prediction_or_performance_decode_count": 0,
    }
    receipt_tmp = output_receipt.with_name(output_receipt.name + ".tmp." + uuid.uuid4().hex)
    receipt_tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    receipt_tmp.replace(output_receipt)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--rule-freeze", type=Path, required=True)
    parser.add_argument("--output-packet", type=Path, required=True)
    parser.add_argument("--output-receipt", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
