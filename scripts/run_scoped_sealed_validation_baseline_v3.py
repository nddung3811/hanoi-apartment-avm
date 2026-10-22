"""Fail-closed wrapper for the frozen 949-row validation baseline QA read.

This append-only revision validates the immutable nested ROOT_GO reviewer
receipt schema and separately validates the disabled legacy-reader gate.
It emits a reader-compatible access-gate.v1 only after all preflights pass.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import data_v2_safe_loader as identity_loader
import extract_sealed_validation_baseline_v1 as reader
import qa_ruleset_freeze as freeze_validator

ROOT = Path(__file__).resolve().parents[1]
RULESET_SHA256 = "e64c30f5a54c8d734735a647b9464f8a515723a70f7ead837bcd8e2a4ceda662"
RULESET_PATH = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_ruleset_freeze_attempt_002/qa_ruleset_manifest_v1.json"
SCOPE_GATE_PATH = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_ruleset_freeze_attempt_002/qa_root_gate_scope10216_target_generation_root_go_v2.json"
SCOPE_REVIEW_PATH = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_ruleset_freeze_attempt_002/reviewer_scope10216_root_go_gate_v2_luna.json"
SCOPE_GATE_SHA256 = "194832f19bc79b804ca546e9139e3e24be1818ed85ecf2ed491f4ee1c8bd6823"
SCOPE_REVIEW_SHA256 = "6b3373a4076831a8c96b122da23f2c981834cafad54422cc36b028b5420a72b3"
PENDING_BASELINE_GATE = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/sealed_validation_baseline_attempt_001/qa_root_gate_validation_baseline_pending_v8.json"
COMPAT_FREEZE = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/sealed_validation_baseline_attempt_001/sealed_validation_baseline_rule_freeze_compat_v1.json"
VALIDATION_COUNT = 949
TEST_COUNT = 1242
ALLOWED_FIELDS = ["asking_price_vnd", "area_m2"]
ROOT_GO_GATE_SCHEMA = "avm.full-population-qa.validation-baseline-wrapper-gate.v1"
ROOT_GO_REVIEW_SCHEMA = "avm.full-population-qa.validation-baseline-root-go-review.v1"
PENDING_READER_GATE_SCHEMA = "avm.full-population-qa.access-gate.v1"

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def ids_hash(ids: set[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode("utf-8")).hexdigest()

def run(*, gate: Path, gate_review: Path, output_packet: Path, output_receipt: Path, legacy_gate_output: Path) -> dict[str, Any]:
    authorization = read_json(gate)
    gate_review_doc = read_json(gate_review)
    pending = read_json(PENDING_BASELINE_GATE)
    if (pending.get("schema_version") != PENDING_READER_GATE_SCHEMA
            or pending.get("status") != "PASS"
            or pending.get("phase") != "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION"
            or pending.get("authorization_state") != "PENDING_INDEPENDENT_REVIEW_AND_ROOT_GO"
            or pending.get("target_decode_authorized") is not False
            or pending.get("test_baseline_decode_authorized") is not False
            or pending.get("root_go_wrapper_gate_schema") != ROOT_GO_GATE_SCHEMA
            or pending.get("permitted_record_count") != VALIDATION_COUNT
            or pending.get("qa_ruleset_sha256") != RULESET_SHA256
            or pending.get("allowed_field_paths") != ALLOWED_FIELDS
            or pending.get("protected_or_outside_scope_decode_count") != 0):
        raise ValueError("validation_wrapper_pending_reader_gate_not_disabled_or_scope_invalid")
    pending_wrapper_pin = pending.get("wrapper_code", {})
    if (pending_wrapper_pin.get("path") != Path(__file__).resolve().relative_to(ROOT).as_posix()
            or pending_wrapper_pin.get("sha256") != sha(Path(__file__))):
        raise ValueError("validation_wrapper_pending_gate_wrapper_pin_mismatch")
    review_gate = gate_review_doc.get("gate", {})
    review_limits = gate_review_doc.get("review_limits", {})
    if (gate_review_doc.get("schema_version") != ROOT_GO_REVIEW_SCHEMA
            or gate_review_doc.get("status") != "PASS_ROOT_GO_VALIDATION_BASELINE_GATE_REVIEW_TARGET_FREE"
            or review_gate.get("path") != gate.resolve().relative_to(ROOT).as_posix()
            or review_gate.get("sha256") != sha(gate)
            or review_gate.get("schema_version") != ROOT_GO_GATE_SCHEMA
            or review_gate.get("authorization_state") != "ROOT_GO"
            or review_gate.get("target_decode_authorized") is not True
            or review_limits.get("wrapper_executed") is not False
            or review_limits.get("baseline_reader_executed") is not False
            or review_limits.get("target_values_read") is not False
            or review_limits.get("test_target_values_read") is not False):
        raise ValueError("validation_wrapper_gate_review_not_pass")
    if (authorization.get("schema_version") != ROOT_GO_GATE_SCHEMA
            or authorization.get("status") != "PASS"
            or authorization.get("authorization_state") != "ROOT_GO"
            or authorization.get("target_decode_authorized") is not True):
        raise ValueError("validation_wrapper_gate_not_root_go")
    if (authorization.get("qa_ruleset_sha256") != RULESET_SHA256
            or authorization.get("ruleset_manifest_sha256") != sha(RULESET_PATH)
            or sha(SCOPE_GATE_PATH) != SCOPE_GATE_SHA256
            or sha(SCOPE_REVIEW_PATH) != SCOPE_REVIEW_SHA256):
        raise ValueError("validation_wrapper_ruleset_or_scope_gate_pin_mismatch")
    rules = freeze_validator.validate_freeze(RULESET_PATH)
    if rules.get("ruleset_sha256") != RULESET_SHA256:
        raise ValueError("validation_wrapper_ruleset_digest_mismatch")
    scope_gate = read_json(SCOPE_GATE_PATH)
    scope_review = read_json(SCOPE_REVIEW_PATH)
    if (scope_gate.get("authorization_state") != "ROOT_GO"
            or scope_gate.get("target_decode_authorized") is not True
            or scope_gate.get("qa_ruleset_sha256") != RULESET_SHA256
            or scope_review.get("status") != "PASS_ROOT_GO_GATE_REVIEW_TARGET_FREE"
            or scope_review.get("gate_sha256") != SCOPE_GATE_SHA256):
        raise ValueError("validation_wrapper_scope_gate_not_independently_passed")
    expected_review = authorization.get("independent_gate_review", {})
    if (expected_review.get("path") != SCOPE_REVIEW_PATH.relative_to(ROOT).as_posix()
            or expected_review.get("sha256") != SCOPE_REVIEW_SHA256):
        raise ValueError("validation_wrapper_independent_review_pin_mismatch")
    if (authorization.get("permitted_record_count") != VALIDATION_COUNT
            or authorization.get("test_baseline_decode_authorized") is not False
            or authorization.get("test_record_count") != TEST_COUNT
            or authorization.get("allowed_field_paths") != ALLOWED_FIELDS
            or authorization.get("protected_or_outside_scope_decode_count") != 0):
        raise ValueError("validation_wrapper_scope_or_field_allowlist_invalid")
    for key, path in (("wrapper_code", Path(__file__)), ("baseline_reader_code", Path(reader.__file__)),
                      ("identity_loader_code", Path(identity_loader.__file__)), ("baseline_file", reader.BASELINE),
                      ("partition_contract", reader.PARTITION_CONTRACT), ("compat_freeze", COMPAT_FREEZE),
                      ("pending_baseline_gate", PENDING_BASELINE_GATE)):
        pin = authorization.get(key)
        if not isinstance(pin, dict) or pin.get("sha256") != sha(path):
            raise ValueError(f"validation_wrapper_input_pin_mismatch:{key}")
        if key == "baseline_file" and pin.get("byte_count") != path.stat().st_size:
            raise ValueError("validation_wrapper_baseline_size_mismatch")
    compat = read_json(COMPAT_FREEZE)
    if (compat.get("qa_ruleset_sha256") != RULESET_SHA256
            or compat.get("qa_ruleset_manifest_sha256") != sha(RULESET_PATH)
            or compat.get("root_go_gate_sha256") != SCOPE_GATE_SHA256
            or compat.get("allowed_field_paths") != ALLOWED_FIELDS
            or compat.get("baseline_validation_decode_count") != VALIDATION_COUNT
            or compat.get("test_baseline_decode_count") != 0):
        raise ValueError("validation_wrapper_compat_freeze_mismatch")
    # Contract and baseline indexing read identity/partition metadata only.
    contract = read_json(reader.PARTITION_CONTRACT)
    records = contract.get("records")
    if not isinstance(records, list) or len(records) != 6263:
        raise ValueError("validation_wrapper_partition_contract_invalid")
    val_ids = {r.get("observation_id") for r in records if r.get("partition") == "validation"}
    test_ids = {r.get("observation_id") for r in records if r.get("partition") == "test"}
    if len(val_ids) != VALIDATION_COUNT or len(test_ids) != TEST_COUNT or val_ids & test_ids:
        raise ValueError("validation_wrapper_direct_partition_counts_invalid")
    val_hash = ids_hash(val_ids)
    indexed = identity_loader.index_records(reader.BASELINE)
    if len(indexed) != 5021:
        raise ValueError("validation_wrapper_baseline_identity_index_count_invalid")
    found: set[str] = set(); row_indices: list[int] = []
    for index, row in enumerate(indexed):
        obs = row.identity.get("observation_id")
        if obs in val_ids:
            if obs in found:
                raise ValueError("validation_wrapper_duplicate_baseline_identity")
            found.add(obs); row_indices.append(index)
    index_hash = hashlib.sha256(json.dumps(sorted(row_indices), separators=(",", ":")).encode("ascii")).hexdigest()
    if (found != val_ids or authorization.get("validation_observation_ids_sha256") != val_hash
            or authorization.get("permitted_row_index_set_sha256") != index_hash
            or pending.get("validation_observation_ids_sha256") != val_hash
            or pending.get("permitted_row_index_set_sha256") != index_hash):
        raise ValueError("validation_wrapper_identity_or_row_index_hash_mismatch")
    if output_packet.exists() or output_receipt.exists() or legacy_gate_output.exists():
        raise FileExistsError("validation baseline output exists; refusing overwrite")
    # Emit reader-compatible access-gate.v1 only after all preflights pass.
    legacy = {"schema_version": PENDING_READER_GATE_SCHEMA, "status": "PASS",
              "phase": "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION", "target_decode_authorized": True,
              "permitted_record_count": VALIDATION_COUNT, "test_baseline_decode_authorized": False,
              "validation_observation_ids_sha256": val_hash, "permitted_row_index_set_sha256": index_hash,
              "allowed_field_paths": ALLOWED_FIELDS}
    for key, path in (("producer_code", Path(reader.__file__)), ("identity_loader_code", Path(identity_loader.__file__)),
                      ("baseline_file", reader.BASELINE), ("partition_contract", reader.PARTITION_CONTRACT),
                      ("rule_freeze_manifest", COMPAT_FREEZE)):
        rel = path.resolve().relative_to(ROOT).as_posix()
        legacy[key] = {"path": rel, "sha256": sha(path)}
        if key == "baseline_file": legacy[key]["byte_count"] = path.stat().st_size
    legacy_gate_tmp = legacy_gate_output.with_name(legacy_gate_output.name + ".tmp")
    try:
        legacy_gate_tmp.write_text(json.dumps(legacy, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        legacy_gate_tmp.replace(legacy_gate_output)
        result = reader.run(gate_path=legacy_gate_output, rule_freeze=COMPAT_FREEZE,
                            output_packet=output_packet, output_receipt=output_receipt)
        proof = output_receipt.with_name("validation_baseline_wrapper_receipt_v3.json")
        proof.write_text(json.dumps({"schema_version": ROOT_GO_GATE_SCHEMA, "status": "PASS_VALIDATION_BASELINE_WRAPPER",
                                     "qa_ruleset_sha256": RULESET_SHA256, "wrapper_code_sha256": sha(Path(__file__)),
                                     "wrapper_gate_sha256": sha(gate), "pending_reader_gate_sha256": sha(PENDING_BASELINE_GATE),
                                     "legacy_reader_gate_sha256": sha(legacy_gate_output),
                                     "baseline_packet_sha256": sha(output_packet), "baseline_receipt_sha256": sha(output_receipt),
                                     "validation_rows": VALIDATION_COUNT, "test_rows": 0, "test_targets_decoded": 0,
                                     "allowed_field_paths": ALLOWED_FIELDS, "target_fields_read": True},
                                    ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        return {"status": result["status"], "validation_rows": VALIDATION_COUNT, "test_rows": 0,
                "baseline_packet_sha256": sha(output_packet), "baseline_receipt_sha256": sha(output_receipt),
                "wrapper_receipt_path": proof.as_posix(), "wrapper_receipt_sha256": sha(proof)}
    except BaseException:
        for path in (legacy_gate_tmp, legacy_gate_output, output_packet, output_receipt,
                     output_receipt.with_name("validation_baseline_wrapper_receipt_v3.json")):
            Path(path).unlink(missing_ok=True)
        for pattern in (output_packet.name + ".tmp.*", output_receipt.name + ".tmp.*"):
            for path in output_packet.parent.glob(pattern): path.unlink(missing_ok=True)
        raise

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--gate-review", type=Path, required=True)
    p.add_argument("--output-packet", type=Path, required=True)
    p.add_argument("--output-receipt", type=Path, required=True)
    p.add_argument("--legacy-gate-output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(**{k.replace("-", "_"): v for k, v in vars(args).items()}), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
