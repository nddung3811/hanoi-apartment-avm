"""Create a versioned Phase 3A protocol repair without changing study semantics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from avm.diagnostics.strict_json import strict_json_load

ROOT = Path(__file__).resolve().parents[1]
ATTEMPT1_REL = Path(
    "reports/avm/phase3a_furniture_recovery/run_20261011/analysis/"
    "frozen_analysis_plan.json"
)
ATTEMPT2_REL = Path(
    "reports/avm/phase3a_furniture_recovery/run_20261011/analysis/"
    "frozen_analysis_plan_v2.json"
)
LINEAGE_REL = Path(
    "reports/avm/phase3a_furniture_recovery/run_20261011/analysis/"
    "protocol_lineage_v2.json"
)
ABORT_REL = Path(
    "reports/avm/phase3a_furniture_recovery/run_20261011/attempts/"
    "attempt_001_abort_record.json"
)
ATTEMPT1_SHA256 = "cf68288f046046aba66ca1e58b5c1842c15f0a17c856253867c39230075abe2a"


class JSONObjectPairs(list):
    """Marker preserving JSON object pairs, including duplicate entries."""


def _to_unique_dict(value: Any, *, path: str = "$") -> Any:
    if isinstance(value, JSONObjectPairs):
        result: dict[str, Any] = {}
        for key, child in value:
            if key in result:
                raise ValueError(f"duplicate_key_outside_repaired_status:{path}.{key}")
            result[key] = _to_unique_dict(child, path=f"{path}.{key}")
        return result
    if isinstance(value, list):
        return [
            _to_unique_dict(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    return value


def _canonical_sha(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    import json as json_module

    source = ROOT / ATTEMPT1_REL
    source_bytes = source.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    if source_sha256 != ATTEMPT1_SHA256:
        raise SystemExit(f"attempt1_hash_mismatch:{source_sha256}")

    original_pairs = json_module.loads(
        source_bytes.decode("utf-8"), object_pairs_hook=JSONObjectPairs
    )
    if not isinstance(original_pairs, JSONObjectPairs):
        raise SystemExit("attempt1_root_must_be_object")
    status_pairs = [(key, value) for key, value in original_pairs if key == "status"]
    if len(status_pairs) != 2:
        raise SystemExit(f"expected_two_status_pairs:{len(status_pairs)}")
    freeze_status, decision_status = (
        status_pairs[0][1],
        _to_unique_dict(status_pairs[1][1]),
    )
    if freeze_status != "FROZEN_BEFORE_CANDIDATE_FIT":
        raise SystemExit(f"unexpected_first_status_pair:{freeze_status!r}")
    if not isinstance(decision_status, dict) or set(decision_status) != {
        "allowed",
        "basis",
        "forbidden",
        "next_experiment",
    }:
        raise SystemExit("unexpected_second_status_pair_shape")

    repaired: dict[str, Any] = {}
    for key, value in original_pairs:
        if key == "status":
            continue
        if key in repaired:
            raise SystemExit(f"duplicate_non_status_root_key:{key}")
        repaired[key] = _to_unique_dict(value, path=f"$.{key}")
    repaired["schema_version"] = "avm.phase3a-furniture-analysis-plan.v2"
    repaired["freeze_status"] = freeze_status
    repaired["decision_status"] = decision_status

    old_semantics = {
        key: _to_unique_dict(value, path=f"$.{key}")
        for key, value in original_pairs
        if key not in {"status", "schema_version"}
    }
    new_semantics = {
        key: value
        for key, value in repaired.items()
        if key not in {"freeze_status", "decision_status", "schema_version"}
    }
    old_semantics_sha256 = _canonical_sha(old_semantics)
    new_semantics_sha256 = _canonical_sha(new_semantics)
    if old_semantics_sha256 != new_semantics_sha256:
        raise SystemExit("modeling_semantics_changed_during_protocol_repair")

    attempt2 = ROOT / ATTEMPT2_REL
    attempt2.parent.mkdir(parents=True, exist_ok=True)
    attempt2.write_text(
        json.dumps(repaired, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    parsed_attempt2 = strict_json_load(attempt2)
    if parsed_attempt2 != repaired:
        raise SystemExit("attempt2_strict_roundtrip_mismatch")
    attempt2_bytes = attempt2.read_bytes()
    attempt2_sha256 = hashlib.sha256(attempt2_bytes).hexdigest()
    script_path = ROOT / "scripts/repair_phase3a_protocol_v2.py"
    script_sha256 = hashlib.sha256(script_path.read_bytes()).hexdigest()
    validator_path = ROOT / "src/avm/diagnostics/strict_json.py"
    validator_sha256 = hashlib.sha256(validator_path.read_bytes()).hexdigest()
    validator_test_path = ROOT / "tests/test_strict_json.py"
    validator_test_sha256 = hashlib.sha256(validator_test_path.read_bytes()).hexdigest()
    abort_path = ROOT / ABORT_REL
    abort_record = strict_json_load(abort_path)
    if (
        abort_record.get("attempt_status") != "ABORTED_BEFORE_FIT_PROTOCOL_ERROR"
        or abort_record.get("fit_count") != 0
    ):
        raise SystemExit("attempt1_abort_record_status_or_fit_count_invalid")
    abort_sha256 = hashlib.sha256(abort_path.read_bytes()).hexdigest()

    lineage = {
        "schema_version": "avm.phase3a-protocol-lineage.v2",
        "attempts": [
            {
                "attempt": 1,
                "plan_path": ATTEMPT1_REL.as_posix(),
                "plan_sha256": source_sha256,
                "status_pairs_extracted_in_order": [
                    {"key": "status", "value": freeze_status},
                    {"key": "status", "value": decision_status},
                ],
                "decision_status": "ABORTED_BEFORE_FIT_PROTOCOL_ERROR",
                "fit_count": 0,
                "preserved_unmodified": True,
                "abort_record_path": ABORT_REL.as_posix(),
                "abort_record_sha256": abort_sha256,
            },
            {
                "attempt": 2,
                "plan_path": ATTEMPT2_REL.as_posix(),
                "plan_sha256": attempt2_sha256,
                "freeze_status": parsed_attempt2["freeze_status"],
                "decision_status": parsed_attempt2["decision_status"],
                "fit_count": 0,
                "strict_json_validation": "PASS",
            },
        ],
        "protocol_repair": {
            "changed_schema_only": True,
            "status_fields_renamed": {
                "status_pair_1": "freeze_status",
                "status_pair_2": "decision_status",
            },
            "modeling_semantics_diff": "NONE",
            "old_modeling_semantics_sha256": old_semantics_sha256,
            "new_modeling_semantics_sha256": new_semantics_sha256,
            "attempt1_status_pairs_preserved_for_audit": True,
        },
        "schema_audit": {
            "schema_version": parsed_attempt2["schema_version"],
            "freeze_status_field": "freeze_status",
            "decision_status_field": "decision_status",
            "generic_status_field_present": "status" in parsed_attempt2,
            "duplicate_keys_at_any_depth": "rejected by strict_json_load",
            "strict_json_roundtrip": "PASS",
        },
        "repair_code": {
            "path": "scripts/repair_phase3a_protocol_v2.py",
            "sha256": script_sha256,
        },
        "duplicate_key_validator": {
            "path": "src/avm/diagnostics/strict_json.py",
            "sha256": validator_sha256,
            "test_path": "tests/test_strict_json.py",
            "test_sha256": validator_test_sha256,
        },
    }
    lineage_path = ROOT / LINEAGE_REL
    lineage_path.write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    strict_json_load(lineage_path)
    if hashlib.sha256(source.read_bytes()).hexdigest() != ATTEMPT1_SHA256:
        raise SystemExit("attempt1_was_modified")
    print(
        json.dumps(
            {
                "attempt1_sha256": source_sha256,
                "attempt2_path": ATTEMPT2_REL.as_posix(),
                "attempt2_sha256": attempt2_sha256,
                "lineage_path": LINEAGE_REL.as_posix(),
                "lineage_sha256": hashlib.sha256(lineage_path.read_bytes()).hexdigest(),
                "modeling_semantics_diff": "NONE",
                "fit_count": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
