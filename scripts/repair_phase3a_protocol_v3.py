"""Version the Phase 3A furniture source-locator correction without fitting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from avm.diagnostics.strict_json import strict_json_load

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("reports/avm/phase3a_furniture_recovery/run_20261011")
V2_REL = BASE / "analysis/frozen_analysis_plan_v2.json"
V3_REL = BASE / "analysis/frozen_analysis_plan_v3.json"
LINEAGE_REL = BASE / "analysis/protocol_lineage_v3.json"
ABORT2_REL = BASE / "attempts/attempt_002_abort_record.json"
LEDGER_REL = Path(
    "reports/avm/phase2e_data_adjudication/run_20261011/provenance/"
    "seven_field_row_ledger.jsonl"
)
V2_SHA256 = "3baed67162b613b629ac32ffcc209847a5fbdf182ad869fdf7cf508b525de3ab"
LEDGER_SHA256 = "570f9f0db809edab0c8bbe4e632384286c509243e898e94fc8fa6c06481778f3"
OLD_SOURCE = (
    "Phase 2E pinned corrected F1 field "
    "corrected_covariates.f1_values.listing_furnishing"
)
NEW_SOURCE = (
    "Phase 2E pinned corrected F1 field "
    "corrected_covariates.f1_values.listing_furnishing_claim; exact lineage: "
    "structured_source_candidate.listing_furniture -> "
    "parsed_F1_candidate.features.listing_furnishing_claim -> "
    "approved_F1.f1_values.listing_furnishing_claim -> "
    "corrected_TASK24.f1_values.listing_furnishing_claim"
)
CANONICAL = {
    "fully_furnished",
    "basic_furnishing",
    "unfurnished",
    "furnished_unspecified",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _semantics(plan: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(plan))
    result.pop("schema_version", None)
    result.pop("freeze_status", None)
    result.pop("decision_status", None)
    result["furniture_contract"]["source"] = "<SOURCE_LOCATOR>"
    return result


def _verify_ledger(path: Path) -> dict[str, Any]:
    if _sha(path) != LEDGER_SHA256:
        raise SystemExit(f"phase2e_ledger_hash_mismatch:{_sha(path)}")
    ids: set[str] = set()
    partitions: Counter[str] = Counter()
    known_by_partition: Counter[str] = Counter()
    train_values: Counter[str] = Counter()
    full_values: Counter[str] = Counter()
    source_paths: Counter[str] = Counter()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if row["observation_id"] in ids:
            raise SystemExit(f"duplicate_phase2e_observation_id:{line_no}")
        ids.add(row["observation_id"])
        partitions[row["partition"]] += 1
        if row.get("target_values_included") is not False:
            raise SystemExit(f"target_bearing_phase2e_row:{line_no}")
        furniture = row["fields"]["listing_furniture"]
        value = furniture.get("corrected_f1_value")
        if value is not None:
            if value not in CANONICAL:
                raise SystemExit(f"unexpected_furniture_category:{line_no}:{value}")
            paths = furniture["source_to_adapter"]["corrected_TASK24"].get(
                "key_or_alias_paths", []
            )
            exact = "f1_values.listing_furnishing_claim"
            if exact not in paths:
                raise SystemExit(f"corrected_path_missing:{line_no}:{paths}")
            source_paths.update(paths)
            full_values[value] += 1
            known_by_partition[row["partition"]] += 1
            if row["partition"] == "train":
                train_values[value] += 1
    if (len(ids), dict(partitions), sum(train_values.values())) != (
        6263,
        {"train": 4072, "validation": 949, "test": 1242},
        3285,
    ):
        raise SystemExit(
            f"phase2e_cohort_or_train_counts_mismatch:{len(ids)}:{dict(partitions)}:{dict(train_values)}"
        )
    if sum(full_values.values()) != 5006 or set(full_values) != CANONICAL:
        raise SystemExit(f"phase2e_full_canonical_counts_mismatch:{dict(full_values)}")
    return {
        "ledger_path": LEDGER_REL.as_posix(),
        "ledger_sha256": LEDGER_SHA256,
        "row_count": len(ids),
        "partition_counts": dict(partitions),
        "target_values_included": False,
        "furniture_known_by_partition": {
            **dict(known_by_partition),
            "full": sum(full_values.values()),
        },
        "train_unknown_count": 4072 - sum(train_values.values()),
        "train_canonical_counts": dict(train_values),
        "full_canonical_counts": dict(full_values),
        "corrected_path": "f1_values.listing_furnishing_claim",
        "observed_corrected_paths": dict(source_paths),
        "raw_html_read": False,
    }


def main() -> None:
    v2_path, v3_path = ROOT / V2_REL, ROOT / V3_REL
    v2_bytes = v2_path.read_bytes()
    if hashlib.sha256(v2_bytes).hexdigest() != V2_SHA256:
        raise SystemExit("v2_plan_hash_mismatch")
    v2 = strict_json_load(v2_path)
    if v2["furniture_contract"]["source"] != OLD_SOURCE:
        raise SystemExit("unexpected_v2_source_locator")
    ledger = _verify_ledger(ROOT / LEDGER_REL)

    # Preserve the already-recorded source-path preflight abort as a distinct event.
    abort2 = {
        "schema_version": "avm.phase3a-attempt-abort.v1",
        "attempt": 2,
        "attempt_status": "ABORTED_BEFORE_FIT_SOURCE_LOCATOR_ERROR",
        "fit_count": 0,
        "plan_path": V2_REL.as_posix(),
        "plan_sha256": V2_SHA256,
        "cause": (
            "Frozen source locator omitted `_claim`; Phase2E row-ledger evidence "
            "identifies the exact corrected path."
        ),
        "candidate_fit_started": False,
        "candidate_labels_loaded": False,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "source_evidence_path": LEDGER_REL.as_posix(),
        "source_evidence_sha256": LEDGER_SHA256,
    }
    abort2_path = ROOT / ABORT2_REL
    if abort2_path.exists():
        raise SystemExit("attempt2_abort_record_already_exists_refusing_overwrite")
    abort2_path.parent.mkdir(parents=True, exist_ok=True)
    abort2_path.write_text(
        json.dumps(abort2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    v3 = json.loads(json.dumps(v2))
    v3["schema_version"] = "avm.phase3a-furniture-analysis-plan.v3"
    v3["furniture_contract"]["source"] = NEW_SOURCE
    v3_path.write_text(
        json.dumps(v3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    strict_v3 = strict_json_load(v3_path)
    if strict_v3 != v3:
        raise SystemExit("v3_strict_json_roundtrip_mismatch")
    if _canonical_sha(_semantics(v2)) != _canonical_sha(_semantics(v3)):
        raise SystemExit("non_locator_semantics_changed")

    script_rel = Path("scripts/repair_phase3a_protocol_v3.py")
    script_sha = _sha(ROOT / script_rel)
    lineage = {
        "schema_version": "avm.phase3a-protocol-lineage.v3",
        "attempts": [
            {
                "attempt": 1,
                "plan_path": (
                    "reports/avm/phase3a_furniture_recovery/run_20261011/analysis/"
                    "frozen_analysis_plan.json"
                ),
                "plan_sha256": (
                    "cf68288f046046aba66ca1e58b5c1842c15f0a17c856253867c39230075abe2a"
                ),
                "decision_status": "ABORTED_BEFORE_FIT_PROTOCOL_ERROR",
                "fit_count": 0,
                "preserved_unmodified": True,
            },
            {
                "attempt": 2,
                "plan_path": V2_REL.as_posix(),
                "plan_sha256": V2_SHA256,
                "decision_status": "ABORTED_BEFORE_FIT_SOURCE_LOCATOR_ERROR",
                "fit_count": 0,
                "abort_record_path": ABORT2_REL.as_posix(),
                "abort_record_sha256": _sha(abort2_path),
            },
            {
                "attempt": 3,
                "plan_path": V3_REL.as_posix(),
                "plan_sha256": _sha(v3_path),
                "freeze_status": v3["freeze_status"],
                "decision_status": v3["decision_status"],
                "fit_count": 0,
                "strict_json_validation": "PASS",
                "source_ledger_audit": ledger,
            },
        ],
        "v2_to_v3_repair": {
            "change_class": "source_locator_only",
            "old_source": OLD_SOURCE,
            "new_source": NEW_SOURCE,
            "normalized_modeling_semantics_diff": "NONE",
            "v2_normalized_semantics_sha256": _canonical_sha(_semantics(v2)),
            "v3_normalized_semantics_sha256": _canonical_sha(_semantics(v3)),
            "canonical_treatments_unchanged": True,
            "furniture_candidate_value_treatment_unchanged": True,
            "model_reference_preprocessing_folds_metrics_unchanged": True,
        },
        "strict_json": {
            "validator_path": "src/avm/diagnostics/strict_json.py",
            "validator_sha256": _sha(ROOT / "src/avm/diagnostics/strict_json.py"),
            "v3_roundtrip": "PASS",
            "nested_duplicate_keys_rejected": True,
        },
        "repair_code": {"path": script_rel.as_posix(), "sha256": script_sha},
    }
    lineage_path = ROOT / LINEAGE_REL
    if lineage_path.exists():
        raise SystemExit("v3_lineage_already_exists_refusing_overwrite")
    lineage_path.write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    strict_json_load(lineage_path)
    if _sha(v2_path) != V2_SHA256:
        raise SystemExit("v2_plan_modified")
    print(json.dumps({
        "v2_preserved_sha256": _sha(v2_path),
        "v3_plan_path": V3_REL.as_posix(),
        "v3_plan_sha256": _sha(v3_path),
        "v3_lineage_path": LINEAGE_REL.as_posix(),
        "v3_lineage_sha256": _sha(lineage_path),
        "attempt2_abort_sha256": _sha(abort2_path),
        "phase2e_ledger": ledger,
        "normalized_modeling_semantics_diff": "NONE",
        "fit_count": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
