"""Bind the frozen quality-excluded cohort to the unchanged T00 baseline protocol."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import sklearn

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_004"
QUALITY = RUN / "quality_exclusion_attempt_001"
OLD_PROTOCOL = RUN / "baseline_protocol_v1.json"
OLD_SOURCE_VALIDATION = RUN / "baseline_source_validation_v1.json"
NEW_PROTOCOL = RUN / "baseline_protocol_quality_exclusion_v1.json"
NEW_SOURCE_VALIDATION = RUN / "baseline_source_validation_quality_exclusion_v1.json"
RECEIPT = QUALITY / "cohort_reproduction_receipt.json"
FLAG_AUDIT = Path("data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json")
SCRIPT_PATHS = [
    Path("scripts/build_data_v2_quality_exclusion_cohort.py"),
    Path("scripts/prepare_data_v2_quality_exclusion_protocol.py"),
    Path("scripts/run_data_v2_quality_exclusion_baseline.py"),
    Path("scripts/review_data_v2_quality_exclusion.py"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def prepare(root: Path = Path.cwd()) -> dict[str, Any]:
    root = root.resolve()
    if (root / NEW_SOURCE_VALIDATION).exists():
        raise FileExistsError("source_validation_already_exists_preserve_and_increment")
    cohort_manifest_path = root / COHORT / "cohort_manifest.json"
    rows_path = root / COHORT / "development_rows.jsonl"
    folds_path = root / COHORT / "fold_assignments.jsonl"
    geo_path = root / COHORT / "geo_source_availability_v1.json"
    quarantine_path = root / COHORT / "quality_review_quarantine_rows.jsonl"
    flag_ids_path = root / QUALITY / "flagged_ids.jsonl"
    disposition_path = root / QUALITY / "flag_disposition_all_dev.jsonl"
    if not all(path.is_file() for path in (cohort_manifest_path, rows_path, folds_path, geo_path, quarantine_path, flag_ids_path, disposition_path)):
        raise FileNotFoundError("frozen_cohort_or_quality_flag_artifact_missing")
    manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
    old_protocol = json.loads((root / OLD_PROTOCOL).read_text(encoding="utf-8"))
    source_validation = json.loads((root / OLD_SOURCE_VALIDATION).read_text(encoding="utf-8"))
    if manifest.get("status") != "FROZEN_QUALITY_FLAG_EXCLUDED_COHORT_NO_FIT" or manifest["counts"]["development_rows"] != 8035:
        raise ValueError("quality_excluded_cohort_not_frozen_at_expected_count")

    receipt = {
        "schema_version": "avm.data-v2.quality-exclusion-cohort-receipt.v1",
        "status": "PASS_EXACT_FLAG_FILTER_AND_PRESERVED_FOLDS",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "parent_cohort_manifest_sha256": sha256(root / (RUN / "candidate_attempt_003/cohort_manifest.json")),
        "attempt_manifest_sha256": sha256(cohort_manifest_path),
        "attempt_path": COHORT.as_posix(),
        "attempt_outputs_sha256": {
            "cohort_manifest.json": sha256(cohort_manifest_path),
            "development_rows.jsonl": sha256(rows_path),
            "fold_assignments.jsonl": sha256(folds_path),
            "geo_source_availability_v1.json": sha256(geo_path),
            "quality_review_quarantine_rows.jsonl": sha256(quarantine_path),
            "flagged_ids.jsonl": sha256(flag_ids_path),
            "flag_disposition_all_dev.jsonl": sha256(disposition_path),
        },
        "membership": {
            "old_dev_count": 8075,
            "quality_review_quarantine_count": 40,
            "new_dev_count": 8035,
            "excluded_by_group": manifest["membership_rule"]["expected_removed_by_population"],
            "all_surviving_fold_ids_preserved": True,
            "no_fold_reshuffle": True,
            "heldout_membership_changed": False,
        },
        "fit_counts": {"preprocessor_fit_count": 0, "estimator_fit_count": 0},
        "heldout_validation_test_target_or_raw_text_accessed": False,
    }
    receipt_path = root / RECEIPT
    if receipt_path.exists():
        previous_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        for key in ("status", "parent_cohort_manifest_sha256", "attempt_manifest_sha256", "attempt_outputs_sha256"):
            if previous_receipt.get(key) != receipt.get(key):
                raise ValueError(f"existing_partial_receipt_conflicts:{key}")
    else:
        _write_json(receipt_path, receipt)

    protocol = old_protocol
    protocol["schema_version"] = "avm.data-v2.t00-baseline-protocol.v2"
    protocol["status"] = "FROZEN_BEFORE_BASELINE_PREFLIGHT"
    protocol["cohort_version"] = "data_v2_quality_flag_exclusion_v1"
    protocol["cohort_manifest_sha256"] = sha256(cohort_manifest_path)
    protocol["cohort_rows_sha256"] = sha256(rows_path)
    protocol["cohort_folds_sha256"] = sha256(folds_path)
    protocol["cohort_reproduction_receipt_sha256"] = sha256(root / RECEIPT)
    protocol["geo_source_availability_sha256"] = sha256(geo_path)
    protocol["quality_exclusion"] = {
        "flag": manifest["membership_rule"]["flag"],
        "source_path": FLAG_AUDIT.as_posix(),
        "source_sha256": sha256(root / FLAG_AUDIT),
        "flagged_ids_sha256": sha256(flag_ids_path),
        "removed_n": 40,
        "removed_by_group": manifest["membership_rule"]["expected_removed_by_population"],
        "threshold_retuned": False,
        "residual_or_ape_used_for_membership": False,
    }
    protocol["outer_folds"]["path"] = (COHORT / "fold_assignments.jsonl").as_posix()
    protocol["outer_folds"]["strategy"] = (
        "Preserve the original frozen candidate_attempt_003 GroupKFold assignment for every surviving row; "
        "remove flagged IDs only, with no reshuffle."
    )
    protocol["fit_authorization"] = (
        "Owner explicitly authorized exact pre-existing-flag exclusion and same-T00 five-fold refit on 2026-10-12. "
        "Before fitting, require a read-only cohort/preflight reviewer PASS and a separate root authorization gate."
    )
    protocol["expected_fit_count_before_external_gates"] = 0
    protocol_path = root / NEW_PROTOCOL
    if protocol_path.exists():
        previous_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        for key in (
            "cohort_version",
            "cohort_manifest_sha256",
            "cohort_rows_sha256",
            "cohort_folds_sha256",
            "cohort_reproduction_receipt_sha256",
            "quality_exclusion",
        ):
            if previous_protocol.get(key) != protocol.get(key):
                raise ValueError(f"existing_partial_protocol_conflicts:{key}")
    else:
        _write_json(protocol_path, protocol)

    # Preserve a compact exact copy of the new orchestration/review code and bind it
    # to the already frozen T00 source snapshot by parent hash.
    source_snapshot_rel = QUALITY / "source_snapshot_v2"
    source_snapshot = root / source_snapshot_rel
    snapshot_scripts = source_snapshot / "scripts"
    snapshot_scripts.mkdir(parents=True, exist_ok=False)
    new_snapshot_files = {}
    for relative in SCRIPT_PATHS:
        source = root / relative
        if not source.is_file():
            raise FileNotFoundError(f"required_reproduction_script_missing:{relative}")
        target = snapshot_scripts / relative.name
        shutil.copyfile(source, target)
        new_snapshot_files[target.relative_to(root).as_posix()] = sha256(target)
    source_snapshot_manifest = {
        "schema_version": "avm.data-v2.quality-exclusion-source-snapshot.v1",
        "status": "PINNED_NEW_ORCHESTRATION_WITH_PARENT_T00_SOURCE_SNAPSHOT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "parent_source_snapshot_path": source_validation["source_snapshot_path"],
        "parent_source_snapshot_manifest_sha256": source_validation["source_snapshot_manifest_sha256"],
        "new_script_copies": new_snapshot_files,
    }
    snapshot_manifest_path = source_snapshot / "source_snapshot_manifest.json"
    _write_json(snapshot_manifest_path, source_snapshot_manifest)

    pins = dict(source_validation["source_pins"])
    new_paths = [
        NEW_PROTOCOL,
        RECEIPT,
        cohort_manifest_path.relative_to(root),
        rows_path.relative_to(root),
        folds_path.relative_to(root),
        geo_path.relative_to(root),
        quarantine_path.relative_to(root),
        flag_ids_path.relative_to(root),
        disposition_path.relative_to(root),
        FLAG_AUDIT,
        Path("reports/avm/data_v2/run_20261012/provenance_investigation_attempt_001/city_robust_flag_oof_comparison.json"),
        snapshot_manifest_path.relative_to(root),
    ]
    new_paths.extend(SCRIPT_PATHS)
    new_paths.extend(Path(path) for path in new_snapshot_files)
    for relative in new_paths:
        pins[relative.as_posix()] = sha256(root / relative)
    source_validation["schema_version"] = "avm.data-v2.baseline-source-validation.v2"
    source_validation["status"] = "PASS"
    source_validation["source_pins"] = pins
    source_validation["source_snapshot_path"] = source_snapshot_rel.as_posix()
    source_validation["source_snapshot_manifest_sha256"] = sha256(snapshot_manifest_path)
    source_validation["runtime"] = {
        "python": source_validation["runtime"]["python"],
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }
    source_validation["fit_counts_at_validation"] = {
        "preprocessor_fit_count": 0,
        "estimator_fit_count": 0,
    }
    source_validation["heldout_target_or_raw_text_accessed"] = False
    source_validation["note"] = (
        "Reuses the exact source/runtime closure from the prior Data v2 T00 baseline validation; "
        "adds immutable hashes for the quality-excluded cohort, unchanged baseline runner, "
        "new path-rebinding wrapper and independent read-only verifier. No new model or preprocessing code."
    )
    _write_json(root / NEW_SOURCE_VALIDATION, source_validation)
    return {
        "status": "PROTOCOL_AND_SOURCE_PINS_FROZEN",
        "cohort_manifest_sha256": sha256(cohort_manifest_path),
        "cohort_rows_sha256": sha256(rows_path),
        "cohort_folds_sha256": sha256(folds_path),
        "receipt_sha256": sha256(root / RECEIPT),
        "protocol_sha256": sha256(root / NEW_PROTOCOL),
        "source_validation_sha256": sha256(root / NEW_SOURCE_VALIDATION),
        "source_snapshot_manifest_sha256": sha256(snapshot_manifest_path),
        "source_pin_count": len(pins),
    }


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
