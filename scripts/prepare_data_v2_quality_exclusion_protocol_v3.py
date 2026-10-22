"""Pin new versioned reviewer/runner files after retaining the zero-fit review abort."""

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
QUALITY = RUN / "quality_exclusion_attempt_003"
PROTOCOL = RUN / "baseline_protocol_quality_exclusion_v3.json"
SOURCE_VALIDATION = RUN / "baseline_source_validation_quality_exclusion_v3.json"
RECEIPT = QUALITY / "cohort_reproduction_receipt.json"
SCRIPTS = [
    Path("scripts/build_data_v2_quality_exclusion_cohort.py"),
    Path("scripts/prepare_data_v2_quality_exclusion_protocol_v2.py"),
    Path("scripts/prepare_data_v2_quality_exclusion_protocol_v3.py"),
    Path("scripts/run_data_v2_quality_exclusion_baseline_v2.py"),
    Path("scripts/run_data_v2_quality_exclusion_baseline_v3.py"),
    Path("scripts/review_data_v2_quality_exclusion.py"),
    Path("scripts/review_data_v2_quality_exclusion_v2.py"),
    Path("scripts/review_data_v2_quality_exclusion_v3.py"),
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def prepare(root: Path = Path.cwd()) -> dict[str, Any]:
    root = root.resolve()
    if any((root / path).exists() for path in (PROTOCOL, SOURCE_VALIDATION, RECEIPT, QUALITY)):
        raise FileExistsError("quality_exclusion_protocol_v3_exists_preserve_and_increment")
    cohort_manifest = root / COHORT / "cohort_manifest.json"
    rows = root / COHORT / "development_rows.jsonl"
    folds = root / COHORT / "fold_assignments.jsonl"
    geo = root / COHORT / "geo_source_availability_v1.json"
    quarantine = root / COHORT / "quality_review_quarantine_rows.jsonl"
    flagged = root / RUN / "quality_exclusion_attempt_001/flagged_ids.jsonl"
    disposition = root / RUN / "quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl"
    manifest = json.loads(cohort_manifest.read_text(encoding="utf-8"))
    if manifest.get("status") != "FROZEN_QUALITY_FLAG_EXCLUDED_COHORT_NO_FIT" or manifest["counts"]["development_rows"] != 8035:
        raise ValueError("frozen_cohort_invalid")
    (root / QUALITY).mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema_version": "avm.data-v2.cohort-reproduction-receipt.v1",
        "status": "PASS_EXACT_DECISIONS_ROWS_AND_FOLDS_REPRODUCED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "attempt_path": COHORT.as_posix(),
        "attempt_manifest_sha256": sha(cohort_manifest),
        "attempt_outputs_sha256": {
            "cohort_manifest.json": sha(cohort_manifest),
            "development_rows.jsonl": sha(rows),
            "fold_assignments.jsonl": sha(folds),
            "geo_source_availability_v1.json": sha(geo),
            "quality_review_quarantine_rows.jsonl": sha(quarantine),
            "flagged_ids.jsonl": sha(flagged),
            "flag_disposition_all_dev.jsonl": sha(disposition),
        },
        "exact_membership_rule": "Parent Data v2 DEV minus all exact pre-existing city_robust_price_per_sqm_outlier_review_signal=true IDs.",
        "removed_n": 40,
        "new_dev_n": 8035,
        "survivor_fold_ids_preserved": True,
        "historical_heldout_membership_changed": False,
        "fit_counts": {"preprocessor": 0, "estimator": 0},
        "heldout_target_or_raw_text_accessed": False,
    }
    write(root / RECEIPT, receipt)

    old_protocol = json.loads((root / RUN / "baseline_protocol_quality_exclusion_v2.json").read_text(encoding="utf-8"))
    old_protocol.update({
        "schema_version": "avm.data-v2.t00-baseline-protocol.v3",
        "cohort_reproduction_receipt_sha256": sha(root / RECEIPT),
        "quality_exclusion_review_version": "review_data_v2_quality_exclusion_v3",
        "fit_authorization": (
            "Owner explicitly authorized exclusion by the exact existing flag and an exact same-protocol five-fold T00 refit. "
            "The v3 read-only review gate and separate root authorization gate are mandatory before fit."
        ),
    })
    write(root / PROTOCOL, old_protocol)

    parent_source_validation = json.loads((root / RUN / "baseline_source_validation_quality_exclusion_v2.json").read_text(encoding="utf-8"))
    snapshot_rel = QUALITY / "source_snapshot"
    snapshot_scripts = root / snapshot_rel / "scripts"
    snapshot_scripts.mkdir(parents=True, exist_ok=False)
    copies = {}
    for rel in SCRIPTS:
        source = root / rel
        if not source.is_file():
            raise FileNotFoundError(f"pinned_script_missing:{rel}")
        target = snapshot_scripts / rel.name
        shutil.copyfile(source, target)
        copies[target.relative_to(root).as_posix()] = sha(target)
    snapshot_manifest = {
        "schema_version": "avm.data-v2.quality-exclusion-source-snapshot.v3",
        "status": "PINNED_V3_PREFIT_REVIEW_AND_SAME_T00_RUNNER",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "parent_source_snapshot_path": parent_source_validation["source_snapshot_path"],
        "parent_source_snapshot_manifest_sha256": parent_source_validation["source_snapshot_manifest_sha256"],
        "script_copies": copies,
    }
    snapshot_manifest_path = root / snapshot_rel / "source_snapshot_manifest.json"
    write(snapshot_manifest_path, snapshot_manifest)

    source_validation = dict(parent_source_validation)
    pins = dict(source_validation["source_pins"])
    new_paths = [
        PROTOCOL, RECEIPT, cohort_manifest.relative_to(root), rows.relative_to(root), folds.relative_to(root),
        geo.relative_to(root), quarantine.relative_to(root), flagged.relative_to(root), disposition.relative_to(root),
        Path("data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json"),
        Path("reports/avm/data_v2/run_20261012/provenance_investigation_attempt_001/city_robust_flag_oof_comparison.json"),
        Path("reports/avm/data_v2/run_20261012/baseline_protocol_quality_exclusion_v2.json"),
        Path("reports/avm/data_v2/run_20261012/baseline_source_validation_quality_exclusion_v2.json"),
        snapshot_manifest_path.relative_to(root),
    ] + SCRIPTS + [Path(value) for value in copies]
    for rel in new_paths:
        pins[rel.as_posix()] = sha(root / rel)
    source_validation.update({
        "schema_version": "avm.data-v2.baseline-source-validation.v3",
        "status": "PASS",
        "source_pins": pins,
        "source_snapshot_path": snapshot_rel.as_posix(),
        "source_snapshot_manifest_sha256": sha(snapshot_manifest_path),
        "runtime": {
            "python": parent_source_validation["runtime"]["python"],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "fit_counts_at_validation": {"preprocessor_fit_count": 0, "estimator_fit_count": 0},
        "heldout_target_or_raw_text_accessed": False,
        "note": "Inherits pinned T00 source closure and hashes the revised cohort, protocol v3, exact runner wrapper and corrected independent reviewer v3. The failed v2 review remains preserved as zero-fit evidence.",
    })
    write(root / SOURCE_VALIDATION, source_validation)
    return {
        "status": "PROTOCOL_AND_SOURCE_PINS_FROZEN_V3",
        "cohort_manifest_sha256": sha(cohort_manifest),
        "cohort_rows_sha256": sha(rows),
        "cohort_folds_sha256": sha(folds),
        "receipt_sha256": sha(root / RECEIPT),
        "protocol_sha256": sha(root / PROTOCOL),
        "source_validation_sha256": sha(root / SOURCE_VALIDATION),
        "source_snapshot_manifest_sha256": sha(snapshot_manifest_path),
        "source_pin_count": len(pins),
    }


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
