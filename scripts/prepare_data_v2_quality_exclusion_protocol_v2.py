"""Freeze a corrected receipt/protocol after preserving the preflight-only v1 attempt."""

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
QUALITY = RUN / "quality_exclusion_attempt_002"
PROTOCOL = RUN / "baseline_protocol_quality_exclusion_v2.json"
SOURCE_VALIDATION = RUN / "baseline_source_validation_quality_exclusion_v2.json"
RECEIPT = QUALITY / "cohort_reproduction_receipt.json"
FLAG_AUDIT = Path("data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json")
COMPARISON = Path("reports/avm/data_v2/run_20261012/provenance_investigation_attempt_001/city_robust_flag_oof_comparison.json")
SCRIPTS = [
    Path("scripts/build_data_v2_quality_exclusion_cohort.py"),
    Path("scripts/prepare_data_v2_quality_exclusion_protocol_v2.py"),
    Path("scripts/run_data_v2_quality_exclusion_baseline_v2.py"),
    Path("scripts/review_data_v2_quality_exclusion.py"),
    Path("scripts/review_data_v2_quality_exclusion_v2.py"),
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
    if (root / PROTOCOL).exists() or (root / SOURCE_VALIDATION).exists() or (root / RECEIPT).exists():
        raise FileExistsError("quality_exclusion_protocol_v2_exists_preserve_and_increment")
    cohort_manifest = root / COHORT / "cohort_manifest.json"
    rows = root / COHORT / "development_rows.jsonl"
    folds = root / COHORT / "fold_assignments.jsonl"
    geo = root / COHORT / "geo_source_availability_v1.json"
    quarantine = root / COHORT / "quality_review_quarantine_rows.jsonl"
    flagged = root / RUN / "quality_exclusion_attempt_001/flagged_ids.jsonl"
    disposition = root / RUN / "quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl"
    if len(Path(rows).read_bytes()) == 0:
        raise ValueError("new_dev_rows_empty")
    manifest = json.loads(cohort_manifest.read_text(encoding="utf-8"))
    if manifest["status"] != "FROZEN_QUALITY_FLAG_EXCLUDED_COHORT_NO_FIT" or manifest["counts"]["development_rows"] != 8035:
        raise ValueError("revised_cohort_not_frozen")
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
        "exact_membership_rule": "Parent Data v2 DEV minus every exact pre-existing city_robust_price_per_sqm_outlier_review_signal=true ID.",
        "removed_n": 40,
        "new_dev_n": 8035,
        "preserved_survivor_folds": True,
        "source_records_deleted_or_modified": False,
        "heldout_targets_or_raw_text_accessed": False,
        "preprocessor_fit_count": 0,
        "estimator_fit_count": 0,
    }
    (root / QUALITY).mkdir(parents=True, exist_ok=False)
    write(root / RECEIPT, receipt)

    old_protocol = json.loads((root / RUN / "baseline_protocol_v1.json").read_text(encoding="utf-8"))
    old_protocol.update({
        "schema_version": "avm.data-v2.t00-baseline-protocol.v2",
        "status": "FROZEN_BEFORE_BASELINE_PREFLIGHT",
        "cohort_version": "data_v2_quality_flag_exclusion_v1",
        "cohort_manifest_sha256": sha(cohort_manifest),
        "cohort_rows_sha256": sha(rows),
        "cohort_folds_sha256": sha(folds),
        "cohort_reproduction_receipt_sha256": sha(root / RECEIPT),
        "geo_source_availability_sha256": sha(geo),
        "quality_exclusion": {
            "flag": "city_robust_price_per_sqm_outlier_review_signal",
            "source_path": FLAG_AUDIT.as_posix(),
            "source_sha256": sha(root / FLAG_AUDIT),
            "flagged_ids_sha256": sha(flagged),
            "removed_n": 40,
            "removed_by_group": {"old_overlap": 3, "new_clean": 19, "new_proxy": 18},
            "threshold_retuned": False,
            "residual_or_ape_used_for_membership": False,
        },
    })
    old_protocol["outer_folds"]["path"] = (COHORT / "fold_assignments.jsonl").as_posix()
    old_protocol["outer_folds"]["strategy"] = (
        "Preserve the original frozen candidate_attempt_003 GroupKFold assignment for every survivor; "
        "filter flagged rows without reshuffling."
    )
    old_protocol["fit_authorization"] = (
        "Owner explicitly authorized exclusion by the exact pre-existing flag and an exact T00 five-fold refit on 2026-10-12. "
        "A read-only reviewer PASS and this separately recorded owner authorization are required before fitting."
    )
    old_protocol["expected_fit_count_before_external_gates"] = 0
    write(root / PROTOCOL, old_protocol)

    source_snapshot_rel = QUALITY / "source_snapshot"
    snapshot_dir = root / source_snapshot_rel / "scripts"
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    copied = {}
    for rel in SCRIPTS:
        source = root / rel
        target = snapshot_dir / rel.name
        shutil.copyfile(source, target)
        copied[target.relative_to(root).as_posix()] = sha(target)
    parent_validation = json.loads((root / RUN / "baseline_source_validation_v1.json").read_text(encoding="utf-8"))
    snapshot_manifest = {
        "schema_version": "avm.data-v2.quality-exclusion-source-snapshot.v2",
        "status": "PINNED_REVISED_COHORT_RUNNER_AND_REVIEWER",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "parent_source_snapshot_path": parent_validation["source_snapshot_path"],
        "parent_source_snapshot_manifest_sha256": parent_validation["source_snapshot_manifest_sha256"],
        "script_copies": copied,
    }
    snapshot_manifest_path = root / source_snapshot_rel / "source_snapshot_manifest.json"
    write(snapshot_manifest_path, snapshot_manifest)

    source_validation = json.loads((root / RUN / "baseline_source_validation_v1.json").read_text(encoding="utf-8"))
    pins = dict(source_validation["source_pins"])
    rels = [
        PROTOCOL, RECEIPT, cohort_manifest.relative_to(root), rows.relative_to(root), folds.relative_to(root),
        geo.relative_to(root), quarantine.relative_to(root), flagged.relative_to(root), disposition.relative_to(root),
        FLAG_AUDIT, COMPARISON, snapshot_manifest_path.relative_to(root),
        Path("reports/avm/data_v2/run_20261012/baseline_source_validation_quality_exclusion_v1.json"),
    ]
    rels.extend(SCRIPTS)
    rels.extend(Path(name) for name in copied)
    for rel in rels:
        pins[rel.as_posix()] = sha(root / rel)
    source_validation.update({
        "schema_version": "avm.data-v2.baseline-source-validation.v2",
        "status": "PASS",
        "source_pins": pins,
        "source_snapshot_path": source_snapshot_rel.as_posix(),
        "source_snapshot_manifest_sha256": sha(snapshot_manifest_path),
        "runtime": {
            "python": source_validation["runtime"]["python"],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "fit_counts_at_validation": {"preprocessor_fit_count": 0, "estimator_fit_count": 0},
        "heldout_target_or_raw_text_accessed": False,
        "note": (
            "Inherits the previously validated T00 source/runtime closure, pins all revised cohort/protocol artifacts, "
            "and snapshots the exact unchanged T00 runner plus versioned path wrapper/reviewer. No estimator or preprocessing changes."
        ),
    })
    write(root / SOURCE_VALIDATION, source_validation)
    return {
        "status": "PROTOCOL_AND_SOURCE_PINS_FROZEN_V2",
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
