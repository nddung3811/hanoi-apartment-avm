"""Reproduce a frozen Data v2 cohort in memory and record an append-only receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import sklearn

from scripts import build_data_v2_frozen_cohort as cohort

SOURCE_FILES = (
    Path("scripts/build_data_v2_frozen_cohort.py"),
    Path("scripts/build_data_v2_safe_index.py"),
    Path("scripts/data_v2_safe_loader.py"),
    Path("tests/test_data_v2_frozen_cohort.py"),
    Path("tests/test_data_v2_safe_loader.py"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_line(row: dict) -> bytes:
    return (
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _jsonl_sha256(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(_json_line(row))
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def verify(root: Path, attempt: Path, output: Path) -> dict:
    root = root.resolve()
    attempt = attempt.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError("data_v2_reproduction_receipt_exists")
    manifest_path = attempt / "cohort_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COHORT_AND_FOLDS_FROZEN_NO_FIT":
        raise ValueError("cohort_manifest_not_frozen_no_fit")

    input_path = root / cohort.INPUT_REL
    materialization_path = root / cohort.INPUT_MANIFEST_REL
    materialization = json.loads(materialization_path.read_text(encoding="utf-8"))
    if _sha256(input_path) != materialization["data_sha256"]:
        raise ValueError("safe_materialization_data_sha256_mismatch")
    if (
        _sha256(materialization_path)
        != manifest["frozen_source_pins"][cohort.INPUT_MANIFEST_REL.as_posix()]
    ):
        raise ValueError("materialization_manifest_pin_mismatch")

    boundary, _ = cohort._load_partition_boundary(root / cohort.PARTITIONS_REL)
    accepted: list[dict] = []
    decisions: list[dict] = []
    seen: set[str] = set()
    for row in _read_jsonl(input_path):
        observation_id = str(row.get("observation_id") or "")
        listing_id = str(row.get("source_listing_id") or "")
        cluster_id = str(row.get("property_cluster_id") or "")
        if not observation_id or not listing_id or not cluster_id:
            raise ValueError("materialized_row_identity_missing")
        if (
            observation_id in boundary["heldout_observation_ids"]
            or listing_id in boundary["heldout_listing_ids"]
            or cluster_id in boundary["heldout_cluster_ids"]
        ):
            raise ValueError("protected_identity_in_materialized_rows")
        if observation_id in seen:
            raise ValueError("materialized_observation_duplicate")
        seen.add(observation_id)
        source_group = str(row.get("avm_eligibility") or "").casefold()
        decision, modeling_group, reason = cohort.decide_row(row, source_group)
        decisions.append(
            {
                "observation_id": observation_id,
                "source_listing_id": listing_id,
                "property_cluster_id": cluster_id,
                "source_group": source_group,
                "decision": decision,
                "modeling_group": modeling_group or None,
                "decision_reason": reason,
                "quality_reason": row.get("quality_reason"),
                "price_outlier_reason": row.get("price_outlier_reason"),
                "observation_type": row.get("observation_type"),
                "main_pair_positive_finite": cohort._positive_finite(
                    row.get("asking_price_vnd")
                )
                and cohort._positive_finite(row.get("area_m2")),
                "tuple_pair_verified": row.get("observation_type") != "extracted_unit"
                or reason == "source_clean_finite_main_pair"
                or reason.startswith("source_proxy_finite_main_pair:")
                or reason.startswith("quarantine_proxy:"),
            }
        )
        if decision == "accepted":
            accepted.append(row)
    accepted.sort(key=lambda row: str(row["observation_id"]))
    decisions.sort(key=lambda row: str(row["observation_id"]))
    fold_rows, fold_audit = cohort._fold_components(accepted)

    if _jsonl_sha256(accepted) != _sha256(attempt / "development_rows.jsonl"):
        raise ValueError("accepted_development_rows_reproduction_mismatch")
    if _jsonl_sha256(decisions) != _sha256(attempt / "cohort_decision_ledger.jsonl"):
        raise ValueError("decision_ledger_reproduction_mismatch")
    if _jsonl_sha256(fold_rows) != _sha256(attempt / "fold_assignments.jsonl"):
        raise ValueError("fold_assignments_reproduction_mismatch")
    if fold_audit != manifest["fold_assignment"]:
        raise ValueError("fold_audit_reproduction_mismatch")
    if len(seen) != materialization["record_count"]:
        raise ValueError("materialized_row_count_mismatch")

    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "source_snapshot"
    for relative in SOURCE_FILES:
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)
    source_pins = {
        relative.as_posix(): {
            "live_sha256": _sha256(root / relative),
            "snapshot_sha256": _sha256(snapshot / relative),
            "bytes_match": _sha256(root / relative) == _sha256(snapshot / relative),
        }
        for relative in SOURCE_FILES
    }
    if not all(pin["bytes_match"] for pin in source_pins.values()):
        raise ValueError("source_snapshot_copy_mismatch")

    outputs = {
        "cohort_manifest.json": _sha256(manifest_path),
        "development_rows.jsonl": _sha256(attempt / "development_rows.jsonl"),
        "cohort_decision_ledger.jsonl": _sha256(
            attempt / "cohort_decision_ledger.jsonl"
        ),
        "fold_assignments.jsonl": _sha256(attempt / "fold_assignments.jsonl"),
    }
    receipt = {
        "schema_version": "avm.data-v2.cohort-reproduction-receipt.v1",
        "status": "PASS_EXACT_DECISIONS_ROWS_AND_FOLDS_REPRODUCED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "attempt_path": attempt.relative_to(root).as_posix(),
        "attempt_manifest_sha256": _sha256(manifest_path),
        "attempt_outputs_sha256": outputs,
        "reproduction_input_sha256": {
            cohort.INPUT_REL.as_posix(): _sha256(input_path),
            cohort.INPUT_MANIFEST_REL.as_posix(): _sha256(materialization_path),
        },
        "source_snapshot_path": snapshot.relative_to(root).as_posix(),
        "source_snapshot_pins": source_pins,
        "current_builder_sha256": _sha256(root / SOURCE_FILES[0]),
        "previously_reported_builder_sha256_not_recovered": (
            "c78ffd364c0279965fa216a7233022b29a1aeb861897b156bfb8035ad550e14d"
        ),
        "runtime": {
            "python": sys.version,
            "scikit_learn": sklearn.__version__,
        },
        "reproduced_counts": {
            "safe_materialized": len(seen),
            "accepted": len(accepted),
            "rejected": len(decisions) - len(accepted),
            "decision_ledger_rows": len(decisions),
            "fold_assignment_rows": len(fold_rows),
            "preprocessor_fit_count": 0,
            "estimator_fit_count": 0,
            "heldout_target_or_raw_text_accessed": False,
        },
        "exact_hash_matches": {
            "accepted_rows": True,
            "decision_ledger": True,
            "fold_assignments": True,
            "fold_audit": True,
        },
        "limitations": (
            "This proves exact reproduction by the current pinned builder; it does "
            "not recover or identify the historical builder bytes that originally "
            "produced attempt_003."
        ),
    }
    receipt_path = output / "reproduction_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    receipt["receipt_sha256"] = _sha256(receipt_path)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=cohort.ROOT)
    parser.add_argument(
        "--attempt",
        type=Path,
        default=cohort.ROOT / cohort.OUTPUT_REL,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New, nonexistent path for the reproduction receipt and source snapshot.",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.attempt, args.output), indent=2))


if __name__ == "__main__":
    main()
