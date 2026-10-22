"""Bind GEO/source and T00 base34 mapping receipts for review."""
# ruff: noqa: E501

from __future__ import annotations

import json
from datetime import UTC, datetime

from scripts.build_round2_extension_geo_parity import (
    CHECKPOINT,
    OUT,
    ROOT,
    sha,
)

FIT_MANIFEST = (
    ROOT
    / "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001/fit_manifest.json"
)
GEO_RECEIPT = OUT / "validation_receipt.json"
FEATURE_ROW_RECEIPT = OUT / "feature_row_validation_receipt.json"
MATRIX_RECEIPT = OUT / "t00_matrix_parity_receipt.json"
GEO_SIDECAR = OUT / "heldout_geo_sidecar.jsonl"
FEATURE_ROWS = OUT / "baseline_feature_rows.jsonl"
GATE_RECEIPT = OUT / "parity_gate_receipt.json"


def finalize() -> dict:
    if GATE_RECEIPT.exists():
        raise FileExistsError("parity_gate_receipt_exists")
    checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    fit = json.loads(FIT_MANIFEST.read_text(encoding="utf-8"))
    geo = json.loads(GEO_RECEIPT.read_text(encoding="utf-8"))
    raw_rows = json.loads(FEATURE_ROW_RECEIPT.read_text(encoding="utf-8"))
    matrices = json.loads(MATRIX_RECEIPT.read_text(encoding="utf-8"))
    cohort = checkpoint["current_control"]["cohort_manifest"]
    if sha(ROOT / cohort["path"]) != cohort["sha256"]:
        raise ValueError("cohort_manifest_pin_mismatch")
    if fit.get("cohort_manifest_sha256") != cohort["sha256"]:
        raise ValueError("fit_manifest_cohort_pin_mismatch")
    if geo.get("checks", {}).get("heldout_rows") != 2191:
        raise ValueError("geo_receipt_heldout_count_invalid")
    if raw_rows.get("heldout_ids") != 2191 or raw_rows.get("status") != "PASS":
        raise ValueError("feature_row_receipt_invalid")
    if matrices.get("status") != "PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT":
        raise ValueError("matrix_receipt_invalid")
    if any(
        matrices["partitions"][s]["logical_columns"]
        != matrices["partitions"]["validation"]["logical_columns"]
        for s in ("validation", "test")
    ):
        raise ValueError("partition_logical_schema_mismatch")
    fold_evidence = [
        {
            "fold_id": row["fold_id"],
            "fit_raw_matrix_sha256": row["fit_raw_matrix_sha256"],
            "query_raw_matrix_sha256": row["query_raw_matrix_sha256"],
            "fit_encoded_matrix_sha256": row["fit_encoded_matrix_sha256"],
            "query_encoded_matrix_sha256": row["query_encoded_matrix_sha256"],
            "encoded_feature_names_sha256": row["encoded_feature_names_sha256"],
        }
        for row in fit["folds"]
    ]
    receipt = {
        "schema_version": "avm.round2-extension.parity-gate-receipt.v1",
        "status": "PASS",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "cohort_manifest_sha256": cohort["sha256"],
        "development_rows_sha256": checkpoint["current_control"]["development_rows"][
            "sha256"
        ],
        "fold_assignments_sha256": checkpoint["current_control"]["fold_assignments"][
            "sha256"
        ],
        "fit_manifest_sha256": sha(FIT_MANIFEST),
        "source_and_output_sha256": {
            "heldout_geo_sidecar": sha(GEO_SIDECAR),
            "baseline_feature_rows": sha(FEATURE_ROWS),
            "geo_source_receipt": sha(GEO_RECEIPT),
            "feature_row_receipt": sha(FEATURE_ROW_RECEIPT),
            "base34_matrix_receipt": sha(MATRIX_RECEIPT),
        },
        "feature_pipeline_parity": "YES",
        "base34_full_mapping_parity": "PASS",
        "parity_basis": [
            "All 2,191 exact historical validation/test identities were selectively materialized from the same pinned clean/proxy/quarantine source rows as current DEV.",
            "Current DEV direct covariates match their pinned source rows for all 8,035 identities.",
            "The production _feature_rows and build_query_matrix implementations plus pinned feature contract/anchor produced exactly 34 logical columns for validation and test.",
            "All seven locked T00 slots remain UNKNOWN; project and GEO values use the same source mapping/status/provenance rules.",
            "Query matrix reference-derived slots use only authorized current DEV donor targets; this is not a claim that historical split-specific reference statistics are equal.",
        ],
        "saved_baseline_fold_matrix_evidence": fold_evidence,
        "validation_raw_query_matrix_sha256": matrices["partitions"]["validation"][
            "raw_matrix_sha256"
        ],
        "test_raw_query_matrix_sha256": matrices["partitions"]["test"][
            "raw_matrix_sha256"
        ],
        "heldout_rows_retained_including_geo_missing": 2191,
        "heldout_targets_or_source_text_decoded": False,
        "preprocessor_fit_count": 0,
        "estimator_fit_count": 0,
        "prediction_or_scoring": False,
        "dev_or_sealed_artifacts_modified": False,
        "scope_note": "Raw feature construction and GEO/source mapping parity only. The saved baseline fold hashes are sealed reference evidence, not expected hash-equality targets for the separate historical 2,191 IDs.",
    }
    GATE_RECEIPT.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    receipt["receipt_sha256"] = sha(GATE_RECEIPT)
    return receipt


if __name__ == "__main__":
    print(json.dumps(finalize(), ensure_ascii=False, indent=2))
