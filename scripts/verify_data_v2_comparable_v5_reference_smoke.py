"""Sample saved DEV reference units across all five outer and inner folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from avm.data.lineage import load_anchor
from avm.modeling.adaptive_comparables_v5 import (
    PreparedComparableIndexV5,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from avm.modeling.reference_features import _fold_by_cluster
from scripts.prepare_data_v2_comparable_v5 import (
    ANCHOR,
    COHORT,
    FIT_MANIFEST,
    _sha256,
    _validate_reference_matrix,
    _verify_checkpoint,
    _verify_protocol_source_pins,
    _verify_source_snapshot,
)
from scripts.run_data_v2_t00_baseline import _feature_rows, _fold_split, read_jsonl


def _validate_sample_feature(
    feature: dict[str, Any], reference_log: float, donor_rows: list[dict[str, Any]]
) -> None:
    donor_logs = [
        float(np.log(float(row["asking_price_vnd"]) / float(row["area_m2"])))
        for row in donor_rows
        if float(row["asking_price_vnd"]) > 0 and float(row["area_m2"]) > 0
    ]
    comparable_log = float(feature["comparable_log_ppsqm"])
    if (
        not donor_logs
        or not min(donor_logs) - 1e-12 <= comparable_log <= max(donor_logs) + 1e-12
    ):
        raise ValueError("comparable_v5_smoke_comparable_outside_donor_range")
    if not np.isfinite(np.exp(comparable_log)) or np.exp(comparable_log) <= 0:
        raise ValueError("comparable_v5_smoke_implied_ppsqm_invalid")
    if not np.isclose(
        feature["t00_reference_log_ppsqm"], reference_log, rtol=1e-12, atol=1e-12
    ):
        raise ValueError("comparable_v5_smoke_reference_unit_mismatch")
    if not np.isclose(
        feature["comparable_premium_log_ppsqm"],
        comparable_log - reference_log,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("comparable_v5_smoke_premium_subtraction_mismatch")


def run_smoke(
    *, root: Path, protocol_path: Path, source_snapshot_receipt_path: Path, output: Path
) -> dict[str, Any]:
    root = root.resolve()
    protocol_path = (
        protocol_path if protocol_path.is_absolute() else root / protocol_path
    ).resolve()
    snapshot_path = (
        source_snapshot_receipt_path
        if source_snapshot_receipt_path.is_absolute()
        else root / source_snapshot_receipt_path
    ).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("comparable_v5_smoke_protocol_not_frozen")
    _verify_protocol_source_pins(root, protocol)
    snapshot_sha = _verify_source_snapshot(root, protocol_path, protocol, snapshot_path)
    checkpoint_result = _verify_checkpoint(root)
    cohort_path = root / COHORT / "cohort_manifest.json"
    rows_path = root / COHORT / "development_rows.jsonl"
    folds_path = root / COHORT / "fold_assignments.jsonl"
    fit_manifest_path = root / FIT_MANIFEST
    if _sha256(cohort_path) != protocol["cohort_manifest_sha256"]:
        raise ValueError("comparable_v5_smoke_cohort_pin_mismatch")
    if _sha256(rows_path) != protocol["development_rows_sha256"]:
        raise ValueError("comparable_v5_smoke_rows_pin_mismatch")
    if _sha256(folds_path) != protocol["fold_assignments_sha256"]:
        raise ValueError("comparable_v5_smoke_folds_pin_mismatch")
    if _sha256(fit_manifest_path) != protocol["t00_fit_manifest_sha256"]:
        raise ValueError("comparable_v5_smoke_t00_pin_mismatch")

    rows = read_jsonl(rows_path)
    fold_rows = read_jsonl(folds_path)
    feature_rows = _feature_rows(rows)
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    contract = feature_contract(anchor.payload)
    fit_manifest = json.loads(fit_manifest_path.read_text(encoding="utf-8"))
    sampled_inner = 0
    sampled_outer = 0
    checked_fit_reference_rows = 0
    checked_query_reference_rows = 0

    for fold_id, (outer_fit, outer_query) in enumerate(
        _fold_split(feature_rows, fold_rows)
    ):
        matrices = build_scope_matrices(
            outer_fit,
            [
                {key: value for key, value in row.items() if key != "asking_price_vnd"}
                for row in outer_query
            ],
            anchor=anchor,
        )
        baseline = fit_manifest["folds"][fold_id]
        if (
            historical_matrix_hash(matrices.fit.matrix)
            != baseline["fit_raw_matrix_sha256"]
        ):
            raise ValueError(f"comparable_v5_smoke_fit_matrix_mismatch:{fold_id}")
        if (
            historical_matrix_hash(matrices.query.matrix)
            != baseline["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"comparable_v5_smoke_query_matrix_mismatch:{fold_id}")
        fit_refs = {
            str(item["observation_id"]): item for item in matrices.fit.references
        }
        query_refs = {
            str(item["observation_id"]): item for item in matrices.query.references
        }
        fit_ids = [str(row["observation_id"]) for row in outer_fit]
        query_ids = [str(row["observation_id"]) for row in outer_query]
        fit_logs = _validate_reference_matrix(
            ids=fit_ids,
            base_matrix=matrices.fit.matrix,
            reference_rows=fit_refs,
            feature_contract_order=tuple(contract.logical_order),
        )
        query_logs = _validate_reference_matrix(
            ids=query_ids,
            base_matrix=matrices.query.matrix,
            reference_rows=query_refs,
            feature_contract_order=tuple(contract.logical_order),
        )
        checked_fit_reference_rows += len(fit_ids)
        checked_query_reference_rows += len(query_ids)

        cluster_by_id = {
            str(row["observation_id"]): str(row["property_cluster_id"])
            for row in outer_fit
        }
        fold_by_cluster = _fold_by_cluster(
            set(cluster_by_id.values()), n_splits=5, seed=42
        )
        observed_inner_folds = {
            identifier: int(fit_refs[identifier]["oof_fold"]) for identifier in fit_ids
        }
        expected_inner_folds = {
            identifier: fold_by_cluster[cluster]
            for identifier, cluster in cluster_by_id.items()
        }
        if observed_inner_folds != expected_inner_folds:
            raise ValueError(f"comparable_v5_smoke_inner_fold_map_mismatch:{fold_id}")
        for inner_fold in sorted(set(expected_inner_folds.values())):
            sample = next(
                row
                for row in outer_fit
                if expected_inner_folds[str(row["observation_id"])] == inner_fold
            )
            sample_id = str(sample["observation_id"])
            held_clusters = {
                cluster
                for cluster, assignment in fold_by_cluster.items()
                if assignment == inner_fold
            }
            inner_fit = [
                row
                for row in outer_fit
                if row["property_cluster_id"] not in held_clusters
            ]
            donor_index = PreparedComparableIndexV5(inner_fit)
            targetless = {
                key: value for key, value in sample.items() if key != "asking_price_vnd"
            }
            feature = donor_index.transform(
                targetless, t00_reference_log_ppsqm=fit_logs[sample_id]
            )
            _validate_sample_feature(feature, fit_logs[sample_id], inner_fit)
            sampled_inner += 1

        query = outer_query[0]
        query_id = str(query["observation_id"])
        targetless_query = {
            key: value for key, value in query.items() if key != "asking_price_vnd"
        }
        feature = PreparedComparableIndexV5(outer_fit).transform(
            targetless_query, t00_reference_log_ppsqm=query_logs[query_id]
        )
        _validate_sample_feature(feature, query_logs[query_id], outer_fit)
        sampled_outer += 1

    output = output if output.is_absolute() else root / output
    if output.exists():
        raise FileExistsError("comparable_v5_reference_smoke_output_exists")
    output.mkdir(parents=True)
    receipt = {
        "schema_version": "avm.data-v2.comparable-v5-reference-smoke.v1",
        "status": "PASS_NO_FIT",
        "protocol_sha256": _sha256(protocol_path),
        "source_snapshot_receipt_sha256": snapshot_sha,
        "cohort_manifest_sha256": _sha256(cohort_path),
        "development_rows_sha256": _sha256(rows_path),
        "fold_assignments_sha256": _sha256(folds_path),
        "t00_fit_manifest_sha256": _sha256(fit_manifest_path),
        "checkpoint_verification": checkpoint_result,
        "outer_fold_count": 5,
        "outer_query_rows_with_full_raw_reference_matrix_check": (
            checked_query_reference_rows
        ),
        "outer_fit_rows_with_full_raw_reference_matrix_check": (
            checked_fit_reference_rows
        ),
        "sampled_inner_reference_aligned_features": sampled_inner,
        "sampled_outer_reference_aligned_features": sampled_outer,
        "reference_unit_invariants": [
            "saved raw reference_ppsqm logged once equals saved T00 "
            "reference_ppsqm_log matrix slot",
            "candidate premium equals comparable log PPSQM minus the same "
            "saved T00 reference log PPSQM",
            "implied comparable PPSQM is positive finite and lies within "
            "permitted donor log-price range",
        ],
        "estimator_fit_count": 0,
        "preprocessor_fit_count": 0,
        "prediction_or_scoring": False,
        "heldout_targets_or_text_accessed": False,
    }
    receipt_path = output / "reference_smoke_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    receipt["receipt_sha256"] = _sha256(receipt_path)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-snapshot-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run_smoke(
                root=args.root,
                protocol_path=args.protocol,
                source_snapshot_receipt_path=args.source_snapshot_receipt,
                output=args.output,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
