"""Prepare draft adaptive-comparable raw matrices without fitting a model.

This is intentionally a no-fit preflight. It verifies saved T00 raw-matrix
parity, inner-fold alignment, and one appended premium column. GEO/anomaly
review and protocol freeze are prerequisites to treating its outputs as a
candidate experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from avm.data.lineage import load_anchor
from avm.modeling.adaptive_comparables_v6 import (
    MAX_DONORS_V6,
    PRIOR_STRENGTH_V6,
    TIER_COSTS_V6,
    build_inner_oof_features_v6,
    t00_reference_log_map_v6,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from scripts.run_data_v2_t00_baseline import _feature_rows, _fold_split, read_jsonl

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_004"
CONTROL = RUN / "baseline_quality_exclusion_attempt_002/candidate_attempt_001"
CHECKPOINT = RUN / "root_resume_review_attempt_001/current_checkpoint.json"
FIT_MANIFEST = CONTROL / "fit_manifest.json"
ANCHOR = Path("configs/anchors/corrected_t00_20261010.toml")
PROTOCOL = Path(
    "reports/avm/round2_extension/run_20261012/"
    "research_coordination_attempt_001/comparable_protocol_v4.json"
)
SOURCE_SNAPSHOT_RECEIPT = Path(
    "reports/avm/round2_extension/run_20261012/"
    "research_coordination_attempt_001/source_snapshot_attempt_004/"
    "source_snapshot_receipt.json"
)
EXPECTED_LOGICAL_FEATURES = 34
CANDIDATE_FEATURE = "comparable_premium_log_ppsqm"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_checkpoint(root: Path) -> dict[str, Any]:
    checkpoint = json.loads((root / CHECKPOINT).read_text(encoding="utf-8"))
    if checkpoint.get("status") != "ROOT_REVIEW_COMPLETE_RESEARCH_READY":
        raise ValueError("comparable_v6_checkpoint_not_research_ready")
    verified = 0
    for item in checkpoint["current_control"].values():
        path = root / item["path"]
        if not path.is_file() or _sha256(path) != item["sha256"]:
            raise ValueError(f"comparable_v6_control_pin_mismatch:{item['path']}")
        verified += 1
    for relative, expected in checkpoint["review_pins"].items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"comparable_v6_review_pin_mismatch:{relative}")
        verified += 1
    return {"checkpoint_status": checkpoint["status"], "verified_pin_count": verified}


def _verify_protocol_source_pins(root: Path, protocol: dict[str, Any]) -> None:
    source_pins = protocol.get("source_pins")
    if not isinstance(source_pins, dict) or not source_pins:
        raise ValueError("comparable_v6_protocol_source_pins_missing")
    for relative, expected in source_pins.items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"comparable_v6_protocol_source_pin_mismatch:{relative}")


def _verify_source_snapshot(
    root: Path,
    protocol_path: Path,
    protocol: dict[str, Any],
    receipt_path: Path,
) -> str:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "PASS":
        raise ValueError("comparable_v6_source_snapshot_not_pass")
    protocol_sha = _sha256(protocol_path)
    if receipt.get("protocol_sha256") != protocol_sha:
        raise ValueError("comparable_v6_source_snapshot_protocol_hash_mismatch")
    files = {item["path"]: item for item in receipt.get("files", [])}
    if set(files) != set(protocol.get("source_pins", {})):
        raise ValueError("comparable_v6_source_snapshot_path_set_mismatch")
    for relative, expected in protocol["source_pins"].items():
        item = files[relative]
        if item.get("sha256") != expected:
            raise ValueError(f"comparable_v6_source_snapshot_pin_mismatch:{relative}")
        snapshot_path = root / item["snapshot_path"]
        if not snapshot_path.is_file() or _sha256(snapshot_path) != expected:
            raise ValueError(f"comparable_v6_source_snapshot_copy_mismatch:{relative}")
    return _sha256(receipt_path)


def _validate_geo_binding(
    geo_parity: dict[str, Any], cohort_manifest_sha: str, current_rows_sha: str
) -> None:
    if (
        geo_parity.get("cohort_manifest_sha256") != cohort_manifest_sha
        or geo_parity.get("development_rows_sha256") != current_rows_sha
    ):
        raise ValueError("comparable_v6_geo_parity_cohort_binding_mismatch")


def _validate_geo_parity_claims(geo_parity: dict[str, Any]) -> None:
    if geo_parity.get("status") != "PASS":
        raise ValueError("comparable_v6_full_geo_parity_not_pass")
    if geo_parity.get("base34_full_mapping_parity") != "PASS":
        raise ValueError("comparable_v6_base34_full_mapping_parity_not_pass")
    if geo_parity.get("feature_pipeline_parity") != "YES":
        raise ValueError("comparable_v6_feature_pipeline_parity_not_pass")


def _same_matrix(left: Any, right: Any) -> bool:
    a = np.asarray(left, dtype=object)
    b = np.asarray(right, dtype=object)
    if a.shape != b.shape:
        return False
    for x, y in zip(a.flat, b.flat, strict=True):
        x_nan = isinstance(x, (float, np.floating)) and np.isnan(x)
        y_nan = isinstance(y, (float, np.floating)) and np.isnan(y)
        if x_nan or y_nan:
            if not (x_nan and y_nan):
                return False
        elif x != y:
            return False
    return True


def _append_one_column(
    base: Any, ids: list[str], features: list[dict[str, Any]]
) -> np.ndarray:
    if len(set(ids)) != len(ids):
        raise ValueError("comparable_v6_matrix_ids_not_unique")
    by_id = {str(item["observation_id"]): item for item in features}
    if set(by_id) != set(ids):
        raise ValueError("comparable_v6_feature_id_set_mismatch")
    values = np.asarray(
        [float(by_id[identifier][CANDIDATE_FEATURE]) for identifier in ids],
        dtype=float,
    ).reshape(-1, 1)
    original = np.asarray(base, dtype=object)
    augmented = np.column_stack((original, values))
    if augmented.shape != (len(ids), EXPECTED_LOGICAL_FEATURES + 1):
        raise ValueError("comparable_v6_augmented_matrix_shape_mismatch")
    if not _same_matrix(augmented[:, :EXPECTED_LOGICAL_FEATURES], original):
        raise ValueError("comparable_v6_base_matrix_changed")
    return augmented


def _feature_summary(features: list[dict[str, Any]]) -> dict[str, Any]:
    parents = Counter(item["parent_level"] for item in features)
    selected_tiers: Counter[str] = Counter()
    dimensions: Counter[int] = Counter()
    for item in features:
        selected_tiers.update(item["selected_tier_counts"])
        dimensions.update(
            donor["shared_structural_dimension_count"]
            for donor in item["selected_donor_ids"]
        )
    values = [float(item[CANDIDATE_FEATURE]) for item in features]
    return {
        "row_count": len(features),
        "parent_level_counts": dict(sorted(parents.items())),
        "selected_tier_counts": dict(sorted(selected_tiers.items())),
        "shared_dimension_counts_across_selected_donors": dict(
            sorted(dimensions.items())
        ),
        "selected_donor_count_min": min(
            item["selected_donor_count"] for item in features
        ),
        "selected_donor_count_max": max(
            item["selected_donor_count"] for item in features
        ),
        "premium_min": min(values),
        "premium_max": max(values),
        "premium_mean": float(np.mean(values)),
    }


def _validate_reference_matrix(
    *,
    ids: list[str],
    base_matrix: Any,
    reference_rows: dict[str, dict[str, Any]],
    feature_contract_order: tuple[str, ...],
) -> dict[str, float]:
    reference_index = feature_contract_order.index("reference_ppsqm_log")
    expected_ids = set(ids)
    if set(reference_rows) != expected_ids:
        raise ValueError("comparable_v6_reference_alignment_id_set_mismatch")
    logged = t00_reference_log_map_v6(
        {
            identifier: reference_rows[identifier]["reference_ppsqm"]
            for identifier in ids
        }
    )
    matrix_log_reference = np.asarray(base_matrix, dtype=object)[
        :, reference_index
    ].astype(float)
    ordered_log_reference = np.asarray([logged[identifier] for identifier in ids])
    if not np.allclose(
        matrix_log_reference, ordered_log_reference, rtol=1e-12, atol=1e-12
    ):
        raise ValueError("comparable_v6_saved_reference_matrix_log_mismatch")
    return {
        identifier: float(matrix_log_reference[index])
        for index, identifier in enumerate(ids)
    }


def _validate_reference_units(
    *,
    ids: list[str],
    base_matrix: Any,
    reference_rows: dict[str, dict[str, Any]],
    features: list[dict[str, Any]],
    feature_contract_order: tuple[str, ...],
    allowed_log_price_min: float,
    allowed_log_price_max: float,
) -> None:
    logged = _validate_reference_matrix(
        ids=ids,
        base_matrix=base_matrix,
        reference_rows=reference_rows,
        feature_contract_order=feature_contract_order,
    )
    expected_ids = set(ids)
    by_id = {str(item["observation_id"]): item for item in features}
    if set(by_id) != expected_ids:
        raise ValueError("comparable_v6_feature_reference_id_set_mismatch")
    for identifier in ids:
        feature = by_id[identifier]
        reference_log = logged[identifier]
        comparable_log = float(feature["comparable_log_ppsqm"])
        premium = float(feature[CANDIDATE_FEATURE])
        implied_ppsqm = float(np.exp(comparable_log))
        if not np.isfinite(implied_ppsqm) or implied_ppsqm <= 0:
            raise ValueError("comparable_v6_nonpositive_or_nonfinite_implied_ppsqm")
        if (
            not allowed_log_price_min - 1e-12
            <= comparable_log
            <= allowed_log_price_max + 1e-12
        ):
            raise ValueError("comparable_v6_comparable_outside_fit_donor_log_range")
        if not np.isclose(
            feature["t00_reference_log_ppsqm"], reference_log, rtol=1e-12, atol=1e-12
        ):
            raise ValueError("comparable_v6_feature_reference_log_mismatch")
        if not np.isclose(
            premium, comparable_log - reference_log, rtol=1e-12, atol=1e-12
        ):
            raise ValueError("comparable_v6_premium_subtraction_mismatch")


def prepare(
    root: Path,
    output: Path,
    *,
    protocol_path: Path = PROTOCOL,
    geo_parity_receipt_path: Path,
    source_snapshot_receipt_path: Path = SOURCE_SNAPSHOT_RECEIPT,
) -> dict[str, Any]:
    root = root.resolve()
    output = output if output.is_absolute() else root / output
    output = output.resolve()
    if output.exists():
        raise FileExistsError("comparable_v6_attempt_output_exists")
    checkpoint_check = _verify_checkpoint(root)
    protocol_path = (
        protocol_path if protocol_path.is_absolute() else root / protocol_path
    )
    protocol_path = protocol_path.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("comparable_v6_protocol_not_frozen")
    _verify_protocol_source_pins(root, protocol)
    source_snapshot_receipt_path = (
        source_snapshot_receipt_path
        if source_snapshot_receipt_path.is_absolute()
        else root / source_snapshot_receipt_path
    ).resolve()
    source_snapshot_sha = _verify_source_snapshot(
        root, protocol_path, protocol, source_snapshot_receipt_path
    )
    geo_parity_receipt_path = (
        geo_parity_receipt_path
        if geo_parity_receipt_path.is_absolute()
        else root / geo_parity_receipt_path
    ).resolve()
    geo_parity = json.loads(geo_parity_receipt_path.read_text(encoding="utf-8"))
    _validate_geo_parity_claims(geo_parity)
    if _sha256(geo_parity_receipt_path) != protocol.get("geo_parity_receipt_sha256"):
        raise ValueError("comparable_v6_geo_parity_receipt_hash_mismatch")
    cohort_manifest_sha = _sha256(root / COHORT / "cohort_manifest.json")
    current_rows_sha = json.loads((root / CHECKPOINT).read_text(encoding="utf-8"))[
        "current_control"
    ]["development_rows"]["sha256"]
    _validate_geo_binding(geo_parity, cohort_manifest_sha, current_rows_sha)
    if protocol.get("cohort_manifest_sha256") != cohort_manifest_sha:
        raise ValueError("comparable_v6_protocol_cohort_binding_mismatch")
    fit_manifest = json.loads((root / FIT_MANIFEST).read_text(encoding="utf-8"))
    cohort_manifest = json.loads(
        (root / COHORT / "cohort_manifest.json").read_text(encoding="utf-8")
    )
    if cohort_manifest["cohort_version"] != "data_v2_quality_flag_exclusion_v1":
        raise ValueError("comparable_v6_cohort_version_mismatch")
    if (
        _sha256(root / COHORT / "cohort_manifest.json")
        != fit_manifest["cohort_manifest_sha256"]
    ):
        raise ValueError("comparable_v6_baseline_cohort_manifest_mismatch")

    rows = read_jsonl(root / COHORT / "development_rows.jsonl")
    folds = read_jsonl(root / COHORT / "fold_assignments.jsonl")
    if _sha256(root / COHORT / "development_rows.jsonl") != fit_manifest.get(
        "cohort_rows_sha256"
    ):
        # Fit manifest pins the original cohort path/schema rather than a copy;
        # the current checkpoint's current_control pin is authoritative here.
        expected = json.loads((root / CHECKPOINT).read_text(encoding="utf-8"))[
            "current_control"
        ]["development_rows"]["sha256"]
        if _sha256(root / COHORT / "development_rows.jsonl") != expected:
            raise ValueError("comparable_v6_development_rows_pin_mismatch")
    checkpoint = json.loads((root / CHECKPOINT).read_text(encoding="utf-8"))
    if (
        _sha256(root / COHORT / "fold_assignments.jsonl")
        != checkpoint["current_control"]["fold_assignments"]["sha256"]
    ):
        raise ValueError("comparable_v6_fold_assignments_pin_mismatch")

    anchor = load_anchor(root / ANCHOR, repo_root=root)
    contract = feature_contract(anchor.payload)
    if len(contract.logical_order) != EXPECTED_LOGICAL_FEATURES:
        raise ValueError("comparable_v6_t00_logical_feature_count_mismatch")
    feature_rows = _feature_rows(rows)
    fold_summaries = []
    fold_details = fit_manifest["folds"]
    for fold_id, (outer_fit, outer_query) in enumerate(
        _fold_split(feature_rows, folds)
    ):
        print(
            f"comparable_v6 preflight outer fold {fold_id + 1}/5 started "
            f"(fit={len(outer_fit)}, query={len(outer_query)})",
            flush=True,
        )
        matrices = build_scope_matrices(
            outer_fit,
            [
                {key: value for key, value in row.items() if key != "asking_price_vnd"}
                for row in outer_query
            ],
            anchor=anchor,
        )
        expected_fold = fold_details[fold_id]
        if (
            historical_matrix_hash(matrices.fit.matrix)
            != expected_fold["fit_raw_matrix_sha256"]
        ):
            raise ValueError(f"comparable_v6_t00_fit_matrix_parity_mismatch:{fold_id}")
        if (
            historical_matrix_hash(matrices.query.matrix)
            != expected_fold["query_raw_matrix_sha256"]
        ):
            raise ValueError(
                f"comparable_v6_t00_query_matrix_parity_mismatch:{fold_id}"
            )

        fit_refs = {
            str(item["observation_id"]): item for item in matrices.fit.references
        }
        fit_ids = [str(row["observation_id"]) for row in outer_fit]
        if set(fit_refs) != set(fit_ids):
            raise ValueError(f"comparable_v6_t00_inner_reference_id_mismatch:{fold_id}")
        inner_reference_map = _validate_reference_matrix(
            ids=fit_ids,
            base_matrix=matrices.fit.matrix,
            reference_rows=fit_refs,
            feature_contract_order=tuple(contract.logical_order),
        )
        inner_fold_map = {
            identifier: int(fit_refs[identifier]["oof_fold"]) for identifier in fit_ids
        }
        train_features = build_inner_oof_features_v6(
            outer_fit,
            inner_reference_map,
            expected_fold_by_observation=inner_fold_map,
        )
        if len(train_features) != len(outer_fit):
            raise ValueError(f"comparable_v6_inner_feature_coverage_mismatch:{fold_id}")
        query_refs = {
            str(item["observation_id"]): item for item in matrices.query.references
        }
        query_reference_log_map = _validate_reference_matrix(
            ids=[str(row["observation_id"]) for row in outer_query],
            base_matrix=matrices.query.matrix,
            reference_rows=query_refs,
            feature_contract_order=tuple(contract.logical_order),
        )
        query_features = []
        index_rows = outer_fit
        from avm.modeling.adaptive_comparables_v6 import PreparedComparableIndexV6

        donor_index = PreparedComparableIndexV6(index_rows)
        for query in outer_query:
            query_id = str(query["observation_id"])
            targetless = {
                key: value for key, value in query.items() if key != "asking_price_vnd"
            }
            reference = query_refs[query_id].get("reference_ppsqm")
            if reference is None:
                raise ValueError(
                    f"comparable_v6_outer_t00_reference_missing:{fold_id}:{query_id}"
                )
            query_features.append(
                donor_index.transform(
                    targetless,
                    t00_reference_log_ppsqm=query_reference_log_map[query_id],
                )
            )
        query_feature_ids = [item["observation_id"] for item in query_features]
        expected_query_ids = [str(row["observation_id"]) for row in outer_query]
        if query_feature_ids != expected_query_ids:
            raise ValueError(f"comparable_v6_outer_query_coverage_mismatch:{fold_id}")
        if not _same_matrix(
            matrices.fit.matrix,
            _append_one_column(matrices.fit.matrix, fit_ids, train_features)[
                :, :EXPECTED_LOGICAL_FEATURES
            ],
        ):
            raise ValueError(f"comparable_v6_fit_base_matrix_changed:{fold_id}")
        query_ids = [str(row["observation_id"]) for row in outer_query]
        donor_log_values = [
            float(np.log(float(row["asking_price_vnd"]) / float(row["area_m2"])))
            for row in outer_fit
            if float(row["asking_price_vnd"]) > 0 and float(row["area_m2"]) > 0
        ]
        if not donor_log_values:
            raise ValueError("comparable_v6_outer_fit_has_no_eligible_price_area")
        donor_log_min = min(donor_log_values)
        donor_log_max = max(donor_log_values)
        _validate_reference_units(
            ids=fit_ids,
            base_matrix=matrices.fit.matrix,
            reference_rows=fit_refs,
            features=train_features,
            feature_contract_order=tuple(contract.logical_order),
            allowed_log_price_min=donor_log_min,
            allowed_log_price_max=donor_log_max,
        )
        _validate_reference_units(
            ids=query_ids,
            base_matrix=matrices.query.matrix,
            reference_rows=query_refs,
            features=query_features,
            feature_contract_order=tuple(contract.logical_order),
            allowed_log_price_min=donor_log_min,
            allowed_log_price_max=donor_log_max,
        )
        augmented_fit = _append_one_column(matrices.fit.matrix, fit_ids, train_features)
        augmented_query = _append_one_column(
            matrices.query.matrix, query_ids, query_features
        )
        fold_summaries.append(
            {
                "fold_id": fold_id,
                "fit_rows": len(outer_fit),
                "query_rows": len(outer_query),
                "t00_fit_raw_matrix_sha256": historical_matrix_hash(
                    matrices.fit.matrix
                ),
                "t00_query_raw_matrix_sha256": historical_matrix_hash(
                    matrices.query.matrix
                ),
                "augmented_fit_raw_matrix_sha256": historical_matrix_hash(
                    augmented_fit
                ),
                "augmented_query_raw_matrix_sha256": historical_matrix_hash(
                    augmented_query
                ),
                "fit_feature_diagnostics": _feature_summary(train_features),
                "query_feature_diagnostics": _feature_summary(query_features),
                "inner_fold_mapping_matches_t00": True,
                "query_target_supplied_to_comparable_builder": False,
                "estimator_fit_count": 0,
                "preprocessor_fit_count": 0,
            }
        )
        print(
            f"comparable_v6 preflight outer fold {fold_id + 1}/5 complete",
            flush=True,
        )

    outer_query_row_count = sum(item["query_rows"] for item in fold_summaries)
    if outer_query_row_count != len(rows):
        raise ValueError("comparable_v6_outer_query_total_coverage_mismatch")
    evidence = {
        "schema_version": "avm.data-v2.comparable-v6-preflight.v1",
        "status": "PREFLIGHT_PASS_NO_FIT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": _sha256(protocol_path),
        "source_snapshot_receipt_sha256": source_snapshot_sha,
        "geo_parity_receipt_sha256": _sha256(geo_parity_receipt_path),
        "geo_parity_status": geo_parity["status"],
        "base34_full_mapping_parity": geo_parity["base34_full_mapping_parity"],
        "feature_pipeline_parity": geo_parity["feature_pipeline_parity"],
        "t00_reference_units": (
            "raw_reference_ppsqm_logged_once_before_v6_inner_and_outer_features"
        ),
        "reference_unit_validation": [
            "PASS_ALL_FIT_AND_QUERY_ROWS",
            "baseline_reference_log_slot_equals_log_saved_reference",
            "premium_equals_comparable_log_minus_reference_log",
            "comparable_log_within_outer_fit_donor_log_range",
            "exp(comparable_log)>0",
        ],
        "cohort_version": cohort_manifest["cohort_version"],
        "cohort_manifest_sha256": _sha256(root / COHORT / "cohort_manifest.json"),
        "development_rows_sha256": _sha256(root / COHORT / "development_rows.jsonl"),
        "fold_assignments_sha256": _sha256(root / COHORT / "fold_assignments.jsonl"),
        "t00_fit_manifest_sha256": _sha256(root / FIT_MANIFEST),
        "t00_oof_sha256": fit_manifest["oof_predictions_sha256"],
        "checkpoint_verification": checkpoint_check,
        "base_logical_feature_count": EXPECTED_LOGICAL_FEATURES,
        "augmented_logical_feature_count": EXPECTED_LOGICAL_FEATURES + 1,
        "base_feature_names": list(contract.logical_order),
        "added_feature_name": CANDIDATE_FEATURE,
        "prespecified_constants": {
            "max_donors": MAX_DONORS_V6,
            "prior_strength": PRIOR_STRENGTH_V6,
            "tier_costs": TIER_COSTS_V6,
            "missing_bed_bath_handling": "diagnostic_only_no_distance_penalty",
        },
        "folds": fold_summaries,
        "counts": {
            "outer_fold_count": len(fold_summaries),
            "outer_query_row_count": outer_query_row_count,
            "inner_crossfit_training_feature_rows_total": sum(
                item["fit_rows"] for item in fold_summaries
            ),
            "estimator_fit_count": 0,
            "preprocessor_fit_count": 0,
            "candidate_prediction_count": 0,
            "query_targets_supplied_to_comparable_builder": False,
        },
        "limitations": [
            "The feature is structural-only; GEO is parity context, not "
            "similarity input.",
            "This preflight does not evaluate candidate OOF predictions or "
            "promotion status.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    path = output / "preflight_evidence.json"
    path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    evidence["preflight_evidence_sha256"] = _sha256(path)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--geo-parity-receipt", type=Path, required=True)
    parser.add_argument(
        "--source-snapshot-receipt", type=Path, default=SOURCE_SNAPSHOT_RECEIPT
    )
    args = parser.parse_args()
    evidence = prepare(
        args.root,
        args.output,
        protocol_path=args.protocol,
        geo_parity_receipt_path=args.geo_parity_receipt,
        source_snapshot_receipt_path=args.source_snapshot_receipt,
    )
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
