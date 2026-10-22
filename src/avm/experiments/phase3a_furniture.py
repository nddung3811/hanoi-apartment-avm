"""Frozen single-feature furniture recovery OOF experiment.

Preflight is deliberately separate from fitting. It verifies the Phase 2B
saved control states against pinned train-only inputs, then the fit command can
run exactly the five authorized candidate folds.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from scipy import sparse

from avm.data.lineage import load_anchor, verify_anchor
from avm.diagnostics.phase2d_data import (
    canonical_ids_sha256,
    load_phase2d_covariates,
    load_training_labels,
)
from avm.diagnostics.strict_json import strict_json_load
from avm.modeling.features.contracts import adapt_corrected_t00_rows, feature_contract
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from avm.modeling.models import build_historical_pipeline, positive_target
from avm.modeling.preprocessing import fit_transform_scope
from avm.modeling.splits import load_split_manifest, require_group_isolation

RUN_REL = Path("reports/avm/phase3a_furniture_recovery/run_20261011")
PLAN_REL = RUN_REL / "analysis/frozen_analysis_plan_v3.json"
LINEAGE_REL = RUN_REL / "analysis/protocol_lineage_v3.json"
PHASE2B_REL = Path("reports/avm/phase2_research_basis/run_20261011/oof")
PHASE2E_REL = Path("reports/avm/phase2e_data_adjudication/run_20261011")
PROTOCOL_REL = Path("configs/protocols/phase3a_furniture_recovery_v3.toml")
PREFLIGHT_REL = RUN_REL / "preflight_attempt_006"
CANDIDATE_REL = RUN_REL / "candidate_attempt_003"
CANONICAL_FURNITURE = {
    "fully_furnished",
    "basic_furnishing",
    "unfurnished",
    "furnished_unspecified",
}
EXPECTED_PINS = {
    "phase3a_plan": "22685e28a546e66b443497f57813cbe41756ee28bf9a2dde5bd257bdfe06794d",
    "phase3a_lineage": (
        "817a4f4818953cd88678712aa7a9925a747980f0c1531baa217b8a8393e2b650"
    ),
    "phase2e_manifest": (
        "2c1adade67b684679c9c63816457ec6815fcd220c91465d1e5ddef247ff724aa"
    ),
    "phase2e_row_ledger": (
        "570f9f0db809edab0c8bbe4e632384286c509243e898e94fc8fa6c06481778f3"
    ),
    "phase2b_manifest": (
        "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e"
    ),
    "phase2b_predictions": (
        "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58"
    ),
    "phase2b_fold_audit": (
        "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e"
    ),
    "phase2b_fold_states": (
        "4c1ddd89d492aa2f31f831f800b73f9e8e1d27e3da0a159e58c5d2eb261091ee"
    ),
    "phase2e_category_support": (
        "ab7c2e524b2500e0e9218db3821758d64ace5634a28f61fde88f308812b93965"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    blob = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sha256_ids(values: set[str] | list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, values))).encode()).hexdigest()


def _all_finite(matrix: Any) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    try:
        numeric = np.asarray(values).astype(np.float64, copy=False)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(numeric).all())


def _fit_predict_encoded(
    model: Any,
    transformed_fit: Any,
    transformed_query: Any,
    fit_rows: list[dict[str, Any]],
    on_fit_start: Callable[[], None] | None = None,
) -> tuple[np.ndarray, float]:
    if not _all_finite(transformed_fit):
        raise ValueError("candidate_encoded_fit_nonfinite")
    if not _all_finite(transformed_query):
        raise ValueError("candidate_encoded_query_nonfinite")
    if on_fit_start is not None:
        on_fit_start()
    fit_started = time.perf_counter()
    model.fit(transformed_fit, np.log(positive_target(fit_rows)))
    fit_seconds = time.perf_counter() - fit_started
    log_prediction = model.predict(transformed_query)
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = np.exp(log_prediction)
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("candidate_prediction_invalid")
    return prediction, fit_seconds


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _check_pins(root: Path) -> dict[str, str]:
    paths = {
        "phase3a_plan": PLAN_REL,
        "phase3a_lineage": LINEAGE_REL,
        "phase2e_manifest": PHASE2E_REL / "manifest.json",
        "phase2e_row_ledger": PHASE2E_REL / "provenance/seven_field_row_ledger.jsonl",
        "phase2e_category_support": PHASE2E_REL
        / "categories/seven_field_category_support.json",
        "phase2b_manifest": PHASE2B_REL / "manifest.json",
        "phase2b_predictions": PHASE2B_REL / "oof_predictions.jsonl",
        "phase2b_fold_audit": PHASE2B_REL / "fold_audit.json",
        "phase2b_fold_states": PHASE2B_REL / "fold_states.joblib",
    }
    actual = {name: sha256_file(root / rel) for name, rel in paths.items()}
    for name, expected in EXPECTED_PINS.items():
        if actual.get(name) != expected:
            raise ValueError(f"phase3a_pinned_artifact_hash_mismatch:{name}")
    return actual


def _validate_protocol_lineage(lineage: dict[str, Any]) -> None:
    attempts = lineage.get("attempts", [])
    if len(attempts) != 3 or any(item.get("fit_count") != 0 for item in attempts):
        raise ValueError("phase3a_attempt_lineage_fit_count_not_zero")
    if attempts[0].get("decision_status") != "ABORTED_BEFORE_FIT_PROTOCOL_ERROR":
        raise ValueError("attempt_1_abort_lineage_missing")
    if attempts[1].get("decision_status") != "ABORTED_BEFORE_FIT_SOURCE_LOCATOR_ERROR":
        raise ValueError("attempt_2_abort_lineage_missing")
    if attempts[2].get("freeze_status") != "FROZEN_BEFORE_CANDIDATE_FIT" or attempts[
        2
    ].get("decision_status", {}).get("allowed") != [
        "PROMISING",
        "NEUTRAL",
        "REGRESSIVE",
        "INCONCLUSIVE",
    ]:
        raise ValueError("attempt_3_freeze_lineage_mismatch")
    repair = lineage.get("v2_to_v3_repair", {})
    if (
        repair.get("change_class") != "source_locator_only"
        or repair.get("normalized_modeling_semantics_diff") != "NONE"
        or repair.get("v2_normalized_semantics_sha256")
        != repair.get("v3_normalized_semantics_sha256")
    ):
        raise ValueError("protocol_repair_changed_modeling_semantics")
    strict_json = lineage.get("strict_json", {})
    if (
        strict_json.get("v3_roundtrip") != "PASS"
        or strict_json.get("nested_duplicate_keys_rejected") is not True
    ):
        raise ValueError("phase3a_strict_json_validation_not_proven")
    ledger = attempts[2].get("source_ledger_audit", {})
    if (
        ledger.get("row_count") != 6263
        or ledger.get("target_values_included") is not False
        or ledger.get("corrected_path") != "f1_values.listing_furnishing_claim"
        or ledger.get("train_unknown_count") != 787
        or ledger.get("furniture_known_by_partition", {}).get("train") != 3285
    ):
        raise ValueError("phase3a_v3_source_ledger_audit_mismatch")


def _load_oof_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"oof_row_not_object:{line_no}")
            rows.append(row)
    return rows


def _same_cell(left: Any, right: Any) -> bool:
    if left is None and right is None:
        return True
    try:
        left_nan = bool(np.isnan(left))
        right_nan = bool(np.isnan(right))
    except (TypeError, ValueError):
        left_nan = right_nan = False
    if left_nan or right_nan:
        return left_nan and right_nan
    return type(left) is type(right) and left == right or left == right


def _same_non_furniture(
    control: np.ndarray, candidate: np.ndarray, names: tuple[str, ...]
) -> dict[str, Any]:
    if control.shape != candidate.shape or control.shape[1] != len(names):
        raise ValueError("raw_matrix_shape_mismatch")
    furniture_col = names.index("listing_furniture")
    mismatches: list[dict[str, Any]] = []
    furniture_differences = 0
    for row_index in range(control.shape[0]):
        for col_index, name in enumerate(names):
            left, right = control[row_index, col_index], candidate[row_index, col_index]
            if _same_cell(left, right):
                continue
            if col_index == furniture_col:
                furniture_differences += 1
            else:
                mismatches.append(
                    {
                        "row_index": row_index,
                        "logical_field": name,
                        "control": str(left),
                        "candidate": str(right),
                    }
                )
                if len(mismatches) >= 5:
                    break
        if mismatches:
            break
    if mismatches:
        raise ValueError(f"non_furniture_raw_input_changed:{mismatches}")
    return {
        "logical_field_count": len(names),
        "furniture_column_index": furniture_col,
        "other_logical_slots_equal": len(names) - 1,
        "different_furniture_cells": furniture_differences,
    }


def _non_furniture_projection_hash(matrix: np.ndarray, names: tuple[str, ...]) -> str:
    selected = [
        index for index, name in enumerate(names) if name != "listing_furniture"
    ]
    return historical_matrix_hash(matrix[:, selected])


def _furniture_from_phase2e(root: Path) -> tuple[dict[str, str | None], dict[str, Any]]:
    ledger = root / PHASE2E_REL / "provenance/seven_field_row_ledger.jsonl"
    values: dict[str, str | None] = {}
    partitions: dict[str, Counter[str]] = {
        name: Counter() for name in ("train", "validation", "test")
    }
    path_counts: Counter[str] = Counter()
    with ledger.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            row = json.loads(line)
            if row.get("target_values_included") is not False:
                raise ValueError(f"phase2e_row_ledger_target_gate_failed:{line_no}")
            observation_id = str(row.get("observation_id") or "")
            if not observation_id or observation_id in values:
                raise ValueError(f"phase2e_furniture_duplicate_or_missing_id:{line_no}")
            partition = str(row.get("partition") or "")
            if partition not in partitions:
                raise ValueError(f"phase2e_furniture_invalid_partition:{line_no}")
            field_record = row.get("fields", {}).get("listing_furniture", {})
            corrected_paths = (
                field_record.get("source_to_adapter", {})
                .get("corrected_TASK24", {})
                .get("key_or_alias_paths", [])
            )
            for source_path in corrected_paths:
                path_counts[str(source_path)] += 1
            canonical = field_record.get("corrected_f1_value")
            if canonical is not None:
                canonical = str(canonical)
                if canonical not in CANONICAL_FURNITURE:
                    raise ValueError(
                        f"phase2e_furniture_value_outside_contract:{line_no}"
                    )
                if "f1_values.listing_furnishing_claim" not in corrected_paths:
                    raise ValueError(
                        f"phase2e_furniture_canonical_without_exact_claim_path:{line_no}"
                    )
                partitions[partition][canonical] += 1
            else:
                partitions[partition]["UNKNOWN"] += 1
            values[observation_id] = canonical
    expected_partitions = {"train": 4072, "validation": 949, "test": 1242}
    counts_by_partition = {
        name: sum(counts.values()) for name, counts in partitions.items()
    }
    if counts_by_partition != expected_partitions or len(values) != 6263:
        raise ValueError(f"phase2e_furniture_cohort_mismatch:{counts_by_partition}")
    known = sum(
        sum(count for category, count in counts.items() if category != "UNKNOWN")
        for counts in partitions.values()
    )
    train_known = sum(
        value
        for category, value in partitions["train"].items()
        if category != "UNKNOWN"
    )
    if known != 5006 or train_known != 3285:
        raise ValueError(f"phase2e_furniture_coverage_mismatch:{known}:{train_known}")
    return values, {
        "row_count": len(values),
        "partition_counts": counts_by_partition,
        "known_count": known,
        "train_known_count": train_known,
        "train_unknown_count": 4072 - train_known,
        "category_counts_by_partition": {
            name: dict(counts) for name, counts in partitions.items()
        },
        "corrected_TASK24_source_path_counts": dict(path_counts),
        "canonical_value_source_path": "f1_values.listing_furnishing_claim",
    }


def _adapt_covariates(
    root: Path,
) -> tuple[Any, Any, Any, dict[str, str | None], dict[str, Any]]:
    data = load_phase2d_covariates(root)
    corrected = list(data.corrected_rows)
    raw_records: list[dict[str, Any]] = []
    geo_records: list[dict[str, Any]] = []
    for record in corrected:
        clean = dict(record)
        geo = clean.pop("geo", {})
        clean.pop("anchor_id", None)
        clean.pop("row_role", None)
        if "asking_price_vnd" in clean:
            raise ValueError("target_field_present_in_covariate_loader_output")
        raw_records.append(clean)
        geo_records.append(
            {
                "observation_id": clean.get("observation_id"),
                "source_listing_id": clean.get("source_listing_id"),
                "geo_values": geo.get("geo_values", {})
                if isinstance(geo, dict)
                else {},
            }
        )
    adapted = adapt_corrected_t00_rows(
        raw_records,
        geo_records,
        expected_partition_counts={"train": 4072, "validation": 949, "test": 1242},
    )
    furniture_values, furniture_audit = _furniture_from_phase2e(root)
    rows_by_id = {str(row["observation_id"]): row for row in adapted.rows}
    raw_by_id = {str(row["observation_id"]): row for row in raw_records}
    if len(rows_by_id) != 6263 or set(rows_by_id) != set(furniture_values):
        raise ValueError("phase2e_ledger_and_corrected_anchor_id_set_mismatch")
    for obs_id, row in rows_by_id.items():
        record = raw_by_id[obs_id]
        f1 = record.get("f1_values") or {}
        direct = f1.get("listing_furnishing_claim") if isinstance(f1, dict) else None
        ledger_value = furniture_values[obs_id]
        if direct != ledger_value:
            raise ValueError(f"phase2e_corrected_f1_value_mismatch:{obs_id}")
        row["listing_furniture"] = ledger_value
    if adapted.audit.get("target_fields_read") != []:
        raise ValueError("adapter_target_field_read_audit_not_empty")
    return (
        data,
        adapted,
        rows_by_id,
        furniture_values,
        {
            "phase2d_target_fields_read": [],
            "adapter_audit": adapted.audit,
            "furniture_source_audit": furniture_audit,
            "covariate_loader_verification": data.verification,
            "coverage": data.coverage,
        },
    )


def _reference_equal(
    control_reference: dict[str, Any], candidate_reference: dict[str, Any]
) -> bool:
    keys = set(control_reference) | set(candidate_reference)
    return all(
        _same_cell(control_reference.get(key), candidate_reference.get(key))
        for key in keys
    )


def _fold_preflight(
    *,
    anchor: Any,
    split: Any,
    rows_by_id: dict[str, dict[str, Any]],
    labels: dict[str, float],
    control_rows_by_id: dict[str, dict[str, Any]],
    control_oof_by_id: dict[str, dict[str, Any]],
    states: dict[str, Any],
    control_audit: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from avm.diagnostics.phase2_reference import _donor_buckets, _selected_donors

    fold_audit_by_id = {int(item["fold"]): item for item in control_audit["folds"]}
    candidate_rows: list[dict[str, Any]] = []
    fold_results: list[dict[str, Any]] = []
    contract = feature_contract(anchor.payload)
    if (
        len(contract.logical_order) != 34
        or contract.logical_order.count("listing_furniture") != 1
    ):
        raise ValueError("unexpected_frozen_logical_feature_contract")
    if contract.encoded_width != 493:
        raise ValueError("unexpected_anchor_encoded_width")
    fold_specs = split.payload.get("folds")
    if not isinstance(fold_specs, list) or len(fold_specs) != 5:
        raise ValueError("expected_exactly_five_frozen_outer_folds")

    for spec in fold_specs:
        fold_id = int(spec["fold"])
        fit_ids = [str(value) for value in spec["fit_ids"]]
        query_ids = [str(value) for value in spec["oof_ids"]]
        state = states.get(str(fold_id))
        audit = fold_audit_by_id.get(fold_id)
        if state is None or audit is None:
            raise ValueError(f"phase2b_fold_state_or_audit_missing:{fold_id}")
        if canonical_ids_sha256(set(fit_ids)) != spec["fit_ids_sha256"]:
            raise ValueError(f"outer_fit_id_hash_mismatch:{fold_id}")
        if canonical_ids_sha256(set(query_ids)) != spec["oof_ids_sha256"]:
            raise ValueError(f"outer_query_id_hash_mismatch:{fold_id}")
        if set(fit_ids) & set(query_ids):
            raise ValueError(f"outer_fit_query_id_overlap:{fold_id}")
        if not (set(fit_ids) | set(query_ids)).issubset(rows_by_id):
            raise ValueError(f"outer_fold_contains_noncohort_id:{fold_id}")
        fit_rows = []
        for obs_id in fit_ids:
            row = dict(rows_by_id[obs_id])
            row["asking_price_vnd"] = float(labels[obs_id])
            fit_rows.append(row)
        query_rows = []
        control_fit_rows = []
        control_query_rows = []
        for obs_id in fit_ids:
            old = dict(control_rows_by_id[obs_id])
            old["asking_price_vnd"] = float(labels[obs_id])
            control_fit_rows.append(old)
        for obs_id in query_ids:
            trial = dict(rows_by_id[obs_id])
            trial.pop("asking_price_vnd", None)
            query_rows.append(trial)
            old = dict(control_rows_by_id[obs_id])
            old.pop("asking_price_vnd", None)
            control_query_rows.append(old)
        isolation = require_group_isolation(fit_rows, query_rows)
        if not isolation["passed"]:
            raise ValueError(f"control_fold_group_isolation_failed:{fold_id}")
        candidate_matrices = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
        control_matrices = build_scope_matrices(
            control_fit_rows, control_query_rows, anchor=anchor
        )
        fit_change = _same_non_furniture(
            control_matrices.fit.matrix,
            candidate_matrices.fit.matrix,
            contract.logical_order,
        )
        query_change = _same_non_furniture(
            control_matrices.query.matrix,
            candidate_matrices.query.matrix,
            contract.logical_order,
        )
        if (
            historical_matrix_hash(control_matrices.fit.matrix)
            != audit["fit_raw_matrix_sha256"]
        ):
            raise ValueError(f"control_fit_raw_matrix_hash_mismatch:{fold_id}")
        if (
            historical_matrix_hash(control_matrices.query.matrix)
            != audit["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"control_query_raw_matrix_hash_mismatch:{fold_id}")
        if (
            historical_matrix_hash(state["query_raw_matrix"])
            != audit["query_raw_matrix_sha256"]
        ):
            raise ValueError(
                f"saved_control_state_query_matrix_hash_mismatch:{fold_id}"
            )
        if historical_matrix_hash(state["query_raw_matrix"]) != historical_matrix_hash(
            control_matrices.query.matrix
        ):
            raise ValueError(
                f"reconstructed_control_query_matrix_differs_saved_state:{fold_id}"
            )
        saved_query_ids = list(map(str, state["query_ids"]))
        if saved_query_ids != query_ids:
            raise ValueError(f"saved_control_state_query_id_order_mismatch:{fold_id}")

        preprocessor = state["pipeline"].named_steps["preprocess"]
        fit_encoded = preprocessor.transform(control_matrices.fit.matrix)
        query_encoded = preprocessor.transform(control_matrices.query.matrix)
        if historical_matrix_hash(fit_encoded) != audit["fit_encoded_matrix_sha256"]:
            raise ValueError(
                f"saved_control_preprocessor_fit_transform_mismatch:{fold_id}"
            )
        if (
            historical_matrix_hash(query_encoded)
            != audit["query_encoded_matrix_sha256"]
        ):
            raise ValueError(
                f"saved_control_preprocessor_query_transform_mismatch:{fold_id}"
            )
        names = [str(item) for item in preprocessor.get_feature_names_out()]
        if names != list(state["encoded_names"]):
            raise ValueError(f"saved_control_encoded_names_mismatch:{fold_id}")
        if sha256_json(names) != audit["encoded_feature_names_sha256"]:
            raise ValueError(f"saved_control_encoded_name_hash_mismatch:{fold_id}")
        fit_cluster_ids = {str(row["property_cluster_id"]) for row in fit_rows}
        query_cluster_ids = {str(row["property_cluster_id"]) for row in query_rows}
        if fit_cluster_ids & query_cluster_ids:
            raise ValueError(f"control_fit_query_cluster_overlap:{fold_id}")
        if sha256_ids(fit_cluster_ids) != audit["fit_cluster_ids_sha256"]:
            raise ValueError(f"control_fit_cluster_hash_mismatch:{fold_id}")
        if sha256_ids(query_cluster_ids) != audit["query_cluster_ids_sha256"]:
            raise ValueError(f"control_query_cluster_hash_mismatch:{fold_id}")
        model = state["pipeline"]
        with np.errstate(over="ignore", invalid="ignore"):
            replay = np.exp(model.predict(control_matrices.query.matrix))
        if not np.isfinite(replay).all() or (replay <= 0).any():
            raise ValueError(f"saved_control_replay_invalid_predictions:{fold_id}")

        donor_buckets = _donor_buckets(control_fit_rows)
        replay_by_id = {
            obs_id: float(value)
            for obs_id, value in zip(query_ids, replay, strict=True)
        }
        ref_checked = 0
        for i, (row, reference, prediction) in enumerate(
            zip(query_rows, candidate_matrices.query.references, replay, strict=True)
        ):
            obs_id = str(row["observation_id"])
            expected = control_oof_by_id[obs_id]
            control_reference = control_matrices.query.references[i]
            if not _reference_equal(control_reference, reference):
                raise ValueError(f"reference_scope_changed_with_furniture:{obs_id}")
            if int(expected["fold"]) != fold_id or str(
                expected["property_cluster_id"]
            ) != str(row["property_cluster_id"]):
                raise ValueError(f"control_oof_identity_fold_mismatch:{obs_id}")
            if float(expected["target_vnd"]) != float(labels[obs_id]):
                raise ValueError(
                    f"control_oof_target_differs_guarded_train_label:{obs_id}"
                )
            if not math.isclose(
                float(expected["prediction_vnd"]),
                float(prediction),
                rel_tol=1e-12,
                abs_tol=1e-8,
            ):
                raise ValueError(f"saved_control_prediction_replay_mismatch:{obs_id}")
            donors = _selected_donors(row, reference, donor_buckets)
            donor_clusters = {str(donor["property_cluster_id"]) for donor in donors}
            if str(row["property_cluster_id"]) in donor_clusters:
                raise ValueError(f"query_cluster_in_reference_donor_pool:{obs_id}")
            donor_hash = hashlib.sha256(
                "\n".join(sorted(donor_clusters)).encode()
            ).hexdigest()
            checks = {
                "reference_ppsqm": float(reference["reference_ppsqm"]),
                "R_vnd": float(row["area_m2"]) * float(reference["reference_ppsqm"]),
                "fallback_level": reference["fallback_level"],
                "support_cluster_count": int(reference["support_cluster_count"]),
                "allowed_donor_cluster_count": len(donor_clusters),
                "reference_donor_cluster_ids_sha256": donor_hash,
            }
            for key, value in checks.items():
                if not _same_cell(expected.get(key), value):
                    raise ValueError(
                        f"control_reference_donor_scope_mismatch:{key}:{obs_id}"
                    )
            ref_checked += 1
            candidate_rows.append(
                {
                    "observation_id": obs_id,
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "fold": fold_id,
                    "target_vnd": float(labels[obs_id]),
                    "prediction_vnd": None,
                    "control_prediction_vnd": float(expected["prediction_vnd"]),
                    "listing_furniture": row["listing_furniture"],
                    "city": row.get("city"),
                    "district": row.get("district"),
                    "project_id": row.get("project_id"),
                    "area_m2": float(row["area_m2"]),
                    "project_cluster_count_log1p": float(
                        candidate_matrices.query.matrix[
                            i,
                            contract.logical_order.index("project_cluster_count_log1p"),
                        ]
                    )
                    if "project_cluster_count_log1p" in contract.logical_order
                    else None,
                    "reference_support_cluster_count": int(
                        reference["support_cluster_count"]
                    ),
                    "support_cluster_count": int(reference["support_cluster_count"]),
                    "reference_ppsqm": float(reference["reference_ppsqm"]),
                    "R_vnd": float(row["area_m2"])
                    * float(reference["reference_ppsqm"]),
                    "fallback_level": reference["fallback_level"],
                    "bedrooms": row.get("bedrooms"),
                }
            )

        fold_results.append(
            {
                "fold": fold_id,
                "fit_observations": len(fit_ids),
                "query_observations": len(query_ids),
                "fit_ids_sha256": spec["fit_ids_sha256"],
                "query_ids_sha256": spec["oof_ids_sha256"],
                "fit_query_cluster_overlap_count": 0,
                "fit_observation_ids_sha256": spec["fit_ids_sha256"],
                "query_observation_ids_sha256": spec["oof_ids_sha256"],
                "fit_cluster_count": len(fit_cluster_ids),
                "query_cluster_count": len(query_cluster_ids),
                "fit_cluster_ids_sha256": sha256_ids(fit_cluster_ids),
                "query_cluster_ids_sha256": sha256_ids(query_cluster_ids),
                "max_reference_donor_overlap_count": 0,
                "query_clusters_excluded_from_model_preprocessor_reference": True,
                "reference_donor_pool_cluster_ids_sha256": sha256_ids(fit_cluster_ids),
                "reference_donor_pool_cluster_count": len(fit_cluster_ids),
                "reference_rows_checked": ref_checked,
                "fit_matrix_hash": audit["fit_raw_matrix_sha256"],
                "query_matrix_hash": audit["query_raw_matrix_sha256"],
                "candidate_fit_matrix_hash": historical_matrix_hash(
                    candidate_matrices.fit.matrix
                ),
                "candidate_query_matrix_hash": historical_matrix_hash(
                    candidate_matrices.query.matrix
                ),
                "saved_control_prediction_replay_max_abs_error": max(
                    abs(
                        float(control_oof_by_id[obs_id]["prediction_vnd"])
                        - replay_by_id[obs_id]
                    )
                    for obs_id in query_ids
                ),
                "33_field_equality": {"fit": fit_change, "query": query_change},
                "non_furniture_raw_projection_sha256": {
                    "fit_control": _non_furniture_projection_hash(
                        control_matrices.fit.matrix, contract.logical_order
                    ),
                    "fit_candidate": _non_furniture_projection_hash(
                        candidate_matrices.fit.matrix, contract.logical_order
                    ),
                    "query_control": _non_furniture_projection_hash(
                        control_matrices.query.matrix, contract.logical_order
                    ),
                    "query_candidate": _non_furniture_projection_hash(
                        candidate_matrices.query.matrix, contract.logical_order
                    ),
                },
                "fit_non_furniture_raw_projection_sha256": (
                    _non_furniture_projection_hash(
                        candidate_matrices.fit.matrix, contract.logical_order
                    )
                ),
                "query_non_furniture_raw_projection_sha256": (
                    _non_furniture_projection_hash(
                        candidate_matrices.query.matrix, contract.logical_order
                    )
                ),
                "control_encoded_width": len(names),
                "control_encoded_feature_name_sha256": audit[
                    "encoded_feature_names_sha256"
                ],
                "candidate_fit_furniture_counts": dict(
                    Counter(
                        str(row.get("listing_furniture") or "UNKNOWN")
                        for row in fit_rows
                    )
                ),
                "candidate_query_furniture_counts": dict(
                    Counter(
                        str(row.get("listing_furniture") or "UNKNOWN")
                        for row in query_rows
                    )
                ),
            }
        )
    candidate_rows.sort(key=lambda row: row["observation_id"])
    if (
        len(candidate_rows) != 4072
        or len({row["observation_id"] for row in candidate_rows}) != 4072
    ):
        raise ValueError("oof_query_coverage_not_exactly_4072")
    return candidate_rows, fold_results


def _prefit_contract(
    root: Path, pins: dict[str, str], plan: dict[str, Any]
) -> dict[str, Any]:
    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=root
    )
    verification = verify_anchor(anchor)
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"),
        expected_sha256=anchor.payload["splits"]["fold_sha256"],
    )
    if plan.get("freeze_status") != "FROZEN_BEFORE_CANDIDATE_FIT":
        raise ValueError("phase3a_plan_not_frozen")
    if plan.get("scope", {}).get("candidate_fields_changed") != ["listing_furniture"]:
        raise ValueError("phase3a_plan_single_change_scope_mismatch")
    if plan.get("decision_status", {}).get("allowed") != [
        "PROMISING",
        "NEUTRAL",
        "REGRESSIVE",
        "INCONCLUSIVE",
    ]:
        raise ValueError("phase3a_plan_decision_contract_mismatch")
    return {
        "schema_version": "avm.phase3a-prefit-contract.v3",
        "experiment_id": "phase3a_furniture_recovery_v1",
        "freeze_status": "FROZEN_BEFORE_CANDIDATE_FIT",
        "decision_status": {"allowed": plan["decision_status"]["allowed"]},
        "anchor_id": anchor.anchor_id,
        "anchor_metadata_verification": {
            "status": verification.verification_status,
            "claim_status": verification.claim_status,
            "checked_pins": len(verification.checked),
        },
        "scope": {
            "train_observations": 4072,
            "fixed_group_oof_folds": 5,
            "validation_targets_opened": False,
            "test_targets_opened": False,
            "candidate_changes": ["listing_furniture"],
            "unchanged_logical_slots": 33,
        },
        "furniture": {
            "source_path": "corrected_covariates.f1_values.listing_furnishing_claim",
            "plan_text_source_path": (
                "corrected_covariates.f1_values.listing_furnishing"
            ),
            "source_path_erratum": (
                "The frozen plan omits the _claim suffix; the pinned Phase 2E "
                "row ledger "
                "and corrected-T00 rows use f1_values.listing_furnishing_claim."
            ),
            "rowwise_source_values_match_ledger": True,
            "phase2e_row_level_authority": (
                "provenance/seven_field_row_ledger.jsonl::"
                "fields.listing_furniture.corrected_f1_value"
            ),
            "canonical_values": sorted(CANONICAL_FURNITURE),
            "missing_value": "UNKNOWN",
            "control_value": "UNKNOWN",
            "candidate_no_new_normalization": True,
            "furniture_specific_rare_threshold": None,
            "onehot_handle_unknown": "ignore",
        },
        "modeling": {
            "feature_contract_sha256": sha256_file(
                anchor.path_for("features", "matrix_contract_path")
            ),
            "reference_code_sha256": anchor.payload["reference"]["sha256"],
            "preprocessing_code_sha256": anchor.payload["preprocessing"]["sha256"],
            "model_config": anchor.payload["model"],
            "split_manifest_sha256": split.sha256,
            "objective_and_target": (
                "frozen T00 log(asking_price_vnd), exp inverse; no changes"
            ),
        },
        "analysis_plan_sha256": pins["phase3a_plan"],
        "protocol_lineage_sha256": pins["phase3a_lineage"],
        "phase2b_control_artifacts": {
            key: value for key, value in pins.items() if key.startswith("phase2b_")
        },
        "phase2e_semantic_artifacts": {
            key: value for key, value in pins.items() if key.startswith("phase2e_")
        },
        "protocol_config": {
            "path": str(PROTOCOL_REL).replace("\\", "/"),
            "sha256": sha256_file(root / PROTOCOL_REL),
        },
        "code_pins": {
            rel: sha256_file(root / rel)
            for rel in (
                "src/avm/experiments/phase3a_furniture.py",
                "src/avm/modeling/features/contracts.py",
                "src/avm/modeling/historical_t00.py",
                "src/avm/modeling/preprocessing.py",
                "src/avm/modeling/models.py",
                "src/avm/modeling/reference_features.py",
                "src/avm/diagnostics/phase2d_data.py",
                "src/avm/diagnostics/phase2_reference.py",
                "src/avm/diagnostics/strict_json.py",
                "src/avm/modeling/splits.py",
                "scripts/run_phase3a_furniture_recovery.py",
            )
        },
        "code_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "environment": {
            "python": sys.version,
            "python_executable": str(Path(sys.executable).resolve()),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": __import__("lightgbm").__version__,
        },
        "lineage": {
            "attempt_1": "ABORTED_BEFORE_FIT_PROTOCOL_ERROR",
            "attempt_1_fit_count": 0,
            "attempt_2": "ABORTED_BEFORE_FIT_SOURCE_LOCATOR_ERROR",
            "attempt_2_fit_count": 0,
            "attempt_3": "FROZEN_PREFIT_PREFLIGHT_IN_PROGRESS",
        },
    }


def run_preflight(repo_root: Path) -> dict[str, Any]:
    root = repo_root.resolve()
    plan_path = root / PLAN_REL
    plan = strict_json_load(plan_path)
    lineage = strict_json_load(root / LINEAGE_REL)
    _validate_protocol_lineage(lineage)
    pins = _check_pins(root)
    protocol_path = root / PROTOCOL_REL
    protocol = tomllib.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("analysis_plan_sha256") != pins["phase3a_plan"]:
        raise ValueError("phase3a_toml_plan_pin_mismatch")
    if protocol.get("protocol_lineage_sha256") != pins["phase3a_lineage"]:
        raise ValueError("phase3a_toml_lineage_pin_mismatch")
    if protocol.get("single_change", {}).get("other_logical_slots_unchanged") != 33:
        raise ValueError("phase3a_toml_single_change_contract_mismatch")
    if protocol.get("single_change", {}).get("phase2e_exact_corrected_path") != (
        "f1_values.listing_furnishing_claim"
    ):
        raise ValueError("phase3a_toml_corrected_furniture_path_mismatch")
    contract = _prefit_contract(root, pins, plan)
    contract_dir = root / RUN_REL / "contract"
    contract_path = contract_dir / "prefit_contract_v6.json"
    _write_json(contract_path, contract)
    contract_hash = sha256_file(contract_path)

    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=root
    )
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"),
        expected_sha256=anchor.payload["splits"]["fold_sha256"],
    )
    control_manifest = strict_json_load(root / PHASE2B_REL / "manifest.json")
    control_audit = strict_json_load(root / PHASE2B_REL / "fold_audit.json")
    control_oof = _load_oof_jsonl(root / PHASE2B_REL / "oof_predictions.jsonl")
    control_oof_by_id = {str(row["observation_id"]): row for row in control_oof}
    fold_query_ids = {
        str(obs_id) for spec in split.payload["folds"] for obs_id in spec["oof_ids"]
    }
    if len(control_oof_by_id) != 4072 or set(control_oof_by_id) != fold_query_ids:
        raise ValueError("phase2b_control_oof_id_set_mismatch")
    states = joblib.load(root / PHASE2B_REL / "fold_states.joblib")
    if set(states) != {str(fold) for fold in range(5)}:
        raise ValueError("phase2b_saved_fold_state_count_mismatch")

    _, adapted, trial_rows_by_id, furniture_by_id, input_audit = _adapt_covariates(root)
    control_rows = []
    for row in adapted.rows:
        old = dict(row)
        old["listing_furniture"] = None
        control_rows.append(old)
    control_rows_by_id = {str(row["observation_id"]): row for row in control_rows}
    if set(control_rows_by_id) != set(trial_rows_by_id):
        raise ValueError("control_candidate_covariate_id_set_mismatch")
    # Target labels are decoded only by the guarded training-only API. No query
    # source is opened; this call fails closed if the pinned train-only scope differs.
    labels = load_training_labels(root)
    if set(labels.labels) != {
        obs_id
        for obs_id, row in control_rows_by_id.items()
        if row["partition"] == "train"
    }:
        raise ValueError("guarded_train_label_ids_mismatch")
    if labels.query_source_opened or labels.decoded_target_count != 4072:
        raise ValueError("guarded_train_label_loader_scope_mismatch")
    candidate_rows, fold_results = _fold_preflight(
        anchor=anchor,
        split=split,
        rows_by_id=trial_rows_by_id,
        labels=labels.labels,
        control_rows_by_id=control_rows_by_id,
        control_oof_by_id=control_oof_by_id,
        states=states,
        control_audit=control_audit,
    )
    if (
        control_manifest["fit_count"] != 5
        or control_manifest["validation_rows_used"] != 0
        or control_manifest["test_rows_used"] != 0
    ):
        raise ValueError("phase2b_control_scope_manifest_mismatch")
    evidence = {
        "schema_version": "avm.phase3a-prefit-preflight.v2",
        "preflight_status": "PASS",
        "experiment_id": contract["experiment_id"],
        "prefit_contract_path": str(contract_path.relative_to(root)).replace("\\", "/"),
        "prefit_contract_sha256": contract_hash,
        "pins": pins,
        "cohort": {
            "n_corrected_covariates": 6263,
            "partition_counts": input_audit["coverage"]["corrected_t00"][
                "partition_counts"
            ],
            "train_oof_rows": len(candidate_rows),
            "train_ids_sha256": canonical_ids_sha256(set(labels.labels)),
            "label_source_sha256": labels.source_sha256,
            "label_pointer_sha256": labels.pointer_sha256,
            "query_source_opened": labels.query_source_opened,
            "validation_targets_opened": False,
            "test_targets_opened": False,
        },
        "input_audit": input_audit,
        "source_path_reconciliation": input_audit["furniture_source_audit"],
        "folds": fold_results,
        "control_replay": {
            "saved_states_reused": True,
            "control_fits_run": 0,
            "oof_prediction_rows": len(control_oof),
            "max_absolute_error": max(
                item["saved_control_prediction_replay_max_abs_error"]
                for item in fold_results
            ),
        },
        "candidate_rows_prepared": len(candidate_rows),
        "candidate_train_covariates_path": str(
            (PREFLIGHT_REL / "candidate_train_covariates.jsonl").as_posix()
        ),
        "candidate_train_covariates_sha256": None,
        "candidate_model_fits_run": 0,
        "candidate_oof_predictions_written": False,
    }
    preflight_path = root / PREFLIGHT_REL / "preflight_evidence.json"
    train_covariates_path = root / PREFLIGHT_REL / "candidate_train_covariates.jsonl"
    train_covariates = [
        {key: value for key, value in trial_rows_by_id[obs_id].items()}
        for obs_id in sorted(trial_rows_by_id)
        if trial_rows_by_id[obs_id].get("partition") == "train"
    ]
    if len(train_covariates) != 4072 or any(
        "asking_price_vnd" in row for row in train_covariates
    ):
        raise ValueError("candidate_train_covariate_cache_scope_mismatch")
    train_covariates_path.parent.mkdir(parents=True, exist_ok=True)
    with train_covariates_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in train_covariates:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    evidence["candidate_train_covariates_sha256"] = sha256_file(train_covariates_path)
    _write_json(preflight_path, evidence)
    _write_json(root / PREFLIGHT_REL / "candidate_rows_prepared.json", candidate_rows)
    evidence["preflight_evidence_sha256"] = sha256_file(preflight_path)
    return evidence


def run_candidate_fits(repo_root: Path, *, reviewer_gate_path: Path) -> dict[str, Any]:
    """Run exactly five frozen candidate OOF fits after internal review gates."""
    root = repo_root.resolve()
    preflight_path = root / PREFLIGHT_REL / "preflight_evidence.json"
    preflight = strict_json_load(preflight_path)
    if (
        preflight.get("preflight_status") != "PASS"
        or preflight.get("candidate_model_fits_run") != 0
    ):
        raise ValueError("phase3a_prefit_evidence_not_passed")
    gate = strict_json_load(
        reviewer_gate_path
        if reviewer_gate_path.is_absolute()
        else root / reviewer_gate_path
    )
    if gate.get("status") != "PASS" or gate.get(
        "preflight_evidence_sha256"
    ) != sha256_file(preflight_path):
        raise ValueError("phase3a_internal_review_gate_missing_or_stale")
    candidate_dir = root / CANDIDATE_REL.relative_to(RUN_REL)
    if (candidate_dir / "candidate_run_manifest.json").exists() or any(
        (candidate_dir / "checkpoints").glob("fold_*_fit_started.json")
    ):
        raise ValueError("phase3a_candidate_attempt_already_started_no_overwrite")
    contract_path = root / preflight["prefit_contract_path"]
    contract = strict_json_load(contract_path)
    if sha256_file(contract_path) != preflight["prefit_contract_sha256"]:
        raise ValueError("phase3a_prefit_contract_hash_changed")
    pins = _check_pins(root)
    if pins != preflight["pins"]:
        raise ValueError("phase3a_pinned_inputs_changed_after_preflight")
    if sha256_file(root / PROTOCOL_REL) != contract["protocol_config"]["sha256"]:
        raise ValueError("phase3a_protocol_config_changed_after_preflight")
    for rel, expected_hash in contract["code_pins"].items():
        if sha256_file(root / rel) != expected_hash:
            raise ValueError(f"phase3a_code_changed_after_preflight:{rel}")
    if _check_pins(root) != preflight["pins"]:
        raise ValueError("phase3a_pinned_inputs_changed_after_preflight")
    if sha256_file(root / PROTOCOL_REL) != contract["protocol_config"]["sha256"]:
        raise ValueError("phase3a_protocol_config_changed_after_preflight")
    for rel, expected_hash in contract["code_pins"].items():
        if sha256_file(root / rel) != expected_hash:
            raise ValueError(f"phase3a_code_changed_after_preflight:{rel}")
    # Model fitting follows only once the reviewed freeze is verified.
    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=root
    )
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"),
        expected_sha256=anchor.payload["splits"]["fold_sha256"],
    )
    labels = load_training_labels(root)
    train_ids = set(labels.labels)
    cache_path = root / preflight["candidate_train_covariates_path"]
    if sha256_file(cache_path) != preflight["candidate_train_covariates_sha256"]:
        raise ValueError("phase3a_candidate_train_covariate_cache_hash_mismatch")
    candidate_rows = _load_oof_jsonl(cache_path)
    candidate_rows_by_id = {str(row["observation_id"]): row for row in candidate_rows}
    if len(candidate_rows_by_id) != 4072 or set(candidate_rows_by_id) != train_ids:
        raise ValueError("phase3a_fit_train_id_set_changed_after_freeze")
    if any(
        "asking_price_vnd" in row or row.get("partition") != "train"
        for row in candidate_rows
    ):
        raise ValueError(
            "phase3a_candidate_covariate_cache_contains_target_or_wrong_partition"
        )
    oof_rows: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    fold_states: dict[str, Any] = {}
    start_total = time.perf_counter()
    from avm.diagnostics.phase2_reference import _donor_buckets, _selected_donors

    preflight_folds = {int(item["fold"]): item for item in preflight["folds"]}

    for spec in split.payload["folds"]:
        fold_id = int(spec["fold"])
        fit_ids = [str(value) for value in spec["fit_ids"]]
        query_ids = [str(value) for value in spec["oof_ids"]]
        fit_rows = []
        for obs_id in fit_ids:
            row = dict(candidate_rows_by_id[obs_id])
            row["asking_price_vnd"] = float(labels.labels[obs_id])
            fit_rows.append(row)
        query_rows = [dict(candidate_rows_by_id[obs_id]) for obs_id in query_ids]
        for row in query_rows:
            row.pop("asking_price_vnd", None)
        isolation = require_group_isolation(fit_rows, query_rows)
        if not isolation["passed"]:
            raise ValueError(f"candidate_fold_group_isolation_failed:{fold_id}")
        matrices = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
        frozen_fold = preflight_folds.get(fold_id)
        if frozen_fold is None:
            raise ValueError(f"phase3a_preflight_fold_missing:{fold_id}")
        if (
            historical_matrix_hash(matrices.fit.matrix)
            != frozen_fold["candidate_fit_matrix_hash"]
        ):
            raise ValueError(
                f"phase3a_candidate_fit_matrix_changed_after_preflight:{fold_id}"
            )
        if (
            historical_matrix_hash(matrices.query.matrix)
            != frozen_fold["candidate_query_matrix_hash"]
        ):
            raise ValueError(
                f"phase3a_candidate_query_matrix_changed_after_preflight:{fold_id}"
            )
        if (
            _non_furniture_projection_hash(
                matrices.fit.matrix, feature_contract(anchor.payload).logical_order
            )
            != frozen_fold["fit_non_furniture_raw_projection_sha256"]
        ):
            raise ValueError(f"phase3a_candidate_fit_33_projection_changed:{fold_id}")
        if (
            _non_furniture_projection_hash(
                matrices.query.matrix, feature_contract(anchor.payload).logical_order
            )
            != frozen_fold["query_non_furniture_raw_projection_sha256"]
        ):
            raise ValueError(f"phase3a_candidate_query_33_projection_changed:{fold_id}")
        fit_furniture_counts = Counter(
            str(row.get("listing_furniture") or "UNKNOWN") for row in fit_rows
        )
        query_furniture_counts = Counter(
            str(row.get("listing_furniture") or "UNKNOWN") for row in query_rows
        )
        if dict(fit_furniture_counts) != frozen_fold["candidate_fit_furniture_counts"]:
            raise ValueError(f"phase3a_candidate_fit_category_counts_changed:{fold_id}")
        if (
            dict(query_furniture_counts)
            != frozen_fold["candidate_query_furniture_counts"]
        ):
            raise ValueError(
                f"phase3a_candidate_query_category_counts_changed:{fold_id}"
            )
        donor_buckets = _donor_buckets(fit_rows)
        pipeline = build_historical_pipeline(
            feature_contract(anchor.payload), anchor.payload
        )
        transformed_fit, transformed_query = fit_transform_scope(
            pipeline.named_steps["preprocess"],
            matrices.fit.matrix,
            matrices.query.matrix,
        )
        fold_start_path = (
            root
            / RUN_REL
            / CANDIDATE_REL.relative_to(RUN_REL)
            / "checkpoints"
            / f"fold_{fold_id}_fit_started.json"
        )

        def record_fit_start(
            path: Path = fold_start_path,
            fold: int = fold_id,
            fit_count: int = len(fit_rows),
            query_count: int = len(query_rows),
            fit_hash: str = spec["fit_ids_sha256"],
            query_hash: str = spec["oof_ids_sha256"],
        ) -> None:
            _write_json(
                path,
                {
                    "schema_version": "avm.phase3a-fold-fit-event.v1",
                    "fold": fold,
                    "event": "CANDIDATE_FIT_STARTED",
                    "fit_observations": fit_count,
                    "query_observations": query_count,
                    "fit_ids_sha256": fit_hash,
                    "query_ids_sha256": query_hash,
                },
            )

        prediction, fit_seconds = _fit_predict_encoded(
            pipeline.named_steps["model"],
            transformed_fit,
            transformed_query,
            fit_rows,
            on_fit_start=record_fit_start,
        )
        names = [
            str(value)
            for value in pipeline.named_steps["preprocess"].get_feature_names_out()
        ]
        model = pipeline.named_steps["model"]
        booster = model.booster_
        split_importance = booster.feature_importance(importance_type="split")
        furniture_split_use = sum(
            int(split_importance[i])
            for i, name in enumerate(names)
            if "listing_furniture" in name
        )
        fit_categories = set(fit_furniture_counts)
        query_unseen_counts = {
            value: count
            for value, count in query_furniture_counts.items()
            if value not in fit_categories
        }
        fold_output = []
        for i, (row, pred) in enumerate(zip(query_rows, prediction, strict=True)):
            obs_id = str(row["observation_id"])
            donors = _selected_donors(row, matrices.query.references[i], donor_buckets)
            donor_clusters = {str(donor["property_cluster_id"]) for donor in donors}
            if str(row["property_cluster_id"]) in donor_clusters:
                raise ValueError(f"candidate_query_cluster_in_donor_pool:{obs_id}")
            record = {
                "observation_id": obs_id,
                "property_cluster_id": str(row["property_cluster_id"]),
                "fold": fold_id,
                "target_vnd": float(labels.labels[obs_id]),
                "prediction_vnd": float(pred),
                "listing_furniture": row.get("listing_furniture") or "UNKNOWN",
                "city": row.get("city"),
                "district": row.get("district"),
                "project_id": row.get("project_id"),
                "area_m2": float(row["area_m2"]),
                "project_cluster_count_log1p": float(
                    matrices.query.matrix[
                        i,
                        feature_contract(anchor.payload).logical_order.index(
                            "project_cluster_count_log1p"
                        ),
                    ]
                ),
                "reference_support_cluster_count": int(
                    matrices.query.references[i]["support_cluster_count"]
                ),
                "support_cluster_count": int(
                    matrices.query.references[i]["support_cluster_count"]
                ),
                "reference_ppsqm": float(
                    matrices.query.references[i]["reference_ppsqm"]
                ),
                "R_vnd": float(row["area_m2"])
                * float(matrices.query.references[i]["reference_ppsqm"]),
                "fallback_level": matrices.query.references[i]["fallback_level"],
                "bedrooms": row.get("bedrooms"),
                "allowed_donor_cluster_count": len(donor_clusters),
                "query_cluster_excluded": True,
                "donor_overlap_count": 0,
                "reference_donor_cluster_ids_sha256": hashlib.sha256(
                    "\n".join(sorted(donor_clusters)).encode("utf-8")
                ).hexdigest(),
            }
            oof_rows.append(record)
            fold_output.append(record)
        fit_cluster_ids = {str(row["property_cluster_id"]) for row in fit_rows}
        query_cluster_ids = {str(row["property_cluster_id"]) for row in query_rows}
        overlap = fit_cluster_ids & query_cluster_ids
        if overlap:
            raise ValueError(f"candidate_fold_cluster_overlap_after_fit:{fold_id}")
        fold_records.append(
            {
                "fold": fold_id,
                "fit_observations": len(fit_rows),
                "query_observations": len(query_rows),
                "fit_cluster_count": len(fit_cluster_ids),
                "query_cluster_count": len(query_cluster_ids),
                "fit_seconds": fit_seconds,
                "fit_ids_sha256": spec["fit_ids_sha256"],
                "query_ids_sha256": spec["oof_ids_sha256"],
                "fit_observation_ids_sha256": spec["fit_ids_sha256"],
                "query_observation_ids_sha256": spec["oof_ids_sha256"],
                "fit_cluster_ids_sha256": sha256_ids(fit_cluster_ids),
                "query_cluster_ids_sha256": sha256_ids(query_cluster_ids),
                "fit_query_cluster_overlap_count": len(overlap),
                "max_reference_donor_overlap_count": 0,
                "query_clusters_excluded_from_model_preprocessor_reference": True,
                "reference_donor_pool_cluster_ids_sha256": sha256_ids(fit_cluster_ids),
                "reference_donor_pool_cluster_count": len(fit_cluster_ids),
                "fit_raw_matrix_sha256": historical_matrix_hash(matrices.fit.matrix),
                "query_raw_matrix_sha256": historical_matrix_hash(
                    matrices.query.matrix
                ),
                "fit_non_furniture_raw_projection_sha256": (
                    _non_furniture_projection_hash(
                        matrices.fit.matrix,
                        feature_contract(anchor.payload).logical_order,
                    )
                ),
                "query_non_furniture_raw_projection_sha256": (
                    _non_furniture_projection_hash(
                        matrices.query.matrix,
                        feature_contract(anchor.payload).logical_order,
                    )
                ),
                "fit_encoded_matrix_sha256": historical_matrix_hash(transformed_fit),
                "query_encoded_matrix_sha256": historical_matrix_hash(
                    transformed_query
                ),
                "encoded_feature_names_sha256": sha256_json(names),
                "encoded_width": int(transformed_fit.shape[1]),
                "furniture_encoded_columns": [
                    name for name in names if "listing_furniture" in name
                ],
                "furniture_split_count": furniture_split_use,
                "furniture_fit_counts": dict(fit_furniture_counts),
                "furniture_query_counts": dict(query_furniture_counts),
                "query_categories_unseen_in_fit": query_unseen_counts,
                "fold_state_reused": False,
            }
        )
        fold_states[str(fold_id)] = {
            "pipeline": pipeline,
            "fit_ids": fit_ids,
            "query_ids": query_ids,
            "query_raw_matrix": matrices.query.matrix,
            "query_references": list(matrices.query.references),
            "encoded_names": names,
            "feature_contract": feature_contract(anchor.payload),
            "predictions_vnd": [float(value) for value in prediction],
        }
        _write_json(
            root
            / CANDIDATE_REL.relative_to(RUN_REL)
            / "checkpoints"
            / f"fold_{fold_id}.json",
            fold_records[-1],
        )
    oof_rows.sort(key=lambda row: row["observation_id"])
    if (
        len(oof_rows) != 4072
        or len({row["observation_id"] for row in oof_rows}) != 4072
    ):
        raise ValueError("candidate_oof_coverage_not_exact_4072")
    if {row["observation_id"] for row in oof_rows} != train_ids:
        raise ValueError("candidate_oof_ids_differ_from_train_labels")
    out_dir = root / CANDIDATE_REL.relative_to(RUN_REL)
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_dir / "candidate_oof_predictions.jsonl"
    _write_jsonl(oof_path, oof_rows)
    audit = {
        "schema_version": "avm.phase3a-furniture-candidate-fold-audit.v1",
        "experiment_id": contract["experiment_id"],
        "prefit_contract_sha256": sha256_file(contract_path),
        "preflight_evidence_sha256": sha256_file(preflight_path),
        "analysis_plan_sha256": EXPECTED_PINS["phase3a_plan"],
        "fit_count": len(fold_records),
        "folds": fold_records,
        "total_elapsed_seconds": time.perf_counter() - start_total,
        "candidate_fit_seconds_sum": sum(row["fit_seconds"] for row in fold_records),
        "control_fit_runtime": "unavailable; saved control OOF states reused",
        "oof_rows": len(oof_rows),
        "oof_sha256": sha256_file(oof_path),
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "query_source_opened": labels.query_source_opened,
        "fit_scope_label_count": labels.decoded_target_count,
    }
    _write_json(out_dir / "candidate_fold_audit.json", audit)
    joblib.dump(fold_states, out_dir / "candidate_fold_states.joblib", compress=3)
    audit["fold_states_sha256"] = sha256_file(out_dir / "candidate_fold_states.joblib")
    _write_json(out_dir / "candidate_fold_audit.json", audit)
    audit_hash = sha256_file(out_dir / "candidate_fold_audit.json")
    manifest = {
        "schema_version": "avm.phase3a-furniture-candidate-run.v1",
        "experiment_id": contract["experiment_id"],
        "experiment_hypothesis": (
            "Restoring only the exact Phase 2E listing-furniture canonical claim "
            "values in the existing corrected-T00 logical slot may improve "
            "train-only Group-OOF accuracy."
        ),
        "decision_status": "PENDING_PAIRED_ANALYSIS",
        "freeze_status": contract["freeze_status"],
        "single_change": "listing_furniture",
        "control_id": "corrected_t00_20261010_phase2b_saved_oof",
        "control_oof_path": str((PHASE2B_REL / "oof_predictions.jsonl").as_posix()),
        "control_oof_sha256": pins["phase2b_predictions"],
        "control_fold_audit_path": str((PHASE2B_REL / "fold_audit.json").as_posix()),
        "control_fold_audit_sha256": pins["phase2b_fold_audit"],
        "control_manifest_path": str((PHASE2B_REL / "manifest.json").as_posix()),
        "control_manifest_sha256": pins["phase2b_manifest"],
        "candidate_oof_path": str(
            (CANDIDATE_REL / "candidate_oof_predictions.jsonl").as_posix()
        ),
        "candidate_oof_sha256": audit["oof_sha256"],
        "candidate_fold_audit_path": str(
            (CANDIDATE_REL / "candidate_fold_audit.json").as_posix()
        ),
        "candidate_fold_audit_sha256": audit_hash,
        "candidate_fold_states_path": str(
            (CANDIDATE_REL / "candidate_fold_states.joblib").as_posix()
        ),
        "candidate_fold_states_sha256": audit["fold_states_sha256"],
        "analysis_plan_path": str(PLAN_REL.as_posix()),
        "analysis_plan_sha256": pins["phase3a_plan"],
        "protocol_lineage_path": str(LINEAGE_REL.as_posix()),
        "protocol_lineage_sha256": pins["phase3a_lineage"],
        "prefit_contract_path": preflight["prefit_contract_path"],
        "prefit_contract_sha256": preflight["prefit_contract_sha256"],
        "preflight_evidence_path": str(
            (PREFLIGHT_REL / "preflight_evidence.json").as_posix()
        ),
        "preflight_evidence_sha256": sha256_file(preflight_path),
        "fit_count": len(fold_records),
        "train_rows": len(oof_rows),
        "train_observation_ids_sha256": preflight["cohort"]["train_ids_sha256"],
        "fold_manifest_sha256": anchor.payload["splits"]["fold_sha256"],
        "label_source_path": labels.source_path,
        "label_source_sha256": labels.source_sha256,
        "label_pointer_path": labels.pointer_path,
        "label_pointer_sha256": labels.pointer_sha256,
        "query_source_opened": labels.query_source_opened,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "environment": contract["environment"],
        "code_revision": contract["code_revision"],
        "code_pins": contract["code_pins"],
        "total_elapsed_seconds": audit["total_elapsed_seconds"],
        "candidate_fit_seconds_sum": audit["candidate_fit_seconds_sum"],
        "control_fit_runtime": audit["control_fit_runtime"],
        "fold_summaries": fold_records,
        "limitations": [
            "Train-only OOF research; validation/test targets were never opened.",
            "Control fitting runtime is unavailable because exact saved Phase 2B "
            "states were reused.",
            "Furniture values are listing claims, not verified contents.",
        ],
    }
    _write_json(out_dir / "candidate_run_manifest.json", manifest)
    manifest["candidate_run_manifest_sha256"] = sha256_file(
        out_dir / "candidate_run_manifest.json"
    )
    return audit
