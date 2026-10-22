"""One-field train-only Group-OOF recovery runner for Phase 3A.

The selected variant and source locator are frozen by its plan/config.  This
runner reuses saved T00 control states, never opens validation/test labels, and
requires an independent reviewer gate before the five candidate fits.
"""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
import sys
import time
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

from avm.data.lineage import load_anchor, verify_anchor
from avm.diagnostics.phase2d_data import (
    canonical_ids_sha256,
    load_phase2d_covariates,
    load_training_labels,
)
from avm.diagnostics.strict_json import strict_json_load
from avm.experiments.phase3a_field_variant import (
    BALCONY_ORIENTATION,
    HOUSE_ORIENTATION,
    FieldVariant,
    assert_only_field_changed,
    read_phase2e_field_values,
    sha256_file,
)
from avm.experiments.phase3a_furniture import (
    _all_finite,
    _fit_predict_encoded,
    _load_oof_jsonl,
    _write_json,
    _write_jsonl,
    sha256_ids,
    sha256_json,
)
from avm.modeling.features.contracts import adapt_corrected_t00_rows, feature_contract
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from avm.modeling.models import build_historical_pipeline
from avm.modeling.preprocessing import fit_transform_scope
from avm.modeling.splits import load_split_manifest, require_group_isolation

RUN_REL = Path("reports/avm/phase3a_field_recovery/run_20261012/house_orientation")
PLAN_REL = RUN_REL / "analysis/frozen_analysis_plan.json"
PROTOCOL_REL = Path("configs/protocols/phase3a_house_orientation_recovery.toml")
PREFLIGHT_REL = RUN_REL / "preflight_attempt_004"
CANDIDATE_REL = RUN_REL / "candidate_attempt_001"
BALCONY_RUN_REL = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation"
)
PHASE2B_REL = Path("reports/avm/phase2_research_basis/run_20261011/oof")
PHASE2E_REL = Path("reports/avm/phase2e_data_adjudication/run_20261011")
LEDGER_SHA256 = "570f9f0db809edab0c8bbe4e632384286c509243e898e94fc8fa6c06481778f3"
PINS = {
    "phase2b_predictions": (
        "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58"
    ),
    "phase2b_fold_audit": (
        "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e"
    ),
    "phase2b_fold_states": (
        "4c1ddd89d492aa2f31f831f800b73f9e8e1d27e3da0a159e58c5d2eb261091ee"
    ),
    "phase2b_manifest": (
        "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e"
    ),
    "phase2e_ledger": LEDGER_SHA256,
    "phase2e_manifest": (
        "2c1adade67b684679c9c63816457ec6815fcd220c91465d1e5ddef247ff724aa"
    ),
}
RUNTIME_CODE_PATHS = (
    "src/avm/__init__.py",
    "src/avm/data/__init__.py",
    "src/avm/diagnostics/__init__.py",
    "src/avm/experiments/__init__.py",
    "src/avm/modeling/__init__.py",
    "src/avm/modeling/features/__init__.py",
    "src/avm/experiments/phase3a_single_field.py",
    "src/avm/experiments/phase3a_field_variant.py",
    "src/avm/experiments/phase3a_furniture.py",
    "scripts/run_phase3a_field_recovery.py",
    "tests/test_phase3a_field_variant.py",
    "src/avm/data/lineage.py",
    "src/avm/diagnostics/phase2d_data.py",
    "src/avm/diagnostics/phase2_reference.py",
    "src/avm/diagnostics/strict_json.py",
    "src/avm/modeling/features/contracts.py",
    "src/avm/modeling/feature_f1_adapter.py",
    "src/avm/modeling/geo_features_v3.py",
    "src/avm/modeling/historical_t00.py",
    "src/avm/modeling/luna_15_limited_tuning.py",
    "src/avm/modeling/models.py",
    "src/avm/modeling/preprocessing.py",
    "src/avm/modeling/reference_features.py",
    "src/avm/modeling/snapshot_cohort.py",
    "src/avm/modeling/snapshot_features_v3.py",
    "src/avm/modeling/splits.py",
)
TRAIN_IDS_SHA256 = "ef5d6ac912c3f6d51d57bfd72c9fd94a712859404efbdcf734373131250fd7a3"
FOLD_MANIFEST_SHA256 = (
    "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
)


@dataclass(frozen=True)
class SingleFieldExperiment:
    experiment_id: str
    variant: FieldVariant
    run_rel: Path
    plan_rel: Path
    protocol_rel: Path
    preflight_rel: Path
    candidate_rel: Path


HOUSE_EXPERIMENT = SingleFieldExperiment(
    experiment_id="phase3a_house_orientation_recovery_v1",
    variant=HOUSE_ORIENTATION,
    run_rel=RUN_REL,
    plan_rel=PLAN_REL,
    protocol_rel=PROTOCOL_REL,
    preflight_rel=PREFLIGHT_REL,
    candidate_rel=CANDIDATE_REL,
)
BALCONY_EXPERIMENT = SingleFieldExperiment(
    experiment_id="phase3a_balcony_orientation_recovery_v1",
    variant=BALCONY_ORIENTATION,
    run_rel=BALCONY_RUN_REL,
    plan_rel=BALCONY_RUN_REL / "analysis/frozen_analysis_plan.json",
    protocol_rel=Path("configs/protocols/phase3a_balcony_orientation_recovery.toml"),
    preflight_rel=BALCONY_RUN_REL / "preflight_attempt_001",
    candidate_rel=BALCONY_RUN_REL / "candidate_attempt_001",
)
EXPERIMENTS = {
    "house_orientation": HOUSE_EXPERIMENT,
    "balcony_orientation": BALCONY_EXPERIMENT,
}


def _check_pins(root: Path) -> dict[str, str]:
    paths = {
        "phase2b_predictions": PHASE2B_REL / "oof_predictions.jsonl",
        "phase2b_fold_audit": PHASE2B_REL / "fold_audit.json",
        "phase2b_fold_states": PHASE2B_REL / "fold_states.joblib",
        "phase2b_manifest": PHASE2B_REL / "manifest.json",
        "phase2e_ledger": PHASE2E_REL / "provenance/seven_field_row_ledger.jsonl",
        "phase2e_manifest": PHASE2E_REL / "manifest.json",
    }
    actual = {name: sha256_file(root / path) for name, path in paths.items()}
    if actual != PINS:
        raise ValueError("phase3a_single_field_pinned_inputs_changed")
    return actual


def _add_pinned_file(pins: dict[str, str], relative_path: str, digest: str) -> None:
    normalized = Path(relative_path).as_posix()
    previous = pins.get(normalized)
    if previous is not None and previous != digest:
        raise ValueError(f"phase3a_conflicting_input_pin:{normalized}")
    pins[normalized] = digest


def _verify_input_pins(root: Path, pins: dict[str, str]) -> None:
    for relative_path, expected in pins.items():
        path = (root / Path(relative_path)).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"phase3a_input_pin_escapes_repo:{relative_path}")
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"phase3a_pinned_input_changed:{relative_path}")


def _complete_input_pins(
    root: Path,
    *,
    anchor: Any,
    anchor_verification: Any,
    phase2d_verification: dict[str, Any],
    labels: Any,
    experiment: SingleFieldExperiment,
    phase3a_protocol_sha256: str,
) -> dict[str, str]:
    """Capture every file read by the frozen runner path, before any fit."""
    result: dict[str, str] = {}

    def add_path(path: Path, digest: str) -> None:
        try:
            relative = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError("phase3a_input_path_outside_repo") from exc
        _add_pinned_file(result, relative, digest)

    add_path(anchor.path, sha256_file(anchor.path))
    for item in anchor_verification.checked:
        artifact = anchor.path_for(item["section"], item["key"])
        add_path(artifact, item["sha256"])

    u0_anchor_path = root / Path("configs/anchors/u0_historical.toml")
    add_path(u0_anchor_path, sha256_file(u0_anchor_path))
    for item in phase2d_verification["u0"]["pins"]:
        add_path(Path(item["path"]), item["sha256"])

    add_path(root / experiment.protocol_rel, phase3a_protocol_sha256)
    add_path(root / Path(labels.protocol_path), labels.protocol_sha256)
    add_path(root / Path(labels.source_path), labels.source_sha256)
    add_path(root / Path(labels.pointer_path), labels.pointer_sha256)

    # These Phase 2 artifacts are direct inputs to folds, variant values,
    # control predictions/states, and the target-free row scope.
    for relative in (
        PHASE2B_REL / "oof_predictions.jsonl",
        PHASE2B_REL / "fold_audit.json",
        PHASE2B_REL / "fold_states.joblib",
        PHASE2B_REL / "manifest.json",
        PHASE2E_REL / "provenance/seven_field_row_ledger.jsonl",
        PHASE2E_REL / "manifest.json",
        Path(
            "reports/avm/coordination_v115/phase0_research_foundation/"
            "run_20261011_phase0_seal/feature_consumption_contract.json"
        ),
        experiment.plan_rel,
    ):
        add_path(root / relative, sha256_file(root / relative))

    _verify_input_pins(root, result)
    return dict(sorted(result.items()))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return _load_oof_jsonl(path)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    _write_jsonl(path, rows)


def _same(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    try:
        left_nan, right_nan = bool(np.isnan(left)), bool(np.isnan(right))
    except (TypeError, ValueError):
        left_nan = right_nan = False
    if left_nan or right_nan:
        return left_nan and right_nan
    return bool(left == right)


def _reference_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(_same(left.get(key), right.get(key)) for key in set(left) | set(right))


def _projection(matrix: Any, logical_order: tuple[str, ...], field: str) -> str:
    indexes = [index for index, value in enumerate(logical_order) if value != field]
    return historical_matrix_hash(np.asarray(matrix, dtype=object)[:, indexes])


def _load_covariates(
    root: Path, variant: FieldVariant = HOUSE_ORIENTATION
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    data = load_phase2d_covariates(root)
    source_records: list[dict[str, Any]] = []
    geo_records: list[dict[str, Any]] = []
    for row in data.corrected_rows:
        clean = dict(row)
        geo = clean.pop("geo", {})
        clean.pop("anchor_id", None)
        clean.pop("row_role", None)
        if "asking_price_vnd" in clean:
            raise ValueError("covariate_loader_exposed_target")
        source_records.append(clean)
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
        source_records,
        geo_records,
        expected_partition_counts={"train": 4072, "validation": 949, "test": 1242},
    )
    values, ledger_audit = read_phase2e_field_values(
        root / PHASE2E_REL / "provenance/seven_field_row_ledger.jsonl",
        variant,
        expected_sha256=LEDGER_SHA256,
    )
    source_by_id = {str(row["observation_id"]): row for row in source_records}
    rows_by_id = {str(row["observation_id"]): dict(row) for row in adapted.rows}
    if len(rows_by_id) != 6263 or set(rows_by_id) != set(values):
        raise ValueError("phase3a_variant_cohort_id_mismatch")
    for observation_id, row in rows_by_id.items():
        f1 = source_by_id[observation_id].get("f1_values") or {}
        direct_value = f1.get(variant.corrected_path.rsplit(".", 1)[-1])
        if direct_value != values[observation_id]:
            raise ValueError(f"phase3a_variant_source_value_mismatch:{observation_id}")
        row[variant.logical_field] = values[observation_id]
    return rows_by_id, {
        "phase2d_verification": data.verification,
        "phase2d_coverage": data.coverage,
        "adapter_audit": adapted.audit,
        "phase2e_field_ledger": ledger_audit,
    }


def _plan(
    root: Path, experiment: SingleFieldExperiment = HOUSE_EXPERIMENT
) -> dict[str, Any]:
    path = root / experiment.plan_rel
    plan = strict_json_load(path)
    if plan.get("freeze_status") != "FROZEN_BEFORE_CANDIDATE_FIT":
        raise ValueError("single_field_plan_not_frozen")
    if plan.get("scope", {}).get("candidate_fields_changed") != [
        experiment.variant.logical_field
    ]:
        raise ValueError("single_field_plan_scope_mismatch")
    return plan


def validate_plan_protocol(
    plan: dict[str, Any],
    protocol: dict[str, Any],
    experiment: SingleFieldExperiment = HOUSE_EXPERIMENT,
) -> None:
    variant = experiment.variant
    feature = protocol.get("feature", {})
    plan_feature = plan.get("feature_contract", {})
    if (
        plan.get("freeze_status") != "FROZEN_BEFORE_CANDIDATE_FIT"
        or protocol.get("status") != "FROZEN_BEFORE_CANDIDATE_FIT"
        or plan.get("scope", {}).get("candidate_fields_changed")
        != [variant.logical_field]
        or plan.get("scope", {}).get("unchanged_logical_slots") != 33
        or feature.get("logical_field") != variant.logical_field
        or feature.get("corrected_path") != variant.corrected_path
        or set(feature.get("canonical_values", [])) != set(variant.allowed_values)
        or len(feature.get("canonical_values", [])) != 8
        or feature.get("missing_value") != "UNKNOWN"
        or feature.get("normalization") is not False
        or feature.get("merge_categories") is not False
        or feature.get("rare_threshold") is not False
        or protocol.get("scope", {}).get("unchanged_logical_slots") != 33
        or plan_feature.get("logical_field") != variant.logical_field
        or plan_feature.get("corrected_path") != variant.corrected_path
        or set(plan_feature.get("canonical_values", [])) != set(variant.allowed_values)
        or (
            protocol.get("scope", {}).get("baseline") is not None
            and plan.get("baseline_decision", {}).get("candidate_baseline")
            != protocol.get("scope", {}).get("baseline")
        )
    ):
        raise ValueError("single_field_plan_protocol_contract_mismatch")


def preflight(
    root: Path, experiment: SingleFieldExperiment = HOUSE_EXPERIMENT
) -> dict[str, Any]:
    variant = experiment.variant
    pins = _check_pins(root)
    plan = _plan(root, experiment)
    protocol_path = root / experiment.protocol_rel
    protocol = tomllib.loads(protocol_path.read_text(encoding="utf-8"))
    validate_plan_protocol(plan, protocol, experiment)
    protocol_sha256 = sha256_file(protocol_path)
    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=root
    )
    anchor_verification = verify_anchor(anchor)
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"),
        expected_sha256=FOLD_MANIFEST_SHA256,
    )
    contract = feature_contract(anchor.payload)
    if (
        len(contract.logical_order) != 34
        or contract.logical_order.count(variant.logical_field) != 1
    ):
        raise ValueError("single_field_contract_slot_invalid")

    # Load only the guarded training-label map; covariate adapter has already
    # stripped target keys from every partition.
    labels = load_training_labels(root)
    if len(labels.labels) != 4072 or labels.query_source_opened:
        raise ValueError("phase3a_train_label_scope_invalid")
    if labels.observation_ids_sha256 != TRAIN_IDS_SHA256:
        raise ValueError("phase3a_train_label_id_hash_mismatch")

    rows_by_id, input_audit = _load_covariates(root, variant)
    complete_pins = _complete_input_pins(
        root,
        anchor=anchor,
        anchor_verification=anchor_verification,
        phase2d_verification=input_audit["phase2d_verification"],
        labels=labels,
        experiment=experiment,
        phase3a_protocol_sha256=protocol_sha256,
    )
    train_ids = set(labels.labels)
    if {
        key for key, row in rows_by_id.items() if row.get("partition") == "train"
    } != train_ids:
        raise ValueError("phase3a_covariate_train_id_set_mismatch")
    control_rows_by_id = {
        observation_id: {**row, variant.logical_field: None}
        for observation_id, row in rows_by_id.items()
    }

    control_rows = _jsonl(root / PHASE2B_REL / "oof_predictions.jsonl")
    control_by_id = {str(row["observation_id"]): row for row in control_rows}
    if len(control_by_id) != 4072 or set(control_by_id) != train_ids:
        raise ValueError("phase2b_control_oof_scope_mismatch")
    control_audit = strict_json_load(root / PHASE2B_REL / "fold_audit.json")
    states = joblib.load(root / PHASE2B_REL / "fold_states.joblib")

    evidence_folds: list[dict[str, Any]] = []
    candidate_logical_index = contract.logical_order.index(variant.logical_field)
    for spec in split.payload["folds"]:
        fold = int(spec["fold"])
        fit_ids, query_ids = (
            list(map(str, spec["fit_ids"])),
            list(map(str, spec["oof_ids"])),
        )
        state = states[str(fold)]
        audit = next(
            item for item in control_audit["folds"] if int(item["fold"]) == fold
        )
        fit_rows, query_rows, old_fit_rows, old_query_rows = [], [], [], []
        for observation_id in fit_ids:
            candidate = dict(rows_by_id[observation_id])
            candidate["asking_price_vnd"] = float(labels.labels[observation_id])
            fit_rows.append(candidate)
            old = dict(control_rows_by_id[observation_id])
            old["asking_price_vnd"] = float(labels.labels[observation_id])
            old_fit_rows.append(old)
        for observation_id in query_ids:
            query_rows.append(dict(rows_by_id[observation_id]))
            old_query_rows.append(dict(control_rows_by_id[observation_id]))
        if not require_group_isolation(fit_rows, query_rows)["passed"]:
            raise ValueError(f"single_field_group_isolation_failed:{fold}")
        candidate_matrices = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
        control_matrices = build_scope_matrices(
            old_fit_rows, old_query_rows, anchor=anchor
        )
        fit_equality = assert_only_field_changed(
            control_matrices.fit.matrix,
            candidate_matrices.fit.matrix,
            contract.logical_order,
            variant.logical_field,
        )
        query_equality = assert_only_field_changed(
            control_matrices.query.matrix,
            candidate_matrices.query.matrix,
            contract.logical_order,
            variant.logical_field,
        )
        if (
            historical_matrix_hash(control_matrices.fit.matrix)
            != audit["fit_raw_matrix_sha256"]
        ):
            raise ValueError(f"saved_control_fit_matrix_mismatch:{fold}")
        if (
            historical_matrix_hash(control_matrices.query.matrix)
            != audit["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"saved_control_query_matrix_mismatch:{fold}")
        if canonical_ids_sha256(set(fit_ids)) != audit["fit_observation_ids_sha256"]:
            raise ValueError(f"control_fit_observation_ids_mismatch:{fold}")
        if (
            canonical_ids_sha256(set(query_ids))
            != audit["query_observation_ids_sha256"]
        ):
            raise ValueError(f"control_query_observation_ids_mismatch:{fold}")
        if (
            historical_matrix_hash(state["query_raw_matrix"])
            != audit["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"saved_state_control_query_matrix_mismatch:{fold}")
        if list(map(str, state["query_ids"])) != query_ids:
            raise ValueError(f"saved_state_query_id_order_mismatch:{fold}")

        control_preprocessor = state["pipeline"].named_steps["preprocess"]
        control_query_encoded = control_preprocessor.transform(
            control_matrices.query.matrix
        )
        if (
            historical_matrix_hash(control_query_encoded)
            != audit["query_encoded_matrix_sha256"]
        ):
            raise ValueError(f"control_preprocessor_replay_mismatch:{fold}")
        replay = np.exp(state["pipeline"].predict(control_matrices.query.matrix))
        if not np.isfinite(replay).all():
            raise ValueError(f"control_saved_prediction_invalid:{fold}")

        candidate_pipeline = build_historical_pipeline(contract, anchor.payload)
        encoded_fit, encoded_query = fit_transform_scope(
            candidate_pipeline.named_steps["preprocess"],
            candidate_matrices.fit.matrix,
            candidate_matrices.query.matrix,
        )
        if not _all_finite(encoded_fit) or not _all_finite(encoded_query):
            raise ValueError(f"candidate_preprocessor_output_nonfinite:{fold}")
        names = [
            str(name)
            for name in candidate_pipeline.named_steps[
                "preprocess"
            ].get_feature_names_out()
        ]
        selected_names = [
            name
            for name in names
            if name.startswith(f"categorical__x{candidate_logical_index}_")
        ]
        selected_indexes = [names.index(name) for name in selected_names]
        if not selected_names:
            raise ValueError(f"single_field_encoded_slot_not_found:{fold}")
        category_counts = Counter(
            str(row.get(variant.logical_field) or "UNKNOWN") for row in fit_rows
        )
        query_counts = Counter(
            str(row.get(variant.logical_field) or "UNKNOWN") for row in query_rows
        )
        unseen = {
            key: count
            for key, count in query_counts.items()
            if key not in category_counts
        }

        fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
        query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
        if sha256_ids(fit_clusters) != audit["fit_cluster_ids_sha256"]:
            raise ValueError(f"control_fit_cluster_ids_mismatch:{fold}")
        if sha256_ids(query_clusters) != audit["query_cluster_ids_sha256"]:
            raise ValueError(f"control_query_cluster_ids_mismatch:{fold}")
        from avm.diagnostics.phase2_reference import _donor_buckets, _selected_donors

        donor_buckets = _donor_buckets(old_fit_rows)
        for query_row, query_ref in zip(
            query_rows, candidate_matrices.query.references, strict=True
        ):
            donors = _selected_donors(query_row, query_ref, donor_buckets)
            donor_clusters = {str(donor["property_cluster_id"]) for donor in donors}
            if str(query_row["property_cluster_id"]) in donor_clusters:
                raise ValueError(
                    f"query_cluster_in_reference_donor_pool:{query_row['observation_id']}"
                )
            donor_hash = hashlib.sha256(
                "\n".join(sorted(donor_clusters)).encode("utf-8")
            ).hexdigest()
            expected_oof = control_by_id[str(query_row["observation_id"])]
            if (
                int(expected_oof["allowed_donor_cluster_count"]) != len(donor_clusters)
                or expected_oof["reference_donor_cluster_ids_sha256"] != donor_hash
                or expected_oof["query_cluster_excluded"] is not True
                or int(expected_oof["donor_overlap_count"]) != 0
            ):
                raise ValueError(
                    f"control_donor_scope_mismatch:{query_row['observation_id']}"
                )

        for index, (row, reference) in enumerate(
            zip(query_rows, candidate_matrices.query.references, strict=True)
        ):
            observation_id = str(row["observation_id"])
            control_reference = control_matrices.query.references[index]
            if not _reference_equal(control_reference, reference):
                raise ValueError(f"reference_scope_changed:{observation_id}")
            control = control_by_id[observation_id]
            if (
                int(control["fold"]) != fold
                or float(control["target_vnd"]) != labels.labels[observation_id]
            ):
                raise ValueError(
                    f"control_identity_or_target_mismatch:{observation_id}"
                )
            if not math.isclose(
                float(control["prediction_vnd"]),
                float(replay[index]),
                rel_tol=1e-12,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    f"saved_control_prediction_replay_mismatch:{observation_id}"
                )
        evidence_folds.append(
            {
                "fold": fold,
                "fit_observations": len(fit_ids),
                "query_observations": len(query_ids),
                "fit_ids_sha256": spec["fit_ids_sha256"],
                "query_ids_sha256": spec["oof_ids_sha256"],
                "fit_cluster_ids_sha256": sha256_ids(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "query_cluster_ids_sha256": sha256_ids(
                    {str(row["property_cluster_id"]) for row in query_rows}
                ),
                "fit_query_cluster_overlap_count": 0,
                "query_clusters_excluded_from_model_preprocessor_reference": True,
                "fit_non_candidate_raw_projection_sha256": _projection(
                    candidate_matrices.fit.matrix,
                    contract.logical_order,
                    variant.logical_field,
                ),
                "query_non_candidate_raw_projection_sha256": _projection(
                    candidate_matrices.query.matrix,
                    contract.logical_order,
                    variant.logical_field,
                ),
                "fit_33_slot_equality": fit_equality,
                "query_33_slot_equality": query_equality,
                f"candidate_fit_{variant.logical_field}_counts": dict(category_counts),
                f"candidate_query_{variant.logical_field}_counts": dict(query_counts),
                "query_categories_unseen_in_fit": unseen,
                "candidate_fit_raw_matrix_sha256": historical_matrix_hash(
                    candidate_matrices.fit.matrix
                ),
                "candidate_query_raw_matrix_sha256": historical_matrix_hash(
                    candidate_matrices.query.matrix
                ),
                "candidate_encoded_names_sha256": sha256_json(names),
                "candidate_encoded_width": int(encoded_fit.shape[1]),
                "candidate_fit_encoded_matrix_sha256": historical_matrix_hash(
                    encoded_fit
                ),
                "candidate_query_encoded_matrix_sha256": historical_matrix_hash(
                    encoded_query
                ),
                "reference_donor_pool_cluster_ids_sha256": sha256_ids(fit_clusters),
                "reference_donor_pool_cluster_count": len(fit_clusters),
                "logical_field_index": candidate_logical_index,
                "field_encoded_columns": selected_names,
                "field_encoded_indices": selected_indexes,
                "candidate_preprocessor_fit_is_target_free": True,
                "control_replay_max_abs_error": max(
                    abs(float(control_by_id[obs_id]["prediction_vnd"]) - float(pred))
                    for obs_id, pred in zip(query_ids, replay, strict=True)
                ),
            }
        )

    candidate_dir = root / experiment.preflight_rel
    candidate_dir.mkdir(parents=True, exist_ok=False)
    train_rows_by_id = {
        observation_id: rows_by_id[observation_id] for observation_id in train_ids
    }
    if len(train_rows_by_id) != 4072 or set(train_rows_by_id) != train_ids:
        raise ValueError("prepared_candidate_train_covariate_scope_mismatch")
    train_cache = candidate_dir / "candidate_train_covariates.jsonl"
    _write_rows(
        train_cache, [train_rows_by_id[key] for key in sorted(train_rows_by_id)]
    )
    anchor_verification_payload = {
        "status": anchor_verification.verification_status,
        "claim_status": anchor_verification.claim_status,
        "checked_pin_count": len(anchor_verification.checked),
    }
    contract_payload = {
        "schema_version": "avm.phase3a-single-field-prefit-contract.v1",
        "experiment_id": experiment.experiment_id,
        "freeze_status": "FROZEN_BEFORE_CANDIDATE_FIT",
        "anchor_id": anchor.anchor_id,
        "plan_path": experiment.plan_rel.as_posix(),
        "plan_sha256": sha256_file(root / experiment.plan_rel),
        "protocol_path": experiment.protocol_rel.as_posix(),
        "protocol_sha256": protocol_sha256,
        "scope": {
            "train_observations": 4072,
            "fixed_group_oof_folds": 5,
            "candidate_fields_changed": [variant.logical_field],
            "unchanged_logical_slots": 33,
            "validation_targets_opened": False,
            "test_targets_opened": False,
            "query_source_opened": False,
        },
        "feature": {
            "logical_field": variant.logical_field,
            "source_path": variant.corrected_path,
            "structured_path": variant.structured_path,
            "parsed_path": variant.parsed_path,
            "approved_path": variant.approved_path,
            "allowed_canonical_values": sorted(variant.allowed_values),
            "missing_treatment": "UNKNOWN; no imputation",
            "control_value": "UNKNOWN",
            "candidate_treatment": "restore exact Phase 2E canonical compass claim",
            "no_normalization_or_category_merge": True,
            "onehot_handle_unknown": "ignore",
            "category_threshold": None,
            "coverage": input_audit["phase2e_field_ledger"],
        },
        "control": {
            "oof_path": (PHASE2B_REL / "oof_predictions.jsonl").as_posix(),
            "oof_sha256": pins["phase2b_predictions"],
            "fold_audit_path": (PHASE2B_REL / "fold_audit.json").as_posix(),
            "fold_audit_sha256": pins["phase2b_fold_audit"],
            "saved_states_path": (PHASE2B_REL / "fold_states.joblib").as_posix(),
            "saved_states_sha256": pins["phase2b_fold_states"],
        },
        "model_scope": {
            "feature_contract_sha256": sha256_file(
                anchor.path_for("features", "matrix_contract_path")
            ),
            "reference_code_sha256": anchor.payload["reference"]["sha256"],
            "preprocessing_code_sha256": anchor.payload["preprocessing"]["sha256"],
            "model_config": anchor.payload["model"],
            "fold_manifest_sha256": FOLD_MANIFEST_SHA256,
            "target_protocol": "existing T00 log target and exp inverse; unchanged",
        },
        "pins": pins,
        "complete_input_pins": complete_pins,
        "input_lineage": {
            "corrected_anchor_path": anchor.path.relative_to(root).as_posix(),
            "corrected_anchor_sha256": sha256_file(anchor.path),
            "train_label_source_path": labels.source_path,
            "train_label_source_sha256": labels.source_sha256,
            "label_pointer_path": labels.pointer_path,
            "label_pointer_sha256": labels.pointer_sha256,
            "label_protocol_path": labels.protocol_path,
            "label_protocol_sha256": labels.protocol_sha256,
            "decoded_train_target_count": labels.decoded_target_count,
            "train_ids_sha256": labels.observation_ids_sha256,
            "query_source_opened": labels.query_source_opened,
            "validation_targets_opened": False,
            "test_targets_opened": False,
            "candidate_train_covariates_path": (
                experiment.preflight_rel / train_cache.name
            ).as_posix(),
            "candidate_train_covariates_sha256": sha256_file(train_cache),
            "candidate_train_covariates_rows": len(train_rows_by_id),
            "candidate_train_targets_in_cache": False,
        },
        "anchor_verification": anchor_verification_payload,
    }
    contract_path = candidate_dir / "prefit_contract.json"
    _write_json(contract_path, contract_payload)
    evidence = {
        "schema_version": "avm.phase3a-single-field-prefit-evidence.v1",
        "status": "PASS",
        "fit_count": 0,
        "experiment_id": contract_payload["experiment_id"],
        "prefit_contract_path": (
            experiment.preflight_rel / "prefit_contract.json"
        ).as_posix(),
        "prefit_contract_sha256": sha256_file(contract_path),
        "train_ids_sha256": TRAIN_IDS_SHA256,
        "fold_manifest_sha256": FOLD_MANIFEST_SHA256,
        "phase2e_field_source_audit": input_audit["phase2e_field_ledger"],
        "phase2d_target_fields_read": [],
        "query_source_opened": False,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "candidate_train_covariates_path": (
            experiment.preflight_rel / train_cache.name
        ).as_posix(),
        "candidate_train_covariates_sha256": sha256_file(train_cache),
        "candidate_train_covariates_rows": len(train_rows_by_id),
        "candidate_train_targets_in_cache": False,
        "pins": pins,
        "complete_input_pins": complete_pins,
        "input_lineage": contract_payload["input_lineage"],
        "code_pins": {path: sha256_file(root / path) for path in RUNTIME_CODE_PATHS},
        "anchor_verification": anchor_verification_payload,
        "runtime_environment": _runtime_environment(root),
        "folds": evidence_folds,
    }
    evidence_path = candidate_dir / "preflight_evidence.json"
    _write_json(evidence_path, evidence)
    evidence["evidence_sha256"] = sha256_file(evidence_path)
    return evidence


def fit_candidate(
    root: Path,
    *,
    reviewer_gate_path: Path,
    experiment: SingleFieldExperiment = HOUSE_EXPERIMENT,
) -> dict[str, Any]:
    variant = experiment.variant
    gate = strict_json_load(reviewer_gate_path)
    evidence_path = root / experiment.preflight_rel / "preflight_evidence.json"
    contract_path = root / experiment.preflight_rel / "prefit_contract.json"
    evidence = strict_json_load(evidence_path)
    contract = strict_json_load(contract_path)
    if gate.get("status") != "PASS":
        raise ValueError("phase3a_reviewer_gate_not_pass")
    if gate.get("preflight_evidence_sha256") != sha256_file(evidence_path):
        raise ValueError("phase3a_reviewer_gate_evidence_hash_mismatch")
    if gate.get("prefit_contract_sha256") != sha256_file(contract_path):
        raise ValueError("phase3a_reviewer_gate_contract_hash_mismatch")
    if evidence.get("fit_count") != 0 or evidence.get("status") != "PASS":
        raise ValueError("phase3a_prefit_evidence_not_fit_free_pass")
    for path, expected in evidence["code_pins"].items():
        if sha256_file(root / path) != expected:
            raise ValueError(f"phase3a_runner_code_changed_after_preflight:{path}")
    if evidence.get("complete_input_pins") != contract.get("complete_input_pins"):
        raise ValueError("phase3a_complete_input_pin_contract_mismatch")
    if evidence.get("input_lineage") != contract.get("input_lineage"):
        raise ValueError("phase3a_input_lineage_contract_mismatch")
    _verify_input_pins(root, evidence["complete_input_pins"])
    _require_runtime_environment(
        evidence["runtime_environment"], _runtime_environment(root)
    )
    if _check_pins(root) != contract["pins"]:
        raise ValueError("phase3a_inputs_changed_after_preflight")
    if sha256_file(root / experiment.plan_rel) != contract["plan_sha256"]:
        raise ValueError("phase3a_plan_changed_after_preflight")
    if sha256_file(root / experiment.protocol_rel) != contract["protocol_sha256"]:
        raise ValueError("phase3a_protocol_changed_after_preflight")

    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=root
    )
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"), expected_sha256=FOLD_MANIFEST_SHA256
    )
    labels = load_training_labels(root)
    if (
        labels.source_path != evidence["input_lineage"]["train_label_source_path"]
        or labels.source_sha256
        != evidence["input_lineage"]["train_label_source_sha256"]
        or labels.pointer_path != evidence["input_lineage"]["label_pointer_path"]
        or labels.pointer_sha256 != evidence["input_lineage"]["label_pointer_sha256"]
        or labels.protocol_path != evidence["input_lineage"]["label_protocol_path"]
        or labels.protocol_sha256 != evidence["input_lineage"]["label_protocol_sha256"]
        or labels.decoded_target_count != 4072
        or labels.observation_ids_sha256 != TRAIN_IDS_SHA256
        or labels.query_source_opened
    ):
        raise ValueError("phase3a_train_label_lineage_changed_after_preflight")
    cache_path = root / evidence["candidate_train_covariates_path"]
    cache_sha = sha256_file(cache_path)
    if (
        cache_sha != evidence["candidate_train_covariates_sha256"]
        or cache_sha != contract["input_lineage"]["candidate_train_covariates_sha256"]
        or evidence["candidate_train_covariates_rows"] != 4072
        or contract["input_lineage"]["candidate_train_covariates_path"]
        != evidence["candidate_train_covariates_path"]
    ):
        raise ValueError("phase3a_candidate_covariate_cache_hash_mismatch")
    rows = _jsonl(cache_path)
    rows_by_id = {str(row["observation_id"]): row for row in rows}
    if len(rows_by_id) != 4072 or set(rows_by_id) != set(labels.labels):
        raise ValueError("phase3a_candidate_train_id_set_mismatch")
    if any(
        "asking_price_vnd" in row or row.get("partition") != "train" for row in rows
    ):
        raise ValueError("phase3a_candidate_train_cache_not_target_free")

    feature = variant.logical_field
    logical_order = feature_contract(anchor.payload).logical_order
    logical_index = logical_order.index(feature)
    oof_rows: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    fold_states: dict[str, Any] = {}
    preflight_folds = {int(item["fold"]): item for item in evidence["folds"]}
    from avm.diagnostics.phase2_reference import _donor_buckets, _selected_donors

    start = time.perf_counter()
    out_dir = root / experiment.candidate_rel
    out_dir.mkdir(parents=True, exist_ok=False)
    for spec in split.payload["folds"]:
        fold = int(spec["fold"])
        fit_ids, query_ids = (
            list(map(str, spec["fit_ids"])),
            list(map(str, spec["oof_ids"])),
        )
        fit_rows = []
        for observation_id in fit_ids:
            row = dict(rows_by_id[observation_id])
            row["asking_price_vnd"] = float(labels.labels[observation_id])
            fit_rows.append(row)
        query_rows = [dict(rows_by_id[observation_id]) for observation_id in query_ids]
        if not require_group_isolation(fit_rows, query_rows)["passed"]:
            raise ValueError(f"phase3a_candidate_group_isolation_failed:{fold}")
        matrices = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
        expected = preflight_folds[fold]
        if (
            historical_matrix_hash(matrices.fit.matrix)
            != expected["candidate_fit_raw_matrix_sha256"]
        ):
            raise ValueError(f"phase3a_candidate_fit_matrix_changed:{fold}")
        if (
            historical_matrix_hash(matrices.query.matrix)
            != expected["candidate_query_raw_matrix_sha256"]
        ):
            raise ValueError(f"phase3a_candidate_query_matrix_changed:{fold}")
        if (
            _projection(matrices.fit.matrix, logical_order, feature)
            != expected["fit_non_candidate_raw_projection_sha256"]
        ):
            raise ValueError(f"phase3a_candidate_fit_33_slot_changed:{fold}")
        if (
            _projection(matrices.query.matrix, logical_order, feature)
            != expected["query_non_candidate_raw_projection_sha256"]
        ):
            raise ValueError(f"phase3a_candidate_query_33_slot_changed:{fold}")

        pipeline = build_historical_pipeline(
            feature_contract(anchor.payload), anchor.payload
        )
        encoded_fit, encoded_query = fit_transform_scope(
            pipeline.named_steps["preprocess"],
            matrices.fit.matrix,
            matrices.query.matrix,
        )
        if not _all_finite(encoded_fit) or not _all_finite(encoded_query):
            raise ValueError(f"phase3a_candidate_encoded_matrix_nonfinite:{fold}")
        checkpoint = out_dir / "checkpoints" / f"fold_{fold}_fit_started.json"

        def start_fit(path: Path = checkpoint, fold_id: int = fold) -> None:
            _write_json(path, {"fold": fold_id, "event": "CANDIDATE_FIT_STARTED"})

        prediction, fit_seconds = _fit_predict_encoded(
            pipeline.named_steps["model"],
            encoded_fit,
            encoded_query,
            fit_rows,
            on_fit_start=start_fit,
        )
        names = [
            str(value)
            for value in pipeline.named_steps["preprocess"].get_feature_names_out()
        ]
        column_names = [
            name for name in names if name.startswith(f"categorical__x{logical_index}_")
        ]
        column_indexes = [names.index(name) for name in column_names]
        booster = pipeline.named_steps["model"].booster_
        split_importance = booster.feature_importance(importance_type="split")
        split_by_column = {
            name: int(split_importance[index])
            for name, index in zip(column_names, column_indexes, strict=True)
        }
        fit_counts = Counter(str(row.get(feature) or "UNKNOWN") for row in fit_rows)
        query_counts = Counter(str(row.get(feature) or "UNKNOWN") for row in query_rows)
        unseen = {
            key: count for key, count in query_counts.items() if key not in fit_counts
        }
        donor_buckets = _donor_buckets(fit_rows)
        fold_oof = []
        for index, (row, pred) in enumerate(zip(query_rows, prediction, strict=True)):
            donors = _selected_donors(
                row, matrices.query.references[index], donor_buckets
            )
            donor_clusters = {str(d["property_cluster_id"]) for d in donors}
            if str(row["property_cluster_id"]) in donor_clusters:
                raise ValueError(f"query_cluster_in_donor_pool:{row['observation_id']}")
            reference = matrices.query.references[index]
            record = {
                "observation_id": str(row["observation_id"]),
                "property_cluster_id": str(row["property_cluster_id"]),
                "fold": fold,
                "target_vnd": float(labels.labels[str(row["observation_id"])]),
                "prediction_vnd": float(pred),
                feature: str(row.get(feature) or "UNKNOWN"),
                "city": row.get("city"),
                "district": row.get("district"),
                "project_id": row.get("project_id"),
                "area_m2": float(row["area_m2"]),
                "project_cluster_count_log1p": float(
                    matrices.query.matrix[
                        index, logical_order.index("project_cluster_count_log1p")
                    ]
                ),
                "reference_support_cluster_count": int(
                    reference["support_cluster_count"]
                ),
                "support_cluster_count": int(reference["support_cluster_count"]),
                "reference_ppsqm": float(reference["reference_ppsqm"]),
                "R_vnd": float(row["area_m2"]) * float(reference["reference_ppsqm"]),
                "fallback_level": reference["fallback_level"],
                "bedrooms": row.get("bedrooms"),
                "allowed_donor_cluster_count": len(donor_clusters),
                "query_cluster_excluded": True,
                "donor_overlap_count": 0,
                "reference_donor_cluster_ids_sha256": hashlib.sha256(
                    "\n".join(sorted(donor_clusters)).encode("utf-8")
                ).hexdigest(),
            }
            oof_rows.append(record)
            fold_oof.append(record)
        fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
        query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
        if fit_clusters & query_clusters:
            raise ValueError(f"fit_query_cluster_overlap_after_fit:{fold}")
        fold_record = {
            **{
                key: expected[key]
                for key in (
                    "fit_observations",
                    "query_observations",
                    "fit_ids_sha256",
                    "query_ids_sha256",
                    "fit_cluster_ids_sha256",
                    "query_cluster_ids_sha256",
                    "fit_query_cluster_overlap_count",
                    "fit_non_candidate_raw_projection_sha256",
                    "query_non_candidate_raw_projection_sha256",
                    "logical_field_index",
                )
            },
            "fold": fold,
            "fit_seconds": fit_seconds,
            f"candidate_fit_{feature}_counts": dict(fit_counts),
            f"candidate_query_{feature}_counts": dict(query_counts),
            "query_categories_unseen_in_fit": unseen,
            "field_encoded_columns": column_names,
            "field_encoded_indices": column_indexes,
            "field_split_use_by_encoded_column": split_by_column,
            "field_split_use_total": sum(split_by_column.values()),
            "encoded_feature_names_sha256": sha256_json(names),
            "encoded_width": int(encoded_fit.shape[1]),
            "candidate_fit_raw_matrix_sha256": historical_matrix_hash(
                matrices.fit.matrix
            ),
            "candidate_query_raw_matrix_sha256": historical_matrix_hash(
                matrices.query.matrix
            ),
            "candidate_fit_encoded_matrix_sha256": historical_matrix_hash(encoded_fit),
            "candidate_query_encoded_matrix_sha256": historical_matrix_hash(
                encoded_query
            ),
            "max_reference_donor_overlap_count": 0,
            "reference_donor_pool_cluster_ids_sha256": sha256_ids(fit_clusters),
            "reference_donor_pool_cluster_count": len(fit_clusters),
        }
        fold_records.append(fold_record)
        fold_states[str(fold)] = {
            "pipeline": pipeline,
            "fit_ids": fit_ids,
            "query_ids": query_ids,
            "query_raw_matrix": matrices.query.matrix,
            "query_references": list(matrices.query.references),
            "encoded_names": names,
            "predictions_vnd": [float(value) for value in prediction],
        }
        _write_json(out_dir / "checkpoints" / f"fold_{fold}.json", fold_record)

    oof_rows.sort(key=lambda row: row["observation_id"])
    if (
        len(oof_rows) != 4072
        or len({row["observation_id"] for row in oof_rows}) != 4072
    ):
        raise ValueError("phase3a_candidate_oof_coverage_mismatch")
    if {row["observation_id"] for row in oof_rows} != set(labels.labels):
        raise ValueError("phase3a_candidate_oof_id_set_mismatch")
    oof_path = out_dir / "candidate_oof_predictions.jsonl"
    _write_rows(oof_path, oof_rows)
    joblib.dump(fold_states, out_dir / "candidate_fold_states.joblib", compress=3)
    run_seconds = time.perf_counter() - start
    audit = {
        "schema_version": "avm.phase3a-single-field-fold-audit.v1",
        "experiment_id": experiment.experiment_id,
        "fit_count": 5,
        "oof_rows": 4072,
        "oof_sha256": sha256_file(oof_path),
        "fold_states_sha256": sha256_file(out_dir / "candidate_fold_states.joblib"),
        "total_elapsed_seconds": run_seconds,
        "candidate_fit_seconds_sum": sum(row["fit_seconds"] for row in fold_records),
        "control_fit_runtime": "unavailable; saved Phase2B control states reused",
        "query_source_opened": labels.query_source_opened,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "fit_scope_label_count": labels.decoded_target_count,
        "runtime_environment": _runtime_environment(root),
        "folds": fold_records,
    }
    audit_path = out_dir / "candidate_fold_audit.json"
    _write_json(audit_path, audit)
    manifest = {
        "schema_version": "avm.phase3a-single-field-run.v1",
        "experiment_id": audit["experiment_id"],
        "decision_status": "PENDING_PAIRED_ANALYSIS",
        "freeze_status": contract["freeze_status"],
        "single_change": feature,
        "control_oof_path": (PHASE2B_REL / "oof_predictions.jsonl").as_posix(),
        "control_oof_sha256": PINS["phase2b_predictions"],
        "control_fold_audit_path": (PHASE2B_REL / "fold_audit.json").as_posix(),
        "control_fold_audit_sha256": PINS["phase2b_fold_audit"],
        "control_manifest_path": (PHASE2B_REL / "manifest.json").as_posix(),
        "control_manifest_sha256": PINS["phase2b_manifest"],
        "candidate_oof_path": (experiment.candidate_rel / oof_path.name).as_posix(),
        "candidate_oof_sha256": audit["oof_sha256"],
        "candidate_fold_audit_path": (
            experiment.candidate_rel / audit_path.name
        ).as_posix(),
        "candidate_fold_audit_sha256": sha256_file(audit_path),
        "candidate_fold_states_path": (
            experiment.candidate_rel / "candidate_fold_states.joblib"
        ).as_posix(),
        "candidate_fold_states_sha256": audit["fold_states_sha256"],
        "prefit_contract_path": (
            experiment.preflight_rel / "prefit_contract.json"
        ).as_posix(),
        "prefit_contract_sha256": sha256_file(
            root / experiment.preflight_rel / "prefit_contract.json"
        ),
        "preflight_evidence_path": (
            experiment.preflight_rel / "preflight_evidence.json"
        ).as_posix(),
        "preflight_evidence_sha256": sha256_file(
            root / experiment.preflight_rel / "preflight_evidence.json"
        ),
        "train_rows": 4072,
        "train_observation_ids_sha256": TRAIN_IDS_SHA256,
        "fold_manifest_sha256": FOLD_MANIFEST_SHA256,
        "fit_count": 5,
        "query_source_opened": labels.query_source_opened,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "elapsed_seconds": run_seconds,
        "candidate_fit_seconds_sum": audit["candidate_fit_seconds_sum"],
        "control_fit_runtime": audit["control_fit_runtime"],
        "runtime_environment": _runtime_environment(root),
        "code_revision": _git_revision(root),
        "code_pins": evidence["code_pins"],
        "label_source_path": labels.source_path,
        "label_source_sha256": labels.source_sha256,
        "label_pointer_path": labels.pointer_path,
        "label_pointer_sha256": labels.pointer_sha256,
        "limitations": [
            "Train-only fixed Group-OOF; no validation/test labels were opened.",
            "Control fit runtime is unavailable because saved Phase2B control "
            "states were reused.",
            "Orientation values are listing claims, not independently verified "
            "directions.",
        ],
    }
    _write_json(out_dir / "candidate_run_manifest.json", manifest)
    return audit


def _git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _runtime_environment(root: Path) -> dict[str, Any]:
    import lightgbm
    import scipy

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
        "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
        "platform": platform.platform(),
        "git_revision": _git_revision(root),
        "working_tree_was_dirty_before_variant": True,
    }


def _require_runtime_environment(
    expected: dict[str, Any], actual: dict[str, Any]
) -> None:
    if actual != expected:
        raise ValueError("phase3a_runtime_environment_changed_after_preflight")
