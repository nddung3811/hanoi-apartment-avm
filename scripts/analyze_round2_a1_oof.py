"""Reproducible post-fit A1 paired OOF analysis with frozen context groups.

This script reads only a completed train-OOF candidate, its train-only
covariate sidecar, the frozen T00 train OOF control, and their hash-bound
manifests. It does not fit estimators or open validation/test targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import tomllib
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.diagnostics.round2_paired_oof import METRIC_KEYS, analyze_paired_oof
from avm.modeling.historical_t00 import historical_matrix_hash


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"json_not_object:{path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"jsonl_row_not_object:{path}:{line_number}")
        rows.append(row)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            )


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _quantile_edges(values: list[float], bins: int) -> list[float]:
    if not values:
        raise ValueError("a1_context_quantile_has_no_values")
    return [
        float(value)
        for value in np.quantile(
            np.asarray(values, dtype=float),
            [index / bins for index in range(1, bins)],
            method="linear",
        )
    ]


def _quantile_label(value: float | None, edges: list[float], prefix: str) -> str:
    if value is None:
        return f"{prefix}_missing_or_ineligible"
    # side='left' keeps exact ties at a boundary in the lower-numbered bin.
    return f"{prefix}_q{int(np.searchsorted(edges, value, side='left')) + 1}"


def _support_bin(value: Any) -> str:
    number = _finite(value)
    if number is None or number < 0:
        return "unknown_or_unavailable"
    if number == 0:
        return "0"
    if number == 1:
        return "1"
    if number == 2:
        return "2"
    if number <= 5:
        return "3_to_5"
    if number <= 10:
        return "6_to_10"
    return "over_10"


def _novelty(value: Any) -> str:
    number = _finite(value)
    if number is None or number < 0:
        return "unknown_or_unavailable"
    return "no_outer_fit_project_cluster" if number == 0 else "has_outer_fit_support"


def _saved_state_ohe_audit(
    root: Path,
    manifest: dict[str, Any],
    evidence: dict[str, Any],
    sidecar_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    control_states_path = root / manifest["control_fold_states_path"]
    candidate_states_path = root / manifest["candidate_fold_states_path"]
    if _sha256(control_states_path) != manifest["control_fold_states_sha256"]:
        raise ValueError("a1_analysis_control_fold_states_sha_mismatch")
    if _sha256(candidate_states_path) != manifest["candidate_fold_states_sha256"]:
        raise ValueError("a1_analysis_candidate_fold_states_sha_mismatch")
    control_states = joblib.load(control_states_path)
    candidate_states = joblib.load(candidate_states_path)
    sidecar = {str(row["observation_id"]): row for row in sidecar_rows}
    candidates = {str(row["observation_id"]): row for row in candidate_rows}
    contexts: dict[str, dict[str, Any]] = {}
    unseen_counts: dict[str, dict[str, Any]] = {}
    replay_deltas: list[float] = []
    evidence_folds = {int(row["fold"]): row for row in evidence["folds"]}
    for fold in range(5):
        state = control_states[str(fold)]
        candidate_pipeline = candidate_states[str(fold)]
        query_ids = list(map(str, state["query_ids"]))
        raw_query = np.asarray(state["query_raw_matrix"], dtype=object)
        if (
            historical_matrix_hash(raw_query)
            != evidence_folds[fold]["base_query_raw_matrix_sha256"]
        ):
            raise ValueError(f"a1_analysis_saved_control_query_hash_mismatch:{fold}")
        contract = state["feature_contract"]
        categorical_names = tuple(contract.categorical_columns)
        encoder = (
            state["pipeline"]
            .named_steps["preprocess"]
            .named_transformers_["categorical"]
            .named_steps["one_hot"]
        )
        if len(categorical_names) != len(encoder.categories_):
            raise ValueError(f"a1_analysis_ohe_width_mismatch:{fold}")
        categories = [
            {str(value) for value in values} for values in encoder.categories_
        ]
        project_category_index = categorical_names.index("project_id")
        project_logical_index = contract.logical_order.index("project_id")
        side_rows = [sidecar[oid] for oid in query_ids]
        candidate_fold_rows = [candidates[oid] for oid in query_ids]
        if any(
            int(side["fold"]) != fold or int(row["fold"]) != fold
            for side, row in zip(side_rows, candidate_fold_rows, strict=True)
        ):
            raise ValueError(f"a1_analysis_query_fold_mismatch:{fold}")
        ratio = np.asarray(
            [
                np.nan if row.get("value") is None else float(row["value"])
                for row in side_rows
            ],
            dtype=object,
        ).reshape(-1, 1)
        numeric_count = len(contract.numeric_columns)
        candidate_raw = np.concatenate(
            [raw_query[:, :numeric_count], ratio, raw_query[:, numeric_count:]],
            axis=1,
        )
        predicted_log = candidate_pipeline.predict(candidate_raw)
        with np.errstate(over="ignore", invalid="ignore"):
            replay = np.exp(predicted_log)
        if not np.isfinite(replay).all() or (replay <= 0).any():
            raise ValueError(f"a1_analysis_saved_prediction_invalid:{fold}")
        category_start = numeric_count + 1
        for row_index, (oid, prediction, candidate_row, side) in enumerate(
            zip(query_ids, replay, candidate_fold_rows, side_rows, strict=True)
        ):
            replay_deltas.append(
                float(prediction) - float(candidate_row["prediction_vnd"])
            )
            unseen_fields = []
            for category_index, field in enumerate(categorical_names):
                category = str(raw_query[row_index, category_start + category_index])
                if category not in categories[category_index]:
                    unseen_fields.append(field)
                    item = unseen_counts.setdefault(
                        field, {"rows": 0, "clusters": set()}
                    )
                    item["rows"] += 1
                    item["clusters"].add(str(candidate_row["property_cluster_id"]))
            project_category = str(raw_query[row_index, project_logical_index])
            project_ohe_unseen = (
                project_category not in categories[project_category_index]
            )
            support = _finite(side.get("project_cluster_count"))
            raw_project = candidate_row.get("project_id")
            missing_pid = (
                raw_project is None
                or not str(raw_project).strip()
                or str(raw_project).strip().casefold() == "unknown"
            )
            if missing_pid:
                project_novelty = "missing_pid"
            elif support is None:
                project_novelty = "known_pid_support_unavailable"
            elif support == 0:
                project_novelty = "known_pid_unseen_in_outer_fit"
            else:
                project_novelty = "known_pid_has_outer_fit_support"
            contexts[oid] = {
                "any_categorical_ohe_unseen": bool(unseen_fields),
                "unseen_categorical_feature_count": len(unseen_fields),
                "project_id_ohe_unseen": project_ohe_unseen,
                "project_missing_vs_unseen": project_novelty,
                "project_outer_fit_support": (
                    "unknown_or_unavailable"
                    if support is None
                    else "no_project_support"
                    if support == 0
                    else "has_project_support"
                ),
                "unseen_categorical_fields": unseen_fields,
            }
    summary = {
        "encoder_unseen_query_categories_by_field": {
            field: {
                "unseen_query_rows": item["rows"],
                "unseen_property_clusters": len(item["clusters"]),
            }
            for field, item in sorted(unseen_counts.items())
        },
        "saved_candidate_states_replay": {
            "estimator_fit_count": 0,
            "preprocessor_fit_count": 0,
            "prediction_rows": len(replay_deltas),
            "max_absolute_prediction_delta_vnd": max(
                map(abs, replay_deltas), default=None
            ),
            "exact_prediction_match": all(value == 0 for value in replay_deltas),
        },
    }
    if not summary["saved_candidate_states_replay"]["exact_prediction_match"]:
        raise ValueError("a1_analysis_saved_candidate_state_replay_mismatch")
    return contexts, summary


def _error_contribution_rankings(context_groups: dict[str, Any]) -> dict[str, Any]:
    rankings: dict[str, Any] = {}
    for field, groups in context_groups.items():
        items = []
        for label, summary in groups.items():
            contribution = summary["error_contribution"]
            items.append(
                {
                    "group": label,
                    "n_observations": summary["n_observations"],
                    "n_property_clusters": summary["n_property_clusters"],
                    "small_support_descriptive": summary["small_support_descriptive"],
                    "candidate_minus_control_absolute_error_sum_vnd": contribution[
                        "candidate_minus_control_absolute_error_sum_vnd"
                    ],
                    "candidate_minus_control_ape_sum": contribution[
                        "candidate_minus_control_ape_sum"
                    ],
                    "ape_improved_rows": contribution["ape_improved_rows"],
                    "ape_worsened_rows": contribution["ape_worsened_rows"],
                    "ape_tied_rows": contribution["ape_tied_rows"],
                }
            )
        rankings[field] = {
            "largest_adverse_absolute_error_contribution": sorted(
                items,
                key=lambda item: item["candidate_minus_control_absolute_error_sum_vnd"],
                reverse=True,
            )[:10],
            "largest_improved_absolute_error_contribution": sorted(
                items,
                key=lambda item: item["candidate_minus_control_absolute_error_sum_vnd"],
            )[:10],
        }
    return rankings


def _assemble_analysis_rows(
    control_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    sidecar_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], dict[str, Any]]:
    control = {str(row["observation_id"]): row for row in control_rows}
    candidate = {str(row["observation_id"]): row for row in candidate_rows}
    sidecar = {str(row["observation_id"]): row for row in sidecar_rows}
    if (
        len(control) != 4072
        or len(candidate) != 4072
        or len(sidecar) != 4072
        or control.keys() != candidate.keys()
        or control.keys() != sidecar.keys()
    ):
        raise ValueError("a1_analysis_id_coverage_mismatch")
    if any(row.get("target_fields_present") != [] for row in sidecar_rows):
        raise ValueError("a1_query_covariate_sidecar_contains_target")

    areas = [
        value
        for row in sidecar_rows
        if (value := _finite(row.get("area_m2"))) is not None and value > 0
    ]
    ratios = [
        value
        for row in sidecar_rows
        if (value := _finite(row.get("value"))) is not None
    ]
    targets = [
        float(row["target_vnd"])
        for row in candidate_rows
        if _finite(row.get("target_vnd")) is not None and float(row["target_vnd"]) > 0
    ]
    if len(areas) != 4072 or len(ratios) != 3675 or len(targets) != 4072:
        raise ValueError("a1_analysis_context_quantile_cohort_mismatch")
    area_edges = _quantile_edges(areas, 4)
    ratio_edges = _quantile_edges(ratios, 4)
    price_edges = _quantile_edges(targets, 5)

    context_fields = [
        "bedroom_state",
        "area_train_quartile",
        "ratio_train_quartile",
        "city",
        "train_oof_price_quintile",
        "reference_fallback_level",
        "reference_support_bin",
        "reference_support_exact",
        "project_support_novelty",
        "project_support_status",
    ]
    enriched_control: list[dict[str, Any]] = []
    enriched_candidate: list[dict[str, Any]] = []
    for observation_id in sorted(control):
        left = dict(control[observation_id])
        right = dict(candidate[observation_id])
        context = sidecar[observation_id]
        if (
            left.get("fold") != right.get("fold")
            or left.get("property_cluster_id") != right.get("property_cluster_id")
            or left.get("target_vnd") != right.get("target_vnd")
            or int(context["fold"]) != int(right["fold"])
            or context.get("area_m2") != right.get("area_m2")
            or context.get("recorded_bedrooms") != right.get("bedrooms")
            or context.get("value")
            != right.get("recorded_area_per_recorded_bedroom_log_ratio")
        ):
            raise ValueError(f"a1_analysis_pair_or_sidecar_mismatch:{observation_id}")
        target = float(right["target_vnd"])
        support = context.get("reference_support_cluster_count")
        exact_support = _finite(support)
        groups = {
            "bedroom_state": (
                "finite_ge_1"
                if (_finite(context.get("recorded_bedrooms")) or -1) >= 1
                else "zero"
                if _finite(context.get("recorded_bedrooms")) == 0
                else "missing_or_nonfinite"
            ),
            "area_train_quartile": _quantile_label(
                _finite(context.get("area_m2")), area_edges, "area"
            ),
            "ratio_train_quartile": _quantile_label(
                _finite(context.get("value")), ratio_edges, "ratio"
            ),
            "city": str(context.get("city") or "UNKNOWN"),
            "train_oof_price_quintile": _quantile_label(target, price_edges, "price"),
            "reference_fallback_level": str(
                context.get("reference_fallback_level") or "UNKNOWN"
            ),
            "reference_support_bin": _support_bin(support),
            "reference_support_exact": (
                "unknown_or_unavailable"
                if exact_support is None
                else f"support_{int(exact_support)}"
            ),
            "project_support_novelty": _novelty(context.get("project_cluster_count")),
            "project_support_status": str(
                context.get("project_support_status") or "unknown"
            ),
        }
        for field, value in groups.items():
            left[field] = value
            right[field] = value
        left["recorded_area_per_recorded_bedroom_log_ratio"] = context.get("value")
        right["recorded_area_per_recorded_bedroom_log_ratio"] = context.get("value")
        enriched_control.append(left)
        enriched_candidate.append(right)
    thresholds = {
        "area_quartile_edges_linear": area_edges,
        "ratio_quartile_edges_linear": ratio_edges,
        "train_target_quintile_edges_linear_after_predictions_frozen": price_edges,
        "area_valid_n": len(areas),
        "ratio_valid_n": len(ratios),
        "target_n": len(targets),
        "ties_at_boundaries": (
            "assigned to lower-numbered interval using searchsorted(side='left')"
        ),
    }
    return enriched_control, enriched_candidate, context_fields, thresholds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--prefit-evidence", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--analysis-plan", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()

    def resolve(path: Path) -> Path:
        resolved = (path if path.is_absolute() else root / path).resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f"a1_analysis_input_invalid:{path}")
        return resolved

    manifest_path = resolve(args.candidate_manifest)
    evidence_path = resolve(args.prefit_evidence)
    snapshot_path = resolve(args.source_snapshot)
    protocol_path = resolve(args.protocol)
    plan_path = resolve(args.analysis_plan)
    control_path = resolve(args.control)
    manifest = _read_json(manifest_path)
    evidence = _read_json(evidence_path)
    snapshot = _read_json(snapshot_path)
    protocol = tomllib.loads(protocol_path.read_text(encoding="utf-8"))
    plan = _read_json(plan_path)
    if (
        manifest.get("status")
        != "CANDIDATE_TRAIN_OOF_COMPLETE_METRICS_PENDING_INDEPENDENT_ANALYSIS"
    ):
        raise ValueError("a1_candidate_manifest_not_complete")
    if manifest.get("fit_count") != 5 or manifest.get("prediction_rows") != 4072:
        raise ValueError("a1_candidate_manifest_fit_or_row_count_mismatch")
    if (
        manifest.get("validation_targets_opened") is not False
        or manifest.get("test_targets_opened") is not False
        or manifest.get("query_source_opened") is not False
    ):
        raise ValueError("a1_candidate_manifest_target_scope_invalid")
    if evidence.get("status") != "PASS_PREFIT_ONLY_REVIEW_REQUIRED":
        raise ValueError("a1_prefit_evidence_not_pass")
    if snapshot.get("status") != "IMMUTABLE_PREFIT_SOURCE_SNAPSHOT":
        raise ValueError("a1_source_snapshot_not_immutable")
    for item in snapshot["files"]:
        live = resolve(Path(item["source_path"]))
        saved = resolve(Path(item["snapshot_path"]))
        if (
            _sha256(live) != item["sha256"]
            or _sha256(saved) != item["snapshot_sha256"]
            or item["sha256"] != item["snapshot_sha256"]
        ):
            raise ValueError(
                f"a1_analysis_snapshot_file_mismatch:{item['source_path']}"
            )
    for relative, expected_sha in snapshot["input_pins"].items():
        if _sha256(resolve(Path(relative))) != expected_sha:
            raise ValueError(f"a1_analysis_input_pin_mismatch:{relative}")
    if _sha256(snapshot_path) != manifest.get("source_snapshot_sha256"):
        raise ValueError("a1_analysis_snapshot_sha_mismatch")
    if _sha256(evidence_path) != manifest.get("prefit_evidence_sha256"):
        raise ValueError("a1_analysis_prefit_sha_mismatch")
    if _sha256(protocol_path) != manifest.get("protocol_sha256"):
        raise ValueError("a1_analysis_protocol_sha_mismatch")
    if _sha256(plan_path) != protocol.get("analysis_plan_sha256"):
        raise ValueError("a1_analysis_plan_sha_mismatch")
    if evidence.get("protocol_sha256") != _sha256(protocol_path):
        raise ValueError("a1_analysis_evidence_protocol_mismatch")
    if evidence.get("source_snapshot_sha256") != _sha256(snapshot_path):
        raise ValueError("a1_analysis_evidence_snapshot_mismatch")
    if (
        manifest.get("control_oof_sha256")
        != protocol["source_control"]["control_oof_sha256"]
    ):
        raise ValueError("a1_analysis_control_pin_disagreement")
    if _sha256(control_path) != manifest.get("control_oof_sha256"):
        raise ValueError("a1_analysis_control_oof_sha_mismatch")
    candidate_path = resolve(Path(manifest["candidate_oof_predictions_path"]))
    if _sha256(candidate_path) != manifest.get("candidate_oof_predictions_sha256"):
        raise ValueError("a1_analysis_candidate_oof_sha_mismatch")
    sidecar_path = resolve(Path(evidence["query_features_path"]))
    if _sha256(sidecar_path) != evidence.get("query_features_sha256"):
        raise ValueError("a1_analysis_query_sidecar_sha_mismatch")
    analyzer_path = root / "src/avm/diagnostics/round2_paired_oof.py"
    if _sha256(analyzer_path) != plan["analysis_protocol"]["utility_source_sha256"]:
        raise ValueError("a1_analysis_generic_helper_sha_mismatch")

    control_rows = _read_jsonl(control_path)
    candidate_rows = _read_jsonl(candidate_path)
    sidecar_rows = _read_jsonl(sidecar_path)
    categorical_context, categorical_audit = _saved_state_ohe_audit(
        root, manifest, evidence, sidecar_rows, candidate_rows
    )
    enriched_control, enriched_candidate, context_fields, thresholds = (
        _assemble_analysis_rows(control_rows, candidate_rows, sidecar_rows)
    )
    context_fields.remove("project_support_novelty")
    context_fields.extend(
        [
            "project_outer_fit_support",
            "project_missing_vs_unseen",
            "project_id_ohe_unseen",
            "any_categorical_ohe_unseen",
            "unseen_categorical_feature_count",
        ]
    )
    for rows in (enriched_control, enriched_candidate):
        for row in rows:
            context = categorical_context[row["observation_id"]]
            row.pop("project_support_novelty", None)
            for field in context_fields:
                if field in context:
                    row[field] = str(context[field])
    analysis = analyze_paired_oof(
        enriched_control,
        enriched_candidate,
        expected_rows=4072,
        n_resamples=2000,
        seed=42,
        context_fields=context_fields,
    )
    analysis["context_group_thresholds"] = thresholds
    analysis["categorical_novelty_audit"] = categorical_audit
    analysis["error_contribution_rankings"] = _error_contribution_rankings(
        analysis["context_groups"]
    )
    analysis["candidate_feature_usage_by_fold"] = [
        {
            "fold": fold["fold"],
            "feature_usage": fold["candidate_feature_usage"],
            "candidate_encoded_width": fold["candidate_encoded_width"],
            "fit_rows": fold["fit_rows"],
            "query_rows": fold["query_rows"],
            "estimator_fit_seconds": fold["estimator_fit_seconds"],
        }
        for fold in _read_json(resolve(Path(manifest["fold_audit_path"])))["folds"]
    ]
    if len(analysis["overall"]["delta_candidate_minus_control_raw"]) != len(
        METRIC_KEYS
    ) or len(analysis["paired_cluster_bootstrap"]["metrics"]) != len(METRIC_KEYS):
        raise ValueError("a1_analysis_all_ten_metrics_missing")

    output_dir = args.output if args.output.is_absolute() else root / args.output
    output_dir = output_dir.resolve()
    if not output_dir.is_relative_to(root) or output_dir.exists():
        raise ValueError("a1_analysis_output_invalid_or_exists")
    output_dir.mkdir(parents=True, exist_ok=False)
    control_analysis_path = output_dir / "paired_control_with_context.jsonl"
    candidate_analysis_path = output_dir / "paired_candidate_with_context.jsonl"
    analysis_path = output_dir / "paired_analysis.json"
    _write_jsonl(control_analysis_path, enriched_control)
    _write_jsonl(candidate_analysis_path, enriched_candidate)
    _write_json(analysis_path, analysis)
    script_path = Path(__file__).resolve()
    manifest_out = {
        "schema_version": "avm.r2-a1-paired-analysis-manifest.v1",
        "status": "TRAIN_OOF_PAIRED_ANALYSIS_COMPLETE",
        "experiment_id": manifest["experiment_id"],
        "inputs": {
            "candidate_manifest": {
                "path": manifest_path.relative_to(root).as_posix(),
                "sha256": _sha256(manifest_path),
            },
            "candidate_oof": {
                "path": candidate_path.relative_to(root).as_posix(),
                "sha256": _sha256(candidate_path),
                "expected_sha256": manifest["candidate_oof_predictions_sha256"],
            },
            "control_oof": {
                "path": control_path.relative_to(root).as_posix(),
                "sha256": _sha256(control_path),
                "expected_sha256": manifest["control_oof_sha256"],
            },
            "query_sidecar": {
                "path": sidecar_path.relative_to(root).as_posix(),
                "sha256": _sha256(sidecar_path),
                "expected_sha256": evidence["query_features_sha256"],
            },
            "prefit_evidence": {
                "path": evidence_path.relative_to(root).as_posix(),
                "sha256": _sha256(evidence_path),
            },
            "source_snapshot": {
                "path": snapshot_path.relative_to(root).as_posix(),
                "sha256": _sha256(snapshot_path),
            },
            "protocol": {
                "path": protocol_path.relative_to(root).as_posix(),
                "sha256": _sha256(protocol_path),
            },
            "analysis_plan": {
                "path": plan_path.relative_to(root).as_posix(),
                "sha256": _sha256(plan_path),
            },
        },
        "analysis_source": {
            "wrapper_path": script_path.relative_to(root).as_posix(),
            "wrapper_sha256": _sha256(script_path),
            "generic_helper_path": analyzer_path.relative_to(root).as_posix(),
            "generic_helper_sha256": _sha256(analyzer_path),
        },
        "outputs": {
            "analysis_path": analysis_path.relative_to(root).as_posix(),
            "analysis_sha256": _sha256(analysis_path),
            "control_context_path": control_analysis_path.relative_to(root).as_posix(),
            "control_context_sha256": _sha256(control_analysis_path),
            "candidate_context_path": candidate_analysis_path.relative_to(
                root
            ).as_posix(),
            "candidate_context_sha256": _sha256(candidate_analysis_path),
        },
        "context_group_thresholds": thresholds,
        "categorical_novelty_audit": categorical_audit,
        "bootstrap": {
            "unit": "property_cluster_id",
            "resamples": 2000,
            "seed": 42,
            "interval": "95% percentile, linear quantile endpoints",
        },
        "fit_count": 0,
        "validation_or_test_targets_opened": False,
        "target_scope": (
            "train OOF targets joined only after completed candidate prediction "
            "manifest; used only for paired scoring and retrospective price "
            "quintile context"
        ),
        "runtime": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
    }
    if any(
        _sha256(path) != digest
        for path, digest in (
            (candidate_path, manifest["candidate_oof_predictions_sha256"]),
            (control_path, manifest["control_oof_sha256"]),
            (sidecar_path, evidence["query_features_sha256"]),
            (analyzer_path, plan["analysis_protocol"]["utility_source_sha256"]),
        )
    ):
        raise ValueError("a1_analysis_input_changed_during_run")
    _write_json(output_dir / "manifest.json", manifest_out)
    print(json.dumps(manifest_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
