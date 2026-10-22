"""Analyze the frozen M0/T00 paired DEV OOF predictions; never fits models."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.diagnostics.round2_paired_oof import (
    _comparison,
    analyze_paired_oof,
)

ROOT = Path.cwd()
COORD = Path(
    "reports/avm/round2_extension/run_20261012/research_coordination_attempt_001"
)
M0_BASE = COORD / "m0_noref_attempt_007"
M0_OUT = M0_BASE / "candidate_attempt_001"
T00_OUT = Path(
    "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001"
)
COHORT = Path("reports/avm/data_v2/run_20261012/candidate_attempt_004")
GROUPS = Path(
    "reports/avm/data_v2/run_20261012/quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl"
)
EXPECTED_ROWS = 8035
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"m0_analysis_jsonl_row_not_object:{path}")
            rows.append(item)
    return rows


def _finite_corr(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    value = float(np.corrcoef(a, b)[0, 1])
    return value if math.isfinite(value) else None


def _rank(values: list[float]) -> list[float]:
    # Average ranks for ties, implemented locally so the analysis has no fit step.
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for j in range(start, end):
            ranks[order[j]] = rank
        start = end
    return ranks


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    index = (len(ordered) - 1) * q
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _quantiles(values: list[float]) -> dict[str, float | None]:
    return {
        f"q{int(q * 100):02d}": _quantile(values, q)
        for q in (0.1, 0.25, 0.5, 0.75, 0.9)
    }


def _wins(rows: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [float(r["m0_ape_fraction"]) - float(r["mr_ape_fraction"]) for r in rows]
    abs_error_deltas = [
        float(r["m0_abs_error_vnd"]) - float(r["mr_abs_error_vnd"]) for r in rows
    ]
    wins = [v for v in deltas if v < -1e-12]
    losses = [v for v in deltas if v > 1e-12]
    ties = [v for v in deltas if abs(v) <= 1e-12]
    return {
        "m0_ape_wins": len(wins),
        "mr_ape_wins": len(losses),
        "ape_ties": len(ties),
        "m0_win_gain_magnitude_fraction_quantiles": _quantiles([-v for v in wins]),
        "mr_win_gain_magnitude_fraction_quantiles": _quantiles(losses),
        "paired_abs_ape_delta_m0_minus_mr_fraction_quantiles": _quantiles(deltas),
        "paired_abs_error_delta_m0_minus_mr_vnd_quantiles": _quantiles(
            abs_error_deltas
        ),
        "interpretation": (
            "Row wins are descriptive; property-cluster bootstrap summarizes "
            "paired uncertainty."
        ),
    }


def _joint_failures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for threshold in (0.2, 0.5, 1.0):
        key = f"ape_gt_{int(threshold * 100)}pct"
        counts = Counter()
        clusters: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            m0_fail = float(r["m0_ape_fraction"]) > threshold
            mr_fail = float(r["mr_ape_fraction"]) > threshold
            cell = (
                "both_fail"
                if m0_fail and mr_fail
                else "m0_only_fail"
                if m0_fail
                else "mr_only_fail"
                if mr_fail
                else "neither_fail"
            )
            counts[cell] += 1
            clusters[cell].add(str(r["property_cluster_id"]))
        output[key] = {
            "row_counts": {
                cell: counts[cell]
                for cell in (
                    "both_fail",
                    "m0_only_fail",
                    "mr_only_fail",
                    "neither_fail",
                )
            },
            "cluster_counts_by_cell": {
                cell: len(clusters[cell])
                for cell in (
                    "both_fail",
                    "m0_only_fail",
                    "mr_only_fail",
                    "neither_fail",
                )
            },
            "failure_rate_m0": sum(
                1 for r in rows if float(r["m0_ape_fraction"]) > threshold
            )
            / len(rows),
            "failure_rate_mr": sum(
                1 for r in rows if float(r["mr_ape_fraction"]) > threshold
            )
            / len(rows),
        }
    return output


def _residuals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    log_m0 = [
        math.log(float(r["m0_prediction_vnd"]) / float(r["target_vnd"])) for r in rows
    ]
    log_mr = [
        math.log(float(r["mr_prediction_vnd"]) / float(r["target_vnd"])) for r in rows
    ]
    ape_m0 = [float(r["m0_ape_fraction"]) for r in rows]
    ape_mr = [float(r["mr_ape_fraction"]) for r in rows]
    return {
        "residual_definition": (
            "log_residual=ln(prediction/target); signed percent error="
            "(prediction-target)/target; absolute percentage error="
            "abs(prediction-target)/target"
        ),
        "m0_log_residual_summary": {
            "mean": float(np.mean(log_m0)),
            "median": _quantile(log_m0, 0.5),
            **_quantiles(log_m0),
        },
        "mr_log_residual_summary": {
            "mean": float(np.mean(log_mr)),
            "median": _quantile(log_mr, 0.5),
            **_quantiles(log_mr),
        },
        "m0_signed_percentage_error_mean": float(
            np.mean(
                [
                    float(r["m0_prediction_vnd"]) / float(r["target_vnd"]) - 1
                    for r in rows
                ]
            )
        ),
        "mr_signed_percentage_error_mean": float(
            np.mean(
                [
                    float(r["mr_prediction_vnd"]) / float(r["target_vnd"]) - 1
                    for r in rows
                ]
            )
        ),
        "pearson_log_residual_correlation_m0_vs_mr": _finite_corr(log_m0, log_mr),
        "spearman_log_residual_correlation_m0_vs_mr": _finite_corr(
            _rank(log_m0), _rank(log_mr)
        ),
        "pearson_absolute_ape_correlation_m0_vs_mr": _finite_corr(ape_m0, ape_mr),
        "spearman_absolute_ape_correlation_m0_vs_mr": _finite_corr(
            _rank(ape_m0), _rank(ape_mr)
        ),
        "note": (
            "Correlations summarize error co-movement; they do not identify a "
            "causal mechanism or imply blend weights."
        ),
    }


def _summary(
    rows: list[dict[str, Any]], *, seed: int, include_bootstrap: bool = True
) -> dict[str, Any]:
    from avm.diagnostics.round2_paired_oof import _bootstrap, _validate_pairs

    control = [dict(r, prediction_vnd=r["mr_prediction_vnd"]) for r in rows]
    m0 = [dict(r, prediction_vnd=r["m0_prediction_vnd"]) for r in rows]
    pairs = _validate_pairs(
        control,
        m0,
        control_prediction_field="prediction_vnd",
        candidate_prediction_field="prediction_vnd",
        expected_rows=None,
    )
    result = _comparison(pairs)
    if include_bootstrap:
        result["paired_cluster_bootstrap"] = _bootstrap(
            pairs, n_resamples=BOOTSTRAP_N, seed=seed
        )
    result["row_wins_and_magnitudes"] = _wins(rows)
    result["joint_failure_counts"] = _joint_failures(rows)
    result["residual_correlations"] = _residuals(rows)
    return result


def _metric_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    context_fields = (
        "population_group",
        "project_support_band",
        "reference_fallback_level",
        "reference_support_band",
        "geo_missing_band",
        "area_train_quartile",
        "price_train_quartile",
    )
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        field: defaultdict(list) for field in context_fields
    }
    for row in rows:
        for field in context_fields:
            label = str(row.get(field) or "UNKNOWN")
            groups[field][label].append(row)
    regimes = {}
    for field, cells in groups.items():
        regimes[field] = {}
        for label, members in sorted(cells.items()):
            metric_rows = [
                dict(
                    row,
                    control_prediction_vnd=row["mr_prediction_vnd"],
                    candidate_prediction_vnd=row["m0_prediction_vnd"],
                )
                for row in members
            ]
            metric = _comparison(metric_rows)
            metric["small_support_descriptive"] = metric["n_property_clusters"] < 30
            metric["row_wins_and_magnitudes"] = _wins(members)
            metric["joint_failure_counts"] = _joint_failures(members)
            metric["residual_correlations"] = _residuals(members)
            regimes[field][label] = metric
    return rows, regimes


def analyze(output_dir: Path) -> dict[str, Any]:
    output_dir = (
        output_dir if output_dir.is_absolute() else ROOT / output_dir
    ).resolve()
    if output_dir.exists():
        raise FileExistsError("m0_mr_analysis_output_exists")
    output_dir.mkdir(parents=True)

    m0_manifest_path = M0_OUT / "fit_manifest.json"
    m0_predictions_path = M0_OUT / "oof_predictions.jsonl"
    t00_manifest_path = T00_OUT / "fit_manifest.json"
    t00_scored_path = T00_OUT / "scored_oof_train_only.jsonl"
    protocol_path = M0_BASE / "m0_noref_protocol_v2.json"
    preflight_path = M0_BASE / "preflight_attempt_001/preflight_evidence.json"
    reviewer_path = (
        M0_BASE / "reviewer_review_attempt_002/independent_reviewer_gate.json"
    )
    root_gate_path = M0_BASE / "root_fit_gate_attempt_001/root_fit_gate.json"
    alignment_receipt_path = (
        M0_BASE / "reviewer_review_attempt_002/fit_target_alignment_receipt.json"
    )
    cohort_manifest_path = COHORT / "cohort_manifest.json"
    group_rows = read_jsonl(GROUPS)
    all_groups = {
        str(r["observation_id"]): str(r["population_group"]) for r in group_rows
    }
    if len(all_groups) != len(group_rows):
        raise ValueError("m0_analysis_duplicate_population_group_ids")

    m0_manifest = read_json(m0_manifest_path)
    t00_manifest = read_json(t00_manifest_path)
    protocol = read_json(protocol_path)
    preflight = read_json(preflight_path)
    root_gate = read_json(root_gate_path)
    if (
        m0_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE"
        or m0_manifest.get("cohort_rows") != EXPECTED_ROWS
        or m0_manifest.get("fold_count") != 5
    ):
        raise ValueError("m0_analysis_candidate_manifest_invalid")
    if (
        m0_manifest.get("pipeline_fit_count") != 5
        or m0_manifest.get("preprocessor_fit_count") != 5
        or m0_manifest.get("prediction_rows") != EXPECTED_ROWS
    ):
        raise ValueError("m0_analysis_candidate_fit_counts_invalid")
    if (
        m0_manifest.get("heldout_targets_or_text_accessed") is not False
        or m0_manifest.get("query_targets_decoded") != 0
        or m0_manifest.get("metrics_or_scoring_computed") is not False
    ):
        raise ValueError("m0_analysis_fit_scope_contract_invalid")
    if sha(m0_predictions_path) != m0_manifest.get("prediction_sha256"):
        raise ValueError("m0_analysis_prediction_hash_mismatch")
    if sha(t00_scored_path) != t00_manifest.get("scored_oof_sha256"):
        raise ValueError("m0_analysis_t00_scored_hash_mismatch")
    if m0_manifest.get("fit_authorization_bindings", {}).get("root_gate_sha256") != sha(
        root_gate_path
    ):
        raise ValueError("m0_analysis_root_gate_hash_mismatch")
    if (
        root_gate.get("status") != "PASS"
        or root_gate.get("fit_authorization") != "AUTHORIZED_M0_FIVE_FOLD_OOF"
        or root_gate.get("independent_reviewer_gate_sha256") != sha(reviewer_path)
    ):
        raise ValueError("m0_analysis_root_authorization_mismatch")
    bind = m0_manifest["fit_authorization_bindings"]
    expected_bind = {
        "protocol_sha256": sha(protocol_path),
        "preflight_evidence_sha256": sha(preflight_path),
        "source_snapshot_receipt_sha256": sha(
            M0_BASE / "source_snapshot_v2/source_snapshot_receipt.json"
        ),
        "cohort_manifest_sha256": sha(COHORT / "cohort_manifest.json"),
        "geo_parity_receipt_sha256": protocol["geo_parity_receipt_sha256"],
        "paired_comparable_decision_sha256": sha(
            ROOT / COORD / "comparable_decision_attempt_001/root_decision.json"
        ),
        "reviewer_gate_sha256": sha(reviewer_path),
        "root_gate_sha256": sha(root_gate_path),
    }
    for key, expected in expected_bind.items():
        if bind.get(key) != expected:
            raise ValueError(f"m0_analysis_binding_mismatch:{key}")
    if (
        t00_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE"
        or t00_manifest.get("fit_count") != 5
        or t00_manifest.get("oof_rows") != EXPECTED_ROWS
    ):
        raise ValueError("m0_analysis_t00_manifest_invalid")
    if sha(cohort_manifest_path) != protocol["cohort_manifest_sha256"]:
        raise ValueError("m0_analysis_cohort_manifest_hash_mismatch")

    m0_rows = read_jsonl(m0_predictions_path)
    t00_rows = read_jsonl(t00_scored_path)
    if len(m0_rows) != EXPECTED_ROWS or len(t00_rows) != EXPECTED_ROWS:
        raise ValueError("m0_analysis_oof_row_count_mismatch")
    t00_by_id = {str(r["observation_id"]): r for r in t00_rows}
    m0_by_id = {str(r["observation_id"]): r for r in m0_rows}
    group_by_id = {
        identifier: all_groups[identifier]
        for identifier in m0_by_id
        if identifier in all_groups
    }
    if (
        len(t00_by_id) != EXPECTED_ROWS
        or len(m0_by_id) != EXPECTED_ROWS
        or t00_by_id.keys() != m0_by_id.keys()
        or t00_by_id.keys() != group_by_id.keys()
    ):
        raise ValueError("m0_analysis_oof_identity_mismatch")
    if not all(f.get("prediction_replay_exact") is True for f in m0_manifest["folds"]):
        raise ValueError("m0_analysis_replay_receipt_mismatch")
    fold_queries: dict[int, list[str]] = defaultdict(list)
    for row in m0_rows:
        fold_queries[int(row["fold_id"])].append(str(row["observation_id"]))
    preflight_by_fold = {int(f["fold_id"]): f for f in preflight["folds"]}
    for f in m0_manifest["folds"]:
        fold_id = int(f["fold_id"])
        query_ids = sorted(fold_queries[fold_id])
        id_digest = hashlib.sha256(
            json.dumps(query_ids, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        if (
            len(query_ids) != int(f["query_rows"])
            or id_digest != f["query_ids_sha256"]
            or id_digest != preflight_by_fold[fold_id]["query_ids_sha256"]
        ):
            raise ValueError(f"m0_analysis_fold_oof_identity_hash_mismatch:{fold_id}")
        pipeline_path = M0_OUT / f["pipeline_path"]
        if sha(pipeline_path) != f["pipeline_sha256"]:
            raise ValueError(f"m0_analysis_pipeline_artifact_hash_mismatch:{fold_id}")

    # Load saved raw scopes/references only; no donor index is reconstructed.
    t00_folds = {int(r["fold_id"]): r for r in t00_manifest["folds"]}
    feature_context: dict[str, dict[str, Any]] = {}
    saved_scope_hashes = {}
    geo_names = {
        "distance_primary_center_m",
        "distance_major_road_m",
        "distance_airport_m",
        "distance_coast_m",
        "distance_lake_m",
        "distance_river_m",
        "poi_density_1km",
        "poi_diversity_1km",
        "road_density_1km",
        "parks_1km",
        "schools_1km",
        "hospitals_2km",
        "malls_3km",
        "urban_rail_stations_2km",
        "cultural_pois_3km",
    }
    for fold_id in range(5):
        meta = t00_folds[fold_id]
        scope_path = T00_OUT / meta["scope_state_path"]
        if sha(scope_path) != meta["scope_state_sha256"]:
            raise ValueError(f"m0_analysis_scope_state_hash_mismatch:{fold_id}")
        state = joblib.load(scope_path)
        names = list(state["raw_feature_names"])
        index = {name: i for i, name in enumerate(names)}
        matrix = np.asarray(state["query_raw_matrix"], dtype=object)
        qids = [str(x) for x in state["query_observation_ids"]]
        clusters = [str(x) for x in state["query_cluster_ids"]]
        refs = {str(r["observation_id"]): r for r in state["query_references"]}
        if (
            len(qids) != len(set(qids))
            or len(clusters) != len(qids)
            or matrix.shape != (len(qids), len(names))
        ):
            raise ValueError(f"m0_analysis_scope_query_alignment_invalid:{fold_id}")
        if any(
            str(t00_by_id[qid]["property_cluster_id"]) != cluster
            for qid, cluster in zip(qids, clusters, strict=True)
        ):
            raise ValueError(f"m0_analysis_scope_cluster_alignment_mismatch:{fold_id}")
        fit_ids = [str(x) for x in state["fit_observation_ids"]]
        fit_targets = [float(t00_by_id[i]["target_vnd"]) for i in fit_ids]
        fit_areas = [
            float(state["fit_raw_matrix"][i, index["area_log"]])
            for i in range(len(fit_ids))
        ]
        area_cut = np.quantile(np.asarray(fit_areas), [0.25, 0.5, 0.75])
        price_cut = np.quantile(np.asarray(fit_targets), [0.25, 0.5, 0.75])
        geo_idx = [index[n] for n in names if n in geo_names]
        for row_index, observation_id in enumerate(qids):
            raw = matrix[row_index]
            area = float(raw[index["area_log"]])
            project_log = float(raw[index["project_cluster_count_log1p"]])
            project_support = max(0, int(round(math.expm1(project_log))))
            geo_missing = 0
            for j in geo_idx:
                value = raw[j]
                if value is None or (
                    isinstance(value, (float, np.floating)) and math.isnan(float(value))
                ):
                    geo_missing += 1
            ref = refs[observation_id]
            support = int(ref.get("support_cluster_count") or 0)
            fallback = str(ref.get("fallback_level") or "UNKNOWN")
            target_price = float(t00_by_id[observation_id]["target_vnd"])
            price_quartile = (
                int(np.searchsorted(price_cut, target_price, side="right")) + 1
            )
            feature_context[observation_id] = {
                "project_outer_fit_support_count": project_support,
                "project_support_band": "1"
                if project_support <= 1
                else "2_5"
                if project_support <= 5
                else "6_20"
                if project_support <= 20
                else "21_plus",
                "reference_fallback_level": fallback,
                "reference_support_cluster_count": support,
                "reference_support_band": "0_1"
                if support <= 1
                else "2_5"
                if support <= 5
                else "6_20"
                if support <= 20
                else "21_plus",
                "geo_missing_count_15_saved_numeric_slots": geo_missing,
                "geo_missing_band": "0"
                if geo_missing == 0
                else "1_3"
                if geo_missing <= 3
                else "4_plus",
                "area_train_quartile": (
                    f"Q{int(np.searchsorted(area_cut, area, side='right')) + 1}"
                ),
                "price_train_quartile": f"Q{price_quartile}",
            }
        saved_scope_hashes[str(fold_id)] = meta["scope_state_sha256"]
    if feature_context.keys() != m0_by_id.keys():
        raise ValueError("m0_analysis_scope_context_id_set_mismatch")

    paired = []
    for observation_id in sorted(m0_by_id):
        m0 = m0_by_id[observation_id]
        mr = t00_by_id[observation_id]
        fold = int(m0["fold_id"])
        mr_fold = int(mr.get("fold_id", mr.get("fold")))
        cluster = str(mr["property_cluster_id"])
        target = float(mr["target_vnd"])
        m0_pred = float(m0["prediction_price_vnd"])
        mr_pred = float(mr["prediction_vnd"])
        if fold != mr_fold or not all(
            math.isfinite(v) and v > 0 for v in (target, m0_pred, mr_pred)
        ):
            raise ValueError(f"m0_analysis_fold_or_numeric_mismatch:{observation_id}")
        if m0.get("fold_id") != next(
            x["fold_id"] for x in m0_manifest["folds"] if int(x["fold_id"]) == fold
        ):
            raise ValueError("m0_analysis_manifest_fold_invalid")
        ape_m0, ape_mr = abs(m0_pred - target) / target, abs(mr_pred - target) / target
        paired.append(
            {
                "observation_id": observation_id,
                "property_cluster_id": cluster,
                "fold": fold,
                "target_vnd": target,
                "m0_prediction_vnd": m0_pred,
                "mr_prediction_vnd": mr_pred,
                "m0_ape_fraction": ape_m0,
                "mr_ape_fraction": ape_mr,
                "m0_abs_error_vnd": abs(m0_pred - target),
                "mr_abs_error_vnd": abs(mr_pred - target),
                "population_group": group_by_id[observation_id],
                **feature_context[observation_id],
            }
        )
    if len({r["property_cluster_id"] for r in paired}) < 2:
        raise ValueError("m0_analysis_cluster_coverage_invalid")

    # Baseline-first contract: shared paired bootstrap draws, 2,000 resamples, seed 42.
    control_rows = [
        {
            "observation_id": r["observation_id"],
            "property_cluster_id": r["property_cluster_id"],
            "fold": r["fold"],
            "target_vnd": r["target_vnd"],
            "prediction_vnd": r["mr_prediction_vnd"],
        }
        for r in paired
    ]
    m0_pair_rows = [
        {
            "observation_id": r["observation_id"],
            "property_cluster_id": r["property_cluster_id"],
            "fold": r["fold"],
            "target_vnd": r["target_vnd"],
            "prediction_vnd": r["m0_prediction_vnd"],
        }
        for r in paired
    ]
    overall = analyze_paired_oof(
        control_rows,
        m0_pair_rows,
        expected_rows=EXPECTED_ROWS,
        n_resamples=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    group_results = {}
    for group_name in ("old_overlap", "new_clean", "new_proxy"):
        subset = [r for r in paired if r["population_group"] == group_name]
        c = [dict(x, prediction_vnd=x["mr_prediction_vnd"]) for x in subset]
        m = [dict(x, prediction_vnd=x["m0_prediction_vnd"]) for x in subset]
        result = analyze_paired_oof(
            c,
            m,
            expected_rows=len(subset),
            n_resamples=BOOTSTRAP_N,
            seed=BOOTSTRAP_SEED,
        )
        result["row_wins_and_magnitudes"] = _wins(subset)
        result["joint_failure_counts"] = _joint_failures(subset)
        result["residual_correlations"] = _residuals(subset)
        group_results[group_name] = result
    fold_results = {}
    for fold in range(5):
        subset = [r for r in paired if r["fold"] == fold]
        fold_results[str(fold)] = _summary(
            subset, seed=BOOTSTRAP_SEED, include_bootstrap=False
        )
    _, regimes = _metric_rows(paired)

    paired_path = output_dir / "paired_m0_mr_oof_rows.jsonl"
    with paired_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in paired:
            stream.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
                + "\n"
            )
    analysis = {
        "schema_version": "avm.m0-mr-complementarity-analysis.v1",
        "status": "PAIRED_M0_MR_ANALYSIS_COMPLETE",
        "classification": "DESCRIPTIVE_COMPLEMENTARITY_ASSESSMENT_NO_BLEND_DECISION",
        "scope": {
            "paired_rows": len(paired),
            "property_clusters": len({r["property_cluster_id"] for r in paired}),
            "folds": 5,
            "heldout_access": False,
            "analysis_fit_count": 0,
            "M0_raw_features": 30,
            "MR_T00_raw_features": 34,
        },
        "input_bindings": {
            "m0_protocol_sha256": sha(protocol_path),
            "m0_preflight_sha256": sha(preflight_path),
            "m0_snapshot_sha256": sha(
                M0_BASE / "source_snapshot_v2/source_snapshot_receipt.json"
            ),
            "m0_reviewer_gate_sha256": sha(reviewer_path),
            "m0_root_gate_sha256": sha(root_gate_path),
            "m0_fit_manifest_sha256": sha(m0_manifest_path),
            "m0_oof_predictions_sha256": sha(m0_predictions_path),
            "t00_fit_manifest_sha256": sha(t00_manifest_path),
            "t00_scored_oof_sha256": sha(t00_scored_path),
            "cohort_manifest_sha256": sha(cohort_manifest_path),
            "population_group_sidecar_sha256": sha(GROUPS),
            "target_alignment_receipt_sha256": sha(alignment_receipt_path),
            "m0_replayed_pipelines": {
                str(f["fold_id"]): f["pipeline_sha256"] for f in m0_manifest["folds"]
            },
            "t00_scope_state_hashes": saved_scope_hashes,
        },
        "overall": overall,
        "population_groups": group_results,
        "folds": fold_results,
        "regime_summaries": regimes,
        "feature_support_availability": {
            "project_outer_fit_support": (
                "Available from frozen T00 scope query matrix "
                "`project_cluster_count_log1p`; saved values are binned without "
                "recomputing support."
            ),
            "reference_fallback_and_support_clusters": (
                "Available from saved query_references. This is donor-cluster "
                "support count, not effective sample size."
            ),
            "geo_quality_proxy": (
                "Count of missing values across 15 saved numeric GEO slots; a "
                "missingness proxy, not coordinate/source accuracy."
            ),
            "area_bands": (
                "Per-fold fit-scope area_log quartiles from saved raw matrices."
            ),
            "train_price_bands": (
                "Per-fold T00 fit-target quartiles; query outcomes are assigned "
                "to those fold-specific bands for description."
            ),
            "selected_donor_similarity_or_neff": (
                "Unavailable in saved M0/T00 scope artifacts; no reference "
                "engine was rerun to create donor diagnostics."
            ),
            "rare_project_regime": (
                "Support bins use saved outer-fit project cluster count; small "
                "cells are descriptive."
            ),
        },
        "complexity_and_runtime": {
            "M0_estimator_fits": 5,
            "M0_preprocessor_fits": 5,
            "T00_refits": 0,
            "M0_serialized_replays_exact": True,
            "fit_seconds": None,
            "note": "No elapsed fit time reconstructed from artifacts.",
        },
        "uncertainty_and_limitations": [
            "Property-cluster bootstrap uses shared draws and preserves within-"
            "cluster multiplicity; it does not correct spatial dependence between "
            "different property clusters.",
            "Contrasts are descriptive train-OOF comparisons on frozen cohorts "
            "and folds, without business margins or causal interpretation.",
            "Subgroup bins are exploratory and use existing fit-scope "
            "covariates/labels; they are not tuned on M0 residuals.",
            "Do not estimate blend weights from outer OOF. Consider an inner-"
            "scope simple blend only if a stable, supported regime shows M0 "
            "materially reducing MR errors while preserving overall reliability.",
        ],
    }
    analysis_path = output_dir / "analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "analysis_path": analysis_path,
        "paired_path": paired_path,
        "analysis": analysis,
    }


if __name__ == "__main__":
    out = Path(
        "reports/avm/round2_extension/run_20261012/research_coordination_attempt_001/m0_mr_complementarity_attempt_002"
    )
    artifacts = analyze(out)
    print(
        json.dumps(
            {
                "analysis": str(artifacts["analysis_path"]),
                "paired_rows": str(artifacts["paired_path"]),
                "classification": artifacts["analysis"]["classification"],
            },
            ensure_ascii=False,
        )
    )
