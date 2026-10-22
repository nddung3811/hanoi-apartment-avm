"""Build a reproducible, train-only provisional champion residual audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.diagnostics.round2_champion_residual_audit import (
    error_concentration,
    finite_number,
    grouped_error_tables,
    project_novelty,
    quantile_band,
)
from avm.modeling.historical_t00 import historical_matrix_hash

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("reports/avm/autonomous_research_round2/run_20261012")
PLAN = BASE / "planning" / "t00_champion_residual_audit_v1"
DEFAULT_OUTPUT = PLAN / "attempt_001"
OOF = Path("reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl")
OOF_MANIFEST = Path("reports/avm/phase2_research_basis/run_20261011/oof/manifest.json")
FOLD_AUDIT = Path("reports/avm/phase2_research_basis/run_20261011/oof/fold_audit.json")
FOLD_STATES = Path(
    "reports/avm/phase2_research_basis/run_20261011/oof/fold_states.joblib"
)
HOUSE_CONTEXT = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/house_orientation/candidate_attempt_001/candidate_oof_predictions.jsonl"
)
DONOR_AUDIT = Path(
    "reports/avm/phase2_research_basis/run_20261011/2b_reference/oof_donor_reliability.jsonl"
)
IQR_AUDIT = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_C/c1_relative_donor_iqr/candidate_attempt_001/nested_donor_iqr_audit.jsonl"
)
BASELINE_CONTEXT = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/t00_residual_context/t00_residual_context.json"
)
BASELINE_CONTEXT_MANIFEST = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/t00_residual_context/manifest.json"
)
C1_MANIFEST = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_C/c1_relative_donor_iqr/candidate_attempt_001/manifest.json"
)
D1_SNAPSHOT = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_D/d1_log_absolute_error_objective/source_snapshot_v1/snapshot_manifest.json"
)

EXPECTED_SHA256 = {
    OOF: "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58",
    OOF_MANIFEST: "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e",
    FOLD_AUDIT: "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e",
    FOLD_STATES: "4c1ddd89d492aa2f31f831f800b73f9e8e1d27e3da0a159e58c5d2eb261091ee",
    HOUSE_CONTEXT: "21ae1349afea5bbe0b6cdb70ecbfb8ca3ad216a2a3f665608c2e0fecc39042d2",
    DONOR_AUDIT: "85afe3e09486da20e26fa6b2aed5f17accc1de7e5f64087bf4e1c6521297e1dd",
    IQR_AUDIT: "81bc723ed0abe92497a8366efbef55fc0c479bcaae6ca7b359aee559e6b62039",
    BASELINE_CONTEXT: (
        "724cbfed7388b780e886e2c7f831953e96692a0d92ede90fe2cdacf27420157d"
    ),
    BASELINE_CONTEXT_MANIFEST: (
        "9856cae2117accfad8fba8d22bc4d54c11bea373a7d30cab38991cd411a49816"
    ),
    C1_MANIFEST: "ca2d11d7912fdd8712418a3b12c7239fb354bf4e2c1a438db28686933c686303",
    D1_SNAPSHOT: "a126873898f9d933193b896ae9aa5e298b00cd9c2271f1e8b5b89af54b601f8b",
}

# Locked from the already completed A1 train-only context audit / baseline area audit.
PRICE_QUINTILE_EDGES_VND = [
    2_350_000_000.0,
    3_300_000_000.0,
    4_800_000_000.0,
    7_800_000_000.0,
]
AREA_QUARTILE_EDGES_M2 = [53.8, 67.2, 85.0]
LOG_RESIDUAL_EDGES = [-0.25, 0.0, 0.25]


def sha(path: Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads((ROOT / path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected_json_object:{path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _index(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    indexed = {str(row["observation_id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate_observation_id:{source}")
    return indexed


def _support_bin(value: Any, prefix: str) -> str:
    number = finite_number(value)
    if number is None or number < 0:
        return f"{prefix}_unknown"
    if number == 0:
        return f"{prefix}_0"
    if number == 1:
        return f"{prefix}_1"
    if number == 2:
        return f"{prefix}_2"
    if number <= 5:
        return f"{prefix}_3_to_5"
    if number <= 10:
        return f"{prefix}_6_to_10"
    return f"{prefix}_over_10"


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or value.strip().casefold() in {
            "unknown",
            "nan",
            "none",
        }
    number = finite_number(value)
    return number is None


def _log_residual_group(value: float) -> str:
    if value <= LOG_RESIDUAL_EDGES[0]:
        return "log_residual_le_-0.25"
    if value < LOG_RESIDUAL_EDGES[1]:
        return "log_residual_(-0.25,0)"
    if value < LOG_RESIDUAL_EDGES[2]:
        return "log_residual_[0,0.25)"
    return "log_residual_ge_0.25"


def _attach_ohe_novelty(
    baseline_rows: dict[str, dict[str, Any]],
    fold_states: dict[str, Any],
    fold_audit: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for fold in range(5):
        state = fold_states[str(fold)]
        contract = state["feature_contract"]
        bathroom_index = contract.logical_order.index("bathrooms")
        if contract.logical_order[bathroom_index] != "bathrooms":
            raise ValueError(f"t00_bathrooms_slot_contract_mismatch:{fold}")
        raw = np.asarray(state["query_raw_matrix"], dtype=object)
        expected_hash = fold_audit["folds"][fold]["query_raw_matrix_sha256"]
        if historical_matrix_hash(raw) != expected_hash:
            raise ValueError(f"t00_saved_query_raw_hash_mismatch:{fold}")
        names = tuple(contract.categorical_columns)
        transformer = (
            state["pipeline"]
            .named_steps["preprocess"]
            .named_transformers_["categorical"]
        )
        encoder = transformer.named_steps["one_hot"]
        if len(names) != len(encoder.categories_):
            raise ValueError(f"t00_ohe_category_width_mismatch:{fold}")
        category_sets = [
            {str(value) for value in values} for values in encoder.categories_
        ]
        start = (
            len(contract.numeric_columns) + 1
        )  # skip T00's district_missing passthrough slot
        ids = list(map(str, state["query_ids"]))
        for row_index, observation_id in enumerate(ids):
            base = baseline_rows.get(observation_id)
            if base is None or int(base["fold"]) != fold:
                raise ValueError(f"t00_ohe_query_identity_mismatch:{observation_id}")
            unseen = []
            for column_index, field in enumerate(names):
                value = str(raw[row_index, start + column_index])
                if value not in category_sets[column_index]:
                    unseen.append(field)
            result[observation_id] = {
                "bathrooms": finite_number(raw[row_index, bathroom_index]),
                "any_categorical_ohe_unseen": bool(unseen),
                "unseen_categorical_fields": unseen,
                "unseen_categorical_feature_count": len(unseen),
                "project_id_ohe_unseen": "project_id" in unseen,
            }
    if result.keys() != baseline_rows.keys():
        raise ValueError("t00_ohe_query_coverage_mismatch")
    return result


def _assemble_rows() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    hashes = {str(path).replace("\\", "/"): sha(path) for path in EXPECTED_SHA256}
    for path, expected in EXPECTED_SHA256.items():
        if hashes[str(path).replace("\\", "/")] != expected:
            raise ValueError(f"pinned_source_sha_mismatch:{path}")
    d1_snapshot = read_json(D1_SNAPSHOT)
    frozen_paths = {row["source_path"] for row in d1_snapshot["files"]}
    supplemental_paths = {
        "src/avm/diagnostics/round2_champion_residual_audit.py",
        "scripts/build_round2_t00_champion_residual_audit.py",
        "scripts/compare_round2_candidate_to_t00_residual_audit.py",
        "tests/test_round2_champion_residual_audit.py",
    }
    if frozen_paths.intersection(supplemental_paths):
        raise ValueError("residual_scaffold_unexpectedly_inside_d1_snapshot")
    baseline_summary = read_json(BASELINE_CONTEXT)
    baseline_manifest = read_json(BASELINE_CONTEXT_MANIFEST)
    if (
        baseline_manifest["output_sha256"]
        != hashes[str(BASELINE_CONTEXT).replace("\\", "/")]
    ):
        raise ValueError("sealed_baseline_context_manifest_mismatch")
    baseline_rows = _index(read_jsonl(OOF), "t00_oof")
    house_rows = _index(read_jsonl(HOUSE_CONTEXT), "house_context")
    donor_rows = _index(read_jsonl(DONOR_AUDIT), "donor_audit")
    nested_iqr_rows = read_jsonl(IQR_AUDIT)
    query_iqr_rows = [
        row for row in nested_iqr_rows if row.get("scope") == "outer_query"
    ]
    if len(nested_iqr_rows) != 20_360 or len(query_iqr_rows) != 4_072:
        raise ValueError("nested_iqr_scope_row_count_mismatch")
    if any(
        row.get("scope") != "outer_fit"
        for row in nested_iqr_rows
        if row not in query_iqr_rows
    ) and any(
        row.get("scope") not in {"outer_fit", "outer_query"} for row in nested_iqr_rows
    ):
        raise ValueError("nested_iqr_scope_value_invalid")
    iqr_rows = _index(query_iqr_rows, "nested_iqr_outer_query")
    if any(
        index.keys() != baseline_rows.keys()
        for index in (house_rows, donor_rows, iqr_rows)
    ):
        raise ValueError("champion_audit_join_ids_mismatch")
    if len(baseline_rows) != 4072:
        raise ValueError("champion_audit_train_oof_count_mismatch")

    states = joblib.load(ROOT / FOLD_STATES)
    ohe = _attach_ohe_novelty(baseline_rows, states, read_json(FOLD_AUDIT))
    iqr_values = [
        number
        for row in iqr_rows.values()
        if (number := finite_number(row.get("relative_donor_iqr"))) is not None
    ]
    if not iqr_values:
        raise ValueError("relative_donor_iqr_has_no_finite_values")
    iqr_edges = [
        float(value)
        for value in np.quantile(iqr_values, [0.25, 0.5, 0.75], method="linear")
    ]

    rows = []
    for oid, base in baseline_rows.items():
        context, donor, iqr = house_rows[oid], donor_rows[oid], iqr_rows[oid]
        for source_name, other in (("context", context), ("donor", donor)):
            for field in (
                "property_cluster_id",
                "fold",
                "target_vnd",
                "city",
                "district",
                "project_id",
                "area_m2",
                "bedrooms",
                "reference_ppsqm",
            ):
                if base.get(field) != other.get(field):
                    raise ValueError(
                        f"champion_audit_{source_name}_scope_mismatch:{field}:{oid}"
                    )
        if (
            context.get("query_cluster_excluded") is not True
            or int(context.get("donor_overlap_count", -1)) != 0
        ):
            raise ValueError(f"champion_audit_context_overlap:{oid}")
        if (
            donor.get("query_cluster_excluded") is not True
            or int(donor.get("donor_overlap_count", -1)) != 0
        ):
            raise ValueError(f"champion_audit_donor_overlap:{oid}")
        if (
            iqr.get("iqr_query_cluster_excluded") is not True
            or int(iqr.get("iqr_donor_overlap_count", -1)) != 0
        ):
            raise ValueError(f"champion_audit_iqr_overlap:{oid}")
        if int(iqr["outer_fold"]) != int(base["fold"]) or iqr.get(
            "property_cluster_id"
        ) != base.get("property_cluster_id"):
            raise ValueError(f"champion_audit_iqr_fold_or_cluster_mismatch:{oid}")
        target = float(base["target_vnd"])
        prediction = float(base["prediction_vnd"])
        if not all(
            math.isfinite(value) and value > 0 for value in (target, prediction)
        ):
            raise ValueError(f"champion_audit_invalid_price:{oid}")
        log_residual = math.log(prediction) - math.log(target)
        project_support_raw = context.get("project_cluster_count_log1p")
        project_support = (
            None
            if _missing(project_support_raw)
            else max(0, int(round(math.expm1(float(project_support_raw)))))
        )
        bedrooms = finite_number(context.get("bedrooms"))
        bedroom_state = (
            "missing_or_nonfinite"
            if bedrooms is None
            else "zero"
            if bedrooms == 0
            else "finite_ge_1"
            if bedrooms >= 1
            else "finite_between_0_and_1"
        )
        bathroom_value = ohe[oid]["bathrooms"]
        bathroom_state = (
            "missing_or_nonfinite"
            if bathroom_value is None
            else "zero"
            if bathroom_value == 0
            else "negative_or_invalid"
            if bathroom_value < 0
            else "finite_ge_1"
            if bathroom_value >= 1
            else "finite_between_0_and_1"
        )
        relative_iqr = finite_number(iqr.get("relative_donor_iqr"))
        novelty_row = {**context, "project_cluster_count": project_support}
        row = {
            **{
                key: base.get(key)
                for key in (
                    "observation_id",
                    "property_cluster_id",
                    "fold",
                    "target_vnd",
                    "prediction_vnd",
                    "R_vnd",
                    "city",
                    "district",
                    "project_id",
                )
            },
            "area_m2": context.get("area_m2"),
            "bedrooms": context.get("bedrooms"),
            "bedroom_state": bedroom_state,
            "bathrooms": bathroom_value,
            "bathroom_state": bathroom_state,
            "reference_ppsqm": context.get("reference_ppsqm"),
            "fallback_level": context.get("fallback_level"),
            "reference_support_cluster_count": context.get("support_cluster_count"),
            "allowed_donor_cluster_count": context.get("allowed_donor_cluster_count"),
            "project_outer_fit_cluster_count": project_support,
            "project_novelty": project_novelty(novelty_row),
            "relative_donor_iqr": relative_iqr,
            "iqr_donor_count": iqr.get("iqr_donor_count"),
            "iqr_selected_fallback_level": iqr.get("iqr_selected_fallback_level"),
            "iqr_reference_support_cluster_count": iqr.get(
                "iqr_reference_support_cluster_count"
            ),
            "signed_log_residual": log_residual,
            "signed_percentage_error_percent": 100.0 * (prediction - target) / target,
            "absolute_log_residual": abs(log_residual),
            "ape_fraction": abs(prediction - target) / target,
            "absolute_error_vnd": abs(prediction - target),
            "price_quintile": quantile_band(
                target, PRICE_QUINTILE_EDGES_VND, "train_price"
            ),
            "area_quartile": quantile_band(
                finite_number(context.get("area_m2")),
                AREA_QUARTILE_EDGES_M2,
                "train_area",
            ),
            "relative_iqr_quartile": quantile_band(
                relative_iqr, iqr_edges, "relative_iqr"
            ),
            "signed_log_residual_band": _log_residual_group(log_residual),
            "absolute_log_residual_gt_0_25": abs(log_residual) > 0.25,
            "absolute_log_residual_gt_0_50": abs(log_residual) > 0.50,
            "absolute_log_residual_gt_1": abs(log_residual) > 1.0,
            **ohe[oid],
        }
        for field in (
            "area_m2",
            "bedrooms",
            "bathrooms",
            "city",
            "district",
            "project_id",
            "reference_ppsqm",
        ):
            row[f"missingness_{field}"] = (
                "missing" if _missing(row.get(field)) else "present"
            )
        row["project_support_bin"] = _support_bin(
            project_support, "project_fit_clusters"
        )
        row["reference_support_bin"] = _support_bin(
            context.get("support_cluster_count"), "selected_reference_cell_clusters"
        )
        row["allowed_donor_support_bin"] = _support_bin(
            context.get("allowed_donor_cluster_count"), "eligible_donor_pool_clusters"
        )
        row["relative_iqr_fallback"] = str(
            iqr.get("iqr_selected_fallback_level") or "MISSING"
        )
        row["fallback_level"] = str(row["fallback_level"] or "MISSING")
        for field in ("city", "district", "project_id"):
            row[field] = "MISSING" if _missing(row.get(field)) else str(row[field])
        rows.append(row)

    # Reuse and cross-check the sealed audit; add only its missing context tables.
    overall = baseline_summary["overall"]
    from avm.diagnostics.phase3a_furniture_analysis import _metrics

    recomputed = _metrics(rows, "prediction_vnd")
    for key, value in overall.items():
        if key in recomputed and not math.isclose(
            float(value), float(recomputed[key]), rel_tol=1e-12, abs_tol=1e-9
        ):
            raise ValueError(f"sealed_baseline_metric_mismatch:{key}")
    return rows, baseline_summary, hashes


def build(output_dir: Path) -> dict[str, Any]:
    rows, baseline, input_hashes = _assemble_rows()
    grouping_fields = (
        "price_quintile",
        "area_quartile",
        "bedroom_state",
        "bathroom_state",
        "city",
        "district",
        "project_id",
        "missingness_area_m2",
        "missingness_bedrooms",
        "missingness_bathrooms",
        "missingness_city",
        "missingness_district",
        "missingness_project_id",
        "missingness_reference_ppsqm",
        "project_support_bin",
        "project_novelty",
        "any_categorical_ohe_unseen",
        "project_id_ohe_unseen",
        "unseen_categorical_feature_count",
        "fallback_level",
        "reference_support_bin",
        "allowed_donor_support_bin",
        "relative_iqr_quartile",
        "relative_iqr_fallback",
        "signed_log_residual_band",
        "absolute_log_residual_gt_0_25",
        "absolute_log_residual_gt_0_50",
        "absolute_log_residual_gt_1",
    )
    tables = grouped_error_tables(rows, group_fields=grouping_fields)
    concentration = error_concentration(rows, top_n=25)
    metrics = baseline["overall"]
    payload = {
        "schema_version": "avm.round2-provisional-champion-residual-audit.v1",
        "status": "PROVISIONAL_TRAIN_OOF_AUDIT_NOT_FINAL",
        "champion": "corrected_T00_pending_D1_reassessment",
        "scope": "4,072 frozen train Group-OOF rows only; no validation/test targets",
        "baseline_metrics_all_10_reused_from_sealed_audit": metrics,
        "metric_units": {
            "mape_fraction": "fraction",
            "mdape_fraction": "fraction",
            "mae_vnd": "VND",
            "rmse_vnd": "VND",
            "p90_ape_fraction": "fraction",
            "p95_ape_fraction": "fraction",
            "within_10_fraction": "fraction",
            "within_20_fraction": "fraction",
            "signed_percentage_bias": "percentage_points; helper emits percent scale",
            "r2": "dimensionless R2 units",
        },
        "fixed_cutpoints": {
            "train_price_quintiles_vnd": PRICE_QUINTILE_EDGES_VND,
            "area_quartiles_m2_reused": AREA_QUARTILE_EDGES_M2,
            "absolute_signed_log_residual_bands": LOG_RESIDUAL_EDGES,
            "relative_donor_iqr_quartile_edges": [
                float(value)
                for value in np.quantile(
                    [
                        float(row["relative_donor_iqr"])
                        for row in rows
                        if row["relative_donor_iqr"] is not None
                    ],
                    [0.25, 0.5, 0.75],
                    method="linear",
                )
            ],
            "tie_policy": "<= edge stays in lower-numbered band",
        },
        "residual_definitions": {
            "signed_log_residual": (
                "ln(prediction_vnd)-ln(target_vnd); positive means overprediction"
            ),
            "signed_percentage_error_percent": "100*(prediction-target)/target",
            "absolute_log_thresholds": [0.25, 0.5, 1.0],
        },
        "group_tables": tables,
        "error_concentration": concentration,
        "lineage": {
            "input_sha256": input_hashes,
            "rows": len(rows),
            "clusters": len({str(row["property_cluster_id"]) for row in rows}),
            "folds": sorted({int(row["fold"]) for row in rows}),
            "saved_encoder_novelty": (
                "raw query category compared with its outer-fold fitted encoder"
            ),
            "project_novelty": (
                "missing PID differs from known PID with zero outer-fit support"
            ),
            "relative_iqr": (
                "nested donor-IQR covariate; candidate predictions are not read"
            ),
            "bathrooms_source": {
                "path": FOLD_STATES.as_posix(),
                "sha256": hashes[str(FOLD_STATES).replace("\\", "/")],
                "raw_contract_logical_index_zero_based": 2,
                "field": "bathrooms",
                "fold_query_matrix_hashes_verified": True,
            },
            "bathrooms_source": {
                "path": FOLD_STATES.as_posix(),
                "sha256": hashes[str(FOLD_STATES).replace("\\", "/")],
                "raw_contract_logical_index_zero_based": 2,
                "field": "bathrooms",
                "fold_query_matrix_hashes_verified": True,
            },
            "reused_sealed_baseline_context_sha256": input_hashes[
                str(BASELINE_CONTEXT).replace("\\", "/")
            ],
        },
        "limitations": [
            "Descriptive train-OOF associations; not causal or a promotion decision.",
            "Price bins are retrospective target groups and are not model inputs.",
            "Groups under 30 property clusters are descriptive only.",
            (
                "Project, city, and district dependence can make row summaries look "
                "overly certain."
            ),
            (
                "Champion status remains provisional through D1; the floor-band "
                "question remains open."
            ),
        ],
    }
    config = {
        "schema_version": "avm.round2-provisional-champion-residual-audit-config.v1",
        "scope": "train-only Group-OOF; retrospective descriptive context",
        "input_sha256": input_hashes,
        "fixed_cutpoints": payload["fixed_cutpoints"],
        "residual_definitions": payload["residual_definitions"],
        "metric_units": payload["metric_units"],
        "group_dimensions": list(grouping_fields),
        "group_support_policy": "fewer than 30 property clusters is descriptive only",
        "error_contribution": (
            "sum absolute error and APE; aggregate contributions differ from mean APE"
        ),
        "top_error_sort": (
            "rows by absolute error then ID; clusters by aggregate error then ID"
        ),
        "project_novelty_policy": (
            "missing PID, known PID with zero support, and supported PID are separate"
        ),
        "categorical_novelty_policy": (
            "query categories compared with matching outer-fold fitted encoder"
        ),
        "relative_iqr_policy": (
            "nested outer-query values; quartile edges frozen in fixed_cutpoints"
        ),
        "validation_or_test_targets_opened": False,
        "model_fit_count": 0,
    }
    destination = ROOT / output_dir
    destination.mkdir(parents=True, exist_ok=False)
    rows_path = destination / "train_oof_context_rows.jsonl"
    with rows_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            )
    summary_path = destination / "audit_tables.json"
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    config_path = destination / "audit_config.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    script_path = Path(__file__).resolve()
    module_path = ROOT / "src/avm/diagnostics/round2_champion_residual_audit.py"
    comparison_script_path = (
        ROOT / "scripts/compare_round2_candidate_to_t00_residual_audit.py"
    )
    manifest = {
        "schema_version": "avm.round2-provisional-champion-residual-audit-manifest.v1",
        "status": "PROVISIONAL_TRAIN_OOF_AUDIT_COMPLETE",
        "script_path": script_path.relative_to(ROOT).as_posix(),
        "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        "module_path": module_path.relative_to(ROOT).as_posix(),
        "module_sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
        "candidate_comparison_tool_path": comparison_script_path.relative_to(
            ROOT
        ).as_posix(),
        "candidate_comparison_tool_sha256": hashlib.sha256(
            comparison_script_path.read_bytes()
        ).hexdigest(),
        "input_sha256": input_hashes,
        "output_sha256": {
            "train_oof_context_rows.jsonl": hashlib.sha256(
                rows_path.read_bytes()
            ).hexdigest(),
            "audit_tables.json": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "audit_config.json": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        },
        "model_fit_count": 0,
        "validation_or_test_targets_opened": False,
        "output_dir": output_dir.as_posix(),
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {"manifest_path": manifest_path.relative_to(ROOT).as_posix(), **manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
