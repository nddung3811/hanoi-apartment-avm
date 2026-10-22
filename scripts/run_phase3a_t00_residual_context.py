"""Build train-only residual context for the frozen corrected-T00 champion."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from avm.diagnostics.phase3a_error_context import (
    _missing,
    _project_outer_fit_status,
    _support_bin,
)
from avm.diagnostics.phase3a_furniture_analysis import _metrics, _quantile

ROOT = Path(__file__).resolve().parents[1]
OOF = Path("reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl")
MANIFEST = Path("reports/avm/phase2_research_basis/run_20261011/oof/manifest.json")
AUDIT = Path("reports/avm/phase2_research_basis/run_20261011/oof/fold_audit.json")
HOUSE_OOF = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/house_orientation/"
    "candidate_attempt_001/candidate_oof_predictions.jsonl"
)
DONOR = Path(
    "reports/avm/phase2_research_basis/run_20261011/2b_reference/"
    "oof_donor_reliability.jsonl"
)
EXPECTED = {
    OOF: "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58",
    MANIFEST: "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e",
    AUDIT: "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e",
    DONOR: "85afe3e09486da20e26fa6b2aed5f17accc1de7e5f64087bf4e1c6521297e1dd",
    HOUSE_OOF: "21ae1349afea5bbe0b6cdb70ecbfb8ca3ad216a2a3f665608c2e0fecc39042d2",
}


def sha256(path: Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _bin(value: float, cuts: list[float], prefix: str) -> str:
    for index, cut in enumerate(cuts, start=1):
        if value <= cut:
            return f"{prefix}_{index}"
    return f"{prefix}_{len(cuts) + 1}"


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("empty_group")
    result = _metrics(rows, "prediction_vnd")
    absolute_errors = [
        abs(float(row["prediction_vnd"]) - float(row["target_vnd"])) for row in rows
    ]
    signed_errors = [
        float(row["prediction_vnd"]) - float(row["target_vnd"]) for row in rows
    ]
    ape = [
        absolute / float(row["target_vnd"])
        for absolute, row in zip(absolute_errors, rows, strict=True)
    ]
    global_absolute = sum(
        abs(float(row["prediction_vnd"]) - float(row["target_vnd"])) for row in ALL_ROWS
    )
    global_ape = sum(
        abs(float(row["prediction_vnd"]) - float(row["target_vnd"]))
        / float(row["target_vnd"])
        for row in ALL_ROWS
    )
    return {
        **result,
        "mean_signed_error_vnd": sum(signed_errors) / len(signed_errors),
        "signed_percentage_bias": 100.0
        * sum(
            error / float(row["target_vnd"])
            for error, row in zip(signed_errors, rows, strict=True)
        )
        / len(rows),
        "ape_p90_fraction": _quantile(ape, 0.9),
        "ape_p95_fraction": _quantile(ape, 0.95),
        "absolute_error_contribution_share": sum(absolute_errors) / global_absolute,
        "ape_contribution_share": sum(ape) / global_ape,
        "small_group_caution": len({str(row["property_cluster_id"]) for row in rows})
        < 30,
    }


ALL_ROWS: list[dict[str, Any]] = []


def main() -> None:
    input_hashes = {str(path): sha256(path) for path in EXPECTED}
    if any(input_hashes[str(path)] != expected for path, expected in EXPECTED.items()):
        raise ValueError("pinned_residual_input_hash_mismatch")
    base_rows = load_jsonl(OOF)
    context_rows = load_jsonl(HOUSE_OOF)
    donor_rows = load_jsonl(DONOR)
    if len(base_rows) != 4072 or len(context_rows) != 4072 or len(donor_rows) != 4072:
        raise ValueError("residual_input_count_mismatch")
    context_by_id = {str(row["observation_id"]): row for row in context_rows}
    donor_by_id = {str(row["observation_id"]): row for row in donor_rows}
    if len(context_by_id) != len(context_rows) or len(donor_by_id) != len(donor_rows):
        raise ValueError("residual_duplicate_id")
    rows: list[dict[str, Any]] = []
    for base in base_rows:
        observation_id = str(base["observation_id"])
        context = context_by_id.get(observation_id)
        donor = donor_by_id.get(observation_id)
        if context is None or donor is None:
            raise ValueError("residual_id_join_incomplete")
        for other in (context, donor):
            for key in (
                "property_cluster_id",
                "fold",
                "target_vnd",
                "city",
                "district",
                "project_id",
                "area_m2",
                "reference_ppsqm",
            ):
                if base.get(key) != other.get(key):
                    raise ValueError(
                        f"residual_context_mismatch:{key}:{observation_id}"
                    )
        if context.get("query_cluster_excluded") is not True:
            raise ValueError("residual_query_cluster_exclusion_unproven")
        if int(context.get("donor_overlap_count", -1)) != 0:
            raise ValueError("residual_donor_overlap")
        if int(donor.get("donor_overlap_count", -1)) != 0:
            raise ValueError("donor_audit_overlap")
        row = dict(base)
        for key in (
            "project_cluster_count_log1p",
            "fallback_level",
            "reference_support_cluster_count",
        ):
            if key in context:
                row[key] = context[key]
        row["reference_support_cluster_count"] = base.get("support_cluster_count")
        row["donor_ppsqm_iqr"] = donor.get("donor_ppsqm_iqr")
        row["donor_ppsqm_mad"] = donor.get("donor_ppsqm_mad")
        row["donor_same_project_share"] = donor.get("donor_same_project_share")
        row["donor_geodistance_coverage"] = donor.get("donor_geodistance_coverage")
        rows.append(row)
    global ALL_ROWS
    ALL_ROWS = rows

    target = [float(row["target_vnd"]) for row in rows]
    area = [float(row["area_m2"]) for row in rows if _positive(row.get("area_m2"))]
    log_target = [math.log(value) for value in target]
    target_cuts = [_quantile(target, q) for q in (0.25, 0.5, 0.75)]
    area_cuts = [_quantile(area, q) for q in (0.25, 0.5, 0.75)]

    grouping: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        oid = str(row["observation_id"])
        for field in ("city", "district", "project_id", "fallback_level"):
            grouping[field][oid] = (
                "MISSING" if _missing(row.get(field)) else str(row[field])
            )
        project_status = _project_outer_fit_status(row)
        grouping["project_outer_fit_status"][oid] = project_status
        project_count_raw = row.get("project_cluster_count_log1p")
        project_count = (
            None
            if project_count_raw is None
            else max(0, int(round(math.expm1(float(project_count_raw)))))
        )
        grouping["project_support_from_outer_fit"][oid] = _support_bin(
            project_count, prefix="project_fit_clusters"
        )
        grouping["reference_selected_cell_support"][oid] = _support_bin(
            None
            if row.get("support_cluster_count") is None
            else int(row["support_cluster_count"]),
            prefix="selected_reference_cell_clusters",
        )
        grouping["allowed_donor_pool_support"][oid] = _support_bin(
            None
            if row.get("allowed_donor_cluster_count") is None
            else int(row["allowed_donor_cluster_count"]),
            prefix="eligible_donor_pool_clusters",
        )
        for field in (
            "city",
            "district",
            "project_id",
            "area_m2",
            "bedrooms",
            "reference_ppsqm",
        ):
            grouping[f"missingness:{field}"][oid] = (
                "missing" if _missing(row.get(field)) else "present"
            )
        grouping["target_price_quantile_band"][oid] = _bin(
            float(row["target_vnd"]), target_cuts, "train_target_q"
        )
        grouping["area_quantile_band"][oid] = (
            _bin(float(row["area_m2"]), area_cuts, "train_area_q")
            if _positive(row.get("area_m2"))
            else "area_missing_or_nonpositive"
        )

    grouped: dict[str, dict[str, Any]] = {}
    rows_by_id = {str(row["observation_id"]): row for row in rows}
    for dimension, labels in grouping.items():
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for oid, label in labels.items():
            by_label[label].append(rows_by_id[oid])
        grouped[dimension] = {
            label: _summary(group) for label, group in sorted(by_label.items())
        }

    prediction_errors = [
        float(row["prediction_vnd"]) - float(row["target_vnd"]) for row in rows
    ]
    ape = [
        abs(error) / target_value
        for error, target_value in zip(prediction_errors, target, strict=True)
    ]
    reference_ape = [
        abs(float(row["R_vnd"]) - float(row["target_vnd"])) / float(row["target_vnd"])
        for row in rows
    ]
    metrics = _metrics(rows, "prediction_vnd")
    payload = {
        "schema_version": "avm.phase3a-t00-train-oof-residual-context.v1",
        "scope": (
            "corrected T00 train-only 4,072 fixed Group-OOF rows; "
            "no validation/test labels"
        ),
        "lineage": {
            "input_sha256": input_hashes,
            "n_rows": len(rows),
            "n_property_clusters": len(
                {str(row["property_cluster_id"]) for row in rows}
            ),
            "folds": sorted({str(row["fold"]) for row in rows}),
            "identity_join": (
                "Phase2B control OOF + same-ID house candidate context + "
                "Phase2B donor audit; predictions/targets come only from "
                "Phase2B control OOF"
            ),
        },
        "overall": metrics,
        "target_shape_train_only": {
            "target_vnd_quantiles": {
                f"q{int(q * 100):02d}": _quantile(target, q)
                for q in (0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
            },
            "log_target_quantiles": {
                f"q{int(q * 100):02d}": _quantile(log_target, q)
                for q in (0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
            },
            "target_mean_vnd": sum(target) / len(target),
            "target_median_vnd": _quantile(target, 0.5),
            "target_skew_proxy_mean_over_median": (sum(target) / len(target))
            / _quantile(target, 0.5),
            "area_quantile_cutpoints_m2": area_cuts,
            "price_quantile_cutpoints_vnd": target_cuts,
        },
        "tail": {
            "ape_quantiles": {
                f"q{int(q * 100):02d}": _quantile(ape, q)
                for q in (0.5, 0.9, 0.95, 0.99, 1)
            },
            "signed_error_quantiles_vnd": {
                f"q{int(q * 100):02d}": _quantile(prediction_errors, q)
                for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
            },
            "signed_bias_percent": metrics["signed_percentage_bias"],
            "reference_baseline_mape_fraction": sum(reference_ape) / len(reference_ape),
            "tail_rows_at_or_above_p95": sum(
                value >= _quantile(ape, 0.95) for value in ape
            ),
            "tail_property_clusters": len(
                {
                    str(row["property_cluster_id"])
                    for row, value in zip(rows, ape, strict=True)
                    if value >= _quantile(ape, 0.95)
                }
            ),
        },
        "groupings": grouped,
        "distinct_support_definitions": {
            "project_support_from_outer_fit": (
                "T00 project_cluster_count_log1p decoded to project cluster "
                "count in this row's outer fit"
            ),
            "reference_selected_cell_support": (
                "selected reference cell's support_cluster_count"
            ),
            "allowed_donor_pool_support": "number of distinct eligible donor clusters",
            "not_interchangeable": True,
        },
        "interpretation_limits": [
            (
                "Descriptive train OOF associations do not establish causal "
                "effects or source/listing correctness."
            ),
            (
                "Price and area quantile bands are retrospective bins from "
                "this train cohort, not deploy-time policy thresholds."
            ),
            (
                "Project, district and city dependence can make cluster-"
                "bootstrap uncertainty too narrow; no new intervals are reported."
            ),
            (
                "Novelty refers only to outer-fit project support, not global "
                "project novelty or unseen city coverage."
            ),
        ],
    }
    output_dir = ROOT / Path(
        "reports/avm/phase3a_field_recovery/run_20261012/t00_residual_context"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "t00_residual_context.json"
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "avm.phase3a-t00-residual-context-manifest.v1",
        "input_sha256": input_hashes,
        "output_path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "output_sha256": out_sha,
        "target_policy": (
            "predictions/labels read only from pinned Phase2B train OOF; "
            "no validation/test target source opened"
        ),
        "model_fit_count": 0,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_sha256": out_sha,
                "overall": metrics,
                "groups": {key: len(value) for key, value in grouped.items()},
            },
            ensure_ascii=True,
        )
    )


def _positive(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number > 0


if __name__ == "__main__":
    main()
