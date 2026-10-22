"""Compact post-baseline EDA for the frozen Data v2 development cohort only."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_003"
BASELINE = RUN / "baseline_attempt_001/candidate_attempt_001"
OLD_OOF = Path(
    "reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl"
)
OUTPUT = BASELINE / "data_v2_delta_eda_v2.json"
SCRIPT = Path("scripts/analyze_data_v2_delta_eda.py")
EXPECTED_OLD_OOF_SHA256 = (
    "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ("p01", "p50", "p95", "p99", "max")}
    array = np.asarray(values, dtype=float)
    return {
        "p01": float(np.quantile(array, 0.01, method="linear")),
        "p50": float(np.quantile(array, 0.50, method="linear")),
        "p95": float(np.quantile(array, 0.95, method="linear")),
        "p99": float(np.quantile(array, 0.99, method="linear")),
        "max": float(np.max(array)),
    }


def _metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    if not rows:
        return {"n": 0}
    target = np.asarray([float(row["target_vnd"]) for row in rows], dtype=float)
    prediction = np.asarray([float(row["prediction_vnd"]) for row in rows], dtype=float)
    if (
        not np.isfinite(target).all()
        or not np.isfinite(prediction).all()
        or (target <= 0).any()
    ):
        raise ValueError(
            "delta_eda_requires_finite_positive_train_targets_and_predictions"
        )
    error = prediction - target
    ape = np.abs(error) / target
    return {
        "n": len(rows),
        "mape_pct": 100.0 * float(np.mean(ape)),
        "mdape_pct": 100.0 * float(np.median(ape)),
        "mae_vnd": float(np.mean(np.abs(error))),
        "p95_ape_pct": 100.0 * float(np.quantile(ape, 0.95, method="linear")),
        "within_20_pct": 100.0 * float(np.mean(ape <= 0.20)),
        "signed_percentage_bias_pct": 100.0 * float(np.mean(error / target)),
    }


def _describe_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    areas = [float(row["area_m2"]) for row in rows if row.get("area_m2") is not None]
    prices = [float(row["asking_price_vnd"]) for row in rows]
    ppsqm = [
        price / float(row["area_m2"]) for price, row in zip(prices, rows, strict=True)
    ]
    city_counts = Counter(str(row.get("city") or "UNKNOWN") for row in rows)
    return {
        "n": len(rows),
        "property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "source_listings": len({str(row["source_listing_id"]) for row in rows}),
        "project_id_present": sum(
            row.get("project_id") not in (None, "", "UNKNOWN") for row in rows
        ),
        "city_top_8": dict(city_counts.most_common(8)),
        "missingness": {
            field: sum(row.get(field) in (None, "", "UNKNOWN") for row in rows)
            for field in ("bedrooms", "bathrooms", "district", "project_id")
        },
        "area_m2_quantiles": _quantiles(areas),
        "asking_price_vnd_quantiles": _quantiles(prices),
        "asking_price_per_recorded_area_quantiles": _quantiles(ppsqm),
    }


def build_report(root: Path | None = None) -> dict[str, Any]:
    root = (root or Path.cwd()).resolve()
    cohort = root / COHORT
    baseline = root / BASELINE
    old_oof = root / OLD_OOF
    old_oof_sha = _sha256(old_oof)
    if old_oof_sha != EXPECTED_OLD_OOF_SHA256:
        raise ValueError("historical_oof_pin_mismatch")
    scored = _jsonl(baseline / "scored_oof_train_only.jsonl")
    dev = _jsonl(cohort / "development_rows.jsonl")
    ledger = _jsonl(cohort / "cohort_decision_ledger.jsonl")
    old_predictions = _jsonl(old_oof)
    old_ids = {str(row["observation_id"]) for row in old_predictions}
    scored_by_id = {str(row["observation_id"]): row for row in scored}
    dev_by_id = {str(row["observation_id"]): row for row in dev}
    if len(scored_by_id) != len(scored) or set(scored_by_id) != set(dev_by_id):
        raise ValueError("baseline_oof_development_id_mismatch")
    if len(old_ids) != 4072 or not old_ids.issubset(scored_by_id):
        raise ValueError("historical_train_overlap_id_mismatch")
    accepted = {
        str(row["observation_id"]): row
        for row in ledger
        if row.get("decision") == "accepted"
    }
    if set(accepted) != set(dev_by_id):
        raise ValueError("accepted_ledger_development_id_mismatch")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for identifier, row in dev_by_id.items():
        decision = accepted[identifier]
        key = str(decision["modeling_group"])
        groups[key].append(row)
        groups[
            f"{key}:{'old_train_overlap' if identifier in old_ids else 'newly_added'}"
        ].append(row)
        groups["old_train_overlap" if identifier in old_ids else "newly_added"].append(
            row
        )

    error_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for identifier, row in scored_by_id.items():
        decision = accepted[identifier]
        old_new = "old_train_overlap" if identifier in old_ids else "newly_added"
        error_groups["full"].append(row)
        error_groups[str(decision["modeling_group"])].append(row)
        error_groups[old_new].append(row)
        error_groups[f"{decision['modeling_group']}:{old_new}"].append(row)

    references: list[dict[str, Any]] = []
    for fold in range(5):
        state = joblib.load(baseline / f"fold_{fold}_scope_state.joblib")
        references.extend(state["query_references"])
    if len(references) != len(dev):
        raise ValueError("baseline_query_reference_id_count_mismatch")
    support_by_level: dict[str, list[int]] = defaultdict(list)
    for reference in references:
        support_by_level[str(reference["fallback_level"])].append(
            int(reference["support_cluster_count"])
        )

    source_counts = Counter(
        str(row.get("geo_coordinate_source") or "missing") for row in dev
    )
    report = {
        "schema_version": "avm.data-v2.post-baseline-delta-eda.v1",
        "status": "DEVELOPMENT_OOF_DIAGNOSTIC_ONLY_NO_MEMBERSHIP_OR_MODEL_CHANGE",
        "cohort_manifest_sha256": _sha256(cohort / "cohort_manifest.json"),
        "development_rows_sha256": _sha256(cohort / "development_rows.jsonl"),
        "fold_assignments_sha256": _sha256(cohort / "fold_assignments.jsonl"),
        "fit_manifest_sha256": _sha256(baseline / "fit_manifest.json"),
        "oof_predictions_sha256": _sha256(baseline / "oof_predictions.jsonl"),
        "scored_oof_sha256": _sha256(baseline / "scored_oof_train_only.jsonl"),
        "analysis_script_path": str(SCRIPT),
        "analysis_script_sha256": _sha256(root / SCRIPT),
        "historical_t00_train_oof_sha256": old_oof_sha,
        "scope": {
            "rows": len(dev),
            "old_train_exact_id_overlap": len(old_ids),
            "newly_added_rows": len(dev) - len(old_ids),
            "validation_test_targets_or_raw_text_accessed": False,
            "use_restriction": (
                "Descriptive diagnosis; not a data filter or candidate promotion rule."
            ),
        },
        "oof_metrics_by_membership_and_quality_group": {
            key: _metrics(value) for key, value in sorted(error_groups.items())
        },
        "covariate_and_target_summaries_by_membership_and_quality_group": {
            key: _describe_rows(value) for key, value in sorted(groups.items())
        },
        "geo_coordinate_source_counts": dict(sorted(source_counts.items())),
        "reference_fallback_and_support": {
            level: {
                "n": len(values),
                "support_cluster_count_quantiles": _quantiles(
                    [float(x) for x in values]
                ),
            }
            for level, values in sorted(support_by_level.items())
        },
        "interpretation_guard": (
            "New-cohort, old-overlap and new-row scores have different "
            "fit-pool/composition scopes. They are not an apples-to-apples "
            "model improvement comparison. Large residuals do not "
            "prove a source error and must not change row membership."
        ),
    }
    return report


def main() -> None:
    root = Path.cwd()
    report = build_report(root)
    output = root / OUTPUT
    if output.exists():
        raise FileExistsError("delta_eda_output_already_exists")
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {"path": str(OUTPUT), "sha256": _sha256(output), "scope": report["scope"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
