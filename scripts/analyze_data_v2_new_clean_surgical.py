"""Surgical OOF diagnostic for Data v2's new-clean error concentration."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_003"
BASELINE = RUN / "baseline_attempt_001/candidate_attempt_001"
OUTPUT = RUN / "baseline_attempt_001/surgical_diagnostic_attempt_001"
OLD_OOF = Path(
    "reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl"
)
SCRIPT = Path("scripts/analyze_data_v2_new_clean_surgical.py")
GEO_FIELDS = (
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
)
EXPECTED = {
    "cohort_manifest.json": (
        "5ade98877b4e98d673c338771e159a2a5cb6f6fa62a71d936ce15c26d2754086"
    ),
    "development_rows.jsonl": (
        "14fe3fa2aa9eafc1d209819e51943865d72033a0a73a24db437ccb464cc51c2d"
    ),
    "fold_assignments.jsonl": (
        "f94a4c3ae7bce86ad261a602a95627d1a25fc3cb21e89870da820f2208a9eb16"
    ),
    "cohort_decision_ledger.jsonl": (
        "f8ffa6f1f26d859dbb48cc0ba7ac8e63bcd6358958a659e674464aff3ca3e2d1"
    ),
    "fit_manifest.json": (
        "7e5b30898ce0bc64844f17cac847ce08825fa9a6e7de496088fc2b60d432d2a4"
    ),
    "oof_predictions.jsonl": (
        "baec93aa5afa2522622490e4ee36e80173d7e6daf7f1786a651715db0a87930f"
    ),
    "scored_oof_train_only.jsonl": (
        "03cd7cf01b6836630be53422cc67e3b2595d8448fc110785829dda475edd4cae"
    ),
    "postfit_review_v2.json": (
        "87fb160a7041ff584ef947bbaf8c0c261242dea7fcd36a55e986f40b398ee9f1"
    ),
    "historical_train_oof.jsonl": (
        "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58"
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in {"", "unknown", "none"}
    if isinstance(value, bool):
        return True
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return bool(value)


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ("p01", "p10", "p50", "p90", "p95", "p99", "max")}
    array = np.asarray(values, dtype=float)
    return {
        key: float(np.quantile(array, q, method="linear"))
        for key, q in (
            ("p01", 0.01),
            ("p10", 0.10),
            ("p50", 0.50),
            ("p90", 0.90),
            ("p95", 0.95),
            ("p99", 0.99),
        )
    } | {"max": float(np.max(array))}


def _error_metrics(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    target = np.asarray([float(row["target_vnd"]) for row in rows], dtype=float)
    predicted = np.asarray([float(row[prediction_key]) for row in rows], dtype=float)
    if (
        not np.isfinite(target).all()
        or not np.isfinite(predicted).all()
        or (target <= 0).any()
    ):
        raise ValueError("invalid_train_oof_target_or_prediction")
    ape = np.abs(predicted - target) / target
    return {
        "n": len(rows),
        "mape_pct": 100.0 * float(np.mean(ape)),
        "mdape_pct": 100.0 * float(np.median(ape)),
        "p90_ape_pct": 100.0 * float(np.quantile(ape, 0.90, method="linear")),
        "p95_ape_pct": 100.0 * float(np.quantile(ape, 0.95, method="linear")),
        "ape_gt_50_count": int(np.count_nonzero(ape > 0.50)),
        "ape_gt_50_pct": 100.0 * float(np.mean(ape > 0.50)),
        "ape_gt_100_count": int(np.count_nonzero(ape > 1.00)),
        "ape_gt_100_pct": 100.0 * float(np.mean(ape > 1.00)),
    }


def _support_bin(value: Any) -> str:
    if value is None or not math.isfinite(float(value)):
        return "unavailable"
    count = max(0, int(round(math.expm1(float(value)))))
    if count == 0:
        return "0"
    if count <= 2:
        return "1-2"
    if count <= 5:
        return "3-5"
    return "6+"


def _top_counts(values: list[str], limit: int = 8) -> dict[str, Any]:
    counts = Counter(values)
    total = len(values)
    return {
        "unique_count": len(counts),
        "top": [
            {"value": value, "n": count, "pct": 100.0 * count / total}
            for value, count in counts.most_common(limit)
        ]
        if total
        else [],
    }


def _group_report(
    *,
    group: str,
    source_rows: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
    feature_values: dict[str, dict[str, Any]],
    reference_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(source_rows)
    ids = [str(row["observation_id"]) for row in source_rows]
    score_by_id = {str(row["observation_id"]): row for row in scored_rows}
    reference_by_id = {str(row["observation_id"]): row for row in reference_rows}
    if set(ids) != set(score_by_id) or set(ids) != set(reference_by_id):
        raise ValueError(f"diagnostic_group_id_join_mismatch:{group}")
    joined = []
    for row in source_rows:
        identifier = str(row["observation_id"])
        ref = reference_by_id[identifier]
        joined.append(
            {
                "target_vnd": float(score_by_id[identifier]["target_vnd"]),
                "t00_prediction_vnd": float(score_by_id[identifier]["prediction_vnd"]),
                "reference_prediction_vnd": ref.get("baseline_total_price_vnd"),
            }
        )

    categorical = {
        "city": [str(row.get("city") or "UNKNOWN") for row in source_rows],
        "source": [str(row.get("source") or "UNKNOWN") for row in source_rows],
        "project": [str(row.get("project_id") or "UNKNOWN") for row in source_rows],
    }
    project_groups = Counter(categorical["project"])
    project_groups.pop("UNKNOWN", None)
    top_project_share = max(project_groups.values(), default=0) / n if n else None
    feature_names = list(feature_values)
    feature_coverage = {
        name: {
            "available_n": sum(
                _present(feature_values[name][identifier]) for identifier in ids
            ),
            "missing_n": sum(
                not _present(feature_values[name][identifier]) for identifier in ids
            ),
            "available_pct": 100.0
            * sum(_present(feature_values[name][identifier]) for identifier in ids)
            / n
            if n
            else None,
        }
        for name in feature_names
    }
    geo_available = [
        sum(_present(feature_values[field][identifier]) for field in GEO_FIELDS)
        for identifier in ids
    ]
    reference_fallback = Counter(
        str(reference_by_id[identifier].get("fallback_level") or "missing")
        for identifier in ids
    )
    reference_support = [
        int(reference_by_id[identifier].get("support_cluster_count") or 0)
        for identifier in ids
    ]
    project_support = Counter(
        _support_bin(feature_values["project_cluster_count_log1p"][identifier])
        for identifier in ids
    )
    areas = [
        float(row["area_m2"]) for row in source_rows if _present(row.get("area_m2"))
    ]
    targets = [
        float(row["asking_price_vnd"])
        for row in source_rows
        if _present(row.get("asking_price_vnd"))
    ]
    ppsqm = [
        float(row["asking_price_vnd"]) / float(row["area_m2"])
        for row in source_rows
        if _present(row.get("asking_price_vnd")) and _present(row.get("area_m2"))
    ]
    return {
        "n": n,
        "property_clusters": len(
            {str(row["property_cluster_id"]) for row in source_rows}
        ),
        "reference_only": _error_metrics(joined, "reference_prediction_vnd"),
        "t00_oof": _error_metrics(joined, "t00_prediction_vnd"),
        "reference": {
            "fallback_n": dict(sorted(reference_fallback.items())),
            "fallback_pct": {
                key: 100.0 * value / n
                for key, value in sorted(reference_fallback.items())
            },
            "support_cluster_count_quantiles": _quantiles(
                [float(value) for value in reference_support]
            ),
            "same_project_reference_n": reference_fallback.get("project", 0),
            "same_project_reference_pct": 100.0
            * reference_fallback.get("project", 0)
            / n,
        },
        "feature_coverage": {
            "fields": feature_coverage,
            "geo_fields_n": len(GEO_FIELDS),
            "geo_available_field_count_quantiles": _quantiles(
                [float(value) for value in geo_available]
            ),
            "geo_any_available_n": sum(value > 0 for value in geo_available),
            "geo_all_missing_n": sum(value == 0 for value in geo_available),
            "project_support_bin_n": dict(sorted(project_support.items())),
        },
        "composition": {
            "city": _top_counts(categorical["city"]),
            "source": _top_counts(categorical["source"]),
            "project": {
                "rows_with_project_id": n
                - sum(value == "UNKNOWN" for value in categorical["project"]),
                "unique_projects_with_id": len(project_groups),
                "largest_project_row_share_pct": 100.0 * top_project_share
                if top_project_share is not None
                else None,
                "top_project_row_counts": sorted(project_groups.values(), reverse=True)[
                    :8
                ],
            },
            "asking_price_vnd_quantiles": _quantiles(targets),
            "area_m2_quantiles": _quantiles(areas),
            "asking_price_per_recorded_area_quantiles": _quantiles(ppsqm),
        },
    }


def build_report(root: Path | None = None) -> dict[str, Any]:
    root = (root or Path.cwd()).resolve()
    cohort, baseline = root / COHORT, root / BASELINE
    postfit = baseline / "postfit_review_v2.json"
    files = {
        "cohort_manifest.json": cohort / "cohort_manifest.json",
        "development_rows.jsonl": cohort / "development_rows.jsonl",
        "fold_assignments.jsonl": cohort / "fold_assignments.jsonl",
        "cohort_decision_ledger.jsonl": cohort / "cohort_decision_ledger.jsonl",
        "fit_manifest.json": baseline / "fit_manifest.json",
        "oof_predictions.jsonl": baseline / "oof_predictions.jsonl",
        "scored_oof_train_only.jsonl": baseline / "scored_oof_train_only.jsonl",
        "postfit_review_v2.json": postfit,
        "historical_train_oof.jsonl": root / OLD_OOF,
    }
    hashes = {key: _sha256(path) for key, path in files.items()}
    if hashes != EXPECTED:
        raise ValueError("surgical_diagnostic_source_pin_mismatch")
    review = json.loads(postfit.read_text(encoding="utf-8"))
    if review.get("status") != "INDEPENDENT_POSTFIT_REPLAY_PASS":
        raise ValueError("baseline_postfit_review_not_pass")

    dev = _read_jsonl(files["development_rows.jsonl"])
    ledger = _read_jsonl(files["cohort_decision_ledger.jsonl"])
    scored = _read_jsonl(files["scored_oof_train_only.jsonl"])
    old_ids = {
        str(row["observation_id"])
        for row in _read_jsonl(files["historical_train_oof.jsonl"])
    }
    dev_by_id = {str(row["observation_id"]): row for row in dev}
    score_by_id = {str(row["observation_id"]): row for row in scored}
    if (
        len(dev_by_id) != 8075
        or set(dev_by_id) != set(score_by_id)
        or len(old_ids) != 4072
    ):
        raise ValueError("surgical_diagnostic_cohort_or_oof_id_mismatch")
    accepted = {
        str(row["observation_id"]): row
        for row in ledger
        if row.get("decision") == "accepted"
    }
    if set(accepted) != set(dev_by_id):
        raise ValueError("surgical_diagnostic_ledger_id_mismatch")

    references: dict[str, dict[str, Any]] = {}
    feature_values: dict[str, dict[str, Any]] = {}
    raw_names: tuple[str, ...] | None = None
    folds_loaded = 0
    for fold_id in range(5):
        state = joblib.load(baseline / f"fold_{fold_id}_scope_state.joblib")
        names = tuple(str(name) for name in state["raw_feature_names"])
        if raw_names is None:
            raw_names = names
            if len(names) != 34:
                raise ValueError("t00_raw_feature_width_not_34")
            feature_values = {name: {} for name in names}
        elif names != raw_names:
            raise ValueError("t00_raw_feature_names_changed_by_fold")
        ids = [str(value) for value in state["query_observation_ids"]]
        matrix = np.asarray(state["query_raw_matrix"], dtype=object)
        refs = state["query_references"]
        if matrix.shape != (len(ids), 34) or len(refs) != len(ids):
            raise ValueError(f"saved_query_scope_shape_mismatch:{fold_id}")
        for position, identifier in enumerate(ids):
            if identifier in references:
                raise ValueError("duplicate_saved_query_reference")
            reference = refs[position]
            if str(reference["observation_id"]) != identifier:
                raise ValueError("saved_reference_order_mismatch")
            references[identifier] = reference
            for col, name in enumerate(names):
                feature_values[name][identifier] = matrix[position, col]
        folds_loaded += 1
    if set(references) != set(dev_by_id) or folds_loaded != 5:
        raise ValueError("saved_reference_id_coverage_mismatch")
    if not set(GEO_FIELDS).issubset(feature_values):
        raise ValueError("expected_geo_fields_not_in_t00_matrix")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for identifier, row in dev_by_id.items():
        if identifier in old_ids:
            groups["old_overlap_4072"].append(row)
        elif accepted[identifier].get("modeling_group") == "clean":
            groups["new_clean_1031"].append(row)
        elif accepted[identifier].get("modeling_group") == "proxy":
            groups["new_proxy"].append(row)
        else:
            raise ValueError(f"unexpected_new_modeling_group:{identifier}")
    expected_counts = {
        "old_overlap_4072": 4072,
        "new_clean_1031": 1031,
        "new_proxy": 2972,
    }
    if {key: len(value) for key, value in groups.items()} != expected_counts:
        raise ValueError("surgical_diagnostic_group_count_mismatch")

    reports = {}
    for key, rows in sorted(groups.items()):
        identifiers = {str(row["observation_id"]) for row in rows}
        reports[key] = _group_report(
            group=key,
            source_rows=rows,
            scored_rows=[score_by_id[item] for item in identifiers],
            feature_values=feature_values,
            reference_rows=[references[item] for item in identifiers],
        )
    return {
        "schema_version": "avm.data-v2.new-clean-surgical-diagnostic.v1",
        "status": "OOF_DIAGNOSTIC_NO_COHORT_OR_MODEL_CHANGE",
        "inputs": {
            key: {"path": str(path), "sha256": hashes[key]}
            for key, path in files.items()
        },
        "groups": {
            key: {"n": value["n"], "property_clusters": value["property_clusters"]}
            for key, value in reports.items()
        },
        "results": reports,
        "scope": {
            "development_rows_only": True,
            "validation_or_test_targets_opened": False,
            "raw_source_or_html_content_used": False,
            "model_residual_used_to_change_membership": False,
            "cohort_or_fold_changed": False,
            "baseline_changed": False,
        },
        "decision": {
            "pipeline_blocker": False,
            "interpretation": (
                "Diagnostic distinguishes reference/feature coverage from "
                "new-population error concentration; subgroup errors do not "
                "justify row removal or source relabeling."
            ),
            "next": (
                "Keep frozen Data v2 baseline as control and proceed to "
                "adaptive comparable preflight."
            ),
        },
        "script_sha256": _sha256(root / SCRIPT),
    }


def main() -> None:
    root = Path.cwd()
    output_dir = root / OUTPUT
    output_dir.mkdir(parents=True, exist_ok=False)
    report = build_report(root)
    path = output_dir / "new_clean_surgical_diagnostic_v1.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "groups": report["groups"],
                "decision": report["decision"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
