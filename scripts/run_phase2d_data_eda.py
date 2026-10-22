"""Build target-gated Phase 2D descriptive tables without fitting models."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from avm.diagnostics.phase2d_data import (
    canonical_ids_sha256,
    load_phase2d_covariates,
    load_training_labels,
)

QUANTILES = (0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)
STRUCTURAL = ("area_m2", "bedrooms", "bathrooms")
NUMERIC_TOP_LEVEL = {
    "area_m2",
    "bedrooms",
    "bathrooms",
    "distance_airport_m",
    "distance_coast_m",
    "distance_lake_m",
    "distance_major_road_m",
    "distance_primary_center_m",
    "distance_river_m",
    "cultural_pois_3km",
    "hospitals_2km",
    "malls_3km",
    "parks_1km",
    "poi_density_1km",
    "poi_diversity_1km",
    "road_density_1km",
    "schools_1km",
    "urban_rail_stations_2km",
}


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _numeric_leaves(value: Any, prefix: str = ""):
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            yield from _numeric_leaves(child, name)
    elif isinstance(value, list):
        return
    else:
        number = _safe_float(value)
        parts = prefix.split(".")
        useful = (
            (len(parts) == 1 and parts[0] in NUMERIC_TOP_LEVEL)
            or (
                parts[:2] == ["geo", "geo_coordinate"]
                and parts[-1] in {"latitude", "longitude"}
            )
            or (parts[:2] == ["geo", "geo_features"] and parts[-1] == "value")
            or (
                parts[:1] == ["f1_values"]
                and parts[-1] == "train_project_cluster_support_log1p"
            )
        )
        if number is not None and useful:
            yield prefix, number


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "quantiles": None, "zero": 0, "negative": 0}
    array = np.asarray(values, dtype=float)
    return {
        "n": int(array.size),
        "quantiles": {
            str(q): float(value)
            for q, value in zip(QUANTILES, np.quantile(array, QUANTILES), strict=True)
        },
        "zero": int(np.count_nonzero(array == 0)),
        "negative": int(np.count_nonzero(array < 0)),
    }


def _count_nonempty(rows: list[dict[str, Any]], getter) -> dict[str, Any]:
    present = [getter(row) for row in rows]
    usable = [value for value in present if value is not None and value != ""]
    return {"n": len(rows), "present": len(usable), "missing": len(rows) - len(usable)}


def build(root: Path) -> dict[str, Any]:
    data = load_phase2d_covariates(root)
    labels = load_training_labels(root)
    rows = list(data.corrected_rows)
    train = [row for row in rows if row["partition"] == "train"]
    by_id = {row["observation_id"]: row for row in train}
    train_prices = {
        obs_id: float(value)
        for obs_id, value in labels.labels.items()
        if obs_id in by_id
    }
    if set(train_prices) != set(by_id):
        raise ValueError("Target labels and exact corrected train cohort differ")

    raw_prices = np.asarray(list(train_prices.values()), dtype=float)
    if np.any(raw_prices <= 0):
        raise ValueError("Train asking prices must be positive for log summary")
    log_prices = np.log(raw_prices)
    target = {
        "scope": (
            "corrected T00 train only; validation/test target values were not decoded"
        ),
        "n": int(raw_prices.size),
        "observation_ids_sha256": labels.observation_ids_sha256,
        "raw_vnd": _distribution(raw_prices.tolist()),
        "log_vnd": _distribution(log_prices.tolist()),
        "log_mean": float(log_prices.mean()),
        "log_sd": float(log_prices.std()),
        "log_skew_moment": float(
            np.mean((log_prices - log_prices.mean()) ** 3) / log_prices.std() ** 3
        ),
        "bins": {
            "lt_1b_vnd": int(np.count_nonzero(raw_prices < 1e9)),
            "1b_to_3b": int(np.count_nonzero((raw_prices >= 1e9) & (raw_prices < 3e9))),
            "3b_to_5b": int(np.count_nonzero((raw_prices >= 3e9) & (raw_prices < 5e9))),
            "5b_to_10b": int(
                np.count_nonzero((raw_prices >= 5e9) & (raw_prices < 10e9))
            ),
            "10b_to_20b": int(
                np.count_nonzero((raw_prices >= 10e9) & (raw_prices < 20e9))
            ),
            "gte_20b": int(np.count_nonzero(raw_prices >= 20e9)),
        },
        "city": {},
        "quality_flags": {
            "price_below_train_p01": int(
                np.count_nonzero(raw_prices < np.quantile(raw_prices, 0.01))
            ),
            "price_above_train_p99": int(
                np.count_nonzero(raw_prices > np.quantile(raw_prices, 0.99))
            ),
            "price_lt_1m": int(np.count_nonzero(raw_prices < 1e6)),
            "price_gt_100b": int(np.count_nonzero(raw_prices > 100e9)),
            "interpretation": (
                "percentile and fixed cutoffs flag records for review only; "
                "no removal or correction"
            ),
        },
    }

    city_values = sorted({str(row.get("city") or "UNKNOWN") for row in train})
    for city in city_values:
        city_rows = [row for row in train if str(row.get("city") or "UNKNOWN") == city]
        values = [train_prices[row["observation_id"]] for row in city_rows]
        ppsqm = [
            train_prices[row["observation_id"]] / area
            for row in city_rows
            if (area := _safe_float(row.get("area_m2"))) is not None and area > 0
        ]
        target["city"][city] = {
            "n": len(city_rows),
            "price_vnd": _distribution(values),
            "area_m2_present": sum(
                _safe_float(row.get("area_m2")) is not None for row in city_rows
            ),
            "project_id_present": sum(
                bool((row.get("f1_values") or {}).get("project_id"))
                for row in city_rows
            ),
        }
        target.setdefault("price_per_sqm", {})[city] = _distribution(ppsqm)

    structural: dict[str, Any] = {}
    numeric_by_field: dict[str, list[float]] = defaultdict(list)
    field_nonnull: Counter[str] = Counter()
    field_null: Counter[str] = Counter()
    for row in rows:
        for field, value in _numeric_leaves(row):
            numeric_by_field[field].append(value)
            field_nonnull[field] += 1
        # Count explicit nulls for scalar and nested leaves.
        stack = [("", row)]
        while stack:
            prefix, obj = stack.pop()
            if isinstance(obj, dict):
                for key, child in obj.items():
                    name = f"{prefix}.{key}" if prefix else str(key)
                    if child is None:
                        field_null[name] += 1
                    elif isinstance(child, dict):
                        stack.append((name, child))

    for field in STRUCTURAL:
        vals = [_safe_float(row.get(field)) for row in train]
        values = [value for value in vals if value is not None]
        structural[field] = {
            **_distribution(values),
            "missing": len(train) - len(values),
            "nonpositive": sum(value <= 0 for value in values),
        }
    structural["bedroom_bathroom_area_pairs"] = {
        "n_area_and_bedrooms": sum(
            _safe_float(row.get("area_m2")) is not None
            and _safe_float(row.get("bedrooms")) is not None
            for row in train
        ),
        "n_area_and_bathrooms": sum(
            _safe_float(row.get("area_m2")) is not None
            and _safe_float(row.get("bathrooms")) is not None
            for row in train
        ),
        "bedrooms_zero": sum(_safe_float(row.get("bedrooms")) == 0 for row in train),
        "bedrooms_gt_5": sum(
            (_safe_float(row.get("bedrooms")) or 0) > 5 for row in train
        ),
        "bathrooms_gt_5": sum(
            (_safe_float(row.get("bathrooms")) or 0) > 5 for row in train
        ),
        "area_lt_15": sum(
            (_safe_float(row.get("area_m2")) or math.inf) < 15 for row in train
        ),
        "area_gt_300": sum(
            (_safe_float(row.get("area_m2")) or -math.inf) > 300 for row in train
        ),
        "interpretation": (
            "screening counts only; thresholds are exploratory and no "
            "record is declared invalid"
        ),
    }

    split_summary: dict[str, Any] = {}
    for part in ("train", "validation", "test"):
        part_rows = [row for row in rows if row.get("partition") == part]
        city_counts = Counter(str(row.get("city") or "UNKNOWN") for row in part_rows)
        project_values = [
            str((row.get("f1_values") or {}).get("project_id")) for row in part_rows
        ]
        district_values = [str(row.get("district") or "") for row in part_rows]
        geo_values = [row.get("geo") or {} for row in part_rows]
        geo_keys = sorted(
            {
                key
                for geo in geo_values
                for key in geo
                if key not in {"observation_id", "source_listing_id"}
            }
        )
        split_summary[part] = {
            "n": len(part_rows),
            "city_counts": dict(sorted(city_counts.items())),
            "project_id_present": sum(
                bool(value) and value.lower() != "none" for value in project_values
            ),
            "district_present": sum(bool(value) for value in district_values),
            "geo_keys_observed": geo_keys,
            "geo_pair_present": sum(
                _safe_float((geo.get("geo_coordinate") or {}).get("latitude"))
                is not None
                and _safe_float((geo.get("geo_coordinate") or {}).get("longitude"))
                is not None
                for geo in geo_values
            ),
        }

    field_summaries = {}
    for name, values in sorted(numeric_by_field.items()):
        field_summaries[name] = {
            **_distribution(values),
            "explicit_null_rows": int(field_null.get(name, 0)),
        }
    listing_ids = [
        str(row.get("source_listing_id"))
        for row in rows
        if row.get("source_listing_id")
    ]
    obs_ids = [str(row.get("observation_id")) for row in rows]
    cluster_ids = [
        str(row.get("property_cluster_id"))
        for row in rows
        if row.get("property_cluster_id")
    ]
    duplicate_listing_ids = {key: n for key, n in Counter(listing_ids).items() if n > 1}
    duplicate_obs_ids = {key: n for key, n in Counter(obs_ids).items() if n > 1}
    quality = {
        "scope": (
            "covariate and train-label flags only; no residuals, source "
            "correction, or row removal"
        ),
        "candidate_rows": len(rows),
        "unique_observation_ids": len(set(obs_ids)),
        "duplicate_observation_ids": duplicate_obs_ids,
        "source_listing_id_rows": len(listing_ids),
        "unique_source_listing_ids": len(set(listing_ids)),
        "duplicate_source_listing_ids": duplicate_listing_ids,
        "property_cluster_rows": len(cluster_ids),
        "unique_property_cluster_ids": len(set(cluster_ids)),
        "quality_reason_counts": dict(
            Counter(str(row.get("quality_reason") or "UNKNOWN") for row in rows)
        ),
        "price_quality_counts": dict(
            Counter(str(row.get("price_quality") or "UNKNOWN") for row in rows)
        ),
    }

    return {
        "schema_version": "avm.phase2d-data-eda.v1",
        "scope": {
            "anchor": data.coverage["corrected_t00"],
            "u0": data.coverage["u0"],
            "target_gate": {
                "decoded_train_targets": labels.decoded_target_count,
                "skipped_target_counts": labels.skipped_target_counts,
                "query_source_opened": labels.query_source_opened,
                "label_source_path": labels.source_path,
                "label_source_sha256": labels.source_sha256,
                "pointer_path": labels.pointer_path,
                "pointer_sha256": labels.pointer_sha256,
            },
            "eda_v1_sources_scope": (
                "core-v4 historical EDA bundle only; kept separate from "
                "corrected T00 anchor"
            ),
        },
        "target": target,
        "structural": structural,
        "numeric_geo": {
            "numeric_leaf_summaries": field_summaries,
            "split_summary": split_summary,
            "note": (
                "Nested GEO was counted only where strict overlay values "
                "exist; coordinates/provenance require stage-specific "
                "verification."
            ),
        },
        "quality": quality,
        "shift": split_summary,
        "hashes": {
            "corrected_observation_ids_sha256": canonical_ids_sha256(set(obs_ids)),
            "train_observation_ids_sha256": labels.observation_ids_sha256,
            "u0_observation_ids_sha256": canonical_ids_sha256(
                {str(row["observation_id"]) for row in data.u0_rows}
            ),
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "reports/avm/phase2d_data_eda/run_20261011"
    output.mkdir(parents=True, exist_ok=True)
    report = build(root)
    for key in ("scope", "target", "structural", "numeric_geo", "quality", "shift"):
        path = output / key
        path.mkdir(parents=True, exist_ok=True)
        (path / "summary.json").write_text(
            json.dumps(
                report.get(key, report["scope"] if key == "scope" else {}),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    (output / "eda_v1" / "data_scope.json").parent.mkdir(parents=True, exist_ok=True)
    (output / "eda_v1" / "data_scope.json").write_text(
        json.dumps(report["scope"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("scope", "target", "structural", "quality", "shift")
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
