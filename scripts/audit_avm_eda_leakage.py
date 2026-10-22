"""Reproducible EDA and leakage audit for a frozen national AVM dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

from avm.modeling.offline_experiment import ExperimentRow, temporal_cluster_split

TRUSTED_TIME = {
    "crawler_acquisition_time",
    "verified_listing_acquisition_evidence",
    "operator_supplied",
}
PROJECT_FIELDS = (
    "project_num_towers",
    "project_num_floors",
    "project_total_units",
    "project_land_area",
    "project_construction_start_year",
    "project_completion_year",
    "project_handover_year",
)
FIELDS = (
    "asking_price_vnd",
    "area_m2",
    "bedrooms",
    "bathrooms",
    "district",
    "ward",
    "project_id",
    *PROJECT_FIELDS,
    "latitude",
    "longitude",
)


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) and result > 0 else None
    except (TypeError, ValueError):
        return None


def summary(values):
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return {"n": 0}

    def at(q):
        return ordered[round((len(ordered) - 1) * q)]

    return {
        "n": len(ordered),
        "min": ordered[0],
        "p10": at(0.1),
        "median": median(ordered),
        "p90": at(0.9),
        "max": ordered[-1],
    }


def distribution(rows):
    prices = [number(row.get("asking_price_vnd")) for row in rows]
    areas = [number(row.get("area_m2")) for row in rows]
    return {
        "rows": len(rows),
        "price_vnd": summary(prices),
        "price_per_m2_vnd": summary(
            price / area if price and area else None
            for price, area in zip(prices, areas, strict=True)
        ),
        "area_m2": summary(areas),
        "bedrooms": dict(
            sorted(Counter(str(row.get("bedrooms")) for row in rows).items())
        ),
        "bathrooms": dict(
            sorted(Counter(str(row.get("bathrooms")) for row in rows).items())
        ),
    }


def missing(rows):
    return (
        {
            field: {
                "count": sum(
                    row.get(field) is None or row.get(field) == "" for row in rows
                ),
                "rate": sum(
                    row.get(field) is None or row.get(field) == "" for row in rows
                )
                / len(rows),
            }
            for field in FIELDS
        }
        if rows
        else {}
    )


def split_rows(rows):
    eligible = []
    for row in rows:
        if (
            row.get("avm_eligibility") != "clean"
            or row.get("target_quality") != "clean"
            or row.get("observed_at_provenance") not in TRUSTED_TIME
            or row.get("identity_status") == "review_possible"
            or row.get("observation_type") == "listing_proxy"
            or row.get("price_outlier_reason")
            or not row.get("property_cluster_id")
            or not number(row.get("asking_price_vnd"))
            or not number(row.get("area_m2"))
            or row.get("bedrooms") is None
            or row.get("bathrooms") is None
            or not row.get("district")
        ):
            continue
        eligible.append(
            ExperimentRow(
                observation_id=str(row["observation_id"]),
                source=str(row["source"]),
                source_listing_id=str(row["source_listing_id"]),
                property_cluster_id=str(row["property_cluster_id"]),
                observed_at=datetime.fromisoformat(
                    row["observed_at"].replace("Z", "+00:00")
                ),
                avm_eligibility="clean",
                target_quality="clean",
                asking_price_vnd=int(row["asking_price_vnd"]),
                area_m2=float(row["area_m2"]),
                bedrooms=int(row["bedrooms"]),
                bathrooms=int(row["bathrooms"]),
                district=row["district"],
                city=row.get("city"),
                observed_at_provenance=row.get("observed_at_provenance"),
            )
        )
    if len(eligible) < 6:
        return {"eligible": len(eligible), "status": "insufficient_rows"}
    try:
        split = temporal_cluster_split(tuple(eligible))
    except ValueError as exc:
        return {
            "eligible": len(eligible),
            "status": "split_unavailable",
            "reason": str(exc),
        }
    by_id = {row["observation_id"]: row for row in rows}
    parts = {
        part: [by_id[row.observation_id] for row in split[part]]
        for part in ("train", "validation", "test")
    }
    cluster_sets = {
        part: {row["property_cluster_id"] for row in part_rows}
        for part, part_rows in parts.items()
    }
    train = parts["train"]
    drift = {}
    for part in ("validation", "test"):
        drift[part] = {}
        for field in ("asking_price_vnd", "area_m2", "bedrooms", "bathrooms"):
            a = summary(number(row.get(field)) for row in train)
            b = summary(number(row.get(field)) for row in parts[part])
            drift[part][field] = {
                "train": a,
                "holdout": b,
                "median_ratio": b.get("median", 0) / a["median"]
                if a.get("median")
                else None,
            }
        train_districts = {row.get("district") for row in train}
        drift[part]["unseen_district_rows"] = sum(
            row.get("district") not in train_districts for row in parts[part]
        )
    return {
        "eligible": len(eligible),
        "status": "ok",
        "cutoffs": {
            key: split[key].isoformat() for key in ("validation_start", "test_start")
        },
        "sizes": {part: len(parts[part]) for part in parts},
        "purged_train_rows": split["purged_train_rows"],
        "purged_validation_rows": split["purged_validation_rows"],
        "cluster_overlap": {
            "train_validation": len(cluster_sets["train"] & cluster_sets["validation"]),
            "train_test": len(cluster_sets["train"] & cluster_sets["test"]),
            "validation_test": len(cluster_sets["validation"] & cluster_sets["test"]),
        },
        "drift": drift,
    }


def audit(rows, *, include_temporal=True):
    cities = defaultdict(list)
    qualities = defaultdict(list)
    projects = defaultdict(list)
    districts = defaultdict(list)
    clusters = Counter()
    for row in rows:
        city = row.get("city") or "UNKNOWN"
        cities[city].append(row)
        qualities[row.get("avm_eligibility") or "UNKNOWN"].append(row)
        if row.get("project_id"):
            projects[(city, str(row["project_id"]))].append(row)
        if row.get("district"):
            districts[(city, str(row["district"]))].append(row)
        if row.get("property_cluster_id"):
            clusters[str(row["property_cluster_id"])] += 1
    project_with_values = [
        row
        for row in rows
        if any(row.get(field) is not None for field in PROJECT_FIELDS)
    ]
    metadata_with_available_at = sum(
        isinstance(row.get("project_metadata"), dict)
        and bool(row["project_metadata"].get("available_at"))
        for row in project_with_values
    )
    return {
        "schema_version": "avm-eda-leakage-v1",
        "rows": len(rows),
        "by_city": {
            city: {**distribution(group), "missing": missing(group)}
            for city, group in sorted(cities.items())
        },
        "by_eligibility": {
            quality: {**distribution(group), "missing": missing(group)}
            for quality, group in sorted(qualities.items())
        },
        "missing_overall": missing(rows),
        "project_concentration": {
            "matched_rows": sum(map(len, projects.values())),
            "distinct_projects": len(projects),
            "top_20": [
                {
                    "city": city,
                    "project_id": project,
                    "rows": len(group),
                    "share_of_all_rows": len(group) / len(rows),
                }
                for (city, project), group in sorted(
                    projects.items(), key=lambda item: len(item[1]), reverse=True
                )[:20]
            ],
        },
        "observations_per_cluster": {
            "clusters": len(clusters),
            "distribution": summary(clusters.values()),
            "frequency": dict(sorted(Counter(clusters.values()).items())),
            "missing_cluster_rows": sum(
                not row.get("property_cluster_id") for row in rows
            ),
        },
        "district_price_vnd": [
            {
                "city": city,
                "district": district,
                **summary(number(row.get("asking_price_vnd")) for row in group),
            }
            for (city, district), group in sorted(districts.items())
        ],
        "project_price_vnd": [
            {
                "city": city,
                "project_id": project,
                **summary(number(row.get("asking_price_vnd")) for row in group),
            }
            for (city, project), group in sorted(projects.items())
        ],
        "temporal_split_by_city": (
            {city: split_rows(group) for city, group in sorted(cities.items())}
            if include_temporal
            else None
        ),
        "project_temporal_leakage": {
            "rows_with_project_values": len(project_with_values),
            "rows_with_project_metadata_available_at": metadata_with_available_at,
            "status": "unverified"
            if project_with_values
            and metadata_with_available_at < len(project_with_values)
            else "timestamp_present",
            "reason": (
                "Project replay is a current snapshot; row-level feature "
                "availability time is not established."
            ),
            "modeling_action": (
                "Exclude project fields until source availability is checked "
                "against observed_at."
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    payload = json.loads(raw)
    rows = payload["records"] if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        parser.error("Input must contain nonempty records")
    result = audit(rows)
    result["input"] = str(args.input)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()
