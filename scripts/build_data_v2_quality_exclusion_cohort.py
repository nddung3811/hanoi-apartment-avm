"""Freeze Data v2 DEV after applying the pre-existing city-robust review flag."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import sklearn

ROOT = Path("reports/avm/data_v2/run_20261012")
OLD_COHORT = ROOT / "candidate_attempt_003"
NEW_COHORT = ROOT / "candidate_attempt_004"
QUALITY = ROOT / "quality_exclusion_attempt_001"
OLD_BASELINE = ROOT / "baseline_attempt_001/candidate_attempt_001"
OLD_OOF = Path("reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl")
QUALITY_AUDIT = Path(
    "data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json"
)
FLAG_COMPARISON = Path(
    "reports/avm/data_v2/run_20261012/provenance_investigation_attempt_001/"
    "city_robust_flag_oof_comparison.json"
)
FLAG = "city_robust_price_per_sqm_outlier_review_signal"
GROUP_EXPECTED = {"old_overlap": 3, "new_clean": 19, "new_proxy": 18}
GEO_FIELDS = [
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
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        .encode("utf-8")
    ).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n"
            )


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _group(
    observation_id: str,
    old_ids: set[str],
    ledger_by_id: dict[str, dict[str, Any]],
) -> str:
    if observation_id in old_ids:
        return "old_overlap"
    model_group = ledger_by_id[observation_id]["modeling_group"]
    if model_group not in {"clean", "proxy"}:
        raise ValueError(f"unexpected_new_modeling_group:{model_group}")
    return f"new_{model_group}"


def _fold_summary(
    rows: list[dict[str, Any]], assignments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    assignment = {str(row["observation_id"]): int(row["fold_id"]) for row in assignments}
    if len(assignment) != len(assignments):
        raise ValueError("duplicate_fold_observation_id")
    if set(assignment) != {str(row["observation_id"]) for row in rows}:
        raise ValueError("fold_cohort_id_mismatch")
    result = []
    for fold_id in range(5):
        query = [row for row in rows if assignment[str(row["observation_id"])] == fold_id]
        fit = [row for row in rows if assignment[str(row["observation_id"])] != fold_id]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit}
        query_clusters = {str(row["property_cluster_id"]) for row in query}
        fit_listings = {str(row["source_listing_id"]) for row in fit}
        query_listings = {str(row["source_listing_id"]) for row in query}
        cluster_overlap = fit_clusters & query_clusters
        listing_overlap = fit_listings & query_listings
        if not fit or not query or cluster_overlap or listing_overlap:
            raise ValueError(f"fold_{fold_id}_isolation_or_empty_scope")
        result.append(
            {
                "fold_id": fold_id,
                "fit_rows": len(fit),
                "query_rows": len(query),
                "fit_observation_ids_sha256": json_sha(
                    sorted(str(row["observation_id"]) for row in fit)
                ),
                "query_observation_ids_sha256": json_sha(
                    sorted(str(row["observation_id"]) for row in query)
                ),
                "fit_cluster_count": len(fit_clusters),
                "query_cluster_count": len(query_clusters),
                "fit_listing_count": len(fit_listings),
                "query_listing_count": len(query_listings),
                "fit_query_cluster_overlap_count": len(cluster_overlap),
                "fit_query_listing_overlap_count": len(listing_overlap),
            }
        )
    return result


def _geo_audit(rows: list[dict[str, Any]], manifest_path: Path) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        source = str(row.get("geo_coordinate_source") or "missing")
        by_source.setdefault(source, []).append(row)
    availability = {}
    for source, group in sorted(by_source.items()):
        coordinate_quality = Counter(str(row.get("coordinate_quality") or "UNKNOWN") for row in group)
        resolution = Counter(
            str(row.get("coordinate_resolution_status") or "UNKNOWN") for row in group
        )
        finite_lat_lon = sum(_finite(row.get("latitude")) and _finite(row.get("longitude")) for row in group)
        all_finite = sum(all(_finite(row.get(field)) for field in GEO_FIELDS) for row in group)
        any_finite = sum(any(_finite(row.get(field)) for field in GEO_FIELDS) for row in group)
        availability[source] = {
            "finite_lat_lon": finite_lat_lon,
            "all_15_t00_geo_features_finite": all_finite,
            "any_t00_geo_feature_finite": any_finite,
            "coordinate_quality_counts": dict(sorted(coordinate_quality.items())),
            "coordinate_resolution_status_counts": dict(sorted(resolution.items())),
        }
    return {
        "schema_version": "avm.data-v2.geo-source-availability.v1",
        "status": "DESCRIPTIVE_COVARIATE_SOURCE_AUDIT_NO_FIT",
        "cohort_manifest_sha256": sha256(manifest_path),
        "development_rows_sha256": sha256(NEW_COHORT / "development_rows.jsonl"),
        "accepted_development_rows": len(rows),
        "heldout_partitions": "not included; only revised frozen DEV cohort audited",
        "source_counts": {key: len(value) for key, value in sorted(by_source.items())},
        "features_checked": GEO_FIELDS,
        "feature_availability_by_source": availability,
        "point_policy_review": (
            "This is a row-filtered copy of the already frozen Data v2 GEO overlay. "
            "No coordinates or GEO values were changed or recomputed by this cohort exclusion."
        ),
        "fit_or_model_changes": 0,
    }


def build(root: Path = Path.cwd()) -> dict[str, Any]:
    root = root.resolve()
    old_cohort = root / OLD_COHORT
    new_cohort = root / NEW_COHORT
    quality_dir = root / QUALITY
    if new_cohort.exists() or quality_dir.exists():
        raise FileExistsError("quality_exclusion_attempt_already_exists_preserve_and_increment")

    original_rows = read_jsonl(old_cohort / "development_rows.jsonl")
    original_ledger = read_jsonl(old_cohort / "cohort_decision_ledger.jsonl")
    original_folds = read_jsonl(old_cohort / "fold_assignments.jsonl")
    old_oof = read_jsonl(root / OLD_OOF)
    old_ids = {str(row["observation_id"]) for row in old_oof}
    rows_by_id = {str(row["observation_id"]): row for row in original_rows}
    ledger_by_id = {str(row["observation_id"]): row for row in original_ledger}
    folds_by_id = {str(row["observation_id"]): row for row in original_folds}
    if not (len(rows_by_id) == len(original_rows) == 8075):
        raise ValueError("unexpected_old_dev_row_count_or_duplicate_ids")
    if not set(rows_by_id) <= set(ledger_by_id) or set(rows_by_id) != set(folds_by_id):
        raise ValueError("old_dev_ledger_or_fold_id_mismatch")

    audit_path = root / QUALITY_AUDIT
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    flag_records: dict[str, dict[str, Any]] = {}
    for record in audit["records"]:
        observation_id = str(record.get("observation_id") or "")
        if observation_id not in rows_by_id:
            continue
        causes = (record.get("review") or {}).get("suspected_causes") or []
        if FLAG in causes:
            if observation_id in flag_records:
                raise ValueError("duplicate_flag_source_observation_id")
            flag_records[observation_id] = record
    if len(flag_records) != sum(GROUP_EXPECTED.values()):
        raise ValueError(f"expected_40_preexisting_flag_ids_got_{len(flag_records)}")

    group_by_id = {
        observation_id: _group(observation_id, old_ids, ledger_by_id)
        for observation_id in rows_by_id
    }
    flagged_by_group = Counter(group_by_id[observation_id] for observation_id in flag_records)
    if dict(flagged_by_group) != GROUP_EXPECTED:
        raise ValueError(f"flagged_group_counts_mismatch:{dict(flagged_by_group)}")

    kept_rows = [row for row in original_rows if str(row["observation_id"]) not in flag_records]
    excluded_rows = [row for row in original_rows if str(row["observation_id"]) in flag_records]
    kept_ids = {str(row["observation_id"]) for row in kept_rows}
    excluded_ids = set(flag_records)
    if len(kept_rows) != 8035 or kept_ids & excluded_ids or kept_ids | excluded_ids != set(rows_by_id):
        raise ValueError("revised_cohort_membership_arithmetic_failed")

    kept_folds = [row for row in original_folds if str(row["observation_id"]) in kept_ids]
    if any(row != folds_by_id[str(row["observation_id"])] for row in kept_folds):
        raise ValueError("surviving_fold_assignment_changed")
    fold_summary = _fold_summary(kept_rows, kept_folds)

    quality_dir.mkdir(parents=True)
    new_cohort.mkdir(parents=True)
    write_jsonl(new_cohort / "development_rows.jsonl", kept_rows)
    write_jsonl(new_cohort / "fold_assignments.jsonl", kept_folds)
    write_jsonl(new_cohort / "quality_review_quarantine_rows.jsonl", excluded_rows)

    flag_rows = []
    disposition_rows = []
    for observation_id in sorted(rows_by_id):
        is_flagged = observation_id in flag_records
        group = group_by_id[observation_id]
        flag_rows.append(
            {
                "observation_id": observation_id,
                "population_group": group,
                "flag": FLAG,
                "flagged": is_flagged,
                "flag_evidence_path": QUALITY_AUDIT.as_posix(),
            }
        )
        old_ledger = ledger_by_id[observation_id]
        disposition_rows.append(
            {
                "observation_id": observation_id,
                "source_listing_id": str(rows_by_id[observation_id]["source_listing_id"]),
                "property_cluster_id": str(rows_by_id[observation_id]["property_cluster_id"]),
                "previous_modeling_group": old_ledger["modeling_group"],
                "population_group": group,
                "previous_decision": old_ledger["decision"],
                "quality_flag": FLAG,
                "quality_flagged": is_flagged,
                "revised_disposition": "quality_review_quarantine" if is_flagged else "retained_dev",
                "exclusion_basis": f"pre_existing:{FLAG}" if is_flagged else None,
                "fold_id_before_and_after": int(folds_by_id[observation_id]["fold_id"]),
            }
        )
    write_jsonl(quality_dir / "flagged_ids.jsonl", [row for row in flag_rows if row["flagged"]])
    write_jsonl(quality_dir / "flag_disposition_all_dev.jsonl", disposition_rows)

    group_counts = Counter(group_by_id.values())
    kept_group_counts = Counter(group_by_id[observation_id] for observation_id in kept_ids)
    excluded_group_counts = Counter(group_by_id[observation_id] for observation_id in excluded_ids)
    city_counts = Counter(str(row.get("city") or "UNKNOWN") for row in kept_rows)
    project_counts = Counter(str(row.get("project_id") or "UNKNOWN") for row in kept_rows)
    cluster_ids = {str(row["property_cluster_id"]) for row in kept_rows}
    listing_ids = {str(row["source_listing_id"]) for row in kept_rows}

    manifest = {
        "schema_version": "avm.data-v2.quality-excluded-development-cohort.v1",
        "status": "FROZEN_QUALITY_FLAG_EXCLUDED_COHORT_NO_FIT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "cohort_version": "data_v2_quality_flag_exclusion_v1",
        "parent_cohort_manifest_sha256": sha256(old_cohort / "cohort_manifest.json"),
        "source_population": json.loads((old_cohort / "cohort_manifest.json").read_text(encoding="utf-8"))["source_population"],
        "membership_rule": {
            "flag": FLAG,
            "operation": "Exclude every flagged row from model-development cohort; retain source row in quality-review quarantine artifact.",
            "flag_source": QUALITY_AUDIT.as_posix(),
            "flag_source_sha256": sha256(audit_path),
            "threshold_or_flag_definition_changed": False,
            "residual_or_ape_used_for_membership": False,
            "expected_removed_by_population": GROUP_EXPECTED,
            "old_to_new_dev_rows": {"old": len(original_rows), "removed": len(excluded_rows), "new": len(kept_rows)},
        },
        "counts": {
            "development_rows": len(kept_rows),
            "property_clusters": len(cluster_ids),
            "source_listing_ids": len(listing_ids),
            "previous_population_groups": dict(sorted(group_counts.items())),
            "retained_by_population_group": dict(sorted(kept_group_counts.items())),
            "quarantined_by_population_group": dict(sorted(excluded_group_counts.items())),
            "unique_projects_nonmissing": len({str(row["project_id"]) for row in kept_rows if row.get("project_id")}),
            "unique_cities_nonmissing": len({str(row["city"]) for row in kept_rows if row.get("city")}),
            "rows_by_city": dict(sorted(city_counts.items())),
            "fold_assignment_rows": len(kept_folds),
            "source_records_deleted_or_modified": False,
            "historical_validation_test_membership_changed": False,
        },
        "fold_assignment": {
            "strategy": "Preserve original candidate_attempt_003 fold_id and component hash for every surviving observation; no reshuffle.",
            "source_fold_assignments_sha256": sha256(old_cohort / "fold_assignments.jsonl"),
            "folds": fold_summary,
            "all_survivor_fold_assignments_preserved": True,
            "all_fold_cluster_and_listing_overlap_counts_zero": True,
        },
        "paths": {
            "development_rows": "development_rows.jsonl",
            "fold_assignments": "fold_assignments.jsonl",
            "quarantine_rows": "quality_review_quarantine_rows.jsonl",
            "quality_flag_ids": "../quality_exclusion_attempt_001/flagged_ids.jsonl",
        },
        "sha256": {},
        "source_pins": {
            OLD_COHORT.joinpath("cohort_manifest.json").as_posix(): sha256(old_cohort / "cohort_manifest.json"),
            OLD_COHORT.joinpath("development_rows.jsonl").as_posix(): sha256(old_cohort / "development_rows.jsonl"),
            OLD_COHORT.joinpath("cohort_decision_ledger.jsonl").as_posix(): sha256(old_cohort / "cohort_decision_ledger.jsonl"),
            OLD_COHORT.joinpath("fold_assignments.jsonl").as_posix(): sha256(old_cohort / "fold_assignments.jsonl"),
            OLD_OOF.as_posix(): sha256(root / OLD_OOF),
            QUALITY_AUDIT.as_posix(): sha256(audit_path),
            FLAG_COMPARISON.as_posix(): sha256(root / FLAG_COMPARISON),
        },
        "fit_count": 0,
        "preprocessor_fit_count": 0,
        "heldout_validation_test_target_or_raw_text_accessed": False,
    }
    manifest_path = new_cohort / "cohort_manifest.json"
    hashes = {
        "development_rows.jsonl": sha256(new_cohort / "development_rows.jsonl"),
        "fold_assignments.jsonl": sha256(new_cohort / "fold_assignments.jsonl"),
        "quality_review_quarantine_rows.jsonl": sha256(new_cohort / "quality_review_quarantine_rows.jsonl"),
        "flagged_ids.jsonl": sha256(quality_dir / "flagged_ids.jsonl"),
        "flag_disposition_all_dev.jsonl": sha256(quality_dir / "flag_disposition_all_dev.jsonl"),
    }
    manifest["sha256"] = hashes
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    geo = _geo_audit(kept_rows, manifest_path)
    geo_path = new_cohort / "geo_source_availability_v1.json"
    geo_path.write_text(json.dumps(geo, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    return {
        "status": "FROZEN_QUALITY_FLAG_EXCLUDED_COHORT_NO_FIT",
        "old_dev_rows": len(original_rows),
        "removed": len(excluded_rows),
        "new_dev_rows": len(kept_rows),
        "removed_by_group": dict(sorted(excluded_group_counts.items())),
        "new_clusters": len(cluster_ids),
        "new_projects": manifest["counts"]["unique_projects_nonmissing"],
        "new_cities": manifest["counts"]["unique_cities_nonmissing"],
        "folds": fold_summary,
        "manifest_sha256": sha256(manifest_path),
        "rows_sha256": sha256(new_cohort / "development_rows.jsonl"),
        "folds_sha256": sha256(new_cohort / "fold_assignments.jsonl"),
        "geo_audit_sha256": sha256(geo_path),
        "quality_flag_ids_sha256": sha256(quality_dir / "flagged_ids.jsonl"),
    }


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
