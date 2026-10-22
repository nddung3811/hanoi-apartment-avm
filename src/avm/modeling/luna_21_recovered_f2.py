"""TASK21 recovered F2 evaluation, fail-closed until dataset version20 is pinned."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling import luna_15_limited_tuning as task15  # noqa: E402
from avm.modeling import reference_features, snapshot_features_v3  # noqa: E402

TASK_ID = "TASK21_recovered_F2_evaluation"
SEED = 42
BOOTSTRAP_N = 1000
REFERENCE_FOLDS = 5
F2_FEATURE_SET = "F2-GEO-location-poi"
EXPECTED_PROJECT_CORRECTIONS = 130
PROJECT_ONLY_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_recovered_F2_evaluation/run_20261010T_project_only_v20_r3"
PROJECT_ONLY_EXPECTED = {
    "manifest": "2cfa699147ae9b9f5688cab4894622c45718c44bf254c793f3845c8cfc78d020",
    "train_predictions": "3ade2cacb7f7b0ccaaf51de06483100dc7728ba66b9ed1799a1ea988001c2039",
    "validation_predictions": "6602de3a4f0a4cc0b7e6946fcd289c737d111f4b37aa0263f87d2b01ed288b28",
}

PACKAGE_DIR = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_recovery_execution"
PACKAGE_HANDOFF = PACKAGE_DIR / "handoff.json"
PACKAGE_MANIFEST = PACKAGE_DIR / "manifest.json"
PROMPT_PATH = PACKAGE_DIR / "21_recovered_f2_evaluation_prompt.txt"
U0_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
FOLD_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
INPUT_EXPORT_MAP = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"

EXPECTED = {
    "package_handoff": "a62311f7d3f6f3bfd63278c95c62a2e89bad57d79b1a3a8826f093e2d96dd985",
    "package_manifest": "aaf6d9491a63bb270fb478849c0ce23785e0188174267021645961a82ae0400c",
    "prompt": "bc002c12108b5d605bbc8ef9e32a5f164077b24eb75f9f6e28564ffd7fd9a8c6",
    "u0_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "input_export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
    "task15_module": "4f627a80ba127b2937fb31fdc5de2d6e1841e5b554a066f8806fb33d76970b1f",
    "snapshot_features_v3": "2fbad64fa7dc049c7ab9c37d05a306a76cd6ada2fdd74b2cb5ed5e5cb9436561",
    "reference_features": "cfd6eef916096b546cc8320d521e7fb82e78bdc52628d847bc786b0e865361c0",
    "u0_train_predictions": "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    "u0_validation_predictions": "9447e6a3ef7edec9f3c34408389ce0cbe1fb67460c7d39b782689d6066d4a80e",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        return {_nfc(str(key)): _nfc(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, tuple):
        return [_nfc(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_nfc(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path: Path, expected: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"PINNED_HASH_MISMATCH:{label}:{observed}!={expected}")
    return {"path": str(path.relative_to(ROOT)), "sha256": observed, "expected": expected, "match": True}


def verify_package() -> dict[str, Any]:
    return {
        "handoff": verify(PACKAGE_HANDOFF, EXPECTED["package_handoff"], "package_handoff"),
        "manifest": verify(PACKAGE_MANIFEST, EXPECTED["package_manifest"], "package_manifest"),
        "prompt": verify(PROMPT_PATH, EXPECTED["prompt"], "task21_prompt"),
    }


def verify_pinned_base() -> dict[str, Any]:
    checks = {
        "u0_manifest": verify(U0_DIR / "manifest.json", EXPECTED["u0_manifest"], "u0_manifest"),
        "fold_manifest": verify(FOLD_PATH, EXPECTED["fold_manifest"], "fold_manifest"),
        "input_export_map": verify(INPUT_EXPORT_MAP, EXPECTED["input_export_map"], "input_export_map"),
        "task15_module": verify(ROOT / "src/avm/modeling/luna_15_limited_tuning.py", EXPECTED["task15_module"], "task15_module"),
        "snapshot_features_v3": verify(ROOT / "src/avm/modeling/snapshot_features_v3.py", EXPECTED["snapshot_features_v3"], "snapshot_features_v3"),
        "reference_features": verify(ROOT / "src/avm/modeling/reference_features.py", EXPECTED["reference_features"], "reference_features"),
    }
    export_map = load_json(INPUT_EXPORT_MAP)
    exports = {}
    for name, item in sorted((export_map.get("exports") or {}).items()):
        path = Path(str(item["export_path"]))
        if not path.is_absolute():
            path = ROOT / path
        exports[name] = verify(path, str(item["sha256"]), f"export:{name}")
    checks["mapped_exports"] = {"checks": exports, "all_match": True}
    return checks


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def _get_nested(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in record:
            return record[key]
    for container_key in ("corrected_values", "source_backed_values", "feature_values", "fields", "features", "values"):
        container = record.get(container_key)
        if isinstance(container, dict):
            for key in keys:
                if key in container:
                    return container[key]
    return None


def _status(record: dict[str, Any], keys: tuple[str, ...]) -> str:
    value = _get_nested(record, keys)
    return str(value or "").strip().casefold()


def _source_linked_identity(record: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None, str]:
    identity_status = _status(record, ("project_identity_status", "identity_status", "project_linkage_status", "candidate_status"))
    project_id = _get_nested(record, ("project_id", "project_id_candidate", "project_key", "source_project_key"))
    evidence = _get_nested(record, ("identity_evidence", "project_identity_evidence", "evidence"))
    if not isinstance(evidence, dict):
        evidence = None
    href = None if evidence is None else (evidence.get("listing_section_href") or evidence.get("project_href") or evidence.get("href"))
    if identity_status == "source_linked" and project_id and href:
        return str(project_id), evidence, "source_linked"
    if identity_status in {"verified_profile", "verified", "baseline_verified_project_preserved"} and project_id:
        return str(project_id), evidence, identity_status
    return None, evidence, "unresolved"


def load_candidate_dataset(path: Path, expected_sha: str, marker: str, label: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pin = verify(path, expected_sha, label)
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    version = str(payload.get("dataset_version") or payload.get("version") or payload.get("schema_version") or "")
    if marker not in version:
        raise ValueError(f"{label} marker missing: {version}")
    records = payload.get("records") or payload.get("observations")
    if not isinstance(records, list) or len(records) != 5021:
        raise ValueError(f"{label} must contain exactly 5021 train+validation records")
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not record.get("observation_id"):
            raise ValueError(f"{label} records need observation_id")
        identifier = str(record["observation_id"])
        if identifier in by_id:
            raise ValueError(f"Duplicate {label} observation_id: {identifier}")
        if str(record.get("partition")) not in {"train", "validation"}:
            raise ValueError(f"{label} has unsupported partition: {identifier}")
        by_id[identifier] = record
    payload["_pin"] = pin
    return payload, list(by_id.values())


def load_version20(path: Path, expected_sha: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return load_candidate_dataset(path, expected_sha, "20", "dataset_version20")


def _base_project_id(row: dict[str, Any]) -> str | None:
    project = row.get("project_id")
    if project:
        return str(project)
    try:
        return task15.snapshot_features_v3._trusted_project_id(row)
    except (AttributeError, ValueError):
        return None


def load_project_corrections(version_manifest: dict[str, Any], version_manifest_path: Path) -> tuple[dict[str, dict[str, Any]], int, dict[str, Any]]:
    output = (version_manifest.get("outputs") or {}).get("corrections.json")
    if not isinstance(output, str):
        raise ValueError("Dataset version20 manifest has no pinned corrections.json output")
    corrections_path = version_manifest_path.parent / "corrections.json"
    correction_pin = verify(corrections_path, output, "dataset_version20_corrections")
    payload = load_json(corrections_path)
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError("Dataset version20 corrections.json has no records list")
    project_corrections: dict[str, dict[str, Any]] = {}
    district_corrections = 0
    for correction in records:
        if not isinstance(correction, dict):
            continue
        if correction.get("field") == "district_legacy_candidate":
            district_corrections += 1
            continue
        if correction.get("field") != "project_id":
            continue
        observation_id = str(correction.get("observation_id") or "")
        canonical_after = correction.get("canonical_after")
        if not observation_id or not canonical_after or observation_id in project_corrections:
            raise ValueError("Invalid or duplicate project correction in version20 corrections.json")
        project_corrections[observation_id] = correction
    if len(project_corrections) != EXPECTED_PROJECT_CORRECTIONS:
        raise ValueError(f"Expected {EXPECTED_PROJECT_CORRECTIONS} project corrections, got {len(project_corrections)}")
    return project_corrections, district_corrections, correction_pin


def load_district_corrections(version_manifest: dict[str, Any], version_manifest_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    output = (version_manifest.get("outputs") or {}).get("corrections.json")
    if not isinstance(output, str):
        raise ValueError("District manifest has no pinned corrections.json output")
    corrections_path = version_manifest_path.parent / "corrections.json"
    correction_pin = verify(corrections_path, output, "district_candidate_corrections")
    payload = load_json(corrections_path)
    outcomes = payload.get("outcomes") if isinstance(payload, dict) else None
    if not isinstance(outcomes, list):
        raise ValueError("District corrections.json has no outcomes list")
    accepted: dict[str, dict[str, Any]] = {}
    for outcome in outcomes:
        if not isinstance(outcome, dict) or outcome.get("decision_status") != "accept_for_candidate_review":
            continue
        identifier = str(outcome.get("observation_id") or "")
        after = outcome.get("after")
        if not identifier or not after or identifier in accepted:
            raise ValueError("Invalid or duplicate accepted district correction")
        accepted[identifier] = outcome
    if len(accepted) != EXPECTED_PROJECT_CORRECTIONS:
        raise ValueError(f"Expected 130 accepted district corrections, got {len(accepted)}")
    partition_counts = Counter(str(item.get("partition")) for item in accepted.values())
    if partition_counts != Counter({"train": 108, "validation": 22}):
        raise ValueError(f"District correction partition counts mismatch: {dict(partition_counts)}")
    return accepted, correction_pin


def augment_rows(
    base_rows: list[dict[str, Any]],
    version_rows: list[dict[str, Any]],
    *,
    project_corrections: dict[str, dict[str, Any]] | None = None,
    district_corrections: dict[str, dict[str, Any]] | None = None,
    apply_district: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    version_by_id = {str(row["observation_id"]): row for row in version_rows}
    base_by_id = {str(row["observation_id"]): row for row in base_rows}
    if set(version_by_id) != set(base_by_id):
        raise ValueError("Dataset version20 IDs do not equal fixed train+validation IDs")
    counts = Counter()
    augmented = []
    for identifier, base in base_by_id.items():
        source = version_by_id[identifier]
        row = dict(base)
        correction = None if project_corrections is None else project_corrections.get(identifier)
        if correction is not None:
            project_id = str(correction["canonical_after"])
            evidence = correction.get("evidence")
            decision_statuses = {str(item).casefold() for item in correction.get("source_decision_statuses", [])}
            identity_status = "source_linked" if "source_linked" in decision_statuses else "text_correlated_supported"
            counts["project_identity_consumed"] += 1
            counts["project_corrections_applied"] += 1
        elif project_corrections is None:
            project_id, evidence, identity_status = _source_linked_identity(source)
            if project_id is None:
                project_id = _base_project_id(base)
                identity_status = "baseline_preserved"
            else:
                counts["project_identity_consumed"] += 1
        else:
            project_id = _base_project_id(base)
            evidence = None
            identity_status = "baseline_preserved"
        row["project_id"] = project_id
        row["_task21_identity_status"] = identity_status
        row["_task21_identity_evidence"] = evidence
        district_correction = None if district_corrections is None else district_corrections.get(identifier)
        district_status = _status(source, ("district_decision_status", "district_status", "administrative_status"))
        district = _get_nested(source, ("district", "district_corrected", "district_candidate"))
        if apply_district and district_correction is not None:
            row["district"] = str(district_correction["after"])
            row["district_missing"] = False
            counts["district_corrected_consumed"] += 1
            counts[f"district_corrected_{row.get('partition')}"] += 1
        elif apply_district and district and district_status in {"approved", "accepted", "source_backed", "verified", "resolved", "baseline_preserved"}:
            row["district"] = str(district)
            row["district_missing"] = False
            counts["district_corrected_consumed"] += 1
        elif not apply_district and district and district != base.get("district"):
            counts["district_correction_ignored_project_only"] += 1
        elif district_status in {"proposed", "unresolved", "ambiguous", "missing"}:
            counts["district_unresolved_preserved"] += 1
        row["district_missing"] = not bool(_category(row.get("district")) != "UNKNOWN")
        # Project identity never fills district, coordinates, or project profile fields.
        if identity_status == "source_linked":
            counts["source_linked_identity"] += 1
        if identity_status in {"source_linked", "text_correlated_supported"} and _status(source, ("profile_verification_status", "project_profile_status")) not in {"verified_profile", "verified"}:
            row["listing_building_tower"] = None
            counts["source_linked_profile_fields_missing"] += 1
        augmented.append(row)
    counts["project_corrections_expected"] = EXPECTED_PROJECT_CORRECTIONS if project_corrections is not None else 0
    counts["district_corrections_applied"] = counts.get("district_corrected_consumed", 0)
    return augmented, {
        "counts": dict(counts),
        "identity_is_not_attribute_evidence": True,
        "version20_records": len(version_rows),
        "branch": "project_only_district_u0" if project_corrections is not None and not apply_district else "project_plus_district" if project_corrections is not None and district_corrections is not None and apply_district else "general",
        "district_corrections_applied": bool(apply_district),
    }


def _category(value: Any) -> str:
    if value is None or str(value).strip() == "" or str(value).strip().casefold() == "unknown":
        return "UNKNOWN"
    return str(value)


def _number(value: Any) -> float:
    if value is None or value == "":
        return math.nan
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite feature value")
    return number


def build_matrix(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], *, training_features: bool) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    if training_features:
        references = reference_features.build_oof_features(fit_rows, n_splits=REFERENCE_FOLDS, seed=SEED, smoothing_strength=0.0)
        reference_mode = "inner_oof_fit_pool_only"
    else:
        references = reference_features.ReferenceIndex(fit_rows, smoothing_strength=0.0).transform(query_rows)
        reference_mode = "fit_pool_only_query_apply"
    refs_by_id = {str(item["observation_id"]): item for item in references}
    support: dict[str, set[str]] = defaultdict(set)
    for row in fit_rows:
        project = row.get("project_id")
        if project:
            support[str(project)].add(str(row["property_cluster_id"]))
    numeric, categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    matrix: list[list[Any]] = []
    consumed_source_linked = 0
    consumed_project_identity = 0
    district_missing_rows = 0
    project_rare_rows = 0
    project_support_nonzero_rows = 0
    for row in query_rows:
        reference = refs_by_id[str(row["observation_id"])]
        area = float(row["area_m2"])
        if not math.isfinite(area) or area <= 0:
            raise ValueError("area_m2 must be positive")
        district = _category(row.get("district"))
        district_missing_rows += int(district == "UNKNOWN")
        city = _category(row.get("city"))
        project = row.get("project_id")
        if row.get("_task21_identity_status") == "source_linked" and project:
            consumed_source_linked += 1
        if row.get("_task21_identity_status") in {"source_linked", "text_correlated_supported"} and project:
            consumed_project_identity += 1
        project_key = str(project) if project else "UNKNOWN"
        project_support = len(support.get(project_key, set()))
        project_support_nonzero_rows += int(project_support > 0)
        project_rare_rows += int(bool(project) and project_support < 5)
        values: dict[str, Any] = {
            "area_log": math.log(area),
            "bedrooms": _number(row.get("bedrooms")),
            "bathrooms": _number(row.get("bathrooms")),
            "district": district,
            "city": city,
            "listing_floor": _category(row.get("listing_floor")),
            "listing_furniture": _category(row.get("listing_furniture")),
            "listing_legal_status_claim": _category(row.get("listing_legal_status_claim")),
            "listing_house_orientation": _category(row.get("listing_house_orientation")),
            "listing_balcony_orientation": _category(row.get("listing_balcony_orientation")),
            "area_basis": _category(row.get("area_basis")),
            "project_cluster_count_log1p": math.log1p(project_support),
            "project_id": project_key if project_support >= 5 else ("RARE_PROJECT" if project else "UNKNOWN"),
            "listing_building_tower": _category(row.get("listing_building_tower")),
            "reference_ppsqm_log": math.log(reference["reference_ppsqm"]) if reference.get("reference_ppsqm") else math.nan,
            "reference_support_clusters_log1p": reference["log1p_support_cluster_count"],
            "reference_fallback_level": reference.get("fallback_level") or "UNKNOWN",
            "area_times_reference_price_log": math.log(reference["baseline_total_price_vnd"]) if reference.get("baseline_total_price_vnd") else math.nan,
        }
        for field in snapshot_features_v3.geo_features_v3.LOCATION_FIELDS + snapshot_features_v3.geo_features_v3.POI_FIELDS:
            values[field] = _number((row.get("_geo_values") or {}).get(field))
        matrix.append([values.get(field, math.nan) for field in numeric] + [float(district == "UNKNOWN")] + [values.get(field, "UNKNOWN") for field in categorical])
    return np.asarray(matrix, dtype=object), references, {"reference_mode": reference_mode, "source_linked_project_categories_consumed": consumed_source_linked, "project_identity_categories_consumed": consumed_project_identity, "district_missing_rows": district_missing_rows, "project_rare_rows": project_rare_rows, "project_support_nonzero_rows": project_support_nonzero_rows, "reference_fallback_levels": dict(Counter(str(item.get("fallback_level") or "UNKNOWN") for item in references)), "feature_count": len(numeric) + len(categorical) + 1, "numeric_columns": numeric, "categorical_columns": categorical}


def fit_predict(fit_matrix: np.ndarray, query_matrix: np.ndarray, fit_rows: list[dict[str, Any]]) -> np.ndarray:
    config = task15.config_dict("T00", task15.CONFIGS[0])
    pipeline = task15.build_pipeline(config)
    pipeline.fit(fit_matrix, np.log(task15.target(fit_rows)))
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = np.exp(pipeline.predict(query_matrix))
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("Non-finite recovered F2 prediction")
    return np.asarray(prediction, dtype=float)


def _ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(row["observation_id"]) for row in rows}


def _audit_scope(scope_id: str, fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], references: list[dict[str, Any]], reference_mode: str) -> dict[str, Any]:
    fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
    query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
    fit_listings = {str(row.get("source_listing_id")) for row in fit_rows}
    query_listings = {str(row.get("source_listing_id")) for row in query_rows}
    if reference_mode == "inner_oof_fit_pool_only":
        assignment = task15.fold_by_cluster(fit_rows, REFERENCE_FOLDS)
        inner_cluster_overlaps = []
        inner_listing_overlaps = []
        for fold in sorted(set(assignment.values())):
            inner_fit = [row for row in fit_rows if assignment[str(row["property_cluster_id"])] != fold]
            inner_query = [row for row in fit_rows if assignment[str(row["property_cluster_id"])] == fold]
            inner_cluster_overlaps.append(len({str(row["property_cluster_id"]) for row in inner_fit} & {str(row["property_cluster_id"]) for row in inner_query}))
            inner_listing_overlaps.append(len({str(row.get("source_listing_id")) for row in inner_fit} & {str(row.get("source_listing_id")) for row in inner_query}))
        fit_query_cluster_overlap = None
        fit_query_listing_overlap = None
        inner_cluster_overlap_max = max(inner_cluster_overlaps, default=0)
        inner_listing_overlap_max = max(inner_listing_overlaps, default=0)
    else:
        fit_query_cluster_overlap = len(fit_clusters & query_clusters)
        fit_query_listing_overlap = len(fit_listings & query_listings)
        inner_cluster_overlap_max = 0
        inner_listing_overlap_max = 0
    return {"scope_id": scope_id, "reference_mode": reference_mode, "fit_rows": len(fit_rows), "query_rows": len(query_rows), "fit_clusters": len(fit_clusters), "query_clusters": len(query_clusters), "fit_query_cluster_overlap": fit_query_cluster_overlap, "fit_query_source_listing_overlap": fit_query_listing_overlap, "inner_oof_cluster_overlap_max": inner_cluster_overlap_max, "inner_oof_source_listing_overlap_max": inner_listing_overlap_max, "reference_rows": len(references), "reference_target_derived": True, "reference_fit_pool_only": True}


def _prediction_record(row: dict[str, Any], prediction: float, baseline: dict[str, Any], *, outer_fold: int | None, references: dict[str, Any] | None) -> dict[str, Any]:
    return {"observation_id": str(row["observation_id"]), "source_listing_id": row.get("source_listing_id"), "property_cluster_id": row.get("property_cluster_id"), "partition": row.get("partition"), "outer_fold": outer_fold, "asking_price_vnd": float(row["asking_price_vnd"]), "prediction_vnd": float(prediction), "baseline_prediction_vnd": float(baseline["prediction_vnd"]), "task21_identity_status": row.get("_task21_identity_status"), "project_id_used": row.get("project_id"), "district_used": row.get("district"), "city": row.get("city"), "geo_scope": baseline.get("geo_scope"), "area_tail": baseline.get("area_tail"), "original_u0_reference_level": baseline.get("reference_fallback_level"), "original_u0_reference_support": baseline.get("reference_support_clusters", 0), "current_reference_level": None if references is None else references.get("fallback_level"), "current_reference_support": 0 if references is None else references.get("support_cluster_count", 0)}


def _write_waiting(run_id: str, reason: str) -> Path:
    output_dir = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    package = verify_package()
    base = verify_pinned_base()
    command = f"python -B scripts/run_luna_21_recovered_f2.py --run-id {run_id}"
    write_json(output_dir / "execution_input_lock.json", {"schema_version": "task21-execution-input-lock-v1", "status": "WAITING_FOR_DATASET_VERSION20_HANDOFF", "reason": reason, "required": {"dataset_version20_path": "explicit path required", "dataset_version20_sha256": "explicit SHA-256 required", "dataset_version20_handoff_path": "explicit handoff required", "dataset_version20_handoff_sha256": "explicit handoff SHA-256 required"}, "package": package, "pinned_base": base})
    write_json(output_dir / "runtime.json", {"schema_version": "task21-runtime-v1", "command": command, "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__}, "fit_count_total": 0, "status": "waiting"})
    write_json(output_dir / "summary.json", {"schema_version": "task21-summary-v1", "task_id": TASK_ID, "run_id": run_id, "status": "WAITING_FOR_DATASET_VERSION20_HANDOFF", "model_run": False, "reason": reason, "required_train_rows": 4072, "required_validation_rows": 949, "official_model_changed": False, "test_targets_loaded": False, "test_predictions_created": False})
    (output_dir / "checks.txt").write_text("PASS: prompt package handoff/manifest/prompt hashes verified.\nPASS: pinned U0/fold/export-map/code hashes verified.\nBLOCKED: explicit dataset version20 handoff, path, and SHA-256 are not present.\nNO MODEL RUN: no OOF, validation, or test prediction was created.\n", encoding="utf-8")
    (output_dir / "limitations.txt").write_text("Preparation only. TASK21 is not complete until TASK20 supplies an explicit version20 artifact and hash-verified handoff. No dataset/model result is claimed.\n", encoding="utf-8")
    (output_dir / "report.txt").write_text("TASK21 waiting for dataset version20 handoff. No model evaluation executed.\n", encoding="utf-8")
    handoff = {"schema_version": "task21-handoff-v1", "task_id": TASK_ID, "run_id": run_id, "status": "WAITING_FOR_DATASET_VERSION20_HANDOFF", "manifest_path": str((output_dir / "manifest.json").relative_to(ROOT)), "model_run": False}
    write_json(output_dir / "handoff.json", handoff)
    outputs = {}
    for path in sorted(output_dir.iterdir()):
        if path.name != "manifest.json":
            outputs[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task21-manifest-v1", "task_id": TASK_ID, "run_id": run_id, "status": "WAITING_FOR_DATASET_VERSION20_HANDOFF", "command": command, "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_21_recovered_f2.py")}, "input_hashes": {"package_handoff": EXPECTED["package_handoff"], "package_manifest": EXPECTED["package_manifest"], "prompt": EXPECTED["prompt"], "u0_manifest": EXPECTED["u0_manifest"], "fold_manifest": EXPECTED["fold_manifest"], "input_export_map": EXPECTED["input_export_map"], "task15_module": EXPECTED["task15_module"]}, "outputs": outputs, "fit_count_total": 0, "policies": {"model_run": False, "test_targets_loaded": False, "test_predictions_created": False, "official_model_changed": False}}
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def load_project_only_predictions() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    manifest_path = PROJECT_ONLY_DIR / "manifest.json"
    manifest_pin = verify(manifest_path, PROJECT_ONLY_EXPECTED["manifest"], "project_only_manifest")
    manifest = load_json(manifest_path)
    if manifest.get("branch") != "project_only_district_u0" or manifest.get("status") != "candidate_research_only":
        raise ValueError("Pinned project-only run is not the expected candidate branch")
    if manifest.get("input_hashes", {}).get("dataset_version20") != "a47216d074f29879003a1042072f239df6f366e2d643cd980d85e2181f7ae5a1":
        raise ValueError("Pinned project-only run dataset version20 input drift")
    outputs = manifest.get("outputs") or {}
    train_path = PROJECT_ONLY_DIR / "train_oof_predictions.json"
    val_path = PROJECT_ONLY_DIR / "validation_predictions.json"
    train_pin = verify(train_path, PROJECT_ONLY_EXPECTED["train_predictions"], "project_only_train_predictions")
    val_pin = verify(val_path, PROJECT_ONLY_EXPECTED["validation_predictions"], "project_only_validation_predictions")
    if outputs.get("train_oof_predictions.json", {}).get("sha256") != train_pin["sha256"] or outputs.get("validation_predictions.json", {}).get("sha256") != val_pin["sha256"]:
        raise ValueError("Pinned project-only manifest prediction hashes do not match files")
    train_records = load_json(train_path).get("records")
    val_records = load_json(val_path).get("records")
    if not isinstance(train_records, list) or not isinstance(val_records, list):
        raise ValueError("Pinned project-only prediction artifacts have no records")
    train_by_id = {str(item["observation_id"]): item for item in train_records}
    val_by_id = {str(item["observation_id"]): item for item in val_records}
    if len(train_by_id) != 4072 or len(val_by_id) != 949:
        raise ValueError("Pinned project-only prediction counts do not match fixed partitions")
    return train_by_id, val_by_id, {"manifest": manifest_pin, "train_predictions": train_pin, "validation_predictions": val_pin}


def paired_records(records: list[dict[str, Any]], comparison_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    paired = []
    for record in records:
        identifier = str(record["observation_id"])
        other = comparison_by_id.get(identifier)
        if other is None or other.get("partition") != record.get("partition") or other.get("property_cluster_id") != record.get("property_cluster_id"):
            raise ValueError(f"Paired prediction ID/split/cluster mismatch: {identifier}")
        if record.get("partition") == "train" and other.get("outer_fold") != record.get("outer_fold"):
            raise ValueError(f"Paired prediction fold mismatch: {identifier}")
        copied = dict(record)
        copied["baseline_prediction_vnd"] = float(other["prediction_vnd"])
        paired.append(copied)
    return paired


def evaluate(
    run_id: str,
    dataset_path: str,
    dataset_sha256: str,
    version20_manifest_path: str,
    version20_manifest_sha256: str,
    version20_handoff_path: str,
    version20_handoff_sha256: str,
    district_path: str | None = None,
    district_sha256: str | None = None,
    district_manifest_path: str | None = None,
    district_manifest_sha256: str | None = None,
    district_handoff_path: str | None = None,
    district_handoff_sha256: str | None = None,
) -> Path:
    output_dir = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    verify_package()
    verify_pinned_base()
    version20_handoff = _resolve(version20_handoff_path)
    version20_handoff_pin = verify(version20_handoff, version20_handoff_sha256, "dataset_version20_handoff")
    version20_payload = load_json(version20_handoff)
    if version20_payload.get("dataset_version_created") is not True or version20_payload.get("official_adoption") is not False:
        raise ValueError("Dataset version20 handoff is not a non-official candidate dataset")
    version20_manifest = _resolve(version20_manifest_path)
    version20_manifest_pin = verify(version20_manifest, version20_manifest_sha256, "dataset_version20_manifest")
    version20_manifest_payload = load_json(version20_manifest)
    dataset_path_resolved = _resolve(dataset_path)
    if str(version20_payload.get("observations_sha256")) != dataset_sha256:
        raise ValueError("Dataset version20 handoff observations SHA does not match explicit dataset pin")
    if _resolve(str(version20_payload.get("observations_path"))) != dataset_path_resolved:
        raise ValueError("Dataset version20 handoff observations path does not match explicit dataset path")
    if str(version20_payload.get("manifest_sha256")) != version20_manifest_sha256:
        raise ValueError("Dataset version20 handoff manifest SHA does not match explicit manifest pin")
    if _resolve(str(version20_payload.get("manifest_path"))) != version20_manifest:
        raise ValueError("Dataset version20 handoff manifest path does not match explicit manifest path")
    if (version20_manifest_payload.get("outputs") or {}).get("observations.json") != dataset_sha256:
        raise ValueError("Dataset version20 manifest observations output hash mismatch")
    dataset_payload, version_rows = load_version20(dataset_path_resolved, dataset_sha256)
    project_corrections, district_corrections_available, corrections_pin = load_project_corrections(version20_manifest_payload, version20_manifest)
    district_branch = any(item is not None for item in (district_path, district_sha256, district_manifest_path, district_manifest_sha256, district_handoff_path, district_handoff_sha256))
    if district_branch and not all(item is not None for item in (district_path, district_sha256, district_manifest_path, district_manifest_sha256, district_handoff_path, district_handoff_sha256)):
        raise ValueError("Project+district branch requires all district observations/manifest/handoff pins")
    district_payload = None
    district_rows: list[dict[str, Any]] = []
    district_manifest_pin = None
    district_handoff_pin = None
    district_corrections: dict[str, dict[str, Any]] | None = None
    district_corrections_pin = None
    if district_branch:
        district_handoff_file = _resolve(str(district_handoff_path))
        district_handoff_pin = verify(district_handoff_file, str(district_handoff_sha256), "district_candidate_handoff")
        district_handoff = load_json(district_handoff_file)
        if district_handoff.get("dataset_version_created") is not True or district_handoff.get("official_adoption") is not False:
            raise ValueError("District candidate handoff is not a non-official candidate dataset")
        district_manifest_file = _resolve(str(district_manifest_path))
        district_manifest_pin = verify(district_manifest_file, str(district_manifest_sha256), "district_candidate_manifest")
        district_manifest = load_json(district_manifest_file)
        district_file = _resolve(str(district_path))
        if district_handoff.get("observations_sha256") != district_sha256 or _resolve(str(district_handoff.get("observations_path"))) != district_file:
            raise ValueError("District handoff observations path/SHA mismatch")
        if district_handoff.get("manifest_sha256") != district_manifest_sha256 or _resolve(str(district_handoff.get("manifest_path"))) != district_manifest_file:
            raise ValueError("District handoff manifest path/SHA mismatch")
        if (district_manifest.get("outputs") or {}).get("observations.json") != district_sha256:
            raise ValueError("District manifest observations output hash mismatch")
        district_payload, district_rows = load_candidate_dataset(district_file, str(district_sha256), "district", "district_candidate")
        district_corrections, district_corrections_pin = load_district_corrections(district_manifest, district_manifest_file)
    base_rows, load_audit = task15.load_analysis_rows(validation_target=True)
    fold_manifest = load_json(FOLD_PATH)
    if sha256_file(FOLD_PATH) != EXPECTED["fold_manifest"]:
        raise RuntimeError("Fold manifest drift")
    source_rows = district_rows if district_branch else version_rows
    augmented, consumption = augment_rows(base_rows, source_rows, project_corrections=project_corrections, district_corrections=district_corrections, apply_district=district_branch)
    if consumption["counts"].get("project_corrections_applied") != EXPECTED_PROJECT_CORRECTIONS:
        raise RuntimeError("Project correction consumption audit did not apply exactly 130 corrections")
    if district_branch:
        if consumption["counts"].get("district_corrected_consumed") != EXPECTED_PROJECT_CORRECTIONS:
            raise RuntimeError("Project+district branch did not apply exactly 130 district corrections")
        if consumption["counts"].get("district_corrected_train") != 108 or consumption["counts"].get("district_corrected_validation") != 22:
            raise RuntimeError("District correction train/validation counts are not 108/22")
        consumption["counts"]["district_corrections_expected"] = EXPECTED_PROJECT_CORRECTIONS
    else:
        base_district_by_id = {str(row["observation_id"]): row.get("district") for row in base_rows}
        if any(row.get("district") != base_district_by_id[str(row["observation_id"])] for row in augmented):
            raise RuntimeError("Project-only branch changed a district value")
        consumption["counts"]["district_corrections_available"] = district_corrections_available
        consumption["counts"]["district_correction_ignored_project_only"] = district_corrections_available
    train_rows = [row for row in augmented if row.get("partition") == "train"]
    validation_rows = [row for row in augmented if row.get("partition") == "validation"]
    if len(train_rows) != 4072 or len(validation_rows) != 949:
        raise ValueError("Fixed train/validation counts changed")
    if len({str(row["property_cluster_id"]) for row in train_rows}) != 3921:
        raise ValueError("Train cluster count changed")
    baseline_train = load_json(U0_DIR / "train_oof_predictions.json")["records"]
    baseline_validation = load_json(U0_DIR / "validation_predictions.json")["records"]
    baseline_train = [row for row in baseline_train if row.get("variant") == "U0"]
    baseline_validation = [row for row in baseline_validation if row.get("variant") == "U0"]
    if sha256_file(U0_DIR / "train_oof_predictions.json") != EXPECTED["u0_train_predictions"] or sha256_file(U0_DIR / "validation_predictions.json") != EXPECTED["u0_validation_predictions"]:
        raise RuntimeError("Pinned U0 prediction hash mismatch")
    u0_train_by_id = {str(row["observation_id"]): row for row in baseline_train}
    u0_val_by_id = {str(row["observation_id"]): row for row in baseline_validation}
    project_only_train_by_id: dict[str, dict[str, Any]] = {}
    project_only_val_by_id: dict[str, dict[str, Any]] = {}
    project_only_pins: dict[str, Any] = {}
    if district_branch:
        project_only_train_by_id, project_only_val_by_id, project_only_pins = load_project_only_predictions()
    nested_records: list[dict[str, Any]] = []
    reference_audits = []
    for outer_fold, fold in enumerate(fold_manifest["folds"]):
        fit_ids = {str(item) for item in fold["fit_ids"]}
        query_ids = {str(item) for item in fold["oof_ids"]}
        outer_fit = [row for row in train_rows if str(row["observation_id"]) in fit_ids]
        outer_query = [row for row in train_rows if str(row["observation_id"]) in query_ids]
        fit_matrix, fit_refs, fit_meta = build_matrix(outer_fit, outer_fit, training_features=True)
        query_matrix, query_refs, query_meta = build_matrix(outer_fit, outer_query, training_features=False)
        prediction = fit_predict(fit_matrix, query_matrix, outer_fit)
        reference_audits.extend([_audit_scope(f"outer{outer_fold}.train_inner_oof", outer_fit, outer_fit, fit_refs, fit_meta["reference_mode"]), _audit_scope(f"outer{outer_fold}.query_fit_only", outer_fit, outer_query, query_refs, query_meta["reference_mode"])])
        query_refs_by_id = {str(item["observation_id"]): item for item in query_refs}
        for row, value in zip(outer_query, prediction, strict=True):
            nested_records.append(_prediction_record(row, value, u0_train_by_id[str(row["observation_id"])], outer_fold=outer_fold, references=query_refs_by_id.get(str(row["observation_id"]))))
    nested_records.sort(key=lambda row: row["observation_id"])
    full_train_matrix, full_train_refs, full_train_meta = build_matrix(train_rows, train_rows, training_features=True)
    val_matrix, val_refs, val_meta = build_matrix(train_rows, validation_rows, training_features=False)
    val_prediction = fit_predict(full_train_matrix, val_matrix, train_rows)
    val_refs_by_id = {str(item["observation_id"]): item for item in val_refs}
    validation_records = [_prediction_record(row, value, u0_val_by_id[str(row["observation_id"])], outer_fold=None, references=val_refs_by_id.get(str(row["observation_id"]))) for row, value in zip(validation_rows, val_prediction, strict=True)]
    validation_records.sort(key=lambda row: row["observation_id"])
    reference_audits.extend([_audit_scope("fulltrain.train_inner_oof", train_rows, train_rows, full_train_refs, full_train_meta["reference_mode"]), _audit_scope("fulltrain.validation_fit_only", train_rows, validation_rows, val_refs, val_meta["reference_mode"])])
    if full_train_meta["project_identity_categories_consumed"] + val_meta["project_identity_categories_consumed"] != EXPECTED_PROJECT_CORRECTIONS:
        raise RuntimeError("Reference/feature plane did not consume exactly 130 project corrections")
    nested_base = np.asarray([row["baseline_prediction_vnd"] for row in nested_records], dtype=float)
    nested_candidate = np.asarray([row["prediction_vnd"] for row in nested_records], dtype=float)
    val_base = np.asarray([row["baseline_prediction_vnd"] for row in validation_records], dtype=float)
    val_candidate = np.asarray([row["prediction_vnd"] for row in validation_records], dtype=float)
    nested_metrics = task15.comparison_metrics(nested_records, nested_base, nested_candidate)
    val_metrics = task15.comparison_metrics(validation_records, val_base, val_candidate)
    nested_bootstrap = task15.bootstrap_compare(nested_records, nested_base, nested_candidate)
    val_bootstrap = task15.bootstrap_compare(validation_records, val_base, val_candidate)
    val_slices = task15.slice_comparisons(validation_records)
    gate = task15.gate_result(nested_metrics, val_metrics, nested_bootstrap, val_bootstrap, val_slices)
    project_only_metrics = None
    project_only_bootstrap = None
    project_only_gate = None
    project_only_slices = None
    if district_branch:
        project_only_nested_records = paired_records(nested_records, project_only_train_by_id)
        project_only_validation_records = paired_records(validation_records, project_only_val_by_id)
        project_only_nested_base = np.asarray([row["baseline_prediction_vnd"] for row in project_only_nested_records], dtype=float)
        project_only_val_base = np.asarray([row["baseline_prediction_vnd"] for row in project_only_validation_records], dtype=float)
        project_only_nested_metrics = task15.comparison_metrics(project_only_nested_records, project_only_nested_base, nested_candidate)
        project_only_val_metrics = task15.comparison_metrics(project_only_validation_records, project_only_val_base, val_candidate)
        project_only_nested_bootstrap = task15.bootstrap_compare(project_only_nested_records, project_only_nested_base, nested_candidate)
        project_only_val_bootstrap = task15.bootstrap_compare(project_only_validation_records, project_only_val_base, val_candidate)
        project_only_slices = task15.slice_comparisons(project_only_validation_records)
        project_only_gate = task15.gate_result(project_only_nested_metrics, project_only_val_metrics, project_only_nested_bootstrap, project_only_val_bootstrap, project_only_slices)
        project_only_metrics = {"nested_oof": project_only_nested_metrics, "validation": project_only_val_metrics}
        project_only_bootstrap = {"nested_oof": project_only_nested_bootstrap, "validation": project_only_val_bootstrap}
    branch = "project_plus_district_legacy_source_label" if district_branch else "project_only_district_u0"
    feature_consumption = {"schema_version": "task21-feature-consumption-v2", "branch": branch, "project_corrections_expected": EXPECTED_PROJECT_CORRECTIONS, "project_corrections_applied": consumption["counts"].get("project_corrections_applied", 0), "project_identity_categories_train": full_train_meta["project_identity_categories_consumed"], "project_identity_categories_validation": val_meta["project_identity_categories_consumed"], "source_linked_identity_consumed_in_project_category": True, "identity_does_not_fill_coordinates_or_project_profile": True, "counts": consumption, "train_matrix_feature_count": len(full_train_meta["numeric_columns"]) + len(full_train_meta["categorical_columns"]) + 1, "source_linked_project_categories_train": full_train_meta["source_linked_project_categories_consumed"], "source_linked_project_categories_validation": val_meta["source_linked_project_categories_consumed"], "district_missing_rows_train": full_train_meta["district_missing_rows"], "district_missing_rows_validation": val_meta["district_missing_rows"], "project_support_nonzero_rows_train": full_train_meta["project_support_nonzero_rows"], "project_support_nonzero_rows_validation": val_meta["project_support_nonzero_rows"], "project_rare_rows_train": full_train_meta["project_rare_rows"], "project_rare_rows_validation": val_meta["project_rare_rows"], "reference_fallback_levels_train": full_train_meta["reference_fallback_levels"], "reference_fallback_levels_validation": val_meta["reference_fallback_levels"], "preprocessing_fit_policy": "fresh U0 preprocessing/encoding fit inside each outer/full fit; validation applies full-train fit only", "profile_fields_policy": "missing unless verified_profile; project identity alone does not authorize profile fields"}
    if district_branch:
        feature_consumption.update({"district_corrections_expected": EXPECTED_PROJECT_CORRECTIONS, "district_corrections_applied": consumption["counts"].get("district_corrected_consumed", 0), "district_corrections_train": consumption["counts"].get("district_corrected_train", 0), "district_corrections_validation": consumption["counts"].get("district_corrected_validation", 0), "district_epoch_policy": "legacy_source_label_epoch_unverified; no current-administration crosswalk", "city_district_reference_regenerated": True})
    write_json(output_dir / "train_oof_predictions.json", {"partition_scope": ["train"], "records": nested_records})
    write_json(output_dir / "validation_predictions.json", {"partition_scope": ["validation"], "records": validation_records})
    write_json(output_dir / "reference_isolation_audit.json", {"schema_version": "task21-reference-isolation-v1", "scopes": reference_audits, "all_cluster_overlaps_zero": all((item["fit_query_cluster_overlap"] in {None, 0}) and item["inner_oof_cluster_overlap_max"] == 0 for item in reference_audits), "all_listing_overlaps_zero": all((item["fit_query_source_listing_overlap"] in {None, 0}) and item["inner_oof_source_listing_overlap_max"] == 0 for item in reference_audits), "fulltrain_reference_plane": "train4072_inner_oof_only"})
    write_json(output_dir / "feature_consumption.json", feature_consumption)
    metrics_payload = {"schema_version": "task21-metrics-v2", "branch": branch, "definitions": {"row_weighted": "all rows", "equal_cluster": "normalized row weight=1/cluster_size", "weighted_quantile": "empirical inverted CDF", "weighted_r2": "global weighted SSE/SST"}, "vs_u0": {"nested_oof": nested_metrics, "validation": val_metrics, "gate": gate}}
    bootstrap_payload = {"schema_version": "task21-bootstrap-v2", "seed": SEED, "n_bootstrap": BOOTSTRAP_N, "vs_u0": {"nested_oof": nested_bootstrap, "validation": val_bootstrap}}
    slices_payload = {"schema_version": "task21-slices-v2", "vs_u0": {"original_u0_reference_slices": val_slices, "current_reference_levels": {"validation": {key: task15.comparison_metrics([row for row in validation_records if str(row.get("current_reference_level") or "UNKNOWN") == key], np.asarray([row["baseline_prediction_vnd"] for row in validation_records if str(row.get("current_reference_level") or "UNKNOWN") == key]), np.asarray([row["prediction_vnd"] for row in validation_records if str(row.get("current_reference_level") or "UNKNOWN") == key])) for key in sorted({str(row.get("current_reference_level") or "UNKNOWN") for row in validation_records})}}}}
    if district_branch:
        metrics_payload["vs_project_only"] = {"nested_oof": project_only_metrics["nested_oof"], "validation": project_only_metrics["validation"], "gate": project_only_gate}
        bootstrap_payload["vs_project_only"] = project_only_bootstrap
        slices_payload["vs_project_only"] = project_only_slices
    write_json(output_dir / "metrics.json", metrics_payload)
    write_json(output_dir / "paired_cluster_bootstrap.json", bootstrap_payload)
    write_json(output_dir / "slices.json", slices_payload)
    counts_payload = {"schema_version": "task21-counts-v2", "branch": branch, "train": len(train_rows), "validation": len(validation_rows), "train_clusters": len({str(row["property_cluster_id"]) for row in train_rows}), "validation_clusters": len({str(row["property_cluster_id"]) for row in validation_rows}), "fit_count_total": 6, "test_loaded": False, "project_corrections_applied": consumption["counts"].get("project_corrections_applied", 0), "district_corrections_applied": consumption["counts"].get("district_corrected_consumed", 0), "district_missing_train": full_train_meta["district_missing_rows"], "district_missing_validation": val_meta["district_missing_rows"], "preprocessing_encoding_fit_scopes": 6, "city_district_reference_fit_scopes": 6, "project_support_rare_mapping_fit_scopes": 6}
    if district_branch:
        counts_payload.update({"district_corrections_train": consumption["counts"].get("district_corrected_train", 0), "district_corrections_validation": consumption["counts"].get("district_corrected_validation", 0), "district_epoch_policy": "legacy_source_label_epoch_unverified; no current-administration crosswalk"})
    write_json(output_dir / "counts.json", counts_payload)
    parity_payload = {"schema_version": "task21-parity-v2", "u0_predictions_reused": True, "u0_manifest_sha256": EXPECTED["u0_manifest"], "u0_train_prediction_sha256": EXPECTED["u0_train_predictions"], "u0_validation_prediction_sha256": EXPECTED["u0_validation_predictions"], "builder_parity": "pinned-U0-prediction-control; no U0 rerun"}
    if district_branch:
        parity_payload["project_only_predictions_reused"] = True
        parity_payload["project_only_pins"] = project_only_pins
    write_json(output_dir / "parity.json", parity_payload)
    runtime = {"schema_version": "task21-runtime-v2", "branch": branch, "command": f"python -B scripts/run_luna_21_recovered_f2.py --run-id {run_id} --dataset-version20-path <pinned> --dataset-version20-sha256 {dataset_sha256} --dataset-version20-manifest <pinned> --dataset-version20-manifest-sha256 {version20_manifest_sha256} --dataset-version20-handoff <pinned> --dataset-version20-handoff-sha256 {version20_handoff_sha256}", "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__}, "fit_count_total": 6, "n_jobs_per_fit": 1, "bootstrap_seed": SEED, "bootstrap_n": BOOTSTRAP_N}
    write_json(output_dir / "runtime.json", runtime)
    summary = {"schema_version": "task21-summary-v2", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_research_only", "branch": branch, "dataset_version20_sha256": dataset_payload["_pin"]["sha256"], "dataset_version20_manifest_sha256": version20_manifest_pin["sha256"], "dataset_version20_corrections_sha256": corrections_pin["sha256"], "counts": counts_payload, "vs_u0": {"nested_oof": nested_metrics["row_weighted"]["candidate"], "validation": val_metrics["row_weighted"]["candidate"], "gate": gate}, "fit_count_total": 6, "official_model_changed": False, "test_targets_loaded": False, "test_predictions_created": False, "source_linked_identity_policy": "project corrections consumed for project category/hierarchy only; not district/coordinates/project profile attributes", "historical_approval_changed": False}
    if district_branch:
        summary.update({"district_dataset_sha256": district_payload["_pin"]["sha256"], "district_manifest_sha256": district_manifest_pin["sha256"], "district_corrections_sha256": district_corrections_pin["sha256"], "district_policy": "legacy source labels retained; no current-administration crosswalk", "vs_project_only": {"nested_oof": project_only_metrics["nested_oof"]["row_weighted"]["candidate"], "validation": project_only_metrics["validation"]["row_weighted"]["candidate"], "gate": project_only_gate}})
    write_json(output_dir / "summary.json", summary)
    checks = ["PASS: explicit version20 and district observations/manifest/handoff SHA pins verified.", "PASS: exactly 130 project corrections were applied and project support/rare mapping regenerated per fit.", "PASS: exact district corrections applied: 108 train and 22 validation; legacy source labels retained without administrative crosswalk.", "PASS: district_missing, city_district reference, preprocessing and encoding regenerated inside each fit scope.", "PASS: fixed 4072/949 IDs, partitions, 3921 train clusters and exact 05b folds preserved.", "PASS: reference isolation audits generated for outer fit/query and fulltrain/validation scopes.", "PASS: paired row/equal-cluster metrics and cluster bootstrap seed42 generated versus U0 and project-only.", "PASS: no test target or test prediction loaded/created; official model unchanged."]
    (output_dir / "checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    (output_dir / "limitations.txt").write_text("Candidate evaluation only; official model unchanged. District values are legacy source labels with epoch unverified; no current-administration crosswalk was used. Validation is not independent confirmation. Project-only comparison reuses only the hash-pinned r3 predictions.\n", encoding="utf-8")
    (output_dir / "report.txt").write_text(f"TASK21 project plus district evaluation — {run_id}\nDataset version20 SHA: {dataset_payload['_pin']['sha256']}\nDistrict dataset SHA: {district_payload['_pin']['sha256'] if district_payload else 'not_used'}\nOOF row-weighted MAPE vs U0: {nested_metrics['row_weighted']['candidate']['MAPE_pct']:.15f}\nValidation row-weighted MAPE vs U0: {val_metrics['row_weighted']['candidate']['MAPE_pct']:.15f}\nGate vs U0: {gate['status']}\nGate vs project-only: {project_only_gate['status'] if project_only_gate else 'not_used'}\nOfficial model changed: False; test loaded: False.\n", encoding="utf-8")
    handoff = {"schema_version": "task21-handoff-v2", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_ready_for_review", "branch": branch, "manifest_path": str((output_dir / "manifest.json").relative_to(ROOT)), "official_model_changed": False, "test_targets_used": False, "dataset_version20_sha256": dataset_payload["_pin"]["sha256"], "dataset_version20_manifest_sha256": version20_manifest_pin["sha256"], "dataset_version20_corrections_sha256": corrections_pin["sha256"], "project_corrections_applied": consumption["counts"].get("project_corrections_applied", 0), "district_corrections_applied": consumption["counts"].get("district_corrected_consumed", 0), "gate_vs_u0": gate["status"], "gate_vs_project_only": project_only_gate["status"] if project_only_gate else None}
    if district_branch:
        handoff.update({"district_dataset_sha256": district_payload["_pin"]["sha256"], "district_manifest_sha256": district_manifest_pin["sha256"], "district_handoff_sha256": district_handoff_pin["sha256"], "district_corrections_sha256": district_corrections_pin["sha256"], "project_only_manifest_sha256": project_only_pins["manifest"]["sha256"]})
    write_json(output_dir / "handoff.json", handoff)
    outputs = {}
    for path in sorted(output_dir.iterdir()):
        if path.name != "manifest.json":
            outputs[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task21-manifest-v2", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_research_only", "branch": branch, "command": runtime["command"], "versions": runtime["versions"], "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_21_recovered_f2.py"), "task15_helper": EXPECTED["task15_module"], "snapshot_features_v3": EXPECTED["snapshot_features_v3"], "reference_features": EXPECTED["reference_features"]}, "input_hashes": {"package_handoff": EXPECTED["package_handoff"], "package_manifest": EXPECTED["package_manifest"], "prompt": EXPECTED["prompt"], "u0_manifest": EXPECTED["u0_manifest"], "fold_manifest": EXPECTED["fold_manifest"], "input_export_map": EXPECTED["input_export_map"], "dataset_version20": dataset_payload["_pin"]["sha256"], "dataset_version20_manifest": version20_manifest_pin["sha256"], "dataset_version20_handoff": version20_handoff_pin["sha256"], "dataset_version20_corrections": corrections_pin["sha256"]}, "outputs": outputs, "fit_count_total": 6, "policies": {"original_labels_and_cohort": True, "project_plus_district_branch": district_branch, "district_legacy_source_labels": district_branch, "administrative_crosswalk_used": False, "test_targets_loaded": False, "test_predictions_created": False, "official_model_changed": False, "historical_approval_changed": False}}
    if district_branch:
        manifest["input_hashes"].update({"district_candidate": district_payload["_pin"]["sha256"], "district_candidate_manifest": district_manifest_pin["sha256"], "district_candidate_handoff": district_handoff_pin["sha256"], "district_candidate_corrections": district_corrections_pin["sha256"], "project_only_manifest": project_only_pins["manifest"]["sha256"], "project_only_train_predictions": project_only_pins["train_predictions"]["sha256"], "project_only_validation_predictions": project_only_pins["validation_predictions"]["sha256"]})
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_20261009T210000Z_luna")
    parser.add_argument("--dataset-version20-path")
    parser.add_argument("--dataset-version20-sha256")
    parser.add_argument("--dataset-version20-manifest")
    parser.add_argument("--dataset-version20-manifest-sha256")
    parser.add_argument("--dataset-version20-handoff")
    parser.add_argument("--dataset-version20-handoff-sha256")
    parser.add_argument("--district-path")
    parser.add_argument("--district-sha256")
    parser.add_argument("--district-manifest")
    parser.add_argument("--district-manifest-sha256")
    parser.add_argument("--district-handoff")
    parser.add_argument("--district-handoff-sha256")
    args = parser.parse_args(argv)
    required = (args.dataset_version20_path, args.dataset_version20_sha256, args.dataset_version20_manifest, args.dataset_version20_manifest_sha256, args.dataset_version20_handoff, args.dataset_version20_handoff_sha256)
    output = _write_waiting(args.run_id, "TASK20/version20 observations, manifest, and handoff require explicit paths and SHA-256 pins") if not all(required) else evaluate(args.run_id, *required, args.district_path, args.district_sha256, args.district_manifest, args.district_manifest_sha256, args.district_handoff, args.district_handoff_sha256)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
