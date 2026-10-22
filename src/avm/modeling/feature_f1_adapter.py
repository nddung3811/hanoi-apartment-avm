"""Strict adapter from the nested F1 artifact to the accepted modeling view.

This adapter copies core values from the pinned modeling view, joins only on
observation_id, and retains the complete F1 source feature objects as audit
provenance. It fails closed on unrecognized non-missing status/confidence pairs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

F1_RUN_ID = "run_20261006T102009Z"
F1_ROOT = Path("reports/avm/coordination_v115/feature_f1") / F1_RUN_ID
MODELING_VIEW_PATH = Path(
    "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json"
)
COHORT_PATH = Path(
    "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
)
CANDIDATE_ROOT = Path(
    "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895"
)
PROJECT_SOURCE_PATH = Path(
    "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json"
)

EXPECTED_SHA256 = {
    "modeling_view": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    "snapshot_cohort": (
        "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826"
    ),
    "candidate_manifest": (
        "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004"
    ),
    "candidate_dataset": (
        "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
    ),
    "project_source_records": (
        "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d"
    ),
    "feature_view": "5f4c8a5265762a62109209352737cdff4d731cfd1a19b18af59eaad1f8a4aeb4",
    "contract": "33d604a9405be20483b197fed8bbad73acd2cca8806d866f1954e41e7a48ebbe",
    "coverage": "dec6a68b26d5f7495d3591b0a552e9a2370b390e2b9e5b4501837ec44978d5a4",
    "source_conflicts": (
        "f514915f8dc241e14cca86f33a59b4066400bfc2ae5544b1cab9ab75b49939fa"
    ),
}

CORE_VALUE_FIELDS = (
    "area_m2",
    "bedrooms",
    "bathrooms",
    "city",
    "district",
)
F1A_FIELDS = (
    "listing_floor_claim",
    "listing_furnishing_claim",
    "listing_legal_claim",
    "listing_entrance_orientation",
    "listing_balcony_orientation",
    "area_basis",
)
F1B_FIELDS = F1A_FIELDS + (
    "project_id",
    "project_building_tower_key",
    "train_project_cluster_support_log1p",
)
FEATURE_SETS = {"F1a": list(F1A_FIELDS), "F1b": list(F1B_FIELDS)}

# Status and confidence are exact source contract values. The only accepted
# low-confidence value is kept in provenance and withheld from model values.
ACCEPTED = {
    "listing_floor_claim": {
        "source_listing_floor_number": ("medium", "categorical_claim"),
        "source_listing_ground_floor_claim": ("medium", "categorical_claim"),
        "source_listing_mezzanine_claim": ("medium", "categorical_claim"),
        "source_listing_basement_claim": ("medium", "categorical_claim"),
        "source_listing_qualitative_floor_band": ("low", "policy_filtered"),
    },
    "listing_furnishing_claim": {
        "source_listing_furnishing_claim": ("medium", "categorical_claim"),
    },
    "listing_legal_claim": {
        "ad_claim_only_unverified": ("medium", "categorical_claim"),
    },
    "listing_entrance_orientation": {
        "source_listing_compass_claim": ("high", "categorical_claim"),
    },
    "listing_balcony_orientation": {
        "source_listing_compass_claim": ("high", "categorical_claim"),
    },
    "area_basis": {
        "explicit_area_basis_matched_to_observation_area": (
            "high",
            "categorical_claim",
        ),
    },
    "project_id": {
        "verified_explicit_project_href_and_project_record": (
            "high",
            "verified_project",
        ),
    },
    "project_building_tower_key": {
        "verified_project_scoped_tower_key": ("medium", "verified_tower"),
    },
}
NULL_STATUSES = {
    "missing_source_value",
    "unsupported_source_value",
    "source_value_contains_price_or_url",
    "floor_number_out_of_range",
    "unresolved_unsupported_floor_claim",
    "unresolved_unsupported_furnishing_claim",
    "conflicting_furnishing_claims",
    "unresolved_unsupported_legal_claim",
    "unresolved_unsupported_orientation_claim",
    "observation_area_missing",
    "observation_area_invalid",
    "no_explicit_area_basis_for_observation_area",
    "conflicting_area_basis_for_observation_area",
    "project_id_or_source_unverified",
    "verified_project_id_required",
    "unresolved_unsupported_building_tower_claim",
    "multiple_building_tower_codes",
    "listing_source_conflict",
    "listing_snapshot_unverified",
    "project_id_unverified",
    "verified_project_unseen_in_train",
    "verified_project_seen_in_train",
}
EVIDENCE_ADDED_AFTER_ID = {
    "listing_legal_claim": {"verified_legal_status"},
    "area_basis": {"matched_to_observation_area"},
    "project_building_tower_key": {"source_field"},
    "train_project_cluster_support_log1p": {
        "cohort_sha256",
        "train_distinct_cluster_count",
        "source_cluster_ids_sha256",
    },
}


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(root: Path, path: Path) -> Any:
    return json.loads((root / path).read_text(encoding="utf-8"))


def _require_sha(path: Path, expected: str, label: str) -> None:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {actual}")


def validate_pinned_inputs(root: Path) -> dict[str, Any]:
    """Verify immutable inputs, accepted artifacts, source snapshots and code."""
    artifact_dir = root / F1_ROOT
    manifest = _read_json(root, F1_ROOT / "manifest.json")
    if manifest.get("run_id") != F1_RUN_ID:
        raise ValueError("F1 run_id mismatch")
    source_integrity = manifest.get("source_snapshot_integrity", {})
    listing_integrity = source_integrity.get("listing", {})
    project_integrity = source_integrity.get("project", {})
    if any(
        listing_integrity.get(key) != 0
        for key in ("missing_path", "missing_file", "hash_mismatch")
    ):
        raise ValueError("Pinned F1 manifest reports listing snapshot integrity errors")
    if any(
        project_integrity.get(key) != 0
        for key in ("missing_file", "hash_mismatch", "duplicate_id")
    ):
        raise ValueError("Pinned F1 manifest reports project snapshot integrity errors")
    expected_paths = {
        "modeling_view": root / MODELING_VIEW_PATH,
        "snapshot_cohort": root / COHORT_PATH,
        "candidate_manifest": root / CANDIDATE_ROOT / "manifest.json",
        "candidate_dataset": root / CANDIDATE_ROOT / "modeling_dataset.json",
        "project_source_records": root / PROJECT_SOURCE_PATH,
        "feature_view": artifact_dir / "feature_view.json",
        "contract": artifact_dir / "contract.json",
        "coverage": artifact_dir / "coverage.json",
        "source_conflicts": artifact_dir / "source_conflicts.json",
    }
    for key, path in expected_paths.items():
        _require_sha(path, EXPECTED_SHA256[key], key)
    manifest_hashes = manifest.get("input_sha256", {})
    manifest_key_map = {
        "modeling_view": "modeling_view_sha256",
        "snapshot_cohort": "snapshot_cohort_sha256",
        "candidate_manifest": "candidate_manifest_sha256",
        "candidate_dataset": "candidate_dataset_sha256",
        "project_source_records": "project_source_records_sha256",
    }
    for key, manifest_key in manifest_key_map.items():
        if manifest_hashes.get(manifest_key) != EXPECTED_SHA256[key]:
            raise ValueError(f"F1 manifest {manifest_key} mismatch")
    declared_outputs = manifest.get("outputs", {})
    for key in ("feature_view", "contract", "coverage", "source_conflicts"):
        declared = declared_outputs.get(key, {})
        if declared.get("sha256") != EXPECTED_SHA256[key]:
            raise ValueError(f"F1 manifest output hash mismatch: {key}")
    for name, descriptor in manifest.get("code_artifacts", {}).items():
        code_path = root / descriptor["path"]
        _require_sha(code_path, descriptor["sha256"], f"F1 code artifact {name}")

    modeling_view = _read_json(root, MODELING_VIEW_PATH)
    cohort = _read_json(root, COHORT_PATH)
    feature_view = _read_json(root, F1_ROOT / "feature_view.json")
    contract = _read_json(root, F1_ROOT / "contract.json")
    conflicts = _read_json(root, F1_ROOT / "source_conflicts.json")
    if (
        feature_view.get("input_hashes", {}).get("modeling_view_sha256")
        != EXPECTED_SHA256["modeling_view"]
    ):
        raise ValueError("F1 feature view modeling_view hash mismatch")
    if (
        feature_view.get("input_hashes", {}).get("snapshot_cohort_sha256")
        != EXPECTED_SHA256["snapshot_cohort"]
    ):
        raise ValueError("F1 feature view cohort hash mismatch")
    if feature_view.get("feature_sets") != FEATURE_SETS:
        raise ValueError("F1 feature-set schema mismatch")
    if contract.get("schema_version") != "avm-feature-f1-contract-v1":
        raise ValueError("Unsupported F1 contract")
    if contract.get("feature_sets") != FEATURE_SETS:
        raise ValueError("F1 contract feature-set mismatch")
    if (
        conflicts.get("schema_version") != "avm-feature-f1-source-conflicts-v1"
        or conflicts.get("count") != 0
        or conflicts.get("records") != []
    ):
        raise ValueError("F1 source conflict artifact is not empty")
    if feature_view.get("target_included") is not False:
        raise ValueError("F1 source artifact must not contain target")
    if feature_view.get("price_text_or_url_included") is not False:
        raise ValueError("F1 source artifact must not contain price/text/URL")

    rows = feature_view.get("records")
    if not isinstance(rows, list):
        raise ValueError("F1 feature records are missing")
    evidence_files: dict[str, str] = {}
    for row in rows:
        features = row.get("features")
        if not isinstance(features, dict) or set(features) != set(F1B_FIELDS):
            raise ValueError(
                f"Unexpected nested F1 feature schema: {row.get('observation_id')}"
            )
        for name, item in features.items():
            if not isinstance(item, dict):
                raise ValueError(f"Invalid F1 feature object: {name}")
            evidence = item.get("evidence")
            if not isinstance(evidence, dict):
                raise ValueError(
                    f"Missing evidence object: {row.get('observation_id')} {name}"
                )
            evidence_id = evidence.get("evidence_id")
            post_id_fields = EVIDENCE_ADDED_AFTER_ID.get(name, set())
            evidence_without_id = {
                key: value
                for key, value in evidence.items()
                if key != "evidence_id" and key not in post_id_fields
            }
            if evidence_id != canonical_sha256(evidence_without_id):
                raise ValueError(
                    f"Evidence ID hash mismatch: {row.get('observation_id')} {name}"
                )
            path_fields = (
                ("snapshot_path", "snapshot_sha256"),
                ("listing_snapshot_path", "listing_snapshot_sha256"),
                ("project_snapshot_path", "project_snapshot_sha256"),
            )
            for path_key, hash_key in path_fields:
                relative_path = evidence.get(path_key)
                expected_hash = evidence.get(hash_key)
                if relative_path is None:
                    continue
                if not isinstance(relative_path, str) or not isinstance(
                    expected_hash, str
                ):
                    raise ValueError("Incomplete source snapshot evidence")
                if len(expected_hash) != 64 or any(
                    character not in "0123456789abcdef" for character in expected_hash
                ):
                    raise ValueError("Malformed source snapshot SHA-256")
                normalized = Path(relative_path.replace("\\", "/"))
                if normalized.is_absolute() or ".." in normalized.parts:
                    raise ValueError("Source evidence path is outside repository")
                path_text = normalized.as_posix()
                prior = evidence_files.get(path_text)
                if prior is not None and prior != expected_hash:
                    raise ValueError(
                        f"Conflicting hashes for evidence path: {path_text}"
                    )
                evidence_files[path_text] = expected_hash
    return {
        "modeling_view": modeling_view,
        "cohort": cohort,
        "feature_view": feature_view,
        "contract": contract,
        "manifest": manifest,
        "f1_manifest_sha256": file_sha256(root / F1_ROOT / "manifest.json"),
        "evidence_file_count": len(evidence_files),
        "evidence_index_sha256": canonical_sha256(evidence_files),
        "source_snapshot_integrity_source": (
            "pinned F1 manifest upstream audit; paths and hashes cross-checked "
            "against nested feature evidence"
        ),
    }


def _unique_rows(rows: Any, label: str) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError(f"{label} records must be a list")
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} row must be an object")
        observation_id = row.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError(f"{label} observation_id is missing")
        if observation_id in output:
            raise ValueError(f"Duplicate {label} observation_id: {observation_id}")
        output[observation_id] = row
    return output


def _cohort_membership(
    cohort: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    partitions = cohort.get("partitions")
    if not isinstance(partitions, dict):
        raise ValueError("Cohort partitions are missing")
    b_by_part: dict[str, list[str]] = {}
    a_by_part: dict[str, set[str]] = {}
    all_b: set[str] = set()
    for part in ("train", "validation", "test"):
        block = partitions.get(part)
        if not isinstance(block, dict):
            raise ValueError(f"Missing cohort partition {part}")
        b_ids, a_ids = block.get("b_ids"), block.get("a_ids")
        if not isinstance(b_ids, list) or not isinstance(a_ids, list):
            raise ValueError(f"Missing A/B IDs for {part}")
        if len(b_ids) != len(set(b_ids)) or len(a_ids) != len(set(a_ids)):
            raise ValueError(f"Duplicate cohort IDs for {part}")
        if not set(a_ids).issubset(b_ids) or all_b.intersection(b_ids):
            raise ValueError(f"Invalid cohort membership for {part}")
        all_b.update(b_ids)
        b_by_part[part] = list(b_ids)
        a_by_part[part] = set(a_ids)
    if len(all_b) != cohort.get("eligible_rows"):
        raise ValueError("Cohort B membership count mismatch")
    return b_by_part, a_by_part


def _as_value_category(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        if not all(isinstance(item, str) for item in value):
            raise ValueError("List category values must be strings")
        return "|".join(sorted(value))
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise ValueError("Unsupported F1 model value type")
    return str(value)


def _validate_feature(
    name: str, item: dict[str, Any], observation_id: str
) -> tuple[Any, str]:
    value = item.get("value")
    confidence = item.get("confidence")
    status = item.get("resolution_status")
    source = item.get("source")
    evidence = item["evidence"]
    if not isinstance(source, str) or not source:
        raise ValueError(f"F1 source missing: {observation_id} {name}")
    if evidence.get("source_observation_id") != observation_id:
        raise ValueError(f"Evidence observation mismatch: {observation_id} {name}")
    if not isinstance(evidence.get("evidence_id"), str):
        raise ValueError(f"Evidence ID missing: {observation_id} {name}")
    if name == "train_project_cluster_support_log1p":
        if status not in {
            "verified_project_seen_in_train",
            "verified_project_unseen_in_train",
            "project_id_unverified",
        }:
            raise ValueError(f"Unrecognized source support status: {observation_id}")
        if status == "project_id_unverified":
            if confidence != "none" or value is not None:
                raise ValueError(
                    f"Unverified source support must be null: {observation_id}"
                )
        elif (
            confidence != "high"
            or isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
            or float(value) < 0
        ):
            raise ValueError(f"Invalid source support provenance: {observation_id}")
        return None, "recomputed_per_fit"
    if status in ACCEPTED.get(name, {}):
        expected_confidence, treatment = ACCEPTED[name][status]
        if confidence != expected_confidence:
            raise ValueError(
                f"Unexpected confidence: {observation_id} {name} {confidence}"
            )
        if value is None:
            raise ValueError(f"Accepted status has null value: {observation_id} {name}")
        if name == "listing_floor_claim" and status == "source_listing_floor_number":
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not (0 <= value <= 150)
            ):
                raise ValueError(f"Invalid numeric floor category: {observation_id}")
        if name == "listing_legal_claim":
            if not isinstance(value, list) or not value:
                raise ValueError(f"Invalid advertised legal claim: {observation_id}")
            if item.get("verified_legal_status") is True:
                raise ValueError("Listing advertising cannot verify legal status")
        if name == "project_id":
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    "Verified project identifier must be a category string"
                )
            for field in (
                "listing_snapshot_path",
                "listing_snapshot_sha256",
                "project_snapshot_path",
                "project_snapshot_sha256",
                "project_source_id",
            ):
                if not evidence.get(field):
                    raise ValueError(
                        f"Verified project evidence is incomplete: {field}"
                    )
        if name == "project_building_tower_key":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Tower key must be a category string")
        return (
            None if treatment == "policy_filtered" else _as_value_category(value)
        ), treatment
    if status in NULL_STATUSES:
        if value is not None:
            raise ValueError(f"Null status carries a value: {observation_id} {name}")
        if confidence != "none":
            raise ValueError(
                f"Null feature confidence must be none: {observation_id} {name}"
            )
        return None, "source_missing_or_unresolved"
    raise ValueError(f"Unrecognized F1 status: {observation_id} {name} {status!r}")


def _coverage(
    records: list[dict[str, Any]], fields: tuple[str, ...], *, raw: bool
) -> dict[str, Any]:
    def group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for feature in fields:
            if feature == "train_project_cluster_support_log1p":
                result[feature] = {
                    "rows": len(rows),
                    "present": None,
                    "missing": None,
                    "policy_filtered": 0,
                    "schema_loss": 0,
                    "status": "recomputed_per_fit_from_unique_property_clusters",
                }
                continue
            value_key = "f1_provenance" if raw else "f1_values"
            statuses = Counter()
            present = 0
            filtered = 0
            for row in rows:
                if raw:
                    item = row[value_key][feature]
                    value = item.get("value")
                    status = item.get("resolution_status")
                else:
                    value = row[value_key][feature]
                    status = row["f1_adaptation"][feature]["resolution_status"]
                    if row["f1_adaptation"][feature]["treatment"] == "policy_filtered":
                        filtered += 1
                present += value is not None
                statuses[str(status)] += 1
            raw_present = present
            schema_loss = 0
            if not raw:
                source_present = sum(
                    row["f1_provenance"][feature].get("value") is not None
                    for row in rows
                )
                schema_loss = source_present - present - filtered
                if schema_loss < 0:
                    raise AssertionError("Coverage accounting produced a negative loss")
                raw_present = source_present
            result[feature] = {
                "rows": len(rows),
                "source_present": raw_present,
                "present": present,
                "missing": len(rows) - present,
                "policy_filtered": filtered,
                "schema_loss": schema_loss,
                "status_counts": dict(sorted(statuses.items())),
            }
        return result

    by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_city[str(row.get("city") or "__MISSING_CITY__")].append(row)
    by_partition = {
        part: group([row for row in records if row["partition"] == part])
        for part in ("train", "validation", "test")
    }
    return {
        "overall": group(records),
        "by_partition": by_partition,
        "by_city": {city: group(rows) for city, rows in sorted(by_city.items())},
    }


def _string_set_sha256(values: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def adapt_modeling_view(
    modeling_view: dict[str, Any], cohort: dict[str, Any], feature_view: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join accepted F1 claims onto immutable modeling rows by observation_id."""
    model_rows = _unique_rows(modeling_view.get("records"), "modeling_view")
    f1_rows = _unique_rows(feature_view.get("records"), "feature_view")
    b_by_part, a_by_part = _cohort_membership(cohort)
    expected_ids = {
        observation_id for ids in b_by_part.values() for observation_id in ids
    }
    if set(f1_rows) != expected_ids:
        raise ValueError("F1 observation IDs do not exactly match cohort B")
    if not expected_ids.issubset(model_rows):
        raise ValueError("Modeling view is missing cohort B observations")
    adapted: list[dict[str, Any]] = []
    for partition in ("train", "validation", "test"):
        for observation_id in b_by_part[partition]:
            source = model_rows[observation_id]
            source_f1 = f1_rows[observation_id]
            if source_f1.get("partition") != partition:
                raise ValueError(f"F1 partition mismatch: {observation_id}")
            if source_f1.get("in_A_subset") is not (
                observation_id in a_by_part[partition]
            ):
                raise ValueError(f"F1 A membership mismatch: {observation_id}")
            if source_f1.get("in_B_subset") is not True:
                raise ValueError(f"F1 B membership mismatch: {observation_id}")
            if source_f1.get("lineage", {}).get("source_listing_id") != str(
                source.get("source_listing_id") or ""
            ):
                raise ValueError(f"F1 listing identity mismatch: {observation_id}")
            base = source_f1.get("base_features")
            if not isinstance(base, dict):
                raise ValueError(f"F1 base features missing: {observation_id}")
            for field in CORE_VALUE_FIELDS:
                if base.get(field) != source.get(field):
                    raise ValueError(
                        f"F1 core base value mismatch: {observation_id} {field}"
                    )
            nested = source_f1.get("features", {})
            if set(nested) != set(F1B_FIELDS):
                raise ValueError(f"Unexpected feature schema: {observation_id}")
            values: dict[str, Any] = {}
            adaptation: dict[str, Any] = {}
            for name in F1B_FIELDS:
                item = nested[name]
                value, treatment = _validate_feature(name, item, observation_id)
                values[name] = value
                adaptation[name] = {
                    "resolution_status": item.get("resolution_status"),
                    "confidence": item.get("confidence"),
                    "treatment": treatment,
                }
            project_verified = values.get("project_id") is not None
            support_status = nested["train_project_cluster_support_log1p"].get(
                "resolution_status"
            )
            if project_verified == (support_status == "project_id_unverified"):
                raise ValueError(
                    "F1 support status conflicts with project verification: "
                    f"{observation_id}"
                )
            if (
                values.get("project_building_tower_key") is not None
                and not project_verified
            ):
                raise ValueError(
                    f"Tower has no verified parent project: {observation_id}"
                )

            row = copy.deepcopy(source)
            row["partition"] = partition
            row["in_A_subset"] = observation_id in a_by_part[partition]
            row["in_B_subset"] = True
            row["f1_values"] = values
            row["f1_provenance"] = {
                name: copy.deepcopy(nested[name]) for name in F1B_FIELDS
            }
            row["f1_adaptation"] = adaptation
            row["f1_verified_legal_status"] = False
            adapted.append(row)
    if len(adapted) != len(expected_ids) or len(
        {row["observation_id"] for row in adapted}
    ) != len(adapted):
        raise ValueError("Adapted join cardinality is not one row per cohort B ID")
    b_train_clusters: dict[str, set[str]] = defaultdict(set)
    for row in adapted:
        project_id = row["f1_values"].get("project_id")
        cluster = row.get("property_cluster_id")
        if row["partition"] == "train" and project_id is not None:
            if not isinstance(cluster, str) or not cluster:
                raise ValueError(
                    "Verified project training row has no property cluster"
                )
            b_train_clusters[project_id].add(cluster)
    source_cohort_sha256 = feature_view.get("input_hashes", {}).get(
        "snapshot_cohort_sha256"
    )
    for row in adapted:
        project_id = row["f1_values"].get("project_id")
        source_support = row["f1_provenance"]["train_project_cluster_support_log1p"]
        evidence = source_support["evidence"]
        if evidence.get("cohort_sha256") != source_cohort_sha256:
            raise ValueError("F1 source support cohort hash mismatch")
        if project_id is None:
            expected_value = None
            expected_status = "project_id_unverified"
            expected_count = None
            expected_cluster_hash = None
        else:
            clusters = b_train_clusters.get(project_id, set())
            expected_count = len(clusters)
            expected_value = math.log1p(expected_count)
            expected_status = (
                "verified_project_seen_in_train"
                if expected_count
                else "verified_project_unseen_in_train"
            )
            expected_cluster_hash = _string_set_sha256(clusters)
        source_value = source_support.get("value")
        if (
            source_support.get("resolution_status") != expected_status
            or source_support.get("confidence")
            != ("high" if project_id is not None else "none")
            or source_support.get("evidence", {}).get("train_distinct_cluster_count")
            != expected_count
            or source_support.get("evidence", {}).get("source_cluster_ids_sha256")
            != expected_cluster_hash
        ):
            raise ValueError(
                f"F1 source support provenance mismatch: {row['observation_id']}"
            )
        if expected_value is None:
            if source_value is not None:
                raise ValueError("Unverified F1 source support value must be null")
        elif (
            not isinstance(source_value, int | float)
            or isinstance(source_value, bool)
            or not math.isclose(float(source_value), expected_value, rel_tol=1e-12)
        ):
            raise ValueError(
                f"F1 source support value mismatch: {row['observation_id']}"
            )
    before = _coverage(adapted, F1B_FIELDS, raw=True)
    after = _coverage(adapted, F1B_FIELDS, raw=False)
    if any(item["schema_loss"] != 0 for item in after["overall"].values()):
        raise ValueError("F1 adapter schema loss detected")
    return adapted, {
        "rows": len(adapted),
        "join_key": "observation_id",
        "join_cardinality": "one_to_one_exact_cohort_b",
        "cohort_b_ids_sha256": canonical_sha256(
            [row["observation_id"] for row in adapted]
        ),
        "before_adapter": before,
        "after_adapter": after,
        "base_value_fields_verified": list(CORE_VALUE_FIELDS),
        "base_city_district_copied_verbatim": True,
        "target_and_partition_source": "accepted_modeling_view_and_frozen_cohort",
        "low_confidence_floor_policy": (
            "retain nested source and provenance; withhold value from model"
        ),
        "support_policy": (
            "discard artifact-level support value; recompute unique-cluster "
            "support per fit"
        ),
    }


def add_fit_scoped_project_support(
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    *,
    fit_scope: str,
    cohort_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach log1p support computed from unique fit clusters only."""
    projects_by_cluster: dict[str, set[str]] = defaultdict(set)
    clusters_by_project: dict[str, set[str]] = defaultdict(set)
    fit_clusters: set[str] = set()
    for row in fit_rows:
        cluster = row.get("property_cluster_id")
        project_id = row.get("f1_values", {}).get("project_id")
        if not isinstance(cluster, str) or not cluster:
            raise ValueError("Support fit row is missing property_cluster_id")
        fit_clusters.add(cluster)
        if project_id is not None:
            projects_by_cluster[cluster].add(project_id)
            clusters_by_project[project_id].add(cluster)
    if any(len(projects) > 1 for projects in projects_by_cluster.values()):
        raise ValueError("One fit cluster maps to multiple verified project IDs")
    counts = Counter(
        {
            project_id: len(clusters)
            for project_id, clusters in clusters_by_project.items()
        }
    )
    fit_id_hash = canonical_sha256(sorted(row["observation_id"] for row in fit_rows))
    cluster_hash = canonical_sha256(sorted(fit_clusters))
    output = []
    for row in query_rows:
        copied = copy.deepcopy(row)
        project_id = copied.get("f1_values", {}).get("project_id")
        if project_id is None:
            value, status, count = None, "project_id_unverified", None
        else:
            count = counts.get(project_id, 0)
            value = math.log1p(count)
            status = (
                "verified_project_seen_in_fit"
                if count
                else "verified_project_unseen_in_fit"
            )
        evidence = {
            "cohort_sha256": cohort_sha256,
            "fit_scope": fit_scope,
            "fit_observation_ids_sha256": fit_id_hash,
            "source_cluster_ids_sha256": cluster_hash,
            "unique_project_cluster_count": count,
            "source_project_evidence_id": (
                copied.get("f1_provenance", {})
                .get("project_id", {})
                .get("evidence", {})
                .get("evidence_id")
                if project_id is not None
                else None
            ),
        }
        evidence["evidence_id"] = canonical_sha256(evidence)
        copied["f1_values"]["train_project_cluster_support_log1p"] = value
        copied["f1_provenance"]["train_project_cluster_support_log1p"] = {
            "value": value,
            "source": "verified_f1_project_id_unique_fit_clusters",
            "confidence": "high" if project_id is not None else "none",
            "resolution_status": status,
            "evidence": evidence,
        }
        copied["f1_adaptation"]["train_project_cluster_support_log1p"] = {
            "resolution_status": status,
            "confidence": "high" if project_id is not None else "none",
            "treatment": "recomputed_per_fit",
        }
        output.append(copied)
    return output, {
        "fit_scope": fit_scope,
        "fit_observation_count": len(fit_rows),
        "fit_cluster_count": len(fit_clusters),
        "verified_projects_in_fit": len(counts),
        "fit_observation_ids_sha256": fit_id_hash,
        "fit_cluster_ids_sha256": cluster_hash,
        "fit_project_cluster_counts_sha256": canonical_sha256(
            dict(sorted(counts.items()))
        ),
        "source": "unique property_cluster_id by verified F1 project_id",
    }
