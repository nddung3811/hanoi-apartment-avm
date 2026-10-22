"""Build target-free validation/test query rows for the frozen 7,023 T00 model.

This projects only an explicit allowlist from the pinned pre-QA canonical source
and joins the already reviewed target-free GEO sidecar. It never decodes target
values and does not read Stage 1 QA covariates or dispositions.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.data_v2_safe_loader import (  # noqa: E402
    _decoded_string,
    _identity_value,
    _skip_value,
    _space,
    index_records,
)
from scripts.build_round2_extension_geo_parity import (  # noqa: E402
    GEO15,
    decode_whitelisted_fields,
    finite,
)
from avm.modeling.deployment_t00 import _ALLOWED_QUERY_KEYS  # noqa: E402


SOURCE = ROOT / (
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
)
PARTITIONS = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
GEO_SIDECAR = ROOT / (
    "reports/avm/round2_extension/run_20261012/geo_parity_attempt_001/"
    "heldout_geo_sidecar.jsonl"
)
TRUSTED_DEV = ROOT / (
    "reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1/"
    "cohort/development_rows.jsonl"
)
T00_BUNDLE = ROOT / (
    "reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1/"
    "cohort/full_fit_attempt_001/trusted_dev_t00_bundle.joblib"
)
OUT = ROOT / (
    "reports/avm/data_v2/run_20261013/heldout_query_packet_7023_v1"
)

EXPECTED_SHA256 = {
    "canonical_source": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "partitions": "88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c",
    "geo_sidecar": "eb506974d3839b0a1a1c7ad67b492a7ef93f1875c2b05684acb7994562a8fd15",
    "trusted_dev_rows": "b238ccbc36363c15271c1246bf9f9d11c20de7e594554f69f5b7aa08f4e3447d",
    "t00_bundle": "5ca7544e87521d1d6daefd4b2e02f4fa202899309420b3557b4f7c2f5bf47720",
}

IDENTITY_FIELDS = ("observation_id", "source_listing_id", "property_cluster_id")
BASE_COVARIATES = ("area_m2", "bedrooms", "bathrooms", "city", "district")
LOCKED_UNKNOWN_FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)
GEO_METADATA_FIELDS = (
    "project_id",
    "project_match_method",
    "project_match_confidence",
    "latitude",
    "longitude",
    "coordinate_quality",
    "coordinate_resolution_status",
    "geo_coordinate_source",
    "geo_point_id",
    "geo_provenance",
)
FORBIDDEN_KEY_NAMES = {
    "asking_price_vnd",
    "price_vnd",
    "target",
    "label",
    "asking_price",
    "total_price_vnd",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_id_hash(values: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def require_hash(name: str, path: Path) -> str:
    observed = sha256(path)
    expected = EXPECTED_SHA256[name]
    if observed != expected:
        raise ValueError(f"input_pin_mismatch:{name}:{observed}")
    return observed


def read_partition_scope() -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    payload = json.loads(PARTITIONS.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("partition_records_missing")
    heldout = [
        row for row in records if row.get("partition") in {"validation", "test"}
    ]
    counts = Counter(row["partition"] for row in heldout)
    if counts != Counter({"validation": 949, "test": 1242}):
        raise ValueError(f"heldout_partition_counts_mismatch:{dict(counts)}")
    required = {
        "observation_id",
        "partition",
        "property_cluster_id",
        "source_listing_id",
    }
    if any(set(row) != required for row in heldout):
        raise ValueError("partition_identity_schema_mismatch")
    by_id = {str(row["observation_id"]): row for row in heldout}
    if len(by_id) != len(heldout):
        raise ValueError("duplicate_heldout_observation_id")
    return heldout, by_id


def identity_only_jsonl(path: Path) -> list[dict[str, str | None]]:
    """Read only top-level identity string values; skip every other JSON value."""
    identities: list[dict[str, str | None]] = []
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            pos = _space(line, 0)
            if pos == len(line):
                continue
            if line[pos] != ord("{"):
                raise ValueError(f"trusted_dev_jsonl_row_not_object:{line_number}")
            row: dict[str, str | None] = {}
            pos = _space(line, pos + 1)
            if line[pos] != ord("}"):
                while True:
                    key, pos = _decoded_string(line, pos)
                    pos = _space(line, pos)
                    if line[pos] != ord(":"):
                        raise ValueError(f"trusted_dev_jsonl_invalid_colon:{line_number}")
                    pos = _space(line, pos + 1)
                    if key in IDENTITY_FIELDS:
                        if key in row:
                            raise ValueError(f"trusted_dev_duplicate_identity_key:{line_number}")
                        row[key], pos = _identity_value(line, pos)
                    else:
                        pos = _skip_value(line, pos)
                    pos = _space(line, pos)
                    if line[pos] == ord("}"):
                        break
                    if line[pos] != ord(","):
                        raise ValueError(f"trusted_dev_jsonl_invalid_separator:{line_number}")
                    pos = _space(line, pos + 1)
            if set(row) != set(IDENTITY_FIELDS) or any(not row.get(k) for k in IDENTITY_FIELDS):
                raise ValueError(f"trusted_dev_identity_missing:{line_number}")
            identities.append(row)
    if len(identities) != 7023 or len({r["observation_id"] for r in identities}) != 7023:
        raise ValueError("trusted_dev_identity_count_or_uniqueness_mismatch")
    return identities


def load_geo_sidecar(scope_ids: set[str]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with GEO_SIDECAR.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            forbidden = set(row) & FORBIDDEN_KEY_NAMES
            if forbidden:
                raise ValueError(f"geo_sidecar_contains_target_key:{line_number}")
            obs = str(row.get("observation_id"))
            if obs not in scope_ids:
                raise ValueError(f"geo_sidecar_extra_id:{obs}")
            if obs in rows:
                raise ValueError(f"geo_sidecar_duplicate_id:{obs}")
            rows[obs] = row
    if set(rows) != scope_ids:
        raise ValueError("geo_sidecar_scope_id_mismatch")
    return rows


def geo_source_mismatches(
    source_row: dict[str, Any], geo_row: dict[str, Any]
) -> list[str]:
    mismatches = []
    for field in GEO_METADATA_FIELDS:
        if source_row.get(field) != geo_row.get(field):
            mismatches.append(field)
    geo_values = geo_row.get("geo_values")
    if not isinstance(geo_values, dict) or set(geo_values) != set(GEO15):
        return mismatches + ["geo_values_schema"]
    for field in GEO15:
        source_value = source_row.get(field)
        source_value = source_value if finite(source_value) else None
        if source_value != geo_values[field]:
            mismatches.append(field)
    return mismatches


def build() -> dict[str, Any]:
    if OUT.exists():
        raise FileExistsError("heldout_query_packet_attempt_exists")
    source_hash = require_hash("canonical_source", SOURCE)
    partitions_hash = require_hash("partitions", PARTITIONS)
    geo_hash = require_hash("geo_sidecar", GEO_SIDECAR)
    dev_hash = require_hash("trusted_dev_rows", TRUSTED_DEV)
    bundle_hash = require_hash("t00_bundle", T00_BUNDLE)

    heldout_rows, heldout_by_id = read_partition_scope()
    heldout_ids = set(heldout_by_id)
    geo_by_id = load_geo_sidecar(heldout_ids)

    source_indices = index_records(SOURCE)
    source_by_id: dict[str, dict[str, Any]] = {}
    identity_by_id: dict[str, dict[str, str | None]] = {}
    with SOURCE.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for item in source_indices:
                obs = item.identity.get("observation_id")
                if obs not in heldout_ids:
                    continue
                if obs in source_by_id:
                    raise ValueError(f"canonical_source_duplicate_observation:{obs}")
                expected_identity = heldout_by_id[obs]
                actual_identity = {
                    field: item.identity.get(field) for field in IDENTITY_FIELDS
                }
                if any(
                    actual_identity[field] != expected_identity[field]
                    for field in IDENTITY_FIELDS
                ):
                    raise ValueError(f"canonical_source_identity_mismatch:{obs}")
                # This helper decodes only HELDOUT_FIELDS. All target and other
                # non-allowlisted values are skipped as raw byte spans.
                source_by_id[obs] = decode_whitelisted_fields(data, item)
                identity_by_id[obs] = actual_identity
    if set(source_by_id) != heldout_ids:
        raise ValueError("canonical_source_exact_scope_mismatch")

    dev_identities = identity_only_jsonl(TRUSTED_DEV)
    dev_observation_ids = {str(row["observation_id"]) for row in dev_identities}
    dev_listing_ids = {str(row["source_listing_id"]) for row in dev_identities}
    dev_cluster_ids = {str(row["property_cluster_id"]) for row in dev_identities}

    heldout_listing_ids = {str(row["source_listing_id"]) for row in heldout_rows}
    heldout_cluster_ids = {str(row["property_cluster_id"]) for row in heldout_rows}
    if dev_observation_ids & heldout_ids:
        raise ValueError("trusted_dev_heldout_observation_overlap")
    if dev_listing_ids & heldout_listing_ids:
        raise ValueError("trusted_dev_heldout_listing_overlap")
    if dev_cluster_ids & heldout_cluster_ids:
        raise ValueError("trusted_dev_heldout_cluster_overlap")

    val_rows = [r for r in heldout_rows if r["partition"] == "validation"]
    test_rows = [r for r in heldout_rows if r["partition"] == "test"]
    for identity_name in ("source_listing_id", "property_cluster_id"):
        left = {str(row[identity_name]) for row in val_rows}
        right = {str(row[identity_name]) for row in test_rows}
        if left & right:
            raise ValueError(f"validation_test_{identity_name}_overlap")

    inference_rows: list[dict[str, Any]] = []
    partition_rows: list[dict[str, str]] = []
    geo_mismatch_count = 0
    missing_counts: Counter[str] = Counter()
    for membership in heldout_rows:
        obs = str(membership["observation_id"])
        source_row = source_by_id[obs]
        geo_row = geo_by_id[obs]
        mismatch = geo_source_mismatches(source_row, geo_row)
        if mismatch:
            geo_mismatch_count += 1
            raise ValueError(f"reviewed_geo_source_mismatch:{obs}:{','.join(mismatch)}")

        row: dict[str, Any] = {
            "observation_id": obs,
            "source_listing_id": str(membership["source_listing_id"]),
            "property_cluster_id": str(membership["property_cluster_id"]),
            "area_m2": source_row.get("area_m2"),
            "bedrooms": source_row.get("bedrooms"),
            "bathrooms": source_row.get("bathrooms"),
            "city": source_row.get("city"),
            "district": source_row.get("district"),
            "project_id": source_row.get("project_id"),
            **{field: None for field in LOCKED_UNKNOWN_FIELDS},
            "_geo_values": dict(geo_row["geo_values"]),
        }
        area = row["area_m2"]
        if isinstance(area, bool) or not isinstance(area, (int, float)):
            raise ValueError(f"invalid_canonical_area:{obs}")
        if not math.isfinite(float(area)) or float(area) <= 0:
            raise ValueError(f"invalid_canonical_area:{obs}")
        for numeric in ("bedrooms", "bathrooms"):
            value = row[numeric]
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"invalid_canonical_numeric:{numeric}:{obs}")
        for category in ("city", "district", "project_id"):
            value = row[category]
            if value is not None and not isinstance(value, str):
                raise ValueError(f"invalid_canonical_category:{category}:{obs}")
        if set(row) != _ALLOWED_QUERY_KEYS:
            raise ValueError(f"inference_contract_keys_mismatch:{obs}")
        if set(row) & FORBIDDEN_KEY_NAMES:
            raise ValueError(f"query_packet_target_key:{obs}")
        if any(row[field] is not None for field in LOCKED_UNKNOWN_FIELDS):
            raise ValueError(f"locked_unknown_semantics_not_null:{obs}")
        for field in BASE_COVARIATES:
            missing_counts[field] += int(row.get(field) is None)
        for field in GEO15:
            missing_counts[f"_geo_values.{field}"] += int(
                row["_geo_values"].get(field) is None
            )
        inference_rows.append(row)
        partition_rows.append(
            {
                "observation_id": obs,
                "source_listing_id": str(membership["source_listing_id"]),
                "property_cluster_id": str(membership["property_cluster_id"]),
                "partition": str(membership["partition"]),
            }
        )

    if len(inference_rows) != 2191:
        raise ValueError("heldout_query_row_count_mismatch")
    if len({row["observation_id"] for row in inference_rows}) != 2191:
        raise ValueError("heldout_query_observation_uniqueness_mismatch")
    if geo_mismatch_count:
        raise ValueError("reviewed_geo_parity_check_failed")

    OUT.mkdir(parents=True, exist_ok=False)
    query_path = OUT / "targetfree_inference_rows.jsonl"
    partition_path = OUT / "partition_provenance.jsonl"
    with query_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in inference_rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
    with partition_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in partition_rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n"
            )

    query_ids = {row["observation_id"] for row in inference_rows}
    partition_ids = {row["observation_id"] for row in partition_rows}
    if query_ids != partition_ids or query_ids != heldout_ids:
        raise ValueError("query_partition_id_set_mismatch")

    result = {
        "schema_version": "avm.t00.targetfree-heldout-query-packet.v1",
        "status": "TARGET_FREE_QUERY_PACKET_FROZEN_NO_PREDICTION",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "validation": len(val_rows),
            "test": len(test_rows),
            "total": len(inference_rows),
            "sorted_observation_ids_sha256": canonical_id_hash(query_ids),
            "partition_source_order_observation_ids_sha256": hashlib.sha256(
                "\n".join(str(row["observation_id"]) for row in heldout_rows).encode("utf-8")
            ).hexdigest(),
        },
        "inputs": {
            "canonical_source_path": SOURCE.relative_to(ROOT).as_posix(),
            "canonical_source_sha256": source_hash,
            "partition_manifest_path": PARTITIONS.relative_to(ROOT).as_posix(),
            "partition_manifest_sha256": partitions_hash,
            "reviewed_geo_sidecar_path": GEO_SIDECAR.relative_to(ROOT).as_posix(),
            "reviewed_geo_sidecar_sha256": geo_hash,
            "trusted_dev_identity_source_path": TRUSTED_DEV.relative_to(ROOT).as_posix(),
            "trusted_dev_identity_source_sha256": dev_hash,
            "frozen_t00_bundle_path": T00_BUNDLE.relative_to(ROOT).as_posix(),
            "frozen_t00_bundle_sha256": bundle_hash,
        },
        "outputs": {
            "inference_rows_path": query_path.relative_to(ROOT).as_posix(),
            "inference_rows_sha256": sha256(query_path),
            "partition_provenance_path": partition_path.relative_to(ROOT).as_posix(),
            "partition_provenance_sha256": sha256(partition_path),
        },
        "contract": {
            "logical_feature_width": 34,
            "runtime_query_key_count": len(_ALLOWED_QUERY_KEYS),
            "runtime_query_keys": sorted(_ALLOWED_QUERY_KEYS),
            "reference_comparable_slots": "not materialized; derive only at inference from the frozen 7,023-row bundle after identity exclusions",
            "locked_semantic_fields": {field: None for field in LOCKED_UNKNOWN_FIELDS},
            "geo_feature_count": len(GEO15),
            "geo_fields": list(GEO15),
        },
        "checks": {
            "exact_scope_rows": len(inference_rows) == 2191,
            "exact_scope_id_set": query_ids == heldout_ids,
            "unique_observation_ids": len(query_ids) == 2191,
            "source_listing_and_cluster_match_partition_manifest": True,
            "zero_overlap_with_frozen_7_023_listing_and_cluster_ids": True,
            "zero_validation_test_listing_and_cluster_overlap": True,
            "geo_values_and_location_mapping_match_canonical_source": True,
            "geo_mismatched_rows": 0,
            "no_target_values_decoded": True,
            "no_target_keys_in_query_rows": True,
            "no_stage1_qa_covariates_or_dispositions_used": True,
            "no_predictions_or_scoring_run": True,
        },
        "covariate_missing_counts": dict(sorted(missing_counts.items())),
        "source_projection": {
            "method": "identity-first index then decode only explicit target-independent feature allowlist; skip every other value without JSON decoding",
            "canonical_rows_joined": len(source_by_id),
            "geo_rows_joined": len(geo_by_id),
            "target_keys_decoded": [],
            "stage1_qa_inputs": [],
        },
        "entrypoint": {
            "script_path": Path(__file__).relative_to(ROOT).as_posix(),
            "script_sha256": sha256(Path(__file__)),
        },
    }
    manifest_path = OUT / "query_packet_manifest.json"
    manifest_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
