"""Build the target-safe full-cohort candidate feature version for TASK24.

The pinned TASK21 train/validation records and feature rows are preserved. Test
rows are projected from the pinned adapted F1 view by a selective JSON reader
that never decodes target values or any unallowlisted fields.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import time
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

TASK_ID = "24_full_feature_version"
DELIVERY_ROOT = Path("reports/avm/coordination_v115/luna_delivery") / TASK_ID
DEFAULT_RUN_ID = "run_task24_full_feature_v1_luna"

TASK21_RUN = Path(
    "reports/avm/coordination_v115/luna_delivery/21_district_feature_version/"
    "run_20261009T223331Z_luna"
)
TASK21_MANIFEST_SHA256 = (
    "08411b5a71ec94b671f531e525843e980cf1bd422ad4a417a223430f5bbe32be"
)
TASK21_HANDOFF_SHA256 = (
    "09877d48b80a2e89c1828e9904d079c03da826b73c63d4ae49a45e2999c2f4d2"
)
TASK21_OBSERVATIONS_SHA256 = (
    "d0afe3e1f451dca73e0eb6375256376da3165286f0d68563ca57582ab5b99ef6"
)
TASK21_X_SHA256 = "f6ab5f38c7576afebc83558a8cd36bc43ae19340cea10922d327b93d50f4cb91"
TASK20_RUN = Path(
    "reports/avm/coordination_v115/luna_delivery/20_recovered_dataset_version/"
    "run_task20_task19_merge_v3"
)
TASK20_MANIFEST_SHA256 = (
    "dd0da5e70c57f202ccc43596240b56f6fd0d23f5ff52a3ca14a79e9fbace9c87"
)
TASK20_HANDOFF_SHA256 = (
    "18d2670f3ba27477d2b90a564955e78d38026afbb618f0a63170084a3cd8630d"
)
TASK20_OBSERVATIONS_SHA256 = (
    "a47216d074f29879003a1042072f239df6f366e2d643cd980d85e2181f7ae5a1"
)
UPSTREAM_BUNDLES = {
    "18": (
        Path(
            "reports/avm/coordination_v115/luna_delivery/18_source_linked_project_identity/run_20261009T203000Z_luna"
        ),
        "3c43d1c2b074b809d153a9e3c01d9a3d38aae93620dfa1841e4622ec80df70dc",
        "03f8996dc6088a1fcad78da93fec7007850482d455a64367e646189db2859cfc",
    ),
    "19": (
        Path(
            "reports/avm/coordination_v115/luna_delivery/TASK19_remaining_project_recovery/run_20261010T001500Z_luna"
        ),
        "14d1f2094c8864d1db30c9399b4599fcf4697ac44df3f747116671b0f354034b",
        "b25a0ef74b21492ab7eb2d0073c2ac6ac8ef3acd60c279754e115a66800f7e4a",
    ),
    "16b": (
        Path(
            "reports/avm/coordination_v115/luna_delivery/16b_district_reconciliation/run_20261009T211500Z_reconcile"
        ),
        "a24ee5758d7861862bfd5bf807a19cbd94a00e06438779ebe8f920b8b5a59b8d",
        "868d311cda2f8e4aab30a84937b82f60efdb51eabac400f27caa823d86b5f1ec",
    ),
}

F1_RUN = Path(
    "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z"
)
F1_MANIFEST_SHA256 = "cc30da5dbf3b767ec98adcde903b36edcf2767c77b94cd0799624ce0e478f458"
F1_ADAPTED_SHA256 = "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976"
F1_COVERAGE_SHA256 = "dc3554ae5b2f4cb0709ad6451a35c67b8ded8c4ad2ef235cd23f2125d6104eea"
F1_ADAPTER_CONTRACT_SHA256 = (
    "a755dcf3ac5e3abb470de5872c8f4601226eeee1869178565b1b7981b240d041"
)
F1_INPUT_ACCEPTANCE_SHA256 = (
    "f4ade1b9cc3f913a33309dad807095af9059e0df13da16792c4f28d50d8bea7b"
)

COHORT_PATH = Path(
    "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/"
    "snapshot_cohort.json"
)
COHORT_SHA256 = "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826"
FOLD_PATH = Path(
    "reports/avm/coordination_v115/luna_delivery/TASK_05_missing/"
    "run_20261008T183000Z/fold_manifest.json"
)
FOLD_SHA256 = "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
F1_MODELING_VIEW_PATH = Path(
    "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/"
    "modeling_view.json"
)
F1_MODELING_VIEW_SHA256 = (
    "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437"
)
F1_SOURCE_FEATURE_VIEW_PATH = Path(
    "reports/avm/coordination_v115/feature_f1/run_20261006T102009Z/feature_view.json"
)
F1_SOURCE_FEATURE_VIEW_SHA256 = (
    "5f4c8a5265762a62109209352737cdff4d731cfd1a19b18af59eaad1f8a4aeb4"
)
F1_SOURCE_CONTRACT_PATH = Path(
    "reports/avm/coordination_v115/feature_f1/run_20261006T102009Z/contract.json"
)
F1_SOURCE_CONTRACT_SHA256 = (
    "33d604a9405be20483b197fed8bbad73acd2cca8806d866f1954e41e7a48ebbe"
)
F1_SOURCE_COVERAGE_PATH = Path(
    "reports/avm/coordination_v115/feature_f1/run_20261006T102009Z/coverage.json"
)
F1_SOURCE_COVERAGE_SHA256 = (
    "dec6a68b26d5f7495d3591b0a552e9a2370b390e2b9e5b4501837ec44978d5a4"
)
F1_SOURCE_CONFLICTS_PATH = Path(
    "reports/avm/coordination_v115/feature_f1/run_20261006T102009Z/source_conflicts.json"
)
F1_SOURCE_CONFLICTS_SHA256 = (
    "f514915f8dc241e14cca86f33a59b4066400bfc2ae5544b1cab9ab75b49939fa"
)
CANDIDATE_MANIFEST_PATH = Path(
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895/manifest.json"
)
CANDIDATE_MANIFEST_SHA256 = (
    "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004"
)
CANDIDATE_DATASET_PATH = Path(
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
)
CANDIDATE_DATASET_SHA256 = (
    "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
)
PROJECT_SOURCE_PATH = Path(
    "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json"
)
PROJECT_SOURCE_SHA256 = (
    "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d"
)

POLICY_DOCS = (
    Path("docs/CURRENT_STATUS.md"),
    Path("docs/PLAN.md"),
    Path("docs/architecture/model_feature_contract.md"),
)
RESEARCH_NOTES_PATH = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"
)
RESEARCH_NOTES_SHA256 = (
    "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19"
)

EXPECTED_PARTITIONS = {"train": 4072, "validation": 949, "test": 1242}
EXPECTED_ROWS = sum(EXPECTED_PARTITIONS.values())
EXPECTED_TRAIN_CLUSTERS = 3921
EXPECTED_VALIDATION_CLUSTERS = 905
MIN_CLUSTER_SUPPORT = 5
TASK21_X_COLUMNS = (
    "district_missing",
    "district_epoch_category",
    "district_category",
    "city_district_category",
    "district_support_clusters_log1p",
    "city_district_reference_ppsqm",
    "city_district_reference_tier",
    "city_district_reference_support_clusters_log1p",
    "project_id_category",
    "project_support_clusters_log1p",
    "project_reference_ppsqm",
)
CORE_FEATURES = ("area_m2", "bedrooms", "bathrooms", "city")
F1_FEATURES = (
    "listing_floor_claim",
    "listing_furnishing_claim",
    "listing_legal_claim",
    "listing_entrance_orientation",
    "listing_balcony_orientation",
    "area_basis",
    "project_building_tower_key",
)
F1_ALL_FEATURES = F1_FEATURES + ("project_id", "train_project_cluster_support_log1p")
RAW_CORE_FIELDS = ("area_m2", "bedrooms", "bathrooms", "city", "district")
MISSINGNESS_FIELDS = RAW_CORE_FIELDS + F1_FEATURES + ("project_id",)
FORBIDDEN_X_FIELDS = {
    "observation_id",
    "source_listing_id",
    "property_cluster_id",
    "project_id",
    "asking_price_vnd",
    "asking_price",
    "price_per_m2",
    "price_m2",
    "loan",
    "rent",
    "yield",
    "url",
    "contact",
    "label",
    "target",
}
FORBIDDEN_INPUT_KEYS = {
    "asking_price_vnd",
    "asking_price",
    "price_vnd",
    "price_m2",
    "price_per_m2",
    "target_value",
    "target",
    "prediction",
    "predicted_price",
    "residual",
    "contact",
    "url",
}
NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


class Task24Error(RuntimeError):
    """Raised when pinned inputs or full-cohort contracts fail."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON token is forbidden: {token}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_load(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, dict):
        return {_nfc(key): _nfc(item) for key, item in value.items()}
    return value


def strict_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            _nfc(value),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(strict_json_bytes(value))


def _verify_hash(root: Path, rel_path: Path, expected: str, label: str) -> Path:
    path = root / rel_path
    if not path.is_file():
        raise Task24Error(f"pinned input missing: {label}")
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise Task24Error(f"pinned hash mismatch: {label}")
    return path


def _verify_output_map(run_dir: Path, outputs: dict[str, str], label: str) -> int:
    for relative, expected in outputs.items():
        path = run_dir / Path(relative)
        if not path.is_file() or sha256_file(path) != expected:
            raise Task24Error(f"{label} output hash mismatch: {relative}")
    return len(outputs)


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _scan_string_end(text: str, pos: int) -> int:
    if pos >= len(text) or text[pos] != '"':
        raise ValueError("expected JSON string")
    i = pos + 1
    while i < len(text):
        char = text[i]
        if char == '"':
            return i + 1
        if ord(char) < 0x20:
            raise ValueError("unescaped control character in JSON string")
        if char == "\\":
            i += 1
            if i >= len(text) or text[i] not in '"\\/bfnrtu':
                raise ValueError("invalid JSON string escape")
            if text[i] == "u":
                digits = text[i + 1 : i + 5]
                if len(digits) != 4 or any(
                    ch not in "0123456789abcdefABCDEF" for ch in digits
                ):
                    raise ValueError("invalid JSON unicode escape")
                i += 4
        i += 1
    raise ValueError("unterminated JSON string")


def _scan_value_end(text: str, pos: int) -> int:
    pos = _skip_ws(text, pos)
    if pos >= len(text):
        raise ValueError("missing JSON value")
    if text[pos] == '"':
        return _scan_string_end(text, pos)
    if text[pos] in "[{":
        stack = ["]" if text[pos] == "[" else "}"]
        i = pos + 1
        while i < len(text) and stack:
            char = text[i]
            if char == '"':
                i = _scan_string_end(text, i)
                continue
            if char == "[":
                stack.append("]")
            elif char == "{":
                stack.append("}")
            elif char in "]}":
                if not stack or char != stack[-1]:
                    raise ValueError("mismatched JSON container")
                stack.pop()
            i += 1
        if stack:
            raise ValueError("unterminated JSON container")
        return i
    match = NUMBER_RE.match(text, pos)
    if match:
        return match.end()
    for token in ("true", "false", "null"):
        if text.startswith(token, pos):
            return pos + len(token)
    raise ValueError("invalid JSON primitive")


def _decode_primitive(text: str, pos: int, end: int) -> Any:
    token = text[pos:end]
    if token.startswith('"'):
        return json.loads(token)
    if token in {"true", "false", "null"} or NUMBER_RE.fullmatch(token):
        return json.loads(token, parse_constant=_reject_constant)
    raise ValueError("invalid primitive token")


def _parse_selected_value(
    text: str,
    pos: int,
    *,
    allowed: set[str] | None = None,
    nested_allowlists: dict[str, set[str]] | None = None,
    depth: int = 0,
) -> tuple[Any, int]:
    if depth > 40:
        raise ValueError("JSON nesting exceeds task limit")
    pos = _skip_ws(text, pos)
    if pos >= len(text):
        raise ValueError("missing JSON value")
    char = text[pos]
    if char == "{":
        result: dict[str, Any] = {}
        seen: set[str] = set()
        i = _skip_ws(text, pos + 1)
        if i < len(text) and text[i] == "}":
            return result, i + 1
        while True:
            i = _skip_ws(text, i)
            key_end = _scan_string_end(text, i)
            key = json.loads(text[i:key_end])
            if key in seen:
                raise ValueError(f"duplicate JSON key: {key}")
            seen.add(key)
            i = _skip_ws(text, key_end)
            if i >= len(text) or text[i] != ":":
                raise ValueError("missing colon after JSON key")
            value_pos = _skip_ws(text, i + 1)
            value_end = _scan_value_end(text, value_pos)
            permitted = key not in FORBIDDEN_INPUT_KEYS and (
                allowed is None or key in allowed
            )
            if permitted:
                nested = (nested_allowlists or {}).get(key)
                value, consumed = _parse_selected_value(
                    text,
                    value_pos,
                    allowed=nested,
                    nested_allowlists=(
                        _nested_allowlists_for(key) if nested is not None else None
                    ),
                    depth=depth + 1,
                )
                if consumed != value_end:
                    raise ValueError("selected JSON parser span mismatch")
                result[key] = value
            i = _skip_ws(text, value_end)
            if i < len(text) and text[i] == ",":
                i += 1
                continue
            if i < len(text) and text[i] == "}":
                return result, i + 1
            raise ValueError("invalid JSON object separator")
    if char == "[":
        values: list[Any] = []
        i = _skip_ws(text, pos + 1)
        if i < len(text) and text[i] == "]":
            return values, i + 1
        while True:
            item, end = _parse_selected_value(text, i, depth=depth + 1)
            values.append(item)
            i = _skip_ws(text, end)
            if i < len(text) and text[i] == ",":
                i += 1
                continue
            if i < len(text) and text[i] == "]":
                return values, i + 1
            raise ValueError("invalid JSON array separator")
    end = _scan_value_end(text, pos)
    return _decode_primitive(text, pos, end), end


def _record_allowlists() -> tuple[set[str], dict[str, set[str]]]:
    allowed = {
        "observation_id",
        "partition",
        "source_listing_id",
        "property_cluster_id",
        "city",
        "district",
        "district_missing_reason",
        "area_m2",
        "bedrooms",
        "bathrooms",
        "base_features",
        "f1_values",
        "f1_provenance",
        "f1_adaptation",
    }
    nested = {
        "base_features": set(RAW_CORE_FIELDS),
        "f1_values": set(F1_ALL_FEATURES),
        "f1_provenance": set(F1_ALL_FEATURES),
        "f1_adaptation": set(F1_ALL_FEATURES),
    }
    return allowed, nested


def _nested_allowlists_for(key: str) -> dict[str, set[str]]:
    if key == "f1_provenance":
        return {
            field: {"value", "source", "confidence", "resolution_status", "evidence"}
            for field in F1_ALL_FEATURES
        }
    if key == "f1_adaptation":
        return {
            field: {"resolution_status", "confidence", "treatment"}
            for field in F1_ALL_FEATURES
        }
    return {}


def read_adapted_records_target_free(path: Path) -> list[dict[str, Any]]:
    """Read only selected covariate keys; forbidden/unknown values are skipped.

    Target values are not decoded. The input bytes are hashed independently for
    provenance, but only allowlisted JSON values enter Python objects.
    """
    text = path.read_text(encoding="utf-8")
    allowed, nested = _record_allowlists()
    records: list[dict[str, Any]] = []
    pos = _skip_ws(text, 0)
    if pos >= len(text) or text[pos] != "{":
        raise Task24Error("adapted view root must be an object")
    pos = _skip_ws(text, pos + 1)
    root_keys: set[str] = set()
    saw_records = False
    while pos < len(text) and text[pos] != "}":
        key_end = _scan_string_end(text, pos)
        key = json.loads(text[pos:key_end])
        if key in root_keys:
            raise Task24Error(f"duplicate root JSON key: {key}")
        root_keys.add(key)
        pos = _skip_ws(text, key_end)
        if pos >= len(text) or text[pos] != ":":
            raise Task24Error("adapted view root key missing colon")
        value_pos = _skip_ws(text, pos + 1)
        if key == "records":
            saw_records = True
            if value_pos >= len(text) or text[value_pos] != "[":
                raise Task24Error("adapted view records must be an array")
            i = _skip_ws(text, value_pos + 1)
            while i < len(text) and text[i] != "]":
                record, end = _parse_selected_value(
                    text,
                    i,
                    allowed=allowed,
                    nested_allowlists=nested,
                )
                if not isinstance(record, dict):
                    raise Task24Error("adapted view record must be an object")
                records.append(record)
                i = _skip_ws(text, end)
                if i < len(text) and text[i] == ",":
                    i = _skip_ws(text, i + 1)
                    continue
                if i < len(text) and text[i] == "]":
                    break
                raise Task24Error("invalid adapted view records separator")
            if i >= len(text) or text[i] != "]":
                raise Task24Error("unterminated adapted view records")
            pos = i + 1
        else:
            pos = _scan_value_end(text, value_pos)
        pos = _skip_ws(text, pos)
        if pos < len(text) and text[pos] == ",":
            pos = _skip_ws(text, pos + 1)
            continue
        if pos < len(text) and text[pos] == "}":
            break
        raise Task24Error("invalid adapted view root separator")
    if not saw_records:
        raise Task24Error("adapted view records are missing")
    pos = _skip_ws(text, pos + 1)
    if pos != len(text):
        raise Task24Error("trailing bytes after adapted view root")
    return records


def _canonical_id_digest(ids: Sequence[str]) -> str:
    canonical = strict_json_bytes(sorted(ids))
    return hashlib.sha256(canonical).hexdigest()


def _canonical_payload_digest(value: Any) -> str:
    return hashlib.sha256(strict_json_bytes(value)).hexdigest()


def _normalize_text(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return unicodedata.normalize("NFC", " ".join(value.split()))


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _valid_target(value: Any) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number > 0 else None


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _cluster_medians(rows_by_cluster: dict[str, list[float]]) -> list[float]:
    return [
        median
        for values in rows_by_cluster.values()
        if (median := _median(values)) is not None
    ]


def _reference_stats(
    fit_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    by_project: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_city_district: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_city: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    global_values: dict[str, list[float]] = defaultdict(list)
    project_support: dict[str, set[str]] = defaultdict(set)
    district_support: dict[tuple[str, str], set[str]] = defaultdict(set)
    city_district_support: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in fit_rows:
        cluster = row["property_cluster_id"]
        project = _normalize_text((row.get("f1_values") or {}).get("project_id"))
        district = _normalize_text(row.get("district"))
        city = _normalize_text(row.get("city"))
        epoch = row.get("district_epoch_status")
        if project:
            project_support[project].add(cluster)
        if district and epoch:
            district_support[(epoch, district)].add(cluster)
        if city and district and epoch:
            city_district_support[(epoch, city, district)].add(cluster)
        if city:
            by_city[city][cluster]
        asking = _valid_target(row.get("asking_price_vnd"))
        area = _finite_number(row.get("area_m2"))
        if asking is None or area is None or area <= 0:
            continue
        rate = asking / area
        if not math.isfinite(rate):
            continue
        global_values[cluster].append(rate)
        if project:
            by_project[project][cluster].append(rate)
        if city:
            by_city[city][cluster].append(rate)
        if city and district and epoch:
            by_city_district[(epoch, city, district)][cluster].append(rate)
    project_refs = {
        project: _median(_cluster_medians(groups))
        for project, groups in by_project.items()
    }
    project_ref_support = {
        project: len(_cluster_medians(groups)) for project, groups in by_project.items()
    }
    city_refs = {
        city: _median(_cluster_medians(groups)) for city, groups in by_city.items()
    }
    city_ref_support = {
        city: len(_cluster_medians(groups)) for city, groups in by_city.items()
    }
    city_district_refs = {
        key: _median(_cluster_medians(groups))
        for key, groups in by_city_district.items()
    }
    city_district_ref_support = {
        key: len(_cluster_medians(groups)) for key, groups in by_city_district.items()
    }
    global_ref = _median(_cluster_medians(global_values))
    return {
        "project_support": project_support,
        "district_support": district_support,
        "city_district_support": city_district_support,
        "project_refs": project_refs,
        "project_ref_support": project_ref_support,
        "city_refs": city_refs,
        "city_ref_support": city_ref_support,
        "city_district_refs": city_district_refs,
        "city_district_ref_support": city_district_ref_support,
        "global_ref": global_ref,
        "global_support": len(global_values),
    }


def _district_key(row: dict[str, Any]) -> tuple[str, str] | None:
    district = _normalize_text(row.get("district"))
    epoch = row.get("district_epoch_status")
    if not district or not isinstance(epoch, str) or epoch == "missing":
        return None
    return (epoch, district)


def _city_district_key(row: dict[str, Any]) -> tuple[str, str, str] | None:
    district_key = _district_key(row)
    city = _normalize_text(row.get("city"))
    return (district_key[0], city, district_key[1]) if district_key and city else None


def _test_features(
    query: dict[str, Any], fit_rows: Sequence[dict[str, Any]], stats: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    cluster = query["property_cluster_id"]
    project = _normalize_text((query.get("f1_values") or {}).get("project_id"))
    project_provenance = (query.get("f1_provenance") or {}).get("project_id") or {}
    project_status = project_provenance.get("resolution_status")
    project_confidence = project_provenance.get("confidence")
    if project and not (
        project_status == "verified_explicit_project_href_and_project_record"
        and project_confidence == "high"
    ):
        project = None
    dkey, pkey = _district_key(query), _city_district_key(query)
    dsupport = len(stats["district_support"].get(dkey, set())) if dkey else 0
    psupport = len(stats["city_district_support"].get(pkey, set())) if pkey else 0
    district_vocab_ok = dsupport >= MIN_CLUSTER_SUPPORT
    pair_vocab_ok = psupport >= MIN_CLUSTER_SUPPORT
    district_category = (
        json.dumps(dkey, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if district_vocab_ok
        else "__RARE__"
        if dsupport > 0
        else "__MISSING__"
    )
    city_district_category = (
        json.dumps(pkey, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if pair_vocab_ok
        else "__RARE__"
        if psupport > 0
        else "__MISSING__"
    )
    city = _normalize_text(query.get("city"))
    ref = None
    tier = "missing"
    ref_support = 0
    pair_reference_support = (
        stats["city_district_ref_support"].get(pkey, 0) if pkey else 0
    )
    city_reference_support = stats["city_ref_support"].get(city, 0) if city else 0
    if pkey and pair_reference_support >= MIN_CLUSTER_SUPPORT:
        ref = stats["city_district_refs"].get(pkey)
        tier = "city_district"
        ref_support = pair_reference_support
    elif city and city_reference_support >= MIN_CLUSTER_SUPPORT:
        ref = stats["city_refs"].get(city)
        tier = "city"
        ref_support = city_reference_support
    elif stats["global_support"] >= MIN_CLUSTER_SUPPORT:
        ref = stats["global_ref"]
        tier = "global"
        ref_support = stats["global_support"]
    project_support = (
        len(stats["project_support"].get(project, set())) if project else 0
    )
    project_category = (
        project
        if project and project_support >= MIN_CLUSTER_SUPPORT
        else "__RARE__"
        if project and project_support > 0
        else "__MISSING__"
    )
    feature_values = {
        "district_missing": int(dkey is None),
        "district_epoch_category": query.get("district_epoch_status", "missing"),
        "district_category": district_category,
        "city_district_category": city_district_category,
        "district_support_clusters_log1p": math.log1p(dsupport),
        "city_district_reference_ppsqm": ref,
        "city_district_reference_tier": tier,
        "city_district_reference_support_clusters_log1p": math.log1p(ref_support),
        "project_id_category": project_category,
        "project_support_clusters_log1p": math.log1p(project_support),
        "project_reference_ppsqm": stats["project_refs"].get(project)
        if project and stats["project_ref_support"].get(project, 0) > 0
        else None,
    }
    audit = {
        "fit_scope": "train_plus_validation_after_feature_policy_freeze",
        "fit_rows": len(fit_rows),
        "fit_clusters": len({row["property_cluster_id"] for row in fit_rows}),
        "fit_rows_with_valid_target_area": sum(
            _valid_target(row.get("asking_price_vnd")) is not None
            and (_finite_number(row.get("area_m2")) or 0) > 0
            for row in fit_rows
        ),
        "query_cluster_excluded": cluster
        not in {r["property_cluster_id"] for r in fit_rows},
        "query_listing_excluded": query["source_listing_id"]
        not in {r["source_listing_id"] for r in fit_rows},
        "project_reference_support_clusters": project_support,
        "city_district_reference_support_clusters": ref_support,
        "project_reference_source": "train_validation_cluster_median_reference",
        "query_target_loaded": False,
    }
    return feature_values, audit


def _check_partition_membership(
    rows: Sequence[dict[str, Any]],
    expected: dict[str, set[str]],
    *,
    label: str,
) -> dict[str, dict[str, Any]]:
    seen: set[str] = set()
    active_partitions = set(expected)
    counts = {partition: 0 for partition in active_partitions}
    clusters: dict[str, set[str]] = {
        partition: set() for partition in active_partitions
    }
    for row in rows:
        oid = row.get("observation_id")
        partition = row.get("partition")
        if not isinstance(oid, str) or not oid or oid in seen:
            raise Task24Error(f"{label}: missing/duplicate observation_id")
        if partition not in active_partitions:
            raise Task24Error(f"{label}: unknown partition")
        seen.add(oid)
        counts[partition] += 1
        cluster = row.get("property_cluster_id")
        if isinstance(cluster, str) and cluster:
            clusters[partition].add(cluster)
        if oid not in expected[partition]:
            raise Task24Error(f"{label}: ID/partition differs from pinned cohort")
    expected_counts = {
        partition: EXPECTED_PARTITIONS[partition] for partition in active_partitions
    }
    if seen != set().union(*expected.values()) or counts != expected_counts:
        raise Task24Error(f"{label}: exact cohort membership/count mismatch")
    if "train" in clusters and len(clusters["train"]) != EXPECTED_TRAIN_CLUSTERS:
        raise Task24Error(f"{label}: train cluster count differs from 3,921")
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        if left in clusters and right in clusters and clusters[left] & clusters[right]:
            raise Task24Error(f"{label}: property-cluster split leakage")
    return {
        partition: {"rows": counts[partition], "clusters": len(clusters[partition])}
        for partition in active_partitions
    }


def _load_cohort_and_folds(root: Path) -> tuple[dict[str, set[str]], dict[str, Any]]:
    cohort_path = _verify_hash(root, COHORT_PATH, COHORT_SHA256, "fixed cohort")
    fold_path = _verify_hash(root, FOLD_PATH, FOLD_SHA256, "fixed fold manifest")
    cohort = strict_json_load(cohort_path)
    fold_doc = strict_json_load(fold_path)
    expected: dict[str, set[str]] = {}
    for partition in EXPECTED_PARTITIONS:
        ids = cohort.get("partitions", {}).get(partition, {}).get("b_ids")
        if not isinstance(ids, list) or len(ids) != EXPECTED_PARTITIONS[partition]:
            raise Task24Error(f"pinned cohort partition invalid: {partition}")
        expected[partition] = set(ids)
        if len(expected[partition]) != len(ids):
            raise Task24Error(f"duplicate IDs in pinned cohort: {partition}")
    folds = fold_doc.get("folds")
    if not isinstance(folds, list) or len(folds) != 5:
        raise Task24Error("pinned fold manifest must contain five folds")
    train_ids = expected["train"]
    seen_oof: list[str] = []
    fold_by_id: dict[str, str] = {}
    for index, fold in enumerate(folds, start=1):
        fold_id = str(fold.get("fold_id", fold.get("fold", index - 1)))
        fit_ids = set(fold.get("fit_ids") or [])
        oof_ids = set(fold.get("oof_ids") or [])
        if fit_ids & oof_ids or fit_ids | oof_ids != train_ids:
            raise Task24Error("pinned fold fit/oof membership mismatch")
        if len(fit_ids) != fold.get("fit_rows") or len(oof_ids) != fold.get("oof_rows"):
            raise Task24Error("pinned fold declared row counts mismatch")
        for oid in oof_ids:
            if oid in fold_by_id:
                raise Task24Error(
                    "pinned train observation appears in multiple OOF folds"
                )
            fold_by_id[oid] = fold_id
        seen_oof.extend(oof_ids)
    if set(seen_oof) != train_ids or len(seen_oof) != len(train_ids):
        raise Task24Error("pinned outer folds do not cover train exactly once")
    task21_ordinal_by_id = {
        oid: str(index)
        for index, fold in enumerate(folds, start=1)
        for oid in (fold.get("oof_ids") or [])
    }
    return expected, {
        "document": fold_doc,
        "fold_by_id": fold_by_id,
        "task21_ordinal_by_id": task21_ordinal_by_id,
    }


def _verify_f1_bundle(root: Path) -> dict[str, Any]:
    f1_manifest_path = _verify_hash(
        root, F1_RUN / "manifest.json", F1_MANIFEST_SHA256, "F1 integration manifest"
    )
    manifest = strict_json_load(f1_manifest_path)
    if manifest.get("schema_version") != "avm-feature-f1-integration-run-v1":
        raise Task24Error("F1 integration manifest schema mismatch")
    if manifest.get("population", {}).get("rows") != EXPECTED_ROWS:
        raise Task24Error("F1 integration population is not the pinned cohort")
    if manifest.get("population", {}).get("partition_counts") != EXPECTED_PARTITIONS:
        raise Task24Error("F1 integration partition counts mismatch")
    if manifest.get("test_evaluated") is not False:
        raise Task24Error("F1 input was evaluated on test")
    output_hashes = manifest.get("output_sha256")
    if not isinstance(output_hashes, dict):
        raise Task24Error("F1 integration output hash map missing")
    verified_outputs = _verify_output_map(F1_RUN, output_hashes, "F1")
    if output_hashes.get("adapted_modeling_view.json") != F1_ADAPTED_SHA256:
        raise Task24Error("F1 adapted view manifest pin mismatch")
    if output_hashes.get("coverage_before_after.json") != F1_COVERAGE_SHA256:
        raise Task24Error("F1 coverage output pin mismatch")
    if output_hashes.get("adapter_contract.json") != F1_ADAPTER_CONTRACT_SHA256:
        raise Task24Error("F1 adapter contract pin mismatch")
    if output_hashes.get("input_acceptance.json") != F1_INPUT_ACCEPTANCE_SHA256:
        raise Task24Error("F1 input acceptance pin mismatch")
    code_hashes = manifest.get("code_sha256")
    if not isinstance(code_hashes, dict):
        raise Task24Error("F1 source code hashes missing")
    for relative, expected in code_hashes.items():
        _verify_hash(root, Path(relative), expected, f"F1 source code {relative}")

    upstream = {
        F1_MODELING_VIEW_PATH: F1_MODELING_VIEW_SHA256,
        COHORT_PATH: COHORT_SHA256,
        F1_SOURCE_FEATURE_VIEW_PATH: F1_SOURCE_FEATURE_VIEW_SHA256,
        F1_SOURCE_CONTRACT_PATH: F1_SOURCE_CONTRACT_SHA256,
        F1_SOURCE_COVERAGE_PATH: F1_SOURCE_COVERAGE_SHA256,
        F1_SOURCE_CONFLICTS_PATH: F1_SOURCE_CONFLICTS_SHA256,
        CANDIDATE_MANIFEST_PATH: CANDIDATE_MANIFEST_SHA256,
        CANDIDATE_DATASET_PATH: CANDIDATE_DATASET_SHA256,
        PROJECT_SOURCE_PATH: PROJECT_SOURCE_SHA256,
    }
    for path, expected in upstream.items():
        _verify_hash(root, path, expected, f"F1 upstream {path.as_posix()}")
    acceptance = strict_json_load(F1_RUN / "input_acceptance.json")
    if (
        acceptance.get("status") != "accepted"
        or acceptance.get("join_cardinality") != "one_to_one_exact_cohort_b"
        or acceptance.get("adapted_rows") != EXPECTED_ROWS
    ):
        raise Task24Error("F1 input acceptance contract mismatch")
    return {
        "manifest": manifest,
        "output_hashes": output_hashes,
        "verified_output_count": verified_outputs,
        "upstream_hashes": {
            path.as_posix(): digest for path, digest in upstream.items()
        },
    }


def _verify_task21_bundle(root: Path) -> dict[str, Any]:
    run_dir = root / TASK21_RUN
    manifest_path = _verify_hash(
        root, TASK21_RUN / "manifest.json", TASK21_MANIFEST_SHA256, "TASK21 manifest"
    )
    handoff_path = _verify_hash(
        root, TASK21_RUN / "handoff.json", TASK21_HANDOFF_SHA256, "TASK21 handoff"
    )
    obs_path = _verify_hash(
        root,
        TASK21_RUN / "observations.json",
        TASK21_OBSERVATIONS_SHA256,
        "TASK21 observations",
    )
    manifest = strict_json_load(manifest_path)
    handoff = strict_json_load(handoff_path)
    if (
        manifest.get("status") != "candidate_district_values_applied_trainval"
        or handoff.get("status") != manifest.get("status")
        or handoff.get("manifest_sha256") != TASK21_MANIFEST_SHA256
        or handoff.get("observations_sha256") != TASK21_OBSERVATIONS_SHA256
        or handoff.get("official_adoption") is not False
    ):
        raise Task24Error("TASK21 manifest/handoff contract mismatch")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise Task24Error("TASK21 output hashes missing")
    if outputs.get("observations.json") != TASK21_OBSERVATIONS_SHA256:
        raise Task24Error("TASK21 observations output hash mismatch")
    if outputs.get("X_district_candidate_feature_block.json") != TASK21_X_SHA256:
        raise Task24Error("TASK21 feature block output hash mismatch")
    verified_outputs = _verify_output_map(run_dir, outputs, "TASK21")
    task20_dir = root / TASK20_RUN
    task20_manifest_path = _verify_hash(
        root, TASK20_RUN / "manifest.json", TASK20_MANIFEST_SHA256, "TASK20 v3 manifest"
    )
    task20_handoff_path = _verify_hash(
        root, TASK20_RUN / "handoff.json", TASK20_HANDOFF_SHA256, "TASK20 v3 handoff"
    )
    task20_manifest = strict_json_load(task20_manifest_path)
    task20_handoff = strict_json_load(task20_handoff_path)
    if (
        task20_manifest.get("status") != "candidate_trainval_dataset_created"
        or task20_handoff.get("manifest_sha256") != TASK20_MANIFEST_SHA256
        or task20_handoff.get("observations_sha256") != TASK20_OBSERVATIONS_SHA256
    ):
        raise Task24Error("TASK20 v3 manifest/handoff mismatch")
    task20_outputs = task20_manifest.get("outputs")
    if not isinstance(task20_outputs, dict):
        raise Task24Error("TASK20 v3 output hash map missing")
    if task20_outputs.get("observations.json") != TASK20_OBSERVATIONS_SHA256:
        raise Task24Error("TASK20 v3 observations pin mismatch")
    task20_verified_outputs = _verify_output_map(
        task20_dir, task20_outputs, "TASK20 v3"
    )
    if (
        manifest.get("input_hashes", {}).get("v3_manifest", {}).get("sha256")
        != TASK20_MANIFEST_SHA256
    ):
        raise Task24Error("TASK21 does not pin TASK20 v3 manifest")
    if (
        manifest.get("input_hashes", {}).get("v3_handoff", {}).get("sha256")
        != TASK20_HANDOFF_SHA256
    ):
        raise Task24Error("TASK21 does not pin TASK20 v3 handoff")
    if (
        manifest.get("input_hashes", {}).get("v3_observations", {}).get("sha256")
        != TASK20_OBSERVATIONS_SHA256
    ):
        raise Task24Error("TASK21 does not pin TASK20 v3 observations")
    for role, (upstream_dir, manifest_sha, handoff_sha) in UPSTREAM_BUNDLES.items():
        _verify_hash(
            root, upstream_dir / "manifest.json", manifest_sha, f"TASK{role} manifest"
        )
        _verify_hash(
            root, upstream_dir / "handoff.json", handoff_sha, f"TASK{role} handoff"
        )
        expected_input = task20_manifest.get("input_hashes", {}).get(
            f"handoff_{role}", {}
        )
        expected_manifest = task20_manifest.get("input_hashes", {}).get(
            f"manifest_{role}", {}
        )
        if (
            expected_input.get("sha256") != handoff_sha
            or expected_manifest.get("sha256") != manifest_sha
        ):
            raise Task24Error(f"TASK20 v3 input lock differs from TASK{role}")
    declared_handoff_outputs = task20_manifest.get("input_hashes", {}).get(
        "all_declared_handoff_outputs", {}
    )
    if not isinstance(declared_handoff_outputs, dict):
        raise Task24Error("TASK20 v3 declared handoff output hashes missing")
    upstream_output_counts: dict[str, int] = {}
    for role, file_map in declared_handoff_outputs.items():
        if not isinstance(file_map, dict):
            raise Task24Error(f"TASK20 upstream output map malformed: {role}")
        verified = 0
        for item in file_map.values():
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise Task24Error(f"TASK20 upstream output pointer malformed: {role}")
            digest = item.get("sha256")
            if not isinstance(digest, str):
                raise Task24Error(f"TASK20 upstream output hash missing: {role}")
            _verify_hash(
                root, Path(item["path"]), digest, f"TASK20 upstream {role} output"
            )
            verified += 1
        upstream_output_counts[role] = verified
    for key in ("fixed_cohort", "fixed_fold_manifest"):
        record = manifest.get("input_hashes", {}).get(key, {})
        if not isinstance(record, dict):
            raise Task24Error(f"TASK21 {key} input record missing")
        rel = Path(record.get("path", ""))
        digest = record.get("sha256")
        if not isinstance(digest, str):
            raise Task24Error(f"TASK21 {key} input hash missing")
        _verify_hash(root, rel, digest, f"TASK21 {key}")
    return {
        "run_dir": run_dir,
        "manifest": manifest,
        "handoff": handoff,
        "observations_path": obs_path,
        "verified_output_count": verified_outputs,
        "task20_verified_output_count": task20_verified_outputs,
        "upstream_handoff_output_counts": upstream_output_counts,
        "task20_manifest": task20_manifest,
    }


def _load_task21_rows(
    task21: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    doc = strict_json_load(task21["observations_path"])
    rows = doc.get("records")
    if not isinstance(rows, list) or len(rows) != 5021:
        raise Task24Error(
            "TASK21 records must contain exact 5,021 train/validation rows"
        )
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        oid = row.get("observation_id")
        if not isinstance(oid, str) or oid in by_id:
            raise Task24Error("TASK21 observation IDs missing or duplicated")
        if row.get("partition") not in {"train", "validation"}:
            raise Task24Error("TASK21 contains a non-train/validation row")
        by_id[oid] = row
    return doc, rows, by_id


def _load_task21_x(task21: dict[str, Any]) -> dict[str, dict[str, Any]]:
    doc = strict_json_load(
        task21["run_dir"] / "X_district_candidate_feature_block.json"
    )
    if doc.get("feature_columns") != list(TASK21_X_COLUMNS):
        raise Task24Error("TASK21 feature allowlist differs")
    result: dict[str, dict[str, Any]] = {}
    for row in doc.get("records", []):
        oid = row.get("observation_id")
        if not isinstance(oid, str) or oid in result:
            raise Task24Error("TASK21 X IDs missing or duplicated")
        features = row.get("features")
        if not isinstance(features, dict) or set(features) != set(TASK21_X_COLUMNS):
            raise Task24Error("TASK21 X row schema mismatch")
        result[oid] = row
    if len(result) != 5021:
        raise Task24Error("TASK21 X block must contain exact 5,021 rows")
    return result


def _safe_test_record(row: dict[str, Any]) -> dict[str, Any]:
    oid = row.get("observation_id")
    if row.get("partition") != "test" or not isinstance(oid, str):
        raise Task24Error("target-free input record is not a test row")
    base = row.get("base_features")
    if not isinstance(base, dict):
        base = {field: row.get(field) for field in RAW_CORE_FIELDS}
    if not isinstance(base, dict):
        raise Task24Error("test input row lacks base_features")
    values = row.get("f1_values") or {}
    provenance = row.get("f1_provenance") or {}
    adaptation = row.get("f1_adaptation") or {}
    copied_values = {
        field: values.get(field)
        for field in F1_ALL_FEATURES
        if field != "train_project_cluster_support_log1p"
    }
    copied_provenance: dict[str, Any] = {}
    for field in F1_ALL_FEATURES:
        item = provenance.get(field)
        if isinstance(item, dict):
            evidence = item.get("evidence") or {}
            copied_provenance[field] = {
                "raw_value": item.get("value"),
                "source": item.get("source"),
                "confidence": item.get("confidence"),
                "resolution_status": item.get("resolution_status"),
                "evidence_id": evidence.get("evidence_id")
                if isinstance(evidence, dict)
                else None,
            }
        else:
            copied_provenance[field] = {
                "raw_value": None,
                "source": "pinned_f1_adapted_view",
                "confidence": "none",
                "resolution_status": "missing_source_value",
                "evidence_id": None,
            }
    city = base.get("city")
    district = base.get("district")
    project_provenance = provenance.get("project_id") or {}
    district_epoch = (
        "parent_district_epoch_unverified" if _normalize_text(district) else "missing"
    )
    row_out = {
        "observation_id": oid,
        "partition": "test",
        "source_listing_id": row.get("source_listing_id"),
        "property_cluster_id": row.get("property_cluster_id"),
        "city": city,
        "district": district,
        "district_epoch_status": district_epoch,
        "district_missing_reason": row.get("district_missing_reason")
        or ("missing_source_value" if not _normalize_text(district) else None),
        "area_m2": base.get("area_m2"),
        "bedrooms": base.get("bedrooms"),
        "bathrooms": base.get("bathrooms"),
        "raw_covariates": {field: base.get(field) for field in RAW_CORE_FIELDS},
        "f1_values": copied_values,
        "f1_provenance": copied_provenance,
        "f1_adaptation": {
            field: {
                key: (adaptation.get(field) or {}).get(key)
                for key in ("resolution_status", "confidence", "treatment")
            }
            for field in F1_ALL_FEATURES
        },
        "f1_verified_legal_status": False,
        "project_identity_policy": {
            "policy": (
                "use only per-row pinned F1 accepted project claim; "
                "no peer-based identity inference"
            ),
            "profile_status": "not_asserted_by_task24",
            "source_linked_patch_from_task18_or_task19": False,
        },
        "identity_linkage_quality": project_provenance.get("resolution_status")
        or "unresolved_or_missing",
        "profile_verification_status": "not_asserted_by_task24",
        "target_status": "withheld_until_task25",
    }
    if _contains_forbidden_key(row_out):
        raise Task24Error(
            "forbidden test target/price/contact field survived projection"
        )
    return _nfc(row_out)


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            str(key).casefold() in FORBIDDEN_INPUT_KEYS or _contains_forbidden_key(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _raw_feature_values(
    row: dict[str, Any], source_row: dict[str, Any]
) -> dict[str, Any]:
    base = source_row.get("base_features")
    if not isinstance(base, dict):
        base = {field: source_row.get(field) for field in RAW_CORE_FIELDS}
    if not any(field in base for field in RAW_CORE_FIELDS):
        base = row.get("raw_covariates") or {}
    f1_provenance = source_row.get("f1_provenance") or row.get("f1_provenance") or {}
    raw: dict[str, Any] = {field: base.get(field) for field in RAW_CORE_FIELDS}
    for field in F1_FEATURES + ("project_id",):
        raw[field] = (f1_provenance.get(field) or {}).get("value")
    return raw


def _adapted_feature_values(row: dict[str, Any]) -> dict[str, Any]:
    result = {field: row.get(field) for field in RAW_CORE_FIELDS}
    f1_values = row.get("f1_values") or {}
    for field in F1_FEATURES + ("project_id",):
        result[field] = f1_values.get(field)
    return result


def _coverage_rows(
    all_rows: Sequence[dict[str, Any]],
    partitions: dict[str, list[dict[str, Any]]],
    source_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for partition, partition_rows in partitions.items():
        for feature in MISSINGNESS_FIELDS:
            raw_missing = 0
            adapted_missing = 0
            for row in partition_rows:
                source_row = source_by_id[row["observation_id"]]
                raw_value = _raw_feature_values(row, source_row).get(feature)
                adapted_value = _adapted_feature_values(row).get(feature)
                raw_missing += raw_value is None or raw_value == ""
                adapted_missing += adapted_value is None or adapted_value == ""
            total = len(partition_rows)
            rows.append(
                {
                    "partition": partition,
                    "feature": feature,
                    "rows": total,
                    "raw_missing_count": int(raw_missing),
                    "raw_missing_rate": raw_missing / total if total else None,
                    "adapter_missing_count": int(adapted_missing),
                    "adapter_missing_rate": adapted_missing / total if total else None,
                    "imputed_count": 0,
                    "imputed_coverage_count": 0,
                    "imputed_coverage_rate": 0.0,
                    "imputation_policy": "no_imputation_performed",
                }
            )
    return rows


def _numeric_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "missing": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
        }
    ordered = sorted(values)

    def quantile(q: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * q
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p25": quantile(0.25),
        "median": quantile(0.5),
        "p75": quantile(0.75),
        "max": ordered[-1],
    }


def _build_eda(
    rows: Sequence[dict[str, Any]], coverage: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_partition = {
        name: [row for row in rows if row["partition"] == name]
        for name in EXPECTED_PARTITIONS
    }
    train_targets = [
        target
        for row in by_partition["train"]
        if (target := _valid_target(row.get("asking_price_vnd"))) is not None
    ]
    target_missing_train = sum(
        _valid_target(row.get("asking_price_vnd")) is None
        for row in by_partition["train"]
    )
    numeric_fields = ("area_m2", "bedrooms", "bathrooms")
    covariates: dict[str, Any] = {}
    for partition, part_rows in by_partition.items():
        covariates[partition] = {
            field: {
                **_numeric_summary(
                    [
                        value
                        for row in part_rows
                        if (value := _finite_number(row.get(field))) is not None
                    ]
                ),
                "missing": sum(
                    _finite_number(row.get(field)) is None for row in part_rows
                ),
            }
            for field in numeric_fields
        }
        covariates[partition]["city_counts"] = dict(
            sorted(
                (
                    (name, count)
                    for name, count in _count_text(part_rows, "city").items()
                ),
                key=lambda item: (-item[1], item[0]),
            )[:50]
        )
        covariates[partition]["district_counts_top20"] = dict(
            sorted(
                _count_text(part_rows, "district").items(),
                key=lambda item: (-item[1], item[0]),
            )[:20]
        )
    return {
        "schema_version": "task24.eda_summary.v1",
        "target_scope": "train_only",
        "target_definition": "asking_price_vnd; asking price, not transaction price",
        "target_train": {
            **_numeric_summary(train_targets),
            "missing_or_invalid": target_missing_train,
        },
        "validation_target_read_for_eda": False,
        "test_target_parsed_or_loaded": False,
        "covariates_by_partition": covariates,
        "missingness_rows": len(coverage),
        "missingness_source": (
            "coverage_by_partition.csv; raw/adapter/imputed are separate columns"
        ),
    }


def _count_text(rows: Sequence[dict[str, Any]], field: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        value = _normalize_text(row.get(field))
        if value:
            counts[value] += 1
    return dict(counts)


def _build_test_feature_rows(
    test_rows: Sequence[dict[str, Any]],
    trainval_rows: Sequence[dict[str, Any]],
    test_x_metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fit_rows = [
        row for row in trainval_rows if row["partition"] in {"train", "validation"}
    ]
    fit_ids = {row["observation_id"] for row in fit_rows}
    query_ids = {row["observation_id"] for row in test_rows}
    fit_clusters = {row["property_cluster_id"] for row in fit_rows}
    query_clusters = {row["property_cluster_id"] for row in test_rows}
    fit_listings = {row["source_listing_id"] for row in fit_rows}
    query_listings = {row["source_listing_id"] for row in test_rows}
    if (
        fit_ids & query_ids
        or fit_clusters & query_clusters
        or fit_listings & query_listings
    ):
        raise Task24Error(
            "test reference fit pool overlaps query IDs/clusters/listings"
        )
    stats = _reference_stats(fit_rows)
    output: list[dict[str, Any]] = []
    for query in test_rows:
        feature_values, audit = _test_features(query, fit_rows, stats)
        if not audit["query_cluster_excluded"] or not audit["query_listing_excluded"]:
            raise Task24Error(
                "test query cluster/listing revisions entered reference fit"
            )
        direct_f1 = query.get("f1_values") or {}
        features = {
            "area_m2": _finite_number(query.get("area_m2")),
            "bedrooms": _finite_number(query.get("bedrooms")),
            "bathrooms": _finite_number(query.get("bathrooms")),
            "city": _normalize_text(query.get("city")),
        }
        features.update({field: direct_f1.get(field) for field in F1_FEATURES})
        features.update(feature_values)
        if FORBIDDEN_X_FIELDS & set(features):
            raise Task24Error("forbidden identifiers/labels entered X")
        output.append(
            {
                "observation_id": query["observation_id"],
                "partition": "test",
                "fit_scope": audit["fit_scope"],
                "fit_fold_id": None,
                "features": features,
                "audit": audit,
            }
        )
    for row in output:
        row["audit"]["fit_observation_ids_sha256"] = _canonical_id_digest(
            sorted(fit_ids)
        )
        row["audit"]["fit_cluster_ids_sha256"] = _canonical_id_digest(
            sorted(fit_clusters)
        )
        row["audit"]["fit_listing_ids_sha256"] = _canonical_id_digest(
            sorted(fit_listings)
        )
        row["audit"]["query_observation_ids_sha256"] = _canonical_id_digest(
            sorted(query_ids)
        )
    return output, {
        "fit_scope": "train_plus_validation_after_feature_policy_freeze",
        "fit_rows": len(fit_rows),
        "fit_clusters": len(fit_clusters),
        "query_rows": len(test_rows),
        "query_clusters": len(query_clusters),
        "fit_ids_sha256": _canonical_id_digest(sorted(fit_ids)),
        "fit_clusters_sha256": _canonical_id_digest(sorted(fit_clusters)),
        "query_ids_sha256": _canonical_id_digest(sorted(query_ids)),
        "query_clusters_sha256": _canonical_id_digest(sorted(query_clusters)),
        "test_targets_loaded": False,
    }


def _check_task21_preservation(
    original_rows: Sequence[dict[str, Any]], combined_rows: Sequence[dict[str, Any]]
) -> None:
    combined_by_id = {row["observation_id"]: row for row in combined_rows}
    for original in original_rows:
        if _nfc(original) != original:
            raise Task24Error(
                "TASK21 row is not Unicode NFC; refusing normalization drift"
            )
        current = combined_by_id.get(original["observation_id"])
        if current != original:
            raise Task24Error(
                "pinned TASK21 train/validation row changed: "
                f"{original['observation_id']}"
            )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    import csv

    if not rows:
        raise Task24Error("coverage table cannot be empty")
    columns = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _preflight(root: Path) -> dict[str, Any]:
    task21 = _verify_task21_bundle(root)
    f1 = _verify_f1_bundle(root)
    expected, folds = _load_cohort_and_folds(root)
    policy_hashes = {path.as_posix(): sha256_file(root / path) for path in POLICY_DOCS}
    research = _verify_hash(
        root, RESEARCH_NOTES_PATH, RESEARCH_NOTES_SHA256, "research notes"
    )
    return {
        "task21": task21,
        "f1": f1,
        "expected": expected,
        "folds": folds,
        "policy_doc_hashes": policy_hashes,
        "research_notes_path": research,
    }


def _copy_code_snapshot(root: Path, run_dir: Path) -> dict[str, dict[str, str]]:
    snapshot_dir = run_dir / "code_snapshot"
    snapshot_dir.mkdir()
    source_paths = (
        Path(__file__).resolve(),
        root / "scripts/run_luna_24_full_feature_version.py",
    )
    result: dict[str, dict[str, str]] = {}
    for source in source_paths:
        relative_name = source.name
        destination = snapshot_dir / relative_name
        shutil.copyfile(source, destination)
        source_hash, snapshot_hash = sha256_file(source), sha256_file(destination)
        if source_hash != snapshot_hash:
            raise Task24Error("task-owned source code changed during snapshot")
        result[relative_name] = {
            "source_path": source.relative_to(root).as_posix(),
            "source_sha256": source_hash,
            "snapshot_path": destination.relative_to(run_dir).as_posix(),
            "snapshot_sha256": snapshot_hash,
        }
    return result


def _build_run(
    root: Path,
    run_id: str,
    command: str,
    preflight: dict[str, Any],
) -> dict[str, Any]:
    run_dir = root / DELIVERY_ROOT / run_id
    if run_dir.exists():
        raise Task24Error(f"refusing to overwrite existing run: {run_dir}")
    started = time.perf_counter()
    task21 = preflight["task21"]
    task21_doc, trainval_rows, trainval_by_id = _load_task21_rows(task21)
    task21_x = _load_task21_x(task21)
    if set(task21_x) != set(trainval_by_id):
        raise Task24Error("TASK21 observations and X membership differ")
    expected = preflight["expected"]
    trainval_stats = _check_partition_membership(
        trainval_rows,
        {"train": expected["train"], "validation": expected["validation"]},
        label="TASK21 trainval",
    )
    if set(trainval_by_id) != expected["train"] | expected["validation"]:
        raise Task24Error("TASK21 trainval IDs differ from fixed cohort")
    if trainval_stats["validation"]["clusters"] != EXPECTED_VALIDATION_CLUSTERS:
        raise Task24Error("validation cluster count differs from pinned 905")

    adapted_path = F1_RUN / "adapted_modeling_view.json"
    adapted_rows = read_adapted_records_target_free(root / adapted_path)
    if len(adapted_rows) != EXPECTED_ROWS:
        raise Task24Error("selective F1 reader did not return exactly 6,263 rows")
    f1_by_id: dict[str, dict[str, Any]] = {}
    for row in adapted_rows:
        oid = row.get("observation_id")
        partition = row.get("partition")
        if not isinstance(oid, str) or oid in f1_by_id:
            raise Task24Error("F1 adapted IDs missing or duplicated")
        if partition not in EXPECTED_PARTITIONS or oid not in expected[partition]:
            raise Task24Error("F1 adapted ID/partition differs from pinned cohort")
        f1_by_id[oid] = row
    if set(f1_by_id) != set().union(*expected.values()):
        raise Task24Error("F1 adapted exact cohort membership mismatch")

    test_rows: list[dict[str, Any]] = []
    for oid in sorted(expected["test"]):
        adapted = f1_by_id[oid]
        test_row = _safe_test_record(adapted)
        for required in ("source_listing_id", "property_cluster_id"):
            if not isinstance(test_row.get(required), str) or not test_row[required]:
                raise Task24Error(f"test row lacks {required}")
        test_rows.append(test_row)

    combined_rows = list(trainval_rows) + test_rows
    split_stats = _check_partition_membership(
        combined_rows, expected, label="full candidate dataset"
    )
    _check_task21_preservation(trainval_rows, combined_rows)
    if len({row["observation_id"] for row in combined_rows}) != EXPECTED_ROWS:
        raise Task24Error("full dataset must have 6,263 unique observation IDs")
    retained_trainval = [
        row for row in combined_rows if row["partition"] in {"train", "validation"}
    ]
    trainval_hash_before = _canonical_payload_digest(trainval_rows)
    trainval_hash_after = _canonical_payload_digest(retained_trainval)
    if trainval_hash_before != trainval_hash_after:
        raise Task24Error("TASK21 canonical train/validation record hash changed")
    preservation = {
        "schema_version": "task24.trainval_preservation.v1",
        "parent_observations_sha256": TASK21_OBSERVATIONS_SHA256,
        "rows": len(trainval_rows),
        "canonical_records_sha256_before": trainval_hash_before,
        "canonical_records_sha256_after": trainval_hash_after,
        "record_by_record_equal": True,
        "asking_price_vnd_trainval_values_changed": 0,
        "raw_values_changed": 0,
    }

    test_feature_rows, test_fit_manifest = _build_test_feature_rows(
        test_rows, trainval_rows, {}
    )
    feature_records: list[dict[str, Any]] = []
    fold_by_id = preflight["folds"]["fold_by_id"]
    for row in trainval_rows:
        oid = row["observation_id"]
        source_x = task21_x[oid]
        if source_x.get("partition") != row.get("partition"):
            raise Task24Error("TASK21 feature partition changed")
        fold_id = fold_by_id.get(oid) if row["partition"] == "train" else None
        task21_ordinal = preflight["folds"]["task21_ordinal_by_id"].get(oid)
        expected_fit_id = source_x.get("fit_fold_id")
        if row["partition"] == "train" and str(expected_fit_id) != task21_ordinal:
            raise Task24Error(
                f"TASK21 fold assignment differs from pinned manifest: {oid}"
            )
        direct = row.get("f1_values") or {}
        feature_values = {
            "area_m2": _finite_number(row.get("area_m2")),
            "bedrooms": _finite_number(row.get("bedrooms")),
            "bathrooms": _finite_number(row.get("bathrooms")),
            "city": _normalize_text(row.get("city")),
        }
        feature_values.update({field: direct.get(field) for field in F1_FEATURES})
        feature_values.update(source_x["features"])
        if FORBIDDEN_X_FIELDS & set(feature_values):
            raise Task24Error("forbidden train/validation field entered X")
        feature_records.append(
            {
                "observation_id": oid,
                "partition": row["partition"],
                "fit_scope": source_x.get("fit_scope"),
                "fit_fold_id": fold_id
                if row["partition"] == "train"
                else source_x.get("fit_fold_id"),
                "features": feature_values,
                "audit": source_x.get("audit", {}),
            }
        )
    feature_records.extend(test_feature_rows)
    feature_records.sort(key=lambda row: row["observation_id"])
    if len(feature_records) != EXPECTED_ROWS:
        raise Task24Error("full candidate X block row count mismatch")
    feature_columns = list(CORE_FEATURES + F1_FEATURES + TASK21_X_COLUMNS)
    if any(set(row["features"]) != set(feature_columns) for row in feature_records):
        raise Task24Error("full candidate X feature allowlist mismatch")
    feature_by_id = {row["observation_id"]: row for row in feature_records}
    if len(feature_by_id) != EXPECTED_ROWS:
        raise Task24Error("full X block IDs are not unique")

    partition_rows = {
        partition: [row for row in combined_rows if row["partition"] == partition]
        for partition in EXPECTED_PARTITIONS
    }
    source_by_id = {oid: f1_by_id[oid] for oid in trainval_by_id}
    source_by_id.update(
        {row["observation_id"]: f1_by_id[row["observation_id"]] for row in test_rows}
    )
    coverage = _coverage_rows(combined_rows, partition_rows, source_by_id)
    eda = _build_eda(combined_rows, coverage)
    train_cluster_count = split_stats["train"]["clusters"]
    validation_cluster_count = split_stats["validation"]["clusters"]

    fold_membership = {
        "schema_version": "task24.fold_membership.v1",
        "fold_manifest_path": FOLD_PATH.as_posix(),
        "fold_manifest_sha256": FOLD_SHA256,
        "folds": [
            {
                "fold_id": str(fold.get("fold_id", fold.get("fold", index - 1))),
                "fit_rows": fold["fit_rows"],
                "oof_rows": fold["oof_rows"],
                "fit_ids_sha256": _canonical_id_digest(sorted(fold["fit_ids"])),
                "oof_ids_sha256": _canonical_id_digest(sorted(fold["oof_ids"])),
            }
            for index, fold in enumerate(
                preflight["folds"]["document"]["folds"], start=1
            )
        ],
        "train_observation_to_outer_fold": dict(sorted(fold_by_id.items())),
        "validation_fit_scope": "train_only",
        "test_fit_scope": test_fit_manifest["fit_scope"],
    }

    labels_pointer_records = []
    for row in combined_rows:
        partition = row["partition"]
        if partition == "train":
            status = "train_label_pointer_preserved"
            pointer = TASK21_OBSERVATIONS_SHA256
        elif partition == "validation":
            status = "validation_label_preserved_not_used_for_eda"
            pointer = TASK21_OBSERVATIONS_SHA256
        else:
            status = "withheld_until_task25"
            pointer = None
        labels_pointer_records.append(
            {
                "observation_id": row["observation_id"],
                "partition": partition,
                "target_field": "asking_price_vnd",
                "label_source_path": (TASK21_RUN / "observations.json").as_posix()
                if partition != "test"
                else F1_MODELING_VIEW_PATH.as_posix(),
                "label_source_sha256": pointer
                if partition != "test"
                else F1_MODELING_VIEW_SHA256,
                "status": status,
                "target_value_materialized_in_task24_test": False,
            }
        )

    full_version = copy.deepcopy(task21_doc)
    full_version.update(
        {
            "schema_version": "task24.full_feature_observations.v1",
            "version": f"task24_full_feature_{run_id}",
            "dataset_scope": "full_fixed_core_6263_trainval_corrected_test_target_free",
            "version_parent": {
                "task_id": "21_district_feature_version",
                "run_id": TASK21_RUN.name,
                "path": (TASK21_RUN / "observations.json").as_posix(),
                "sha256": TASK21_OBSERVATIONS_SHA256,
            },
            "records": combined_rows,
            "test_label_policy": (
                "target values not decoded or emitted; available only to TASK25"
            ),
        }
    )

    policy = {
        "schema_version": "task24.source_policy.v1",
        "task20_project_identity": (
            "source_linked accepted separately from profile status; "
            "TASK20/TASK21 trainval corrections preserved"
        ),
        "task21_district_policy": (
            "source-backed legacy label epoch retained; no current-boundary "
            "crosswalk; unresolved stays missing"
        ),
        "test_policy": (
            "no TASK18/TASK19/TASK16b correction decisions cover test; test "
            "passes through pinned F1 evidence status without peer inference"
        ),
        "task18_profile_verified_required_for_identity": False,
        "historical_approval_changed": False,
        "research_notes_role": "hypothesis_source_only",
    }

    parent_contract = {
        "schema_version": "task24.parent_contract.v1",
        "parent_task21_manifest_sha256": TASK21_MANIFEST_SHA256,
        "parent_task21_handoff_sha256": TASK21_HANDOFF_SHA256,
        "parent_task21_observations_sha256": TASK21_OBSERVATIONS_SHA256,
        "rows": EXPECTED_ROWS,
        "partitions": EXPECTED_PARTITIONS,
        "train_clusters": train_cluster_count,
        "validation_clusters": validation_cluster_count,
        "trainval_preserved_record_by_record": True,
        "trainval_canonical_records_sha256": trainval_hash_before,
        "test_target_free": True,
        "fold_manifest_sha256": FOLD_SHA256,
    }

    summary = {
        "schema_version": "task24.summary.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "candidate_full_feature_version_created_test_target_free",
        "dataset_version_created": True,
        "official_model_adoption": False,
        "target_used_for_correction_or_selection": False,
        "test_target_parsed_or_loaded": False,
        "counts": {
            "rows": EXPECTED_ROWS,
            "partitions": EXPECTED_PARTITIONS,
            "train_clusters": train_cluster_count,
            "validation_clusters": validation_cluster_count,
            "test_clusters": split_stats["test"]["clusters"],
            "preserved_task21_trainval_rows": len(trainval_rows),
            "test_covariate_rows": len(test_rows),
            "source_linked_policy_decisions_applied_to_test": 0,
            "test_project_id_missing_after_pinned_adapter": sum(
                1
                for row in test_rows
                if not (row.get("f1_values") or {}).get("project_id")
            ),
            "validation_target_used_for_eda": False,
            "validation_labels_used_for_test_reference_fit": True,
            "imputed_values": 0,
        },
        "reference_fit": test_fit_manifest,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "handoff_recipients": ["agent3", "agent4"],
    }

    changes = {
        "schema_version": "task24.changes.v1",
        "parent_task21_trainval_records_changed": 0,
        "test_records_appended": len(test_rows),
        "test_target_values_decoded": 0,
        "test_target_values_emitted": 0,
        "official_model_changed": False,
        "historical_approval_changed": False,
        "raw_values_overwritten": 0,
        "task21_trainval_canonical_records_sha256_before": trainval_hash_before,
        "task21_trainval_canonical_records_sha256_after": trainval_hash_after,
    }
    checks = {
        "schema_version": "task24.checks.v1",
        "task21_manifest_handoff_and_all_declared_outputs_hash_verified": True,
        "f1_manifest_and_all_declared_outputs_hash_verified": True,
        "fixed_cohort_and_outer_fold_sha_verified": True,
        "full_6263_exact_ids_and_partitions": True,
        "train_clusters_3921_and_cross_partition_cluster_disjoint": True,
        "task21_trainval_records_preserved_record_by_record": True,
        "task21_trainval_canonical_records_hash_preserved": trainval_hash_before
        == trainval_hash_after,
        "test_target_values_decoded": False,
        "test_target_values_emitted": False,
        "validation_target_used_for_eda": False,
        "validation_fit_scope": "train_only",
        "test_reference_fit_scope": test_fit_manifest["fit_scope"],
        "test_fit_query_cluster_and_listing_revision_disjoint": True,
        "forbidden_columns_in_X": [],
        "strict_json_allow_nan_false_and_unicode_nfc": True,
        "imputation": "none; unresolved values remain missing",
    }
    limitations = {
        "schema_version": "task24.limitations.v1",
        "items": [
            "Candidate feature version only; not baseline replacement or official "
            "adoption.",
            "No row-specific TASK18/19/16b correction covers test; existing pinned "
            "F1 covariates are used and unresolved fields remain missing.",
            "Test project identity follows pinned F1 evidence status; TASK24 makes "
            "no peer-based identity decision or profile-verification inference.",
            "Train+validation labels fit target-derived references for test after "
            "feature-policy freeze. Validation target EDA is omitted; test target "
            "is not read.",
            "No imputations were performed; imputed coverage is zero by design.",
            "Research notes are hypothesis sources only, not local effectiveness "
            "evidence.",
        ],
    }

    outputs: dict[str, Any] = {
        "observations.json": full_version,
        "trainval_preservation.json": preservation,
        "full_feature_version.json": {
            "schema_version": "task24.full_feature_version_pointer.v1",
            "observations_path": "observations.json",
            "rows": EXPECTED_ROWS,
            "partitions": EXPECTED_PARTITIONS,
            "test_target_free": True,
        },
        "X_full_candidate_feature_block.json": {
            "schema_version": "task24.X_full_candidate_feature_block.v1",
            "feature_columns": feature_columns,
            "target_field": None,
            "records": feature_records,
        },
        "labels_source_pointer.json": {
            "schema_version": "task24.labels_source_pointer.v1",
            "target_field": "asking_price_vnd",
            "target_semantics": "asking price, not transaction price",
            "records": labels_pointer_records,
        },
        "fold_membership.json": fold_membership,
        "coverage_by_partition.csv": None,
        "feature_dictionary.json": {
            "schema_version": "task24.feature_dictionary.v1",
            "feature_columns": feature_columns,
            "nominal_features_are_unencoded_source_tokens": list(F1_FEATURES)
            + [
                "city",
                "district_category",
                "city_district_category",
                "project_id_category",
            ],
            "support_and_rare_policy": (
                "fit-pool-only; >=5 distinct property clusters; existing train "
                "OOF/validation blocks preserved; test fit from train+validation "
                "after policy freeze"
            ),
            "target_derived_features": [
                "city_district_reference_ppsqm",
                "project_reference_ppsqm",
            ],
            "target_derived_reference_policy": (
                "cluster median then median across clusters; train inner-OOF, "
                "validation train-fit, test train+validation fit; query cluster "
                "and listing revisions excluded"
            ),
            "forbidden_feature_fields": sorted(FORBIDDEN_X_FIELDS),
            "imputation": "none; target never imputed",
        },
        "source_policy.json": policy,
        "parent_contract.json": parent_contract,
        "changes.json": changes,
        "checks.json": checks,
        "limitations.json": limitations,
        "eda_summary.json": eda,
        "summary.json": summary,
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    code_hashes = _copy_code_snapshot(root, run_dir)
    for filename, value in outputs.items():
        if filename.endswith(".csv"):
            continue
        write_json(run_dir / filename, value)
    full_pointer = strict_json_load(run_dir / "full_feature_version.json")
    full_pointer["observations_sha256"] = sha256_file(run_dir / "observations.json")
    write_json(run_dir / "full_feature_version.json", full_pointer)
    _write_csv(run_dir / "coverage_by_partition.csv", coverage)
    (run_dir / "checks.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in checks.items()) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (run_dir / "limitations.txt").write_text(
        "\n".join(f"- {item}" for item in limitations["items"]) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    input_hashes = {
        "task21": {
            "manifest": {
                "path": (TASK21_RUN / "manifest.json").as_posix(),
                "sha256": TASK21_MANIFEST_SHA256,
            },
            "handoff": {
                "path": (TASK21_RUN / "handoff.json").as_posix(),
                "sha256": TASK21_HANDOFF_SHA256,
            },
            "observations": {
                "path": (TASK21_RUN / "observations.json").as_posix(),
                "sha256": TASK21_OBSERVATIONS_SHA256,
            },
            "feature_block": {
                "path": (
                    TASK21_RUN / "X_district_candidate_feature_block.json"
                ).as_posix(),
                "sha256": TASK21_X_SHA256,
            },
            "verified_output_count": task21["verified_output_count"],
            "task20_manifest_sha256": TASK20_MANIFEST_SHA256,
            "task20_handoff_sha256": TASK20_HANDOFF_SHA256,
            "task20_verified_output_count": task21["task20_verified_output_count"],
            "task20_upstream_handoff_output_counts": task21[
                "upstream_handoff_output_counts"
            ],
            "task21_code_hashes": task21["manifest"].get("code_hashes"),
            "task20_code_hashes": task21["task20_manifest"].get("code_hashes"),
            "task20_source_handoff_pins": {
                role: {
                    "run_dir": bundle[0].as_posix(),
                    "manifest_sha256": bundle[1],
                    "handoff_sha256": bundle[2],
                }
                for role, bundle in UPSTREAM_BUNDLES.items()
            },
            "task20_verified_handoff_outputs": task21["task20_manifest"]
            .get("input_hashes", {})
            .get("all_declared_handoff_outputs", {}),
        },
        "f1": {
            "manifest": {
                "path": (F1_RUN / "manifest.json").as_posix(),
                "sha256": F1_MANIFEST_SHA256,
            },
            "adapted_view": {
                "path": adapted_path.as_posix(),
                "sha256": F1_ADAPTED_SHA256,
            },
            "coverage": {
                "path": (F1_RUN / "coverage_before_after.json").as_posix(),
                "sha256": F1_COVERAGE_SHA256,
            },
            "upstream_hashes": preflight["f1"]["upstream_hashes"],
            "code_hashes": preflight["f1"]["manifest"].get("code_sha256"),
            "declared_output_hashes": preflight["f1"]["output_hashes"],
            "verified_output_count": preflight["f1"]["verified_output_count"],
        },
        "fixed_cohort": {"path": COHORT_PATH.as_posix(), "sha256": COHORT_SHA256},
        "fixed_fold_manifest": {"path": FOLD_PATH.as_posix(), "sha256": FOLD_SHA256},
        "policy_docs": preflight["policy_doc_hashes"],
        "research_notes": {
            "path": RESEARCH_NOTES_PATH.as_posix(),
            "sha256": RESEARCH_NOTES_SHA256,
            "role": "hypothesis_source_only",
        },
    }
    input_lock = {
        "schema_version": "task24.execution_input_lock.v1",
        "input_hashes_verified_before_data_merge": True,
        "lock_artifact_written_with_completed_run": True,
        "input_hashes": input_hashes,
        "test_target_policy": (
            "selective parser skips forbidden and unknown values before decoding"
        ),
        "policy_freeze": (
            "TASK20/TASK21 candidate policy; TASK18/19/16b corrections "
            "train/validation-only"
        ),
    }
    write_json(run_dir / "execution_input_lock.json", input_lock)

    output_hashes = {
        path.relative_to(run_dir).as_posix(): sha256_file(path)
        for path in run_dir.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "handoff.json"}
    }
    if any("__pycache__" in path or path.endswith(".pyc") for path in output_hashes):
        raise Task24Error("pyc/cache must not be included in the manifest")
    code_hashes = {key: value for key, value in code_hashes.items()}
    manifest = {
        "schema_version": "task24.manifest.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": summary["status"],
        "config": {
            "expected_partitions": EXPECTED_PARTITIONS,
            "expected_train_clusters": EXPECTED_TRAIN_CLUSTERS,
            "minimum_cluster_support": MIN_CLUSTER_SUPPORT,
            "feature_policy_version": "task20-task21-frozen-source-policy-v1",
            "test_target_access": (
                "target values skipped before JSON decoding; matching field "
                "names are used only to skip"
            ),
            "test_reference_fit_scope": test_fit_manifest["fit_scope"],
            "imputation": "none",
        },
        "execution": {
            "command": command,
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "python_version": __import__("sys").version,
            "merge_executed": True,
        },
        "input_hashes": input_hashes,
        "code_hashes": code_hashes,
        "outputs": output_hashes,
        "provenance": {
            "target_eda_scope": "train_only",
            "validation_target_used_for_eda": False,
            "validation_target_used_for_test_reference_fit": True,
            "test_target_parsed_or_loaded": False,
            "official_model_adoption": False,
            "historical_approval_changed": False,
            "research_notes_role": "hypothesis_source_only",
            "unicode": "UTF-8_NFC",
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(run_dir / "manifest.json")
    observations_sha = sha256_file(run_dir / "observations.json")
    handoff = {
        "schema_version": "task24.handoff.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": summary["status"],
        "dataset_version_created": True,
        "official_model_adoption": False,
        "observations_path": (run_dir / "observations.json")
        .relative_to(root)
        .as_posix(),
        "observations_sha256": observations_sha,
        "full_feature_version_path": (run_dir / "observations.json")
        .relative_to(root)
        .as_posix(),
        "full_feature_version_sha256": observations_sha,
        "full_feature_version_pointer_path": (run_dir / "full_feature_version.json")
        .relative_to(root)
        .as_posix(),
        "full_feature_version_pointer_sha256": sha256_file(
            run_dir / "full_feature_version.json"
        ),
        "feature_block_path": (run_dir / "X_full_candidate_feature_block.json")
        .relative_to(root)
        .as_posix(),
        "feature_block_sha256": sha256_file(
            run_dir / "X_full_candidate_feature_block.json"
        ),
        "labels_source_pointer_path": (run_dir / "labels_source_pointer.json")
        .relative_to(root)
        .as_posix(),
        "labels_source_pointer_sha256": sha256_file(
            run_dir / "labels_source_pointer.json"
        ),
        "eda_path": (run_dir / "eda_summary.json").relative_to(root).as_posix(),
        "eda_sha256": sha256_file(run_dir / "eda_summary.json"),
        "coverage_path": (run_dir / "coverage_by_partition.csv")
        .relative_to(root)
        .as_posix(),
        "coverage_sha256": sha256_file(run_dir / "coverage_by_partition.csv"),
        "manifest_path": (run_dir / "manifest.json").relative_to(root).as_posix(),
        "manifest_sha256": manifest_sha,
        "output_hashes": output_hashes,
        "counts": summary["counts"],
        "handoff_recipients": ["agent3", "agent4"],
    }
    write_json(run_dir / "handoff.json", handoff)
    for relative, expected_hash in output_hashes.items():
        if sha256_file(run_dir / relative) != expected_hash:
            raise Task24Error(f"output hash verification failed: {relative}")
    if sha256_file(run_dir / "manifest.json") != manifest_sha:
        raise Task24Error("manifest hash verification failed")
    if sha256_file(run_dir / "observations.json") != observations_sha:
        raise Task24Error("observations hash verification failed")
    return {
        "run_dir": run_dir.as_posix(),
        "manifest_sha256": manifest_sha,
        "handoff_sha256": sha256_file(run_dir / "handoff.json"),
        "observations_sha256": observations_sha,
        "feature_block_sha256": handoff["feature_block_sha256"],
        "outputs_verified": len(output_hashes),
        "counts": summary["counts"],
    }


def run(root: Path, run_id: str, command: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise Task24Error("run_id may contain only letters, digits, underscore, hyphen")
    if (root / DELIVERY_ROOT / run_id).exists():
        raise Task24Error(f"refusing to overwrite existing run: {run_id}")
    preflight = _preflight(root)
    return _build_run(root, run_id, command, preflight)


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tạo TASK24 full feature candidate target-free cho test."
    )
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    command = (
        f"python -B scripts/run_luna_24_full_feature_version.py --run-id {args.run_id}"
    )
    result = run(args.root.resolve(), args.run_id, command)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
