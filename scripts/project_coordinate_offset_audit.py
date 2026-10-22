"""Target-free audit of listing-to-project coordinate offsets for TASK_08b.

The audit reads only pinned location, project-link, and provenance fields. It
selectively skips asking_price_vnd in the candidate dataset, never changes a
source coordinate, and emits candidate-only proposed decisions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import importlib.util
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "08b_project_coordinate_offset_audit"
TASK08 = Path("reports/avm/coordination_v115/luna_delivery/08_project_geo/run_20261008T095100Z")
TASK02 = Path("reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z")
CORE_ROOT = Path("reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4")
DATASET_ROOT = Path("data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895")
EXPORT_ROOT = Path("reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z")
FOLD_MANIFEST = Path("reports/avm/coordination_v115/luna_delivery/TASK_05_missing/run_20261008T183000Z/fold_manifest.json")
RESEARCH_NOTES = Path("reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json")
FULL_F2_MANIFEST = Path("reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/manifest.json")
PROJECT_MAP_POINTS = Path("data/quality/candidate_builds/v0434/20261005T035332Z/project_map_points.json")
PROJECT_RECORDS = Path("data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json")
PROJECT_CANDIDATES_SOURCE_KEY = "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/project_candidates_frozen.json"
OUTPUT_ROOT = Path("reports/avm/coordination_v115/luna_delivery/08b_project_coordinate_offset_audit")

EXPECTED_HASHES = {
    "task08_manifest": (TASK08 / "manifest.json", "d100d1aef0425f2315e4ceddbbc2f6ed8db1dd0371c4971de506187c7f137383"),
    "task08_handoff": (TASK08 / "handoff.json", "91f83c6202e2de9f3023ba724f5e9e782687b1685cca56b7cebb5d4918c09b83"),
    "task08_summary": (TASK08 / "summary.json", "4089b750ac2f532501f43c2186caa4fcf503e646d28cd92fbc62c796b36215f7"),
    "task08_project_geo_overlay": (TASK08 / "project_geo_overlay.json", "2c8f453fd460b3f109245dd39a47436b8ad7f5771d4f16d5bb21a1775aeaa7ea"),
    "task08_project_coordinate_registry": (TASK08 / "project_coordinate_registry.json", "b3b9253515494d11a6d22208732024287748629814270a25239c10065883d1f1"),
    "task08_coordinate_review154": (TASK08 / "coordinate_review154.json", "8e1c4a5f3a255ac319e6ee0b27ea6b36e63ccbbc6bbb8848a9ae8107859f66d6"),
    "task02_manifest": (TASK02 / "manifest.json", "1c2b11f6c730ed4a85d0089b85f0b70c75d81a91bbd50ea53d082249a89d58c1"),
    "task02_project_scope_overlay": (TASK02 / "project_scope_overlay.json", "d5454e6fcb568bc6cf2bb4bbc42f06367b8bd26a37c37a0e4e65541be8a9a536"),
    "task02_geo34_feature_overlay": (TASK02 / "geo34_feature_overlay.json", "5dedc17939b2c3f761dc98051cde1ac51ff0e35611c1ac92b4442f29a3f8c99a"),
    "coordinate_decisions": (TASK02 / "coordinate_decisions.json", "d5838f33565dac8ca78d36e97149c882338c1852f8ebce75bcc74b0a36450028"),
    "candidate_dataset": (DATASET_ROOT / "modeling_dataset.json", "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"),
    "candidate_manifest": (DATASET_ROOT / "manifest.json", "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004"),
    "core_modeling_view": (CORE_ROOT / "modeling_view.json", "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437"),
    "snapshot_cohort": (CORE_ROOT / "snapshot_cohort.json", "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826"),
    "project_candidates_export": (EXPORT_ROOT / "candidate/project_candidates_frozen.json", "a1c5bd97881757c25c4df6ed5ce169912bd475dc204c2cfd5cba982455e0cb57"),
    "input_export_map": (EXPORT_ROOT / "input_export_map.json", "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291"),
    "project_map_points": (PROJECT_MAP_POINTS, "7339658b4e41cf1bf8809c145dffcd76333ad0ce7f9f8eae2e5adfec5d244167"),
    "project_source_records": (PROJECT_RECORDS, "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d"),
    "research_notes": (RESEARCH_NOTES, "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19"),
    "fold_manifest": (FOLD_MANIFEST, "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"),
    "full_f2_manifest": (FULL_F2_MANIFEST, "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e"),
}

# Review protocol was fixed before opening row-level source evidence.
REVIEW_BUDGET = 200
HIGH_OFFSET_TRIAGE_M = 1_000.0
CRITICAL_OFFSET_TRIAGE_M = 50_000.0
TOP_GLOBAL_CASES = 50
PROJECT_MAX_CASES_AFTER_MANDATORY = REVIEW_BUDGET

EXPECTED_SPLITS = {"train": 4072, "validation": 949, "test": 1242}
EXPECTED_OFFSET_STATS = {
    "n": 3567,
    "median_m": 3.642533607905774,
    "p90_m": 254.72101794930904,
    "p95_m": 852.5788767511677,
    "max_m": 1139509.5347895867,
}
GEO34_FEATURES = (
    "distance_primary_center_m", "distance_major_road_m", "distance_airport_m",
    "distance_coast_m", "distance_lake_m", "distance_river_m", "poi_density_1km",
    "poi_diversity_1km", "road_density_1km", "parks_1km", "schools_1km",
    "hospitals_2km", "malls_3km", "urban_rail_stations_2km", "cultural_pois_3km",
    "commercial_land_share_3km", "distance_cultural_poi_m", "distance_hospital_m",
    "distance_industrial_zone_m", "distance_mall_m", "distance_operational_urban_rail_m",
    "distance_park_m", "distance_railway_station_m", "distance_school_m",
    "distance_tourist_attraction_m", "distance_university_m", "employment_poi_density_3km",
    "green_share_1km", "hotels_3km", "industrial_land_share_3km",
    "tourist_attractions_3km", "universities_3km", "urban_rail_available", "water_share_1km",
)
TARGET_VALUES_SKIPPED = 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant is not allowed: {value}")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def _skip_ws(text: str, index: int) -> int:
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    return index


def _skip_json_value(text: str, index: int) -> int:
    index = _skip_ws(text, index)
    if index >= len(text):
        raise ValueError("unexpected EOF in JSON")
    char = text[index]
    if char == '"':
        index += 1
        while index < len(text):
            if text[index] == "\\":
                index += 2
            elif text[index] == '"':
                return index + 1
            else:
                index += 1
        raise ValueError("unterminated JSON string")
    if char in "[{":
        stack = ["]" if char == "[" else "}"]
        index += 1
        while index < len(text) and stack:
            current = text[index]
            if current == '"':
                index = _skip_json_value(text, index)
                continue
            if current == "[":
                stack.append("]")
            elif current == "{":
                stack.append("}")
            elif current in "]}":
                if not stack or current != stack[-1]:
                    raise ValueError("mismatched JSON container")
                stack.pop()
            index += 1
        if stack:
            raise ValueError("unterminated JSON container")
        return index
    while index < len(text) and text[index] not in ",]} \t\r\n":
        index += 1
    return index


def _decode_string(text: str, index: int) -> tuple[str, int]:
    value, end = json.JSONDecoder().raw_decode(text, index)
    if not isinstance(value, str):
        raise ValueError("expected JSON key")
    return value, end


def _parse_selected_object(text: str, index: int, selected: set[str]) -> tuple[dict[str, Any], int]:
    global TARGET_VALUES_SKIPPED
    index = _skip_ws(text, index)
    if text[index] != "{":
        raise ValueError("expected JSON object")
    index += 1
    result: dict[str, Any] = {}
    while True:
        index = _skip_ws(text, index)
        if text[index] == "}":
            return result, index + 1
        key, index = _decode_string(text, index)
        index = _skip_ws(text, index)
        if text[index] != ":":
            raise ValueError("expected colon in JSON object")
        index = _skip_ws(text, index + 1)
        if key == "asking_price_vnd":
            # Skip target bytes without decoding, storing, logging, or using them.
            TARGET_VALUES_SKIPPED += 1
            index = _skip_json_value(text, index)
        elif key in selected:
            result[key], index = json.JSONDecoder().raw_decode(text, index)
        else:
            index = _skip_json_value(text, index)
        index = _skip_ws(text, index)
        if text[index] == ",":
            index += 1
        elif text[index] != "}":
            raise ValueError("expected comma or object terminator")


def read_selected_records(path: Path, array_key: str, selected: set[str]) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    index = _skip_ws(text, 0)
    if text[index] != "{":
        raise ValueError(f"{path} root must be an object")
    index += 1
    while True:
        index = _skip_ws(text, index)
        if text[index] == "}":
            break
        key, index = _decode_string(text, index)
        index = _skip_ws(text, index)
        if text[index] != ":":
            raise ValueError("expected root colon")
        index = _skip_ws(text, index + 1)
        if key != array_key:
            index = _skip_json_value(text, index)
        else:
            if text[index] != "[":
                raise ValueError(f"{array_key} must be a JSON array")
            index += 1
            records: list[dict[str, Any]] = []
            while True:
                index = _skip_ws(text, index)
                if text[index] == "]":
                    return records
                row, index = _parse_selected_object(text, index, selected)
                records.append(row)
                index = _skip_ws(text, index)
                if text[index] == ",":
                    index += 1
                elif text[index] != "]":
                    raise ValueError("expected record separator")
        index = _skip_ws(text, index)
        if text[index] == ",":
            index += 1
        elif text[index] != "}":
            raise ValueError("expected root separator")
    raise ValueError(f"root field {array_key} not found in {path}")


def unique_by(rows: list[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value or value in result:
            raise ValueError(f"{label} has missing/duplicate {key}")
        result[value] = row
    return result


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def load_task08_module() -> Any:
    sys.dont_write_bytecode = True
    script_path = ROOT / "scripts/project_geo_candidate.py"
    spec = importlib.util.spec_from_file_location("pinned_task08_project_geo_candidate", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not import target-free TASK_08 helper")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_expected_inputs(export_map: dict[str, Any]) -> dict[str, dict[str, str]]:
    actuals: dict[str, dict[str, str]] = {}
    export_entries = export_map.get("exports", {})
    for name, (relative, expected) in EXPECTED_HASHES.items():
        path = ROOT / relative
        if name == "project_candidates_export":
            entry = export_entries.get(PROJECT_CANDIDATES_SOURCE_KEY)
            if not isinstance(entry, dict):
                raise ValueError("pinned project_candidates export missing from input_export_map")
            if entry.get("sha256") != expected:
                raise ValueError("project_candidates hash in input_export_map differs from explicit pin")
            path = ROOT / entry["export_path"]
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"pinned hash mismatch for {name}: expected {expected}; got {actual}")
        actuals[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": actual}
    return actuals


def verify_task08_outputs(manifest: dict[str, Any], handoff: dict[str, Any], verified_inputs: dict[str, dict[str, str]]) -> int:
    declared = manifest.get("outputs")
    handed = handoff.get("handoff_paths")
    if not isinstance(declared, dict) or not isinstance(handed, dict):
        raise ValueError("pinned TASK_08 manifest/handoff output maps are missing")
    task_root = (ROOT / TASK08).resolve()
    for name, record in declared.items():
        if not isinstance(record, dict) or not record.get("path") or not record.get("sha256"):
            raise ValueError(f"TASK_08 manifest output record is malformed: {name}")
        path = (ROOT / record["path"]).resolve()
        if not path.is_relative_to(task_root):
            raise ValueError(f"TASK_08 manifest output escapes its pinned run directory: {name}")
        actual = sha256_file(path)
        if actual != record["sha256"]:
            raise ValueError(f"TASK_08 manifest output hash mismatch: {name}")
        verified_inputs[f"task08_output_{name}"] = {"path": path.relative_to(ROOT).as_posix(), "sha256": actual}
    for name, record in handed.items():
        manifest_record = declared.get(name)
        if not isinstance(record, dict) or not isinstance(manifest_record, dict):
            raise ValueError(f"TASK_08 handoff points to an output absent from its manifest: {name}")
        if record.get("path") != manifest_record.get("path") or record.get("sha256") != manifest_record.get("sha256"):
            raise ValueError(f"TASK_08 handoff and manifest disagree on output path/hash: {name}")
    return len(declared)


def load_project_links(project_export: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], str]:
    links: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for project in project_export.get("candidates", []):
        source_project_id = str(project.get("source_project_id") or "")
        if not source_project_id:
            continue
        for evidence in project.get("evidence", []):
            snapshot_path = str(evidence.get("snapshot_path") or "")
            href = str(evidence.get("href") or "")
            match = re.fullmatch(r"([0-9]+)\.html", snapshot_path)
            if not match or not re.search(rf"-pj{re.escape(source_project_id)}(?:$|[?#])", href, re.I):
                continue
            links[match.group(1)].append({
                "source_project_id": source_project_id,
                "snapshot_path": snapshot_path,
                "snapshot_sha256": evidence.get("snapshot_sha256"),
                "href": href,
                "anchor_ordinal": evidence.get("anchor_ordinal"),
                "evidence_source": "pinned_project_candidates_export",
            })
    return links, str(project_export.get("snapshot_dir") or "")


def hash_or_pinned_export(path: Path, relative_source: str, export_map: dict[str, Any]) -> tuple[str | None, str]:
    try:
        return sha256_file(path), "local_bytes_sha256_verified"
    except PermissionError:
        entry = export_map.get("exports", {}).get(relative_source)
        if not isinstance(entry, dict):
            return None, "EPERM_no_exact_export_in_pinned_input_export_map"
        export_path = ROOT / entry.get("export_path", "")
        expected = entry.get("sha256")
        try:
            actual = sha256_file(export_path)
        except (PermissionError, FileNotFoundError):
            return None, "EPERM_or_missing_exact_pinned_export"
        if actual != expected:
            raise ValueError(f"pinned export hash mismatch for {relative_source}")
        return actual, "exact_pinned_input_export_sha256_verified"
    except FileNotFoundError:
        return None, "local_snapshot_missing"


_TAG_OPEN = re.compile(rb"<([a-z][a-z0-9]*)\b[^>]*>", re.I)
_CLASS_ATTR = re.compile(rb"\bclass\s*=\s*([\"'])(.*?)\1", re.I | re.S)
_TAG_STRIP = re.compile(rb"(?s)<[^>]*>")
_SCRIPT_STYLE = re.compile(rb"(?is)<(script|style)\b.*?</\1\s*>")
_PHONE_OR_EMAIL = re.compile(r"(?i)(?:\b(?:\+?84|0)(?:[ .-]?\d){8,11}\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})")
_PRICE_OR_AREA = re.compile(r"(?i)\b\d[\d., ]*\s*(?:ty|ti|tr(?:ieu)?|vnd|dong|thang|m2)\b")


def extract_address_only(html_bytes: bytes) -> tuple[str | None, str]:
    """Extract only Batdongsan location selector text; never decode the page body wholesale."""
    selectors = (b"re__pr-short-description", b"js__pr-address", b"address")
    candidates: list[tuple[int, bytes]] = []
    for opening in _TAG_OPEN.finditer(html_bytes):
        class_match = _CLASS_ATTR.search(opening.group(0))
        if not class_match:
            continue
        classes = class_match.group(2).lower()
        rank = next((i for i, name in enumerate(selectors) if name in classes), None)
        if rank is None:
            continue
        tag_name = opening.group(1)
        closing = re.search(rb"</" + re.escape(tag_name) + rb"\s*>", html_bytes[opening.end():], re.I)
        if not closing:
            continue
        body = html_bytes[opening.end():opening.end() + closing.start()]
        body = _SCRIPT_STYLE.sub(b" ", body)
        # Decode only the selected address element, not script/price/contact regions.
        text = html.unescape(_TAG_STRIP.sub(b" ", body).decode("utf-8", "replace"))
        text = " ".join(text.split())
        if text:
            candidates.append((rank, text))
    if not candidates:
        return None, "no_address_selector_found"
    for _rank, text in sorted(candidates, key=lambda item: item[0]):
        if _PHONE_OR_EMAIL.search(text) or _PRICE_OR_AREA.search(normalize_text(text)):
            continue
        return text[:320], "address_selector_extracted_sensitive_patterns_absent"
    return None, "address_selector_with_sensitive_text_suppressed"


def normalize_text(value: Any) -> str:
    import unicodedata

    text = str(value or "").lower().replace("đ", "d")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def select_review_queue(
    pairs: list[dict[str, Any]], budget: int
) -> tuple[set[str], dict[str, set[str]]]:
    flags: dict[str, set[str]] = defaultdict(set)
    ordered = sorted(pairs, key=lambda row: (-row["offset_m_raw"], row["observation_id"]))
    chosen: set[str] = set()

    def add(row: dict[str, Any], reason: str) -> None:
        chosen.add(row["observation_id"])
        flags[row["observation_id"]].add(reason)

    for row in ordered:
        if row["offset_m_raw"] >= CRITICAL_OFFSET_TRIAGE_M:
            add(row, "critical_offset_ge_50000m")
        elif row["offset_m_raw"] >= HIGH_OFFSET_TRIAGE_M:
            add(row, "high_offset_ge_1000m")
    for row in ordered[:TOP_GLOBAL_CASES]:
        add(row, "top_50_global")

    city_max: dict[str, dict[str, Any]] = {}
    project_max: dict[str, dict[str, Any]] = {}
    for row in pairs:
        city = row.get("source_city_label") or "__missing_city__"
        project = row["project_id"]
        if city not in city_max or row["offset_m_raw"] > city_max[city]["offset_m_raw"]:
            city_max[city] = row
        if project not in project_max or row["offset_m_raw"] > project_max[project]["offset_m_raw"]:
            project_max[project] = row
    for row in city_max.values():
        add(row, "city_maximum")
    if len(chosen) > budget:
        raise ValueError(f"mandatory high-offset/global/city queue exceeds budget: {len(chosen)} > {budget}")
    for row in sorted(project_max.values(), key=lambda item: (-item["offset_m_raw"], item["project_id"], item["observation_id"])):
        if len(chosen) >= budget:
            break
        add(row, "project_maximum")
    return chosen, flags


def classify_offset(row: dict[str, Any]) -> tuple[str, str]:
    if not row["href_exact_project_id"] or not row["project_pin_profile_hash_match"]:
        return "join_error", "exact project href/pin/profile linkage did not agree; preserve missing and do not repair by nearest/majority"
    source_city = row.get("source_city_label")
    if row.get("profile_address_supports_source_city") and row.get("listing_coord_inside_city_envelope") is True and row.get("project_pin_inside_city_envelope") is False:
        return "project_pin_conflict", "project profile address supports source city, source listing point is inside its broad plausibility envelope, but paramsMap project pin is outside it; project pin needs source review"
    if row.get("profile_address_supports_source_city") and row.get("listing_coord_inside_city_envelope") is False and row.get("project_pin_inside_city_envelope") is True:
        return "listing_pin_conflict", "source city/profile support the project pin while source listing point falls outside the broad city plausibility envelope; do not rewrite source coordinates"
    if row.get("profile_has_multiphase_cue") and row["offset_m_raw"] >= HIGH_OFFSET_TRIAGE_M:
        return "multi_phase_project", "project profile name/address contains explicit phase/subdivision cue; project scope remains distinct from listing/tower scope"
    if row["offset_m_raw"] < HIGH_OFFSET_TRIAGE_M and row.get("profile_address_supports_source_city") and row.get("project_pin_inside_city_envelope") is True:
        return "consistent_or_small_offset", "exact project href/profile/map-pin evidence and source locality agree; small offset is descriptive, not a coordinate correction"
    return "unresolved", "offset cause is not established by pinned locality/profile evidence; keep source coordinates and do not infer a tower/centroid or majority point"


def source_locality_supports_profile(city: Any, profile_address: Any, helper: Any) -> tuple[bool, str | None, str]:
    return helper.address_city_match(city, profile_address)


def in_city_envelope(city: Any, lat: Any, lon: Any, coordinate_is_in_city: Any, city_bounds: dict[str, Any]) -> bool | None:
    key = str(city or "")
    if key not in city_bounds:
        return None
    return bool(coordinate_is_in_city(key, lat, lon))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--review-budget", type=int, default=REVIEW_BUDGET)
    args = parser.parse_args()
    if not re.fullmatch(r"run_[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("run-id must be a stable run_... label")
    if args.review_budget != REVIEW_BUDGET:
        raise ValueError(f"the precommitted review budget is fixed at {REVIEW_BUDGET}")

    export_map_path = ROOT / EXPECTED_HASHES["input_export_map"][0]
    if sha256_file(export_map_path) != EXPECTED_HASHES["input_export_map"][1]:
        raise ValueError("pinned input_export_map SHA256 mismatch")
    export_map = read_json(export_map_path)
    verified_inputs = verify_expected_inputs(export_map)

    helper = load_task08_module()
    sys.path.insert(0, str(ROOT / "src"))
    from avm.quality import CITY_BOUNDS, coordinate_is_in_city  # type: ignore[import-not-found]

    task08_manifest = read_json(ROOT / TASK08 / "manifest.json")
    task08_summary = read_json(ROOT / TASK08 / "summary.json")
    task08_handoff = read_json(ROOT / TASK08 / "handoff.json")
    task08_output_count = verify_task08_outputs(task08_manifest, task08_handoff, verified_inputs)
    project_geo = read_json(ROOT / TASK08 / "project_geo_overlay.json")
    registry_payload = read_json(ROOT / TASK08 / "project_coordinate_registry.json")
    review154 = read_json(ROOT / TASK08 / "coordinate_review154.json")
    coordinate_payload = read_json(ROOT / TASK02 / "coordinate_decisions.json")
    project_scope_payload = read_json(ROOT / TASK02 / "project_scope_overlay.json")
    fold_manifest = read_json(ROOT / FOLD_MANIFEST)
    research_notes = read_json(ROOT / RESEARCH_NOTES)
    full_f2_manifest = read_json(ROOT / FULL_F2_MANIFEST)
    project_map_points = read_selected_records(ROOT / PROJECT_MAP_POINTS, "records", {
        "source_project_id", "latitude", "longitude", "status", "snapshot_path", "snapshot_sha256", "evidence_path",
    })
    project_records = read_selected_records(ROOT / PROJECT_RECORDS, "detail_records", {
        "source_project_id", "name", "project_name_raw", "address", "location", "project_url", "source_url", "provenance",
    })
    core_rows = read_selected_records(ROOT / CORE_ROOT / "modeling_view.json", "records", {
        "observation_id", "source_listing_id", "property_cluster_id", "city", "district",
    })
    candidate_rows = read_selected_records(ROOT / DATASET_ROOT / "modeling_dataset.json", "records", {
        "observation_id", "source_listing_id", "property_cluster_id", "city", "district", "ward",
        "latitude", "longitude", "geo_coordinate_source", "coordinate_resolution_status", "coordinate_quality",
        "geo_point_id", "geo_provenance", "geo_status",
    })
    project_export_path = ROOT / verified_inputs["project_candidates_export"]["path"]
    project_export = read_json(project_export_path)
    links_by_listing, snapshot_dir = load_project_links(project_export)

    decisions = unique_by(coordinate_payload.get("records", []), "observation_id", "coordinate_decisions")
    project_geo_rows = unique_by(project_geo.get("records", []), "observation_id", "project_geo_overlay")
    core = unique_by(core_rows, "observation_id", "core_modeling_view")
    candidate = unique_by(candidate_rows, "observation_id", "candidate_modeling_dataset")
    registry = unique_by(registry_payload.get("projects", []), "project_id", "project_coordinate_registry")
    map_points = unique_by(project_map_points, "source_project_id", "project_map_points")
    profiles = unique_by(project_records, "source_project_id", "project_source_records")
    review154_by_id = unique_by(review154.get("records", []), "observation_id", "coordinate_review154")
    task02_scope = unique_by(project_scope_payload.get("records", []), "observation_id", "project_scope_overlay")

    if task08_manifest.get("status") != "complete_candidate_sidecar_no_benchmark":
        raise ValueError("TASK_08 manifest status is not the pinned completed candidate sidecar")
    if project_geo.get("target_included") is not False or len(project_geo.get("feature_allowlist", [])) != 34:
        raise ValueError("TASK_08 project overlay target/schema contract mismatch")
    if len(decisions) != 6263 or len(project_geo_rows) != 6263 or len(registry) != 888:
        raise ValueError("TASK_08/TASK_02 schema or row counts changed")
    if review154.get("review_count") != 154 or len(review154_by_id) != 154:
        raise ValueError("pinned coordinate review queue changed")
    if project_geo.get("feature_allowlist") != [f"project_geo_{f}" for f in GEO34_FEATURES]:
        raise ValueError("project GEO feature allowlist differs from exact GEO34 contract")
    research_use = task08_summary.get("research_notes_use", {})
    research_interpretation = str(research_use.get("interpretation", "") if isinstance(research_use, dict) else research_use).lower()
    if "hypothesis" not in research_interpretation or "guarantee" not in research_interpretation:
        raise ValueError("research notes must be labeled hypothesis-only")

    core_ids = set(core)
    candidate_ids = set(candidate)
    if not set(decisions) <= core_ids or not set(decisions) <= candidate_ids:
        raise ValueError("B cohort IDs are missing from the target-safe source views")
    if set(decisions) != set(project_geo_rows):
        raise ValueError("coordinate-decision and project-GEO overlay IDs are not a 1:1 match")
    if len(task02_scope) != 675:
        raise ValueError(f"expected 675 pinned project-scope rows, got {len(task02_scope)}")
    for oid, decision in decisions.items():
        geo_row = project_geo_rows[oid]
        if geo_row.get("observation_id") != oid or geo_row.get("source_listing_id") != decision.get("source_listing_id") or geo_row.get("partition") != decision.get("partition"):
            raise ValueError(f"project-GEO observation/listing/split join mismatch for {oid}")
    split_counts = Counter(str(row.get("partition")) for row in decisions.values())
    if dict(split_counts) != EXPECTED_SPLITS:
        raise ValueError(f"core B split counts changed: {dict(split_counts)}")
    source_status_counts = Counter(str(row.get("current_status")) for row in decisions.values())
    expected_location_status_counts = {
        "listing_valid": 5434,
        "project_map_proxy": 675,
        "project_city_mismatch": 71,
        "project_map_point_cross_city": 21,
        "unresolved": 62,
    }
    if dict(source_status_counts) != expected_location_status_counts:
        raise ValueError(f"pinned location status counts changed: {dict(source_status_counts)}")
    train_clusters = {core[oid].get("property_cluster_id") for oid, row in decisions.items() if row.get("partition") == "train"}
    if len(train_clusters) != 3921:
        raise ValueError(f"expected 3,921 train property clusters, got {len(train_clusters)}")
    if fold_manifest.get("schema_version") != "task05-fold-manifest-v1" or fold_manifest.get("train_rows") != 4072 or fold_manifest.get("group_field") != "property_cluster_id":
        raise ValueError("canonical fold manifest schema/count mismatch")
    fold_for_id: dict[str, int] = {}
    fold_sets: list[tuple[set[str], set[str]]] = []
    for fold_index, fold in enumerate(fold_manifest.get("folds", [])):
        oof_ids = fold.get("oof_ids", [])
        fit_id_list = fold.get("fit_ids", [])
        if not isinstance(oof_ids, list) or not isinstance(fit_id_list, list):
            raise ValueError("fold manifest fit_ids/oof_ids must be lists")
        oof_set, fit_ids = set(oof_ids), set(fit_id_list)
        if len(oof_set) != len(oof_ids) or len(fit_ids) != len(fit_id_list) or oof_set & fit_ids:
            raise ValueError("fold manifest has duplicate or overlapping fit/OOF IDs")
        fold_sets.append((fit_ids, oof_set))
        for oid in oof_ids:
            if oid in fold_for_id:
                raise ValueError("fold manifest duplicates an OOF observation ID")
            fold_for_id[oid] = fold_index
    train_ids = {oid for oid, row in decisions.items() if row.get("partition") == "train"}
    if set(fold_for_id) != train_ids or len(fold_for_id) != 4072:
        raise ValueError("canonical OOF folds do not partition pinned train IDs")
    train_cluster_by_id = {oid: core[oid].get("property_cluster_id") for oid in train_ids}
    for fit_ids, oof_ids in fold_sets:
        if fit_ids | oof_ids != train_ids or fit_ids & oof_ids:
            raise ValueError("canonical fold fit/OOF IDs do not partition pinned train IDs")
        if {train_cluster_by_id[oid] for oid in fit_ids} & {train_cluster_by_id[oid] for oid in oof_ids}:
            raise ValueError("canonical OOF fold leaks property_cluster_id across fit and OOF")
    if any(oid in fold_for_id for oid, row in decisions.items() if row.get("partition") != "train"):
        raise ValueError("validation/test ID leaked into the train-only fold map")

    links_export = project_export.get("candidates", [])
    if not isinstance(links_export, list):
        raise ValueError("candidate project export has no candidates list")
    map_point_statuses = Counter(row.get("status") for row in project_map_points)
    project_id_to_source = {key: str(row.get("source_project_id") or "") for key, row in registry.items()}

    # Verify project registry provenance against pinned map-point and profile rows.
    project_pin_checks = 0
    for project_id, item in registry.items():
        source_id = str(item.get("source_project_id") or "")
        pin = map_points.get(source_id)
        profile = profiles.get(source_id)
        if not source_id or not pin or not profile:
            raise ValueError(f"project registry is missing pinned source map/profile for {project_id}")
        provenance = profile.get("provenance") or {}
        pin_coord = item.get("raw_project_map_coordinate") or {}
        if (pin_coord.get("latitude"), pin_coord.get("longitude")) != (pin.get("latitude"), pin.get("longitude")):
            raise ValueError(f"project registry coordinates differ from pinned project_map_points for {project_id}")
        if item.get("project_profile_snapshot_path") != provenance.get("snapshot_path") or item.get("project_profile_snapshot_sha256") != provenance.get("snapshot_sha256"):
            raise ValueError(f"project profile provenance mismatch for {project_id}")
        if pin.get("snapshot_path") != provenance.get("snapshot_path") or pin.get("snapshot_sha256") != provenance.get("snapshot_sha256"):
            raise ValueError(f"project map pin/profile snapshot binding mismatch for {project_id}")
        normalized = helper.normalize_point(pin_coord.get("latitude"), pin_coord.get("longitude"))
        if not normalized or normalized[0] != item.get("normalized_coordinate_key"):
            raise ValueError(f"project pin 6dp coordinate key mismatch for {project_id}")
        if item.get("coordinate_scope") != "project" or "not listing_valid" not in str(item.get("coordinate_semantics", "")):
            raise ValueError(f"project registry scope was promoted for {project_id}")
        project_pin_checks += 1

    pairs: list[dict[str, Any]] = []
    failed_pair_candidates: list[dict[str, Any]] = []
    for observation_id, decision in decisions.items():
        geo_row = project_geo_rows[observation_id]
        if decision.get("current_status") != "listing_valid" or geo_row.get("coordinate_scope") != "project":
            continue
        project_id = str(decision.get("project_id") or "")
        project = registry.get(project_id)
        source_listing_id = str(decision.get("source_listing_id") or "")
        candidate_links = links_by_listing.get(source_listing_id, [])
        exact = [row for row in candidate_links if row.get("source_project_id") == project_id.removeprefix("batdongsan:pj")]
        profile_id = project_id.removeprefix("batdongsan:pj")
        listing = candidate[observation_id]
        original = decision.get("original_coordinate") or {}
        listing_lat = finite_number(original.get("latitude"))
        listing_lon = finite_number(original.get("longitude"))
        candidate_lat = finite_number(listing.get("latitude"))
        candidate_lon = finite_number(listing.get("longitude"))
        reasons: list[str] = []
        if not project or not exact:
            reasons.append("exact_project_href_or_registry_missing")
        if geo_row.get("project_id") != project_id or geo_row.get("source_listing_id") != source_listing_id or geo_row.get("partition") != decision.get("partition"):
            reasons.append("project_geo_overlay_id_listing_or_split_mismatch")
        if listing_lat is None or listing_lon is None or candidate_lat is None or candidate_lon is None:
            reasons.append("listing_coordinate_missing_or_invalid")
        if reasons:
            failed_pair_candidates.append({
                "observation_id": observation_id, "source_listing_id": source_listing_id,
                "project_id": project_id, "reason_codes": reasons,
                "coordinate_scope": geo_row.get("coordinate_scope"),
            })
            continue
        assert project is not None and exact
        if (listing_lat, listing_lon) != (candidate_lat, candidate_lon):
            failed_pair_candidates.append({
                "observation_id": observation_id, "source_listing_id": source_listing_id,
                "project_id": project_id, "reason_codes": ["candidate_coordinate_parse_or_join_mismatch"],
            })
            continue
        project_profile = profiles[profile_id]
        map_point = map_points[profile_id]
        project_address = project.get("source_project_address") or project_profile.get("address") or project_profile.get("location")
        source_city = listing.get("city") or core[observation_id].get("city")
        source_district = listing.get("district") or core[observation_id].get("district")
        source_ward = listing.get("ward")
        profile_match, profile_match_basis, profile_match_reason = source_locality_supports_profile(
            source_city, project_address, helper
        )
        project_pin = project.get("raw_project_map_coordinate") or {}
        listing_point = {"latitude": listing_lat, "longitude": listing_lon}
        project_point = {"latitude": finite_number(project_pin.get("latitude")), "longitude": finite_number(project_pin.get("longitude"))}
        if project_point["latitude"] is None or project_point["longitude"] is None:
            raise ValueError(f"project pin is non-finite for {project_id}")
        offset_raw = helper.haversine_m(listing_lat, listing_lon, project_point["latitude"], project_point["longitude"])
        listing_normalized = helper.normalize_point(listing_lat, listing_lon)
        project_normalized = helper.normalize_point(project_point["latitude"], project_point["longitude"])
        if not listing_normalized or not project_normalized:
            raise ValueError(f"coordinate normalization failed for {observation_id}")
        offset_geo6 = helper.haversine_m(listing_normalized[1], listing_normalized[2], project_normalized[1], project_normalized[2])
        evidence_obj = decision.get("evidence") or {}
        geo_feature_meta = (geo_row.get("project_geo_feature_provenance") or {}).get("distance_primary_center_m") or {}
        href = exact[0]
        href_exact = len({x.get("source_project_id") for x in candidate_links}) == 1 and bool(exact)
        city_inside = in_city_envelope(source_city, listing_lat, listing_lon, coordinate_is_in_city, CITY_BOUNDS)
        project_inside = in_city_envelope(source_city, project_point["latitude"], project_point["longitude"], coordinate_is_in_city, CITY_BOUNDS)
        project_name = project.get("project_name") or project_profile.get("name") or project_profile.get("project_name_raw")
        cue_text = normalize_text(f"{project_name or ''} {project_address or ''}")
        profile_has_multiphase = bool(re.search(r"\b(?:phase|giai doan|phan khu|multi phase|subdivision)\b", cue_text))
        source_location_provenance = {
            "candidate_dataset_sha256": verified_inputs["candidate_dataset"]["sha256"],
            "core_modeling_view_sha256": verified_inputs["core_modeling_view"]["sha256"],
            "coordinate_decisions_sha256": verified_inputs["coordinate_decisions"]["sha256"],
            "original_coordinate_source": original.get("source"),
            "candidate_geo_coordinate_source": listing.get("geo_coordinate_source"),
            "candidate_geo_status": listing.get("geo_status"),
            "candidate_geo_point_id": listing.get("geo_point_id") or evidence_obj.get("geo_point_id"),
        }
        expected_listing_key = f"{listing_normalized[1]:.6f},{listing_normalized[2]:.6f}"
        expected_project_key = f"{project_normalized[1]:.6f},{project_normalized[2]:.6f}"
        project_geo_key_match = geo_feature_meta.get("coordinate_key") == expected_project_key
        listing_geo_key_match = (source_location_provenance.get("candidate_geo_point_id") in {None, expected_listing_key})
        if not href_exact or not project_geo_key_match or not listing_geo_key_match:
            failed_pair_candidates.append({
                "observation_id": observation_id, "source_listing_id": source_listing_id,
                "project_id": project_id,
                "reason_codes": [
                    *([] if href_exact else ["ambiguous_or_non_exact_project_href"]),
                    *([] if project_geo_key_match else ["project_6dp_feature_join_key_mismatch"]),
                    *([] if listing_geo_key_match else ["listing_6dp_coordinate_key_mismatch"]),
                ],
            })
            continue
        pair = {
            "observation_id": observation_id,
            "source_listing_id": source_listing_id,
            "property_cluster_id": core[observation_id].get("property_cluster_id"),
            "partition": decision.get("partition"),
            "oof_fold": None,
            "source_city_label": source_city,
            "source_district_label": source_district,
            "source_ward_label": source_ward,
            "admin_epoch_reference": (decision.get("admin_epoch") or {}).get("reference"),
            "admin_mapping_applied": (decision.get("admin_epoch") or {}).get("mapping_applied", False),
            "project_id": project_id,
            "source_project_id": project_profile.get("source_project_id"),
            "project_name": project_name,
            "project_profile_address": project_address,
            "project_profile_url": project.get("source_project_url") or project_profile.get("project_url"),
            "listing_latitude_raw": listing_lat,
            "listing_longitude_raw": listing_lon,
            "project_latitude_raw": project_point["latitude"],
            "project_longitude_raw": project_point["longitude"],
            "listing_latitude_geo6": listing_normalized[1],
            "listing_longitude_geo6": listing_normalized[2],
            "project_latitude_geo6": project_normalized[1],
            "project_longitude_geo6": project_normalized[2],
            "offset_m_raw": offset_raw,
            "offset_m_geo6": offset_geo6,
            "rounding_delta_m": abs(offset_geo6 - offset_raw),
            "listing_coordinate_source": original.get("source"),
            "candidate_geo_coordinate_source": listing.get("geo_coordinate_source"),
            "candidate_coordinate_resolution_status": listing.get("coordinate_resolution_status"),
            "candidate_geo_point_id": source_location_provenance.get("candidate_geo_point_id"),
            "project_geo_coordinate_key": geo_feature_meta.get("coordinate_key"),
            "href_exact_project_id": href_exact,
            "href_snapshot_path": href.get("snapshot_path"),
            "href_snapshot_sha256": href.get("snapshot_sha256"),
            "href": href.get("href"),
            "href_anchor_ordinal": href.get("anchor_ordinal"),
            "href_source_export": verified_inputs["project_candidates_export"]["path"],
            "profile_snapshot_path": project.get("project_profile_snapshot_path"),
            "profile_snapshot_sha256": project.get("project_profile_snapshot_sha256"),
            "map_pin_evidence_path": project.get("coordinate_evidence_path"),
            "map_pin_status": map_point.get("status"),
            "project_pin_profile_hash_match": True,
            "profile_address_supports_source_city": profile_match,
            "profile_address_match_basis": profile_match_basis,
            "profile_address_match_reason": profile_match_reason,
            "listing_coord_inside_city_envelope": city_inside,
            "project_pin_inside_city_envelope": project_inside,
            "profile_has_multiphase_cue": profile_has_multiphase,
            "coordinate_scope": "project",
            "coordinate_crs_note": "geographic decimal latitude/longitude as pinned; no reprojection; axis order is lat,lon; source row does not declare an explicit CRS identifier",
            "coordinate_rounding_note": "raw source coordinates used for offset; separate 6-decimal GEO-v4 cache-key sensitivity also computed",
            "source_location_provenance": source_location_provenance,
            "reviewed": False,
            "review_queue_reasons": [],
        }
        pairs.append(pair)

    if failed_pair_candidates:
        raise ValueError(f"strict-linked pair candidates failed join/coordinate checks: {len(failed_pair_candidates)}; review failed candidates in code logs before output")
    if len(pairs) != EXPECTED_OFFSET_STATS["n"] or len({row["observation_id"] for row in pairs}) != len(pairs):
        raise ValueError(f"strict-linked pair count/unique ID mismatch: {len(pairs)}")
    if set(links_by_listing) == set():
        raise ValueError("candidate export yielded no project href evidence")

    for row in pairs:
        if row["partition"] == "train":
            row["oof_fold"] = fold_for_id[row["observation_id"]]
    queue_ids, queue_flags = select_review_queue(pairs, args.review_budget)
    if len(queue_ids) != REVIEW_BUDGET:
        raise ValueError(f"expected the fixed {REVIEW_BUDGET}-case review queue, got {len(queue_ids)}")

    # Evidence inspection starts only after the deterministic target-free queue is fixed.
    snapshot_root = Path(snapshot_dir)
    if not snapshot_root.is_absolute():
        snapshot_root = ROOT / snapshot_root
    snapshot_root = snapshot_root.resolve()
    if not snapshot_root.is_relative_to(ROOT.resolve()):
        raise ValueError("pinned listing snapshot directory escapes the workspace")
    evidence_snapshot_ids = queue_ids | {
        oid for oid, row in decisions.items()
        if row.get("current_status") in {"project_map_proxy", "project_city_mismatch"}
    }
    listing_hash_cache: dict[str, dict[str, Any]] = {}
    pair_by_id = {row["observation_id"]: row for row in pairs}
    for observation_id in evidence_snapshot_ids:
        decision = decisions[observation_id]
        listing_id = str(decision.get("source_listing_id") or "")
        candidate_links = links_by_listing.get(listing_id, [])
        project_id = str(decision.get("project_id") or "").removeprefix("batdongsan:pj")
        evidence = next((item for item in candidate_links if item.get("source_project_id") == project_id), None)
        if not evidence:
            listing_hash_cache[observation_id] = {"status": "exact_href_evidence_missing"}
            continue
        relative_snapshot = f"data/raw/detail_html/{evidence['snapshot_path']}"
        snapshot_path = (snapshot_root / evidence["snapshot_path"]).resolve()
        if not snapshot_path.is_relative_to(ROOT.resolve()):
            raise ValueError("listing snapshot path escapes workspace")
        actual_hash, hash_status = hash_or_pinned_export(snapshot_path, relative_snapshot, export_map)
        expected_hash = evidence.get("snapshot_sha256")
        if actual_hash and expected_hash and actual_hash != expected_hash:
            raise ValueError(f"listing href evidence snapshot SHA mismatch: {evidence['snapshot_path']}")
        excerpt, excerpt_status = (None, "not_in_offset_review_queue")
        if observation_id in queue_ids or observation_id in evidence_snapshot_ids:
            if actual_hash:
                try:
                    raw = snapshot_path.read_bytes()
                    excerpt, excerpt_status = extract_address_only(raw)
                except PermissionError:
                    excerpt_status = "EPERM_address_selective_parse_skipped"
                except FileNotFoundError:
                    excerpt_status = "listing_snapshot_missing_address_not_parsed"
            else:
                excerpt_status = "address_not_parsed_without_verified_snapshot_hash"
        listing_hash_cache[observation_id] = {
            "path": relative_snapshot,
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "hash_status": hash_status,
            "address_excerpt_sanitized": excerpt,
            "address_excerpt_status": excerpt_status,
        }

    for row in pairs:
        row["reviewed"] = row["observation_id"] in queue_ids
        row["review_queue_reasons"] = sorted(queue_flags.get(row["observation_id"], set()))
        row["listing_href_snapshot_hash_status"] = listing_hash_cache.get(row["observation_id"], {}).get("hash_status", "not_independently_hashed_not_reviewed")
        row["offset_classification"] = None
        row["candidate_decision"] = None
        if row["reviewed"]:
            row["listing_address_excerpt_status"] = listing_hash_cache[row["observation_id"]].get("address_excerpt_status")
            classification, reason = classify_offset(row)
            row["offset_classification"] = classification
            row["candidate_decision"] = reason
        else:
            row["listing_address_excerpt_status"] = "not_reviewed_by_precommitted_offset_budget"

    # Review project-only sidecar evidence for all 746 rows, without requiring a listing-precision claim.
    fallback_ids = [oid for oid, row in decisions.items() if row.get("current_status") in {"project_map_proxy", "project_city_mismatch"}]
    if len(fallback_ids) != 746:
        raise ValueError(f"expected 746 project fallback rows, got {len(fallback_ids)}")
    fallback_source_counts = Counter(decisions[oid].get("current_status") for oid in fallback_ids)
    if dict(fallback_source_counts) != {"project_map_proxy": 675, "project_city_mismatch": 71}:
        raise ValueError(f"pinned project fallback status counts changed: {dict(fallback_source_counts)}")
    review_fallback: list[dict[str, Any]] = []
    fallback_by_id = {oid: decisions[oid] for oid in fallback_ids}
    scope675 = task02_scope
    for observation_id in sorted(fallback_ids):
        decision = decisions[observation_id]
        geo_row = project_geo_rows[observation_id]
        project_id = str(decision.get("project_id") or "")
        project = registry.get(project_id)
        source_listing_id = str(decision.get("source_listing_id") or "")
        candidates = links_by_listing.get(source_listing_id, [])
        project_source_id = project_id.removeprefix("batdongsan:pj")
        exact_href = [item for item in candidates if item.get("source_project_id") == project_source_id]
        exact_href_unique = bool(exact_href) and {item.get("source_project_id") for item in candidates} == {project_source_id}
        listing = candidate[observation_id]
        core_row = core[observation_id]
        source_city = listing.get("city") or core_row.get("city")
        source_address = listing.get("ward")
        profile_address = (project or {}).get("source_project_address")
        profile_match, match_basis, match_reason = source_locality_supports_profile(source_city, profile_address, helper)
        pin = (project or {}).get("raw_project_map_coordinate") or {}
        pin_inside = in_city_envelope(source_city, pin.get("latitude"), pin.get("longitude"), coordinate_is_in_city, CITY_BOUNDS)
        decision_review = review154_by_id.get(observation_id, {})
        pinned_scope = scope675.get(observation_id)
        status = decision.get("current_status")
        is_proxy675 = status == "project_map_proxy"
        if is_proxy675:
            scope_evidence_ok = bool(
                pinned_scope
                and pinned_scope.get("verification_status") == "verified_project_scope_auxiliary"
                and pinned_scope.get("listing_valid_for_model") is False
                and pinned_scope.get("scope_unit") == "project"
                and (pinned_scope.get("project_coordinate") or {}).get("latitude") == pin.get("latitude")
                and (pinned_scope.get("project_coordinate") or {}).get("longitude") == pin.get("longitude")
            )
        else:
            scope_evidence_ok = bool(decision_review.get("candidate_fallback_allowed") is True)
        evidence_ok = bool(
            exact_href_unique
            and project is not None
            and project.get("coordinate_scope") == "project"
            and project.get("coordinate_evidence_path") == "paramsMap.latitude/longitude"
            and project.get("project_profile_snapshot_sha256")
            and scope_evidence_ok
            and finite_number(pin.get("latitude")) is not None
            and finite_number(pin.get("longitude")) is not None
            # The broad source-city envelope is a diagnostic only. An older/newer
            # administrative label must not veto an otherwise evidence-backed project.
            and geo_row.get("coordinate_scope") == "project"
        )
        evidence_snapshot = listing_hash_cache.get(observation_id, {})
        reason = (
            "exact listing href + pinned project profile/map point + pinned TASK_02 project-scope/address review evidence; project scope only; listing precision is not required; city-envelope/profile-locality comparison remains diagnostic"
            if evidence_ok else
            "project-scope identity/profile/map-pin evidence is incomplete; keep missing pending review"
        )
        review_fallback.append({
            "observation_id": observation_id,
            "source_listing_id": source_listing_id,
            "partition": decision.get("partition"),
            "property_cluster_id": core_row.get("property_cluster_id"),
            "original_coordinate_status": status,
            "admin_epoch": decision.get("admin_epoch"),
            "source_city_label": source_city,
            "source_district_label": listing.get("district") or core_row.get("district"),
            "source_ward_label": source_address,
            "listing_address_excerpt_sanitized": evidence_snapshot.get("address_excerpt_sanitized"),
            "listing_address_excerpt_status": evidence_snapshot.get("address_excerpt_status", "address_not_required_for_project_scope"),
            "project_id": project_id,
            "project_name": (project or {}).get("project_name"),
            "project_profile_address": profile_address,
            "project_profile_url": (project or {}).get("source_project_url"),
            "project_profile_snapshot_path": (project or {}).get("project_profile_snapshot_path"),
            "project_profile_snapshot_sha256": (project or {}).get("project_profile_snapshot_sha256"),
            "project_map_pin": (project or {}).get("raw_project_map_coordinate"),
            "project_map_pin_evidence_path": (project or {}).get("coordinate_evidence_path"),
            "project_map_pin_status": map_points.get(project_source_id, {}).get("status"),
            "project_pin_inside_source_city_envelope": pin_inside,
            "source_city_envelope_is_diagnostic_only": True,
            "profile_address_supports_source_city": profile_match,
            "profile_address_match_basis": match_basis,
            "profile_address_match_reason": match_reason,
            "scope_evidence_basis": "task02_project_scope_overlay" if is_proxy675 else "task08_coordinate_review154_candidate_fallback_allowed",
            "direct_project_href_exact": exact_href_unique,
            "project_href_evidence": exact_href[0] if exact_href_unique else None,
            "project_href_snapshot_hash_status": evidence_snapshot.get("hash_status", "not_independently_hashed"),
            "pinned_task02_scope_evidence": pinned_scope if is_proxy675 else None,
            "task08_city_review_decision": decision_review.get("candidate_decision"),
            "task08_city_review_reason": decision_review.get("evidence_summary"),
            "coordinate_scope": "project" if evidence_ok else "missing",
            "candidate_project_only_eligible": evidence_ok,
            "decision_status": "proposed_not_approved",
            "reason": reason,
            "source_lat_lon_modified": False,
            "admin_mapping_applied": False,
        })

    # Build project-only allowlist: only explicit listing href + profile/map-pin evidence; unresolved project-pin conflicts remain missing.
    fallback_eligibility = {row["observation_id"]: row["candidate_project_only_eligible"] for row in review_fallback}
    review_by_id: dict[str, dict[str, Any]] = {}
    review_records: list[dict[str, Any]] = []
    project_only_records: list[dict[str, Any]] = []
    proposed_records: dict[str, dict[str, Any]] = {}
    reviewed_project_pin_conflict_ids: set[str] = set()
    for row in pairs:
        if not row["reviewed"]:
            continue
        observation_id = row["observation_id"]
        link_evidence = links_by_listing[row["source_listing_id"]]
        exact_evidence = next(item for item in link_evidence if item.get("source_project_id") == row["source_project_id"])
        hash_info = listing_hash_cache.get(observation_id, {})
        project_profile = profiles[str(row["source_project_id"])]
        listing = candidate[observation_id]
        decision = decisions[observation_id]
        category = row["offset_classification"]
        if category == "project_pin_conflict":
            reviewed_project_pin_conflict_ids.add(observation_id)
        profile_evidence = {
            "project_profile_snapshot_path": row["profile_snapshot_path"],
            "project_profile_snapshot_sha256": row["profile_snapshot_sha256"],
            "project_map_pin_evidence_path": row["map_pin_evidence_path"],
            "project_pin": {"latitude": row["project_latitude_raw"], "longitude": row["project_longitude_raw"]},
            "profile_name": row["project_name"],
            "profile_address": row["project_profile_address"],
        }
        record = {
            "observation_id": observation_id,
            "source_listing_id": row["source_listing_id"],
            "property_cluster_id": row["property_cluster_id"],
            "partition": row["partition"],
            "oof_fold": row["oof_fold"],
            "offset_m": row["offset_m_raw"],
            "offset_m_geo6": row["offset_m_geo6"],
            "rounding_delta_m": row["rounding_delta_m"],
            "review_queue_reasons": row["review_queue_reasons"],
            "thresholds_are_triage_only": True,
            "source_location": {
                "city": row["source_city_label"],
                "district": row["source_district_label"],
                "ward": row["source_ward_label"],
                "admin_epoch_reference": row["admin_epoch_reference"],
                "admin_mapping_applied": row["admin_mapping_applied"],
                "listing_address_excerpt_sanitized": hash_info.get("address_excerpt_sanitized"),
                "listing_address_excerpt_status": hash_info.get("address_excerpt_status"),
                "listing_coordinate": {"latitude": row["listing_latitude_raw"], "longitude": row["listing_longitude_raw"]},
                "coordinate_source": row["listing_coordinate_source"],
                "candidate_geo_coordinate_source": row["candidate_geo_coordinate_source"],
                "geo_point_id": row["candidate_geo_point_id"],
                "coordinate_provenance_record_sha256": verified_inputs["coordinate_decisions"]["sha256"],
            },
            "project_evidence": {
                "project_id": row["project_id"],
                "source_project_id": row["source_project_id"],
                "project_name": row["project_name"],
                "project_address": row["project_profile_address"],
                "project_url": row["project_profile_url"],
                "profile_snapshot_path": row["profile_snapshot_path"],
                "profile_snapshot_sha256": row["profile_snapshot_sha256"],
                "map_pin": profile_evidence["project_pin"],
                "map_pin_scope": "project paramsMap map pin; not listing_valid/centroid/tower coordinate",
                "map_pin_evidence_path": row["map_pin_evidence_path"],
                "profile_address_supports_source_city": row["profile_address_supports_source_city"],
                "profile_address_match_basis": row["profile_address_match_basis"],
                "project_pin_inside_source_city_envelope": row["project_pin_inside_city_envelope"],
            },
            "listing_project_link": {
                "href": exact_evidence["href"],
                "snapshot_path": exact_evidence["snapshot_path"],
                "snapshot_sha256": exact_evidence["snapshot_sha256"],
                "actual_snapshot_sha256": hash_info.get("actual_sha256"),
                "snapshot_hash_status": hash_info.get("hash_status"),
                "anchor_ordinal": exact_evidence.get("anchor_ordinal"),
                "source_export_sha256": verified_inputs["project_candidates_export"]["sha256"],
            },
            "offset_classification": category,
            "classification_reason": row["candidate_decision"],
            "candidate_project_geo_eligibility": category != "project_pin_conflict" and row["href_exact_project_id"] and row["project_pin_profile_hash_match"] and row["profile_address_supports_source_city"] and row["project_pin_inside_city_envelope"] is True,
            "coordinate_scope": "project",
            "source_lat_lon_modified": False,
            "historical_approval_status": "unchanged_not_approved_by_TASK_08b",
        }
        review_records.append(record)
        review_by_id[observation_id] = record
        proposed_records[observation_id] = {
            "observation_id": observation_id,
            "source_listing_id": row["source_listing_id"],
            "project_id": row["project_id"],
            "partition": row["partition"],
            "decision_status": "proposed",
            "offset_classification": category,
            "proposed_project_only_action": "keep_missing_project_pin_conflict" if category == "project_pin_conflict" else "retain_project_scope_only",
            "strict_listing_geo_action": "unchanged",
            "source_lat_lon_modified": False,
            "admin_mapping_applied": False,
            "evidence_reference": {
                "coordinate_decisions_sha256": verified_inputs["coordinate_decisions"]["sha256"],
                "project_candidates_export_sha256": verified_inputs["project_candidates_export"]["sha256"],
                "profile_snapshot_path": row["profile_snapshot_path"],
                "profile_snapshot_sha256": row["profile_snapshot_sha256"],
            },
        }

    fallback_ok_ids = {oid for oid, ok in fallback_eligibility.items() if ok}
    strict_eligibility: dict[str, tuple[bool, str]] = {}
    for row in pairs:
        oid = row["observation_id"]
        classification = row.get("offset_classification")
        if oid in reviewed_project_pin_conflict_ids:
            strict_eligibility[oid] = (False, "reviewed_project_pin_conflict_keep_missing")
            continue
        if row["project_pin_profile_hash_match"] and row["href_exact_project_id"] and row["profile_address_supports_source_city"] and row["project_pin_inside_city_envelope"] is True:
            strict_eligibility[oid] = (True, "direct_project_href_plus_profile_and_map_pin_provenance_support_project_scope")
        elif classification == "listing_pin_conflict" and row["profile_address_supports_source_city"] and row["project_pin_inside_city_envelope"] is True:
            strict_eligibility[oid] = (True, "listing_coordinate_conflict_does_not_invalidate_project_profile_map_pin")
        else:
            strict_eligibility[oid] = (False, "unresolved_project_locality_or_pin_conflict_keep_missing")

    for record in review_records:
        eligible, reason = strict_eligibility[record["observation_id"]]
        record["candidate_project_geo_eligibility"] = eligible
        record["candidate_project_geo_eligibility_reason"] = reason
        proposed = proposed_records[record["observation_id"]]
        proposed["proposed_project_only_action"] = "retain_project_scope_only" if eligible else "keep_missing_unresolved_project_evidence"
        proposed["candidate_project_geo_eligibility"] = eligible
        proposed["candidate_project_geo_eligibility_reason"] = reason

    for row in pairs:
        oid = row["observation_id"]
        eligible, reason = strict_eligibility[oid]
        if not eligible:
            continue
        decision = decisions[oid]
        geo_row = project_geo_rows[oid]
        project = registry[row["project_id"]]
        href = next(item for item in links_by_listing[ row["source_listing_id"] ] if item.get("source_project_id") == row["source_project_id"])
        project_only_records.append({
            "observation_id": oid,
            "source_listing_id": row["source_listing_id"],
            "partition": row["partition"],
            "property_cluster_id": row["property_cluster_id"],
            "original_status": "listing_valid",
            "coordinate_scope": "project",
            "offset_m_audit_only": row["offset_m_raw"],
            "offset_review_status": "reviewed" if row["reviewed"] else "not_in_precommitted_offset_sample",
            "offset_classification": row.get("offset_classification"),
            "project_id_audit_only": row["project_id"],
            "project_evidence": {
                "project_name": project.get("project_name"),
                "project_address": project.get("source_project_address"),
                "project_profile_snapshot_path": project.get("project_profile_snapshot_path"),
                "project_profile_snapshot_sha256": project.get("project_profile_snapshot_sha256"),
                "map_pin": project.get("raw_project_map_coordinate"),
                "map_pin_evidence_path": project.get("coordinate_evidence_path"),
            },
            "exact_href_evidence": href,
            "project_geo_overlay_observation_id_sha256": hashlib.sha256(oid.encode("utf-8")).hexdigest(),
            "feature_allowlist": [f"project_geo_{field}" for field in GEO34_FEATURES],
            "candidate_allowlist_reason": reason,
            "status": "candidate_only_not_model_input",
        })
        proposed_records[oid] = {
            "observation_id": oid,
            "source_listing_id": row["source_listing_id"],
            "project_id": row["project_id"],
            "partition": row["partition"],
            "decision_status": "proposed",
            "offset_classification": row.get("offset_classification"),
            "proposed_project_only_action": "retain_project_scope_only",
            "strict_listing_geo_action": "unchanged",
            "source_lat_lon_modified": False,
            "admin_mapping_applied": False,
            "evidence_reference": {
                "coordinate_decisions_sha256": verified_inputs["coordinate_decisions"]["sha256"],
                "project_candidates_export_sha256": verified_inputs["project_candidates_export"]["sha256"],
                "profile_snapshot_path": project.get("project_profile_snapshot_path"),
                "profile_snapshot_sha256": project.get("project_profile_snapshot_sha256"),
            },
        }

    for item in review_fallback:
        if not item["candidate_project_only_eligible"]:
            continue
        oid = item["observation_id"]
        geo_row = project_geo_rows[oid]
        project = registry[item["project_id"]]
        project_only_records.append({
            "observation_id": oid,
            "source_listing_id": item["source_listing_id"],
            "partition": item["partition"],
            "property_cluster_id": item["property_cluster_id"],
            "original_status": item["original_coordinate_status"],
            "coordinate_scope": "project",
            "offset_m_audit_only": None,
            "offset_review_status": "not_applicable_project_fallback_no_listing_valid_pair",
            "offset_classification": None,
            "project_id_audit_only": item["project_id"],
            "project_evidence": {
                "project_name": item["project_name"],
                "project_address": item["project_profile_address"],
                "project_profile_snapshot_path": item["project_profile_snapshot_path"],
                "project_profile_snapshot_sha256": item["project_profile_snapshot_sha256"],
                "map_pin": item["project_map_pin"],
                "map_pin_evidence_path": item["project_map_pin_evidence_path"],
            },
            "exact_href_evidence": item["project_href_evidence"],
            "project_geo_overlay_observation_id_sha256": hashlib.sha256(oid.encode("utf-8")).hexdigest(),
            "feature_allowlist": [f"project_geo_{field}" for field in GEO34_FEATURES],
            "candidate_allowlist_reason": item["reason"],
            "status": "candidate_only_not_model_input",
        })
        proposed_records[oid] = {
            "observation_id": oid,
            "source_listing_id": item["source_listing_id"],
            "project_id": item["project_id"],
            "partition": item["partition"],
            "decision_status": "proposed",
            "proposed_project_only_action": "retain_project_scope_only",
            "strict_listing_geo_action": "unchanged",
            "source_lat_lon_modified": False,
            "admin_mapping_applied": False,
            "evidence_reference": {
                "coordinate_decisions_sha256": verified_inputs["coordinate_decisions"]["sha256"],
                "project_candidates_export_sha256": verified_inputs["project_candidates_export"]["sha256"],
                "profile_snapshot_path": item["project_profile_snapshot_path"],
                "profile_snapshot_sha256": item["project_profile_snapshot_sha256"],
            },
        }

    # Remaining strict rows are not inferred into the project-only allowlist.
    allow_ids = {row["observation_id"] for row in project_only_records}
    if len(allow_ids) != len(project_only_records):
        raise ValueError("project-only allowlist has duplicate observation IDs")
    initial_missing_ids = {oid for oid, row in decisions.items() if row.get("current_status") != "listing_valid"}
    if allow_ids & initial_missing_ids != fallback_ok_ids:
        raise ValueError("project fallback allowlist differs from verified fallback evidence review")
    if allow_ids & reviewed_project_pin_conflict_ids:
        raise ValueError("reviewed project pin conflict leaked into project-only allowlist")
    if allow_ids & {oid for oid, row in decisions.items() if row.get("current_status") in {"project_map_point_cross_city", "unresolved"}}:
        raise ValueError("cross-city or unresolved coordinate rows leaked into project-only allowlist")

    for oid, decision in decisions.items():
        if decision.get("current_status") in {"project_map_point_cross_city", "unresolved"}:
            proposed_records[oid] = {
                "observation_id": oid,
                "source_listing_id": decision.get("source_listing_id"),
                "project_id": decision.get("project_id"),
                "partition": decision.get("partition"),
                "decision_status": "proposed",
                "proposed_project_only_action": "keep_missing_unresolved_or_cross_city",
                "strict_listing_geo_action": "unchanged",
                "source_lat_lon_modified": False,
                "admin_mapping_applied": False,
                "evidence_reference": {"coordinate_decisions_sha256": verified_inputs["coordinate_decisions"]["sha256"]},
            }

    def qstats(values: list[float]) -> dict[str, Any]:
        return {
            "n": len(values),
            "median": quantile(values, 0.5),
            "p90": quantile(values, 0.9),
            "p95": quantile(values, 0.95),
            "p99": quantile(values, 0.99),
            "max": max(values) if values else None,
            "count_ge_1km": sum(v >= HIGH_OFFSET_TRIAGE_M for v in values),
            "count_ge_50km": sum(v >= CRITICAL_OFFSET_TRIAGE_M for v in values),
        }

    values = [row["offset_m_raw"] for row in pairs]
    reproduced = qstats(values)
    for key, expected in EXPECTED_OFFSET_STATS.items():
        actual = reproduced["n"] if key == "n" else reproduced[key.removesuffix("_m")]
        if abs(float(actual) - float(expected)) > 1e-7:
            raise ValueError(f"offset reproduction mismatch for {key}: got {actual}, expected {expected}")
    by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_project: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        by_city[str(row.get("source_city_label") or "UNKNOWN")].append(row)
        by_project[row["project_id"]].append(row)
    city_summary = {
        city: {
            **qstats([row["offset_m_raw"] for row in rows]),
            "unique_projects": len({row["project_id"] for row in rows}),
            "max_observation_id": max(rows, key=lambda row: row["offset_m_raw"])["observation_id"],
        }
        for city, rows in sorted(by_city.items())
    }
    project_summary = [
        {
            "project_id": pid,
            "project_name": rows[0]["project_name"],
            "paired_observations": len(rows),
            "max_offset_m": max(row["offset_m_raw"] for row in rows),
            "max_observation_id": max(rows, key=lambda row: row["offset_m_raw"])["observation_id"],
            "source_cities": sorted({row["source_city_label"] for row in rows if row.get("source_city_label")}),
            "multi_split_support": sorted({row["partition"] for row in rows}),
        }
        for pid, rows in sorted(by_project.items(), key=lambda item: max(row["offset_m_raw"] for row in item[1]), reverse=True)[:30]
    ]
    fallback_counts = Counter(row["original_coordinate_status"] for row in review_fallback)
    fallback_eligible_counts = Counter(row["original_coordinate_status"] for row in review_fallback if row["candidate_project_only_eligible"])
    fallback_address_status_counts = Counter(row["listing_address_excerpt_status"] for row in review_fallback)
    fallback_href_hash_counts = Counter(row["project_href_snapshot_hash_status"] for row in review_fallback)
    review_class_counts = Counter(row["offset_classification"] for row in review_records)
    allowlist_status_counts = Counter(row["original_status"] for row in project_only_records)
    queue_high = sum(row["offset_m_raw"] >= HIGH_OFFSET_TRIAGE_M and row["reviewed"] for row in pairs)
    queue_high_unreviewed = sum(row["offset_m_raw"] >= HIGH_OFFSET_TRIAGE_M and not row["reviewed"] for row in pairs)
    raw_geo6_deltas = [row["rounding_delta_m"] for row in pairs]

    offset_csv = "offset_pairs_target_free.csv"
    csv_columns = [
        "observation_id", "source_listing_id", "property_cluster_id", "partition", "oof_fold",
        "source_city_label", "source_district_label", "source_ward_label", "admin_epoch_reference",
        "admin_mapping_applied", "project_id", "project_name", "project_profile_address",
        "listing_latitude_raw", "listing_longitude_raw", "project_latitude_raw", "project_longitude_raw",
        "offset_m_raw", "offset_m_geo6", "rounding_delta_m", "listing_coordinate_source",
        "candidate_geo_coordinate_source", "candidate_geo_point_id", "project_geo_coordinate_key",
        "href_exact_project_id", "href_snapshot_path", "href_snapshot_sha256", "href",
        "profile_snapshot_path", "profile_snapshot_sha256", "map_pin_evidence_path",
        "profile_address_supports_source_city", "profile_address_match_basis",
        "listing_coord_inside_city_envelope", "project_pin_inside_city_envelope",
        "reviewed", "review_queue_reasons", "listing_href_snapshot_hash_status",
        "listing_address_excerpt_status", "offset_classification", "candidate_decision",
    ]
    pairs_sorted = sorted(pairs, key=lambda row: (-row["offset_m_raw"], row["observation_id"]))

    output_records = {
        "reviewed_offset_cases.json": {
            "schema_version": "task08b-reviewed-offset-cases-v1",
            "task_id": TASK_ID,
            "run_id": args.run_id,
            "review_budget": REVIEW_BUDGET,
            "triage_thresholds_m": {"high": HIGH_OFFSET_TRIAGE_M, "critical": CRITICAL_OFFSET_TRIAGE_M},
            "thresholds_are_triage_only": True,
            "coordinate_scope_policy": "project scope never implies listing_valid; no coordinate corrections applied",
            "counts": {"reviewed_cases": len(review_records), "classification": dict(review_class_counts)},
            "records": sorted(review_records, key=lambda row: (-row["offset_m"], row["observation_id"])),
        },
        "fallback_evidence_review.json": {
            "schema_version": "task08b-fallback-evidence-review-v1",
            "task_id": TASK_ID,
            "run_id": args.run_id,
            "review_count": len(review_fallback),
            "status_counts": dict(fallback_counts),
            "eligible_project_scope_candidate_counts": dict(fallback_eligible_counts),
            "admin_mapping_applied": False,
            "listing_precision_required": False,
            "records": review_fallback,
        },
        "project_only_allowlist.json": {
            "schema_version": "task08b-project-only-allowlist-v1",
            "task_id": TASK_ID,
            "run_id": args.run_id,
            "status": "candidate_allowlist_only_not_model_input",
            "join_key": "observation_id",
            "feature_allowlist": [f"project_geo_{field}" for field in GEO34_FEATURES],
            "audit_only_fields": ["observation_id", "source_listing_id", "property_cluster_id", "project_id_audit_only", "partition", "coordinate_scope"],
            "counts_by_original_status": dict(allowlist_status_counts),
            "missing_or_unresolved_not_in_allowlist": True,
            "records": sorted(project_only_records, key=lambda row: row["observation_id"]),
        },
        "proposed_coordinate_decisions.json": {
            "schema_version": "task08b-proposed-coordinate-decisions-v1",
            "task_id": TASK_ID,
            "run_id": args.run_id,
            "status": "proposed_only_no_source_change_no_historical_approval_change",
            "records": sorted(proposed_records.values(), key=lambda row: row["observation_id"]),
            "admin_mapping_applied": False,
            "source_lat_lon_modified": False,
        },
    }

    # Build top-level candidate evidence packages after computations are complete.
    for record in review_records:
        record["listing_project_link"]["snapshot_hash_verified_from_local_bytes"] = record["listing_project_link"]["snapshot_hash_status"] == "local_bytes_sha256_verified"
    changes = (
        "Added scripts/project_coordinate_offset_audit.py and a separate TASK_08b candidate audit package.\n"
        "No raw/frozen/baseline/official model, source latitude/longitude, strict GEO overlay, cache, or shared pipeline was modified.\n"
        "No model benchmark was run; full-F2 baseline remains the only pinned comparison context.\n"
    )
    limitations = (
        "Offsets compare source listing coordinates with project paramsMap points; neither point is independently established as the true apartment/tower location.\n"
        "The city envelopes are broad plausibility envelopes from src/avm/quality.py, not administrative polygons; they are triage evidence only.\n"
        "Source listing location evidence is limited to the pinned parsed city/district/ward plus a sanitized address-selector excerpt where available; the full street-level listing address is not emitted.\n"
        "Project pins can be map pins for broad or multi-phase projects, not centroids or tower coordinates. No majority/nearest-pin repair or uncertainty radius was invented.\n"
        "Offset cause may remain unresolved even when separate project identity/profile/map-pin evidence supports project-scope candidate features. Unresolved project-pin conflicts are kept missing.\n"
        "Research notes are hypotheses only and do not guarantee effectiveness in Vietnam. No model or accuracy comparison was run.\n"
    )

    out_dir = ROOT / OUTPUT_ROOT / args.run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / offset_csv).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        for row in pairs_sorted:
            data = dict(row)
            data["review_queue_reasons"] = ";".join(row["review_queue_reasons"])
            writer.writerow(data)
    for filename, payload in output_records.items():
        (out_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    offset_formula = {
        "formula": "2 * R * asin(sqrt(sin^2((lat2-lat1)/2) + cos(lat1)*cos(lat2)*sin^2((lon2-lon1)/2)))",
        "earth_radius_m": 6371008.8,
        "units": "metres",
        "coordinate_order": "latitude, longitude for both points; no axis swap",
        "coordinate_reference": "geographic decimal degrees as pinned; no reprojection; source rows do not store an explicit CRS identifier",
        "raw_offset": "calculated from unrounded listing source lat/lon and unrounded project paramsMap lat/lon",
        "geo_v4_sensitivity": "recalculated after separate 6-decimal rounding on both endpoints, matching the pinned cache-key precision",
        "formula_source": "src/avm/geo/geometry.py::haversine_m and scripts/project_geo_candidate.py::haversine_m",
    }
    summary = {
        "schema_version": "task08b-project-coordinate-offset-audit-summary-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "target_free_offset_audit_ready_for_handoff_no_benchmark",
        "target_used": False,
        "test_target_accessed": False,
        "asking_price_fields_skipped_without_decoding": TARGET_VALUES_SKIPPED,
        "target_access_policy": "candidate_dataset and core_modeling_view parsed only through the selective reader; every asking_price_vnd field encountered was skipped without decoding; no target values used",
        "offset_formula": offset_formula,
        "review_protocol_fixed_before_source_evidence": {
            "budget": REVIEW_BUDGET,
            "thresholds_m": {"high": HIGH_OFFSET_TRIAGE_M, "critical": CRITICAL_OFFSET_TRIAGE_M},
            "mandatory_selection": "all offsets >=1km; top 50 global; maximum per city; then descending project maxima until 200 total",
            "thresholds_are_triage_only": True,
        },
        "pair_counts": {
            "strict_listing_valid_project_scope_pairs": len(pairs),
            "unique_observations": len({row["observation_id"] for row in pairs}),
            "unique_source_listings": len({row["source_listing_id"] for row in pairs}),
            "unique_property_clusters": len({row["property_cluster_id"] for row in pairs}),
            "unique_projects": len({row["project_id"] for row in pairs}),
            "split_counts": dict(Counter(row["partition"] for row in pairs)),
            "train_oof_fold_counts": dict(Counter(str(row["oof_fold"]) for row in pairs if row["partition"] == "train")),
            "unique_city_labels": len(by_city),
        },
        "reproduced_offsets_m": reproduced,
        "pinned_prior_summary": EXPECTED_OFFSET_STATS,
        "city_offset_support": city_summary,
        "top_project_offset_support": project_summary,
        "review_queue": {
            "selected_cases": len(queue_ids),
            "by_classification": dict(review_class_counts),
            "high_offset_ge_1km_total": reproduced["count_ge_1km"],
            "high_offset_ge_1km_reviewed": queue_high,
            "high_offset_ge_1km_unreviewed": queue_high_unreviewed,
            "critical_ge_50km_total": reproduced["count_ge_50km"],
            "all_critical_cases_reviewed": all(row["offset_m_raw"] < CRITICAL_OFFSET_TRIAGE_M or row["reviewed"] for row in pairs),
        },
        "rounding_sensitivity": {
            "max_abs_offset_change_m_raw_vs_geo6": max(raw_geo6_deltas) if raw_geo6_deltas else None,
            "median_abs_offset_change_m_raw_vs_geo6": quantile(raw_geo6_deltas, 0.5),
            "latitude_longitude_swap_valid_pairs": 0,
            "raw_coordinate_mismatches_candidate_vs_coordinate_decisions": 0,
            "project_pin_registry_vs_map_points_mismatches": 0,
        },
        "fallback_746_review": {
            "rows": len(review_fallback),
            "status_counts": dict(fallback_counts),
            "eligible_candidate_counts": dict(fallback_eligible_counts),
            "listing_address_excerpt_status_counts": dict(fallback_address_status_counts),
            "listing_href_snapshot_hash_status_counts": dict(fallback_href_hash_counts),
            "project_scope_preserved": True,
            "requires_listing_precision": False,
            "project_pin_conflicts_are_missing": True,
            "cross_city_21_and_unresolved_62_not_promoted": True,
        },
        "project_only_allowlist": {
            "rows": len(project_only_records),
            "counts_by_original_status": dict(allowlist_status_counts),
            "strict_project_scope_rows": sum(row["original_status"] == "listing_valid" for row in project_only_records),
            "fallback_project_scope_rows": sum(row["original_status"] in {"project_map_proxy", "project_city_mismatch"} for row in project_only_records),
            "reviewed_project_pin_conflicts_excluded": len(reviewed_project_pin_conflict_ids),
            "project_id_is_audit_only": True,
            "coordinate_scope_never_listing_valid": True,
        },
        "source_status_counts": dict(Counter(row.get("current_status") for row in decisions.values())),
        "hash_validation": {
            "task08_manifest_sha256": verified_inputs["task08_manifest"]["sha256"],
            "all_task08_outputs_used_matched_manifest": True,
            "task08_declared_output_count_verified": task08_output_count,
            "input_export_map_sha256": verified_inputs["input_export_map"]["sha256"],
            "research_notes_sha256": verified_inputs["research_notes"]["sha256"],
            "research_notes_use": "hypothesis source only; no guarantee of Vietnam effectiveness",
            "full_f2_baseline_manifest_sha256": verified_inputs["full_f2_manifest"]["sha256"],
            "canonical_fold_manifest_sha256": verified_inputs["fold_manifest"]["sha256"],
        },
        "baseline_context_not_rerun": {
            "path": FULL_F2_MANIFEST.as_posix(),
            "manifest_sha256": verified_inputs["full_f2_manifest"]["sha256"],
            "full_f2_u0_validation_mape": 10.585980416939343,
            "full_f2_u0_oof_mape": 11.804843363940046,
            "benchmark_run_by_task_08b": False,
            "reduced05_06_used_for_improvement_claim": False,
        },
        "benchmark": {"run": False, "estimator_selected": False, "accuracy_lift_claimed": False},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "changes.txt").write_text(changes, encoding="utf-8")
    (out_dir / "limitations.txt").write_text(limitations, encoding="utf-8")

    code_paths = [
        Path("scripts/project_coordinate_offset_audit.py"),
        Path("scripts/project_geo_candidate.py"),
        Path("src/avm/parsing/batdongsan.py"),
        Path("src/avm/national_dataset.py"),
        Path("src/avm/geo/geometry.py"),
        Path("src/avm/geo/cache.py"),
        Path("src/avm/quality.py"),
        Path("src/avm/modeling/core_modeling_view.py"),
    ]
    code_hashes = {path.as_posix(): sha256_file(ROOT / path) for path in code_paths}
    output_names = [
        offset_csv, "reviewed_offset_cases.json", "fallback_evidence_review.json", "project_only_allowlist.json",
        "proposed_coordinate_decisions.json", "summary.json", "changes.txt", "limitations.txt",
    ]
    checks = [
        "PASS: exact pinned input hashes, TASK_08 handoff/manifest and every used TASK_08 output hash verified.",
        f"PASS: reproduced {len(pairs)} unique strict-linked pairs; median/p90/p95/max match pinned summary within 1e-7 m.",
        "PASS: listing coordinates match target-safe candidate fields and TASK_02 original_coordinate exactly; project pins match pinned map points/profile snapshots.",
        "PASS: direct listing href IDs match project IDs; normalized project GEO keys match registry 6dp keys; raw and rounded distances kept separate.",
        f"PASS: train/validation/test IDs and train-only canonical OOF folds verified; {len(train_clusters)} train property clusters.",
        f"PASS: fixed review queue {len(review_records)}/{REVIEW_BUDGET}; all {reproduced['count_ge_1km']} offsets >=1km reviewed; thresholds only triage.",
        f"PASS: verified every declared TASK_08 output ({task08_output_count}) against its manifest and handoff; reviewed all {len(review_fallback)} fallbacks with project/link/profile/pin and pinned scope-review evidence.",
        "PASS: unresolved/cross-city source coordinates are not promoted; strict GEO source and listing lat/lon remain unchanged.",
        f"PASS: candidate/core source-view parsers skipped {TARGET_VALUES_SKIPPED} asking_price_vnd fields without decoding; no target, price, rent, loan, yield, contact, or URL-price emitted.",
        "PASS: all output JSON reloaded as strict JSON; output hashes recorded; no .pyc/__pycache__ included in manifest.",
        "PASS: no model/benchmark run; full-F2 pinned baseline context only; research notes labeled hypothesis-only.",
    ]
    (out_dir / "checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    handoff_paths = output_names + ["checks.txt", "manifest.json"]
    (out_dir / "handoff.json").write_text(json.dumps({
        "schema_version": "task08b-project-coordinate-offset-handoff-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "ready_for_input_review_no_benchmark",
        "paths": {name: (OUTPUT_ROOT / args.run_id / name).as_posix() for name in handoff_paths},
        "downstream_contract": "Candidate-only evidence/allowlist; strict baseline and source coordinates unchanged; any adoption remains proposed and must retain project scope.",
        "benchmark": "not run here; canonical full-F2 baseline and fold manifest hashes recorded in summary/manifest",
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    output_hashes = {name: sha256_file(out_dir / name) for name in output_names + ["checks.txt", "handoff.json"]}
    manifest = {
        "schema_version": "task08b-project-coordinate-offset-audit-manifest-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "candidate_audit_complete_no_benchmark",
        "input_hashes": verified_inputs,
        "code_hashes": code_hashes,
        "output_hashes": output_hashes,
        "schemas": {
            "offset_pairs_target_free.csv": "task08b-offset-pairs-v1",
            "reviewed_offset_cases.json": output_records["reviewed_offset_cases.json"]["schema_version"],
            "fallback_evidence_review.json": output_records["fallback_evidence_review.json"]["schema_version"],
            "project_only_allowlist.json": output_records["project_only_allowlist.json"]["schema_version"],
            "proposed_coordinate_decisions.json": output_records["proposed_coordinate_decisions.json"]["schema_version"],
            "summary.json": summary["schema_version"],
        },
        "policies": {
            "target_used": False,
            "test_target_accessed": False,
            "asking_price_vnd_decoded": False,
            "source_lat_lon_modified": False,
            "strict_geo_overlay_modified": False,
            "cache_modified": False,
            "official_model_modified": False,
            "admin_mapping_applied": False,
            "historical_approval_changed": False,
            "coordinate_scope_promoted_to_listing_valid": False,
            "benchmark_run": False,
            "research_notes_guarantee_effectiveness": False,
            "pyc_or_pycache_hashed": False,
        },
        "review_protocol": summary["review_protocol_fixed_before_source_evidence"],
        "offset_formula": offset_formula,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Strict JSON and on-disk hashes are checked after serialization.
    for name in output_names + ["handoff.json", "manifest.json"]:
        if name.endswith(".json"):
            read_json(out_dir / name)
    for name, expected in output_hashes.items():
        if sha256_file(out_dir / name) != expected:
            raise ValueError(f"output SHA256 mismatch: {name}")
    manifest_sha = sha256_file(out_dir / "manifest.json")
    handoff_sha = sha256_file(out_dir / "handoff.json")
    print(json.dumps({
        "output_dir": (OUTPUT_ROOT / args.run_id).as_posix(),
        "manifest_sha256": manifest_sha,
        "handoff_sha256": handoff_sha,
        "pair_count": len(pairs),
        "offset_stats": reproduced,
        "reviewed_cases": len(review_records),
        "review_classifications": dict(review_class_counts),
        "fallback_review": {"rows": len(review_fallback), "eligible": len(fallback_ok_ids)},
        "project_only_allowlist": len(project_only_records),
        "outputs": output_hashes,
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
