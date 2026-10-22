"""Build a target-free project-scope GEO candidate sidecar.

This script consumes only the explicitly pinned candidate/GEO artifacts for
TASK_08.  It does not alter the strict GEO overlay, shared GEO pipeline, cache,
or frozen inputs.  Core locations are selectively read while the target field
is skipped without decoding it.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import hashlib
import json
import math
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "TASK_08_project_geo"
TASK02 = Path("reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z")
CANDIDATE_ROOT = Path("data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895")
CORE_ROOT = Path("reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4")
PROTOCOL_ROOT = Path("reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z")
ADMIN_ROOT = Path("reports/avm/coordination_v115/admin_location_review/20261006T120217Z")
EXPORT_ROOT = Path("reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z")
FOLD_MANIFEST = Path("reports/avm/coordination_v115/luna_delivery/TASK_05_missing/run_20261008T183000Z/fold_manifest.json")
PROJECT_MAP_POINTS = Path("data/quality/candidate_builds/v0434/20261005T035332Z/project_map_points.json")
PROJECT_RECORDS = Path("data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json")
OSM_ROOT = Path("data/external/osm")
CACHE_PATH = Path("data/processed/geo_cache/geo_point_cache.sqlite")
SOURCE_GEO_ROOT = Path("data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4")
PINNED_INPUTS_COMPLETE = Path("reports/avm/coordination_v115/p0_readiness/run_20261007T083000Z/pinned_inputs_complete.json")
OUTPUT_ROOT = Path("reports/avm/coordination_v115/luna_delivery/08_project_geo")

EXPECTED_HASHES = {
    "candidate_dataset": (CANDIDATE_ROOT / "modeling_dataset.json", "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"),
    "candidate_manifest": (CANDIDATE_ROOT / "manifest.json", "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004"),
    "core_modeling_view": (CORE_ROOT / "modeling_view.json", "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437"),
    "snapshot_cohort": (CORE_ROOT / "snapshot_cohort.json", "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826"),
    "adapted_modeling_view": (Path("reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"), "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976"),
    "baseline_geo_overlay": (PROTOCOL_ROOT / "geo_overlay.json", "e780410857226cb09e2f6919efd27b6c42a4e93cd55ee89571e1d132fb0b195f"),
    "baseline_final_manifest": (PROTOCOL_ROOT / "final_run_manifest.json", "57e1adcee8c4c1e06e1097bf86aec0daab0e9b5b8be8f05f36d216ff9364e58a"),
    "geo_dataset": (SOURCE_GEO_ROOT / "modeling_dataset.json", "38c051ae6c5630986403f68749a4238ee390a86a0dc157ffec90f59614b17081"),
    "geo_report": (SOURCE_GEO_ROOT / "report.json", "d0b6778214548a71aa2989b70578af4a0ae75cbd74298d3d6e502cea6d183dde"),
    "admin_decisions": (ADMIN_ROOT / "reviewed_mapping_decisions.json", "fe9c0e9069b1e9cb14c13f991aaac71b2a8940523e76a77feaae0264b8270d90"),
    "admin_proposal": (ADMIN_ROOT / "overlay_correction_proposal.json", "af517269a7990f4741946bee7e23e7cb717dbe84de403fec9518d06b8c026a9e"),
    "admin_temporal_manifest": (Path("reference/administrative/temporal_v2/derived/manifest_v1.json"), "6a33951eac78b4b1c7ecb434dabfe71eef48f95a5f94462f60b74de5eef34ae7"),
    "input_export_map": (EXPORT_ROOT / "input_export_map.json", "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291"),
    "project_candidates_export": (EXPORT_ROOT / "candidate/project_candidates_frozen.json", "a1c5bd97881757c25c4df6ed5ce169912bd475dc204c2cfd5cba982455e0cb57"),
    "research_notes": (Path("reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"), "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19"),
    "task02_manifest": (TASK02 / "manifest.json", "1c2b11f6c730ed4a85d0089b85f0b70c75d81a91bbd50ea53d082249a89d58c1"),
    "project_scope_overlay": (TASK02 / "project_scope_overlay.json", "d5454e6fcb568bc6cf2bb4bbc42f06367b8bd26a37c37a0e4e65541be8a9a536"),
    "geo34_feature_overlay": (TASK02 / "geo34_feature_overlay.json", "5dedc17939b2c3f761dc98051cde1ac51ff0e35611c1ac92b4442f29a3f8c99a"),
    "coordinate_decisions": (TASK02 / "coordinate_decisions.json", "d5838f33565dac8ca78d36e97149c882338c1852f8ebce75bcc74b0a36450028"),
    "fold_manifest": (FOLD_MANIFEST, "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"),
    "project_map_points": (PROJECT_MAP_POINTS, "7339658b4e41cf1bf8809c145dffcd76333ad0ce7f9f8eae2e5adfec5d244167"),
    "project_source_records": (PROJECT_RECORDS, "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d"),
    "osm_metadata": (OSM_ROOT / "vietnam-260916.metadata.json", "59612700de44986c8581baf354fe190716e5afc9c6c81dc024a9caedc668e4e0"),
    "osm_pbf": (OSM_ROOT / "vietnam-260916.osm.pbf", "1fe482699b822008f8214d0c0f5a696a2a6f799b91dd654e241b61260390674c"),
}

BASELINE_FIELDS = (
    "distance_primary_center_m", "distance_major_road_m", "distance_airport_m",
    "distance_coast_m", "distance_lake_m", "distance_river_m", "poi_density_1km",
    "poi_diversity_1km", "road_density_1km", "parks_1km", "schools_1km",
    "hospitals_2km", "malls_3km", "urban_rail_stations_2km", "cultural_pois_3km",
)
ADDITIONAL_FIELDS = (
    "commercial_land_share_3km", "distance_cultural_poi_m", "distance_hospital_m",
    "distance_industrial_zone_m", "distance_mall_m", "distance_operational_urban_rail_m",
    "distance_park_m", "distance_railway_station_m", "distance_school_m",
    "distance_tourist_attraction_m", "distance_university_m", "employment_poi_density_3km",
    "green_share_1km", "hotels_3km", "industrial_land_share_3km",
    "tourist_attractions_3km", "universities_3km", "urban_rail_available", "water_share_1km",
)
GEO34_FIELDS = BASELINE_FIELDS + ADDITIONAL_FIELDS
EXTERNAL_UNAVAILABLE_FIELDS = (
    "population_density_1km", "nightlight_mean_1km", "elevation_m", "flood_risk_score",
    "distance_secondary_center_m", "distance_employment_cluster_m",
)
ALL_PROJECT_FIELDS = GEO34_FIELDS + EXTERNAL_UNAVAILABLE_FIELDS
GEO_SNAPSHOT = "vietnam-260916"
GEO_SCHEMA = "geo-v4"
EXPECTED_PARTITION_COUNTS = {"train": 4072, "validation": 949, "test": 1242}
CITY_ALIASES = {
    "hanoi": ("hanoi", "ha noi"),
    "ho chi minh city": ("ho chi minh city", "ho chi minh", "tp hcm", "tphcm", "sai gon"),
    "binh dinh": ("binh dinh", "quy nhon"),
    "khanh hoa": ("khanh hoa", "nha trang"),
    "thua thien hue": ("thua thien hue", "hue"),
    "quang ninh": ("quang ninh", "ha long"),
    "lam dong": ("lam dong", "da lat"),
    "dong nai": ("dong nai", "bien hoa", "long thanh"),
    "dak lak": ("dak lak", "buon ma thuot"),
    "quang binh": ("quang binh", "dong hoi"),
    "nghe an": ("nghe an", "vinh"),
}
CORE_LOCATION_FIELDS = {"observation_id", "source_listing_id", "property_cluster_id", "city", "district"}
CORE_FORBIDDEN_TARGET = "asking_price_vnd"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: Any) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def verify_inputs() -> dict[str, dict[str, str]]:
    hashes: dict[str, dict[str, str]] = {}
    for label, (relative_path, expected) in EXPECTED_HASHES.items():
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"pinned input missing: {relative_path}")
        actual = sha256_file(path)
        if actual.lower() != expected.lower():
            raise ValueError(f"pinned input hash mismatch for {label}: {actual}")
        hashes[label] = {"path": relative_path.as_posix(), "sha256": actual}
    return hashes


def _skip_ws(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _scan_string(text: str, index: int) -> int:
    if text[index] != '"':
        raise ValueError("expected JSON string")
    index += 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == '"':
            return index + 1
        index += 1
    raise ValueError("unterminated JSON string")


def _skip_json_value(text: str, index: int) -> int:
    index = _skip_ws(text, index)
    if index >= len(text):
        raise ValueError("missing JSON value")
    if text[index] == '"':
        return _scan_string(text, index)
    if text[index] in "[{":
        stack = ["]" if text[index] == "[" else "}"]
        index += 1
        while stack:
            if index >= len(text):
                raise ValueError("unterminated JSON container")
            char = text[index]
            if char == '"':
                index = _scan_string(text, index)
                continue
            if char == "[":
                stack.append("]")
            elif char == "{":
                stack.append("}")
            elif char in "]}":
                if not stack or char != stack[-1]:
                    raise ValueError("mismatched JSON container")
                stack.pop()
            index += 1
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
    index = _skip_ws(text, index)
    if text[index] != "{":
        raise ValueError("expected row object")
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
        if key == CORE_FORBIDDEN_TARGET:
            # Target values are scalar by the pinned core contract; skip raw bytes
            # without decoding, storing, logging, or using the value.
            index = _skip_json_value(text, index)
        elif key in selected:
            result[key], index = json.JSONDecoder().raw_decode(text, index)
        else:
            index = _skip_json_value(text, index)
        index = _skip_ws(text, index)
        if text[index] == ",":
            index += 1
        elif text[index] != "}":
            raise ValueError("expected comma or row terminator")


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


def records(payload: Any, name: str) -> list[dict[str, Any]]:
    result = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(result, list) or not all(isinstance(row, dict) for row in result):
        raise ValueError(f"{name} must contain a records array")
    return result


def unique_by_observation(rows: list[dict[str, Any]], name: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = row.get("observation_id")
        if not isinstance(identifier, str) or not identifier or identifier in result:
            raise ValueError(f"{name} has missing or duplicate observation_id")
        result[identifier] = row
    return result


def norm_text(value: Any) -> str:
    text = str(value or "").lower().replace("đ", "d")
    text = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def address_city_match(city: Any, address: Any) -> tuple[bool, str | None, str]:
    city_norm = norm_text(city)
    address_norm = norm_text(address)
    candidates = CITY_ALIASES.get(city_norm, (city_norm,))
    for alias in candidates:
        alias_norm = norm_text(alias)
        if alias_norm and re.search(rf"(?:^| ){re.escape(alias_norm)}(?: |$)", address_norm):
            basis = "city_label" if alias_norm == city_norm else f"named_locality_alias:{alias}"
            return True, basis, "source_project_address_locality_match"
    return False, None, "source_project_address_city_not_supported"


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize_point(latitude: Any, longitude: Any) -> tuple[str, float, float] | None:
    lat = finite_number(latitude)
    lon = finite_number(longitude)
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    lat = 0.0 if round(lat, 6) == 0 else round(lat, 6)
    lon = 0.0 if round(lon, 6) == 0 else round(lon, 6)
    return f"{lat:.6f},{lon:.6f}", lat, lon


def build_listing_project_links(candidate_payload: dict[str, Any]) -> tuple[dict[str, set[str]], dict[str, list[dict[str, Any]]]]:
    candidate_rows = candidate_payload.get("candidates")
    if not isinstance(candidate_rows, list):
        raise ValueError("candidate project export missing candidates list")
    links: dict[str, set[str]] = defaultdict(set)
    evidence_by_listing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for project in candidate_rows:
        project_id = str(project.get("source_project_id") or "")
        for evidence in project.get("evidence", []):
            snapshot = str(evidence.get("snapshot_path") or "")
            href = str(evidence.get("href") or "")
            match = re.fullmatch(r"([0-9]+)\.html", snapshot)
            exact_href = bool(re.search(rf"-pj{re.escape(project_id)}(?:$|[?#])", href, re.IGNORECASE))
            if not project_id or not match or not exact_href:
                continue
            listing_id = match.group(1)
            links[listing_id].add(project_id)
            evidence_by_listing[listing_id].append({
                "project_id": f"batdongsan:pj{project_id}",
                "snapshot_path": snapshot,
                "snapshot_sha256": evidence.get("snapshot_sha256"),
                "href": href,
                "anchor_ordinal": evidence.get("anchor_ordinal"),
                "evidence_source": "pinned_project_candidates_export",
            })
    return links, evidence_by_listing


def formula_sources() -> tuple[dict[str, str], str, dict[str, Any]]:
    files = (
        Path("src/avm/geo/pipeline.py"), Path("src/avm/geo/geometry.py"),
        Path("src/avm/geo/cache.py"), Path("src/avm/geo/config.py"),
        Path("src/avm/geo/index.py"), Path("src/avm/geo/loaders.py"),
        Path("src/avm/geo/models.py"), Path("src/avm/geo/project.py"),
        Path("scripts/geo_candidate_overlay.py"), Path("scripts/enrich_batdongsan_national_geo.py"),
    )
    hashes = {path.as_posix(): sha256_file(ROOT / path) for path in files}
    return hashes, canonical_sha256(hashes), extract_geo_constants(ROOT / "src/avm/geo/pipeline.py")


def extract_geo_constants(path: Path) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"FEATURE_FIELDS", "RADIUS_BY_FIELD", "LAYER_BY_FIELD"}
    found: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value_node = node.value
            if value_node is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    found[target.id] = ast.literal_eval(value_node)
    if set(found) != wanted:
        raise ValueError("could not read GEO constants from pinned pipeline source")
    return found


def feature_valid(field: str, value: Any) -> bool:
    if field == "urban_rail_available":
        return isinstance(value, bool)
    number = finite_number(value)
    if number is None:
        return False
    if field.endswith("_share_1km") or field.endswith("_share_3km"):
        return 0.0 <= number <= 1.0
    if field.startswith("distance_") or "density" in field or field.endswith(("_1km", "_2km", "_3km")):
        return number >= 0.0
    return True


def field_unit(field: str) -> str:
    if field == "urban_rail_available":
        return "boolean_source_availability_flag"
    if field.endswith("_share_1km") or field.endswith("_share_3km"):
        return "proportion_0_1"
    if field.startswith("distance_"):
        return "metres"
    if field in {"road_density_1km"}:
        return "metres_of_major_road_per_square_kilometre"
    if field in {"poi_density_1km", "employment_poi_density_3km"}:
        return "features_per_square_kilometre"
    if field == "poi_diversity_1km":
        return "normalized_shannon_entropy_0_1"
    if field.endswith(("_1km", "_2km", "_3km")):
        return "deduplicated_feature_count"
    return "source_value"


def field_formula(field: str) -> str:
    if field == "distance_primary_center_m":
        return "minimum haversine distance to configured primary-center registry point"
    if field == "urban_rail_available":
        return "boolean indicating any operational urban-rail feature is registered in the pinned layer; False is valid when layer is available and empty"
    if field == "poi_diversity_1km":
        return "normalized Shannon entropy of POI categories inside the 1 km buffer; exact pinned category rules; retain valid zero"
    if field == "road_density_1km":
        return "sum of clipped major-road segment lengths inside 1 km buffer divided by circle area in km2"
    if field.endswith("_share_1km") or field.endswith("_share_3km"):
        return "union of matching polygons intersected with circular buffer divided by buffer area; deterministic 75 m local metric grid"
    if field in {"poi_density_1km", "employment_poi_density_3km"}:
        radius = "1 km" if field.endswith("1km") else "3 km"
        return f"deduplicated matching feature count inside {radius} circular buffer divided by buffer area in km2"
    if field.startswith("distance_"):
        return "nearest matching indexed feature distance from normalized project/listing point using pinned GEO-v4 geometry routine"
    if field.endswith("_1km") or field.endswith("_2km") or field.endswith("_3km"):
        radius = field.rsplit("_", 1)[-1][:-2] + " km"
        return f"deduplicated matching feature count within the field-specific {radius} circular buffer"
    return "pinned geo-v4 feature formula; see source code hashes in manifest"


def field_layer(field: str, constants: dict[str, Any]) -> str:
    if field == "distance_primary_center_m":
        return "configured_primary_center_registry"
    if field in constants["LAYER_BY_FIELD"]:
        return str(constants["LAYER_BY_FIELD"][field])
    if field.startswith("poi_"):
        return "poi"
    return "geo_v4_pipeline"


def field_radius_m(field: str, constants: dict[str, Any]) -> float | None:
    if field in constants["RADIUS_BY_FIELD"]:
        return float(constants["RADIUS_BY_FIELD"][field])
    suffixes = {"_500m": 500.0, "_1km": 1000.0, "_2km": 2000.0, "_3km": 3000.0}
    for suffix, radius in suffixes.items():
        if field.endswith(suffix):
            return radius
    return None


def read_cache_rows(point_ids: set[str]) -> dict[str, dict[str, Any]]:
    uri = (ROOT / CACHE_PATH).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        result: dict[str, dict[str, Any]] = {}
        ordered = sorted(point_ids)
        for start in range(0, len(ordered), 400):
            batch = ordered[start:start + 400]
            placeholders = ",".join("?" for _ in batch)
            query = (
                "SELECT geo_point_id, normalized_lat, normalized_lon, generated_at, "
                "feature_values_json, feature_status_json "
                "FROM geo_point_features WHERE osm_snapshot=? AND geo_schema_version=? "
                f"AND geo_point_id IN ({placeholders})"
            )
            for row in connection.execute(query, [GEO_SNAPSHOT, GEO_SCHEMA, *batch]):
                result[row[0]] = {
                    "geo_point_id": row[0], "normalized_lat": row[1], "normalized_lon": row[2],
                    "generated_at": row[3], "feature_values": json.loads(row[4]),
                    "feature_status": json.loads(row[5]),
                }
        return result
    finally:
        connection.close()


def compute_from_pinned_layers(
    points_by_city: dict[str, dict[str, dict[str, float]]],
    processed_layers: Path,
    feature_fields: tuple[str, ...],
    run_id: str,
) -> dict[str, dict[str, Any]]:
    """Compute missing pin points with the unchanged geo-v4 pipeline, read-only."""
    if not points_by_city:
        return {}
    src_path = str(ROOT / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    from avm.geo import GeoDataCatalog, GeoEnrichmentPipeline
    from avm.geo.loaders import load_geojsonl

    global_layers = {"airport", "coast", "railway_station", "urban_rail_operational", "urban_rail_planned"}
    layer_paths = sorted(processed_layers.glob("*.geojsonl"))
    if len(layer_paths) != 21:
        raise ValueError(f"expected 21 pinned OSM processed layers, found {len(layer_paths)}")
    computed: dict[str, dict[str, Any]] = {}
    for city, points in sorted(points_by_city.items()):
        coords = list(points.values())
        bbox = (
            min(point["latitude"] for point in coords) - 0.5,
            max(point["latitude"] for point in coords) + 0.5,
            min(point["longitude"] for point in coords) - 0.5,
            max(point["longitude"] for point in coords) + 0.5,
        )
        catalog = GeoDataCatalog()
        for layer_path in layer_paths:
            layer = layer_path.stem
            catalog.add_features(
                layer,
                load_geojsonl(
                    layer_path,
                    layer=layer,
                    bbox=None if layer in global_layers else bbox,
                ),
            )
        pipeline = GeoEnrichmentPipeline(catalog)
        for point_id, point in sorted(points.items()):
            result = pipeline.enrich_one({
                "listing_id": f"project:{point_id}",
                "latitude": point["latitude"],
                "longitude": point["longitude"],
                "city": city,
            })
            computed[point_id] = {
                "geo_point_id": point_id,
                "feature_values": {field: result.get(field) for field in feature_fields},
                "feature_status": dict(result.get("feature_status", {})),
                "osm_snapshot": GEO_SNAPSHOT,
                "geo_schema_version": GEO_SCHEMA,
                "generated_at": None,
                "computation_method": "direct_read_only_geo_v4_pipeline_from_pinned_osm_layers",
                "computation_run_id": run_id,
            }
        del pipeline, catalog
        gc.collect()
    return computed


def read_candidate_cache_hits(point_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Read unique geo-v4 rows used by the pinned candidate fingerprint."""
    uri = (ROOT / CACHE_PATH).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        rows_by_point: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        ordered = sorted(point_ids)
        for start in range(0, len(ordered), 400):
            batch = ordered[start:start + 400]
            placeholders = ",".join("?" for _ in batch)
            query = (
                "SELECT geo_point_id, feature_values_json, feature_status_json, "
                "osm_snapshot, generated_at FROM geo_point_features "
                f"WHERE geo_schema_version=? AND geo_point_id IN ({placeholders})"
            )
            for row in connection.execute(query, [GEO_SCHEMA, *batch]):
                rows_by_point[row[0]].append(row[1:])
        hits: dict[str, dict[str, Any]] = {}
        for point_id, matches in rows_by_point.items():
            # Match src/avm/national_dataset.py::_join_geo_cache semantics:
            # only a unique schema-v4 row can enter the candidate fingerprint.
            if len(matches) != 1:
                continue
            values_json, status_json, snapshot, generated_at = matches[0]
            hits[point_id] = {
                "feature_values": json.loads(values_json),
                "feature_status": json.loads(status_json),
                "osm_snapshot": snapshot,
                "generated_at": generated_at,
            }
        return hits
    finally:
        connection.close()


def candidate_cache_fingerprint(hits: dict[str, dict[str, Any]]) -> str:
    payload = json.dumps(hits, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = p2 - p1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def project_key(project_id: Any) -> str | None:
    if not project_id:
        return None
    value = str(project_id)
    match = re.fullmatch(r"(?:batdongsan:)?pj([0-9]+)", value)
    return match.group(1) if match else None


def project_url_key(project_url: Any) -> str | None:
    match = re.search(r"-pj([0-9]+)(?:$|[?#])", str(project_url or ""), re.IGNORECASE)
    return match.group(1) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="unique output folder name, e.g. run_20261008T095100Z")
    args = parser.parse_args()
    if not re.fullmatch(r"run_[A-Za-z0-9T_-]+Z", args.run_id):
        raise SystemExit("run-id must be a safe run_...Z identifier")
    out_dir = ROOT / OUTPUT_ROOT / args.run_id
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {out_dir}")

    input_hashes = verify_inputs()
    pinned_inputs_payload = read_json(ROOT / PINNED_INPUTS_COMPLETE)
    pinned_inputs_sha = sha256_file(ROOT / PINNED_INPUTS_COMPLETE)
    protected_hashes = {
        str(row.get("path", "")).replace("\\", "/"): str(row.get("sha256", "")).lower()
        for row in pinned_inputs_payload.get("protected_files", [])
    }
    pinned_cache_hash = protected_hashes.get(CACHE_PATH.as_posix())
    if not pinned_cache_hash:
        raise ValueError("p0 pinned-input registry does not include the GEO point cache")
    if pinned_cache_hash != sha256_file(ROOT / CACHE_PATH).lower():
        raise ValueError("read-only GEO cache differs from p0 protected-input SHA256")
    if protected_hashes.get(PROJECT_RECORDS.as_posix()) != EXPECTED_HASHES["project_source_records"][1]:
        raise ValueError("p0 protected project-source hash differs from candidate-pinned project records")
    input_hashes["pinned_inputs_complete"] = {
        "path": PINNED_INPUTS_COMPLETE.as_posix(), "sha256": pinned_inputs_sha,
        "protected_geo_cache_sha256": pinned_cache_hash,
    }
    code_hashes, formula_hash, geo_constants = formula_sources()
    if set(geo_constants["FEATURE_FIELDS"]) != set(ALL_PROJECT_FIELDS):
        raise ValueError("GEO pipeline fields do not cover project output fields")
    if len(GEO34_FIELDS) != 34 or len(set(GEO34_FIELDS)) != 34:
        raise ValueError("geo34 allowlist must contain exactly 34 unique fields")
    if set(GEO34_FIELDS) & set(EXTERNAL_UNAVAILABLE_FIELDS):
        raise ValueError("external-unavailable audit fields must stay outside geo34 model allowlist")

    geo_report = read_json(ROOT / SOURCE_GEO_ROOT / "report.json")
    osm_meta = read_json(ROOT / OSM_ROOT / "vietnam-260916.metadata.json")
    extraction_meta_path = ROOT / OSM_ROOT / "processed/extraction_metadata.json"
    extraction_meta = read_json(extraction_meta_path)
    if geo_report.get("osm_snapshot") != GEO_SNAPSHOT or geo_report.get("geo_schema_version") != GEO_SCHEMA:
        raise ValueError("pinned GEO report version mismatch")
    if osm_meta.get("snapshot") != GEO_SNAPSHOT or osm_meta.get("sha256") != input_hashes["osm_pbf"]["sha256"]:
        raise ValueError("pinned OSM snapshot metadata mismatch")
    if Path(extraction_meta.get("source_file", "")).name != "vietnam-260916.osm.pbf":
        raise ValueError("processed OSM layers do not identify pinned PBF source")

    # Hash the exact processed OSM layer files used by geo-v4; no other snapshot
    # or later mtime-selected layer is consulted.
    required_layer_names = {field_layer(field, geo_constants) for field in GEO34_FIELDS} - {"configured_primary_center_registry", "geo_v4_pipeline"}
    if "poi" in required_layer_names:
        required_layer_names.remove("poi")
        required_layer_names.update({"school", "university", "hospital", "mall", "park", "tourist_attraction", "cultural_poi", "hotel", "employment_poi"})
    layer_paths = sorted((ROOT / OSM_ROOT / "processed").glob("*.geojsonl"))
    layer_names = {path.stem for path in layer_paths}
    if len(layer_paths) != 21 or not required_layer_names <= layer_names:
        raise ValueError("pinned processed OSM layers do not cover the geo34 sources")
    layer_hashes: dict[str, str] = {}
    for layer_path in layer_paths:
        layer_hashes[layer_path.relative_to(ROOT).as_posix()] = sha256_file(layer_path)
    layer_hashes[(OSM_ROOT / "processed/extraction_metadata.json").as_posix()] = sha256_file(extraction_meta_path)

    candidate_manifest = read_json(ROOT / CANDIDATE_ROOT / "manifest.json")
    cache_before = sha256_file(ROOT / CACHE_PATH)
    candidate_geo_rows = read_selected_records(
        ROOT / CANDIDATE_ROOT / "modeling_dataset.json", "records",
        {"geo_point_id", "geo_status", "geo_provenance", "geo_feature_status", *geo_constants["FEATURE_FIELDS"]},
    )
    candidate_point_ids = {str(row["geo_point_id"]) for row in candidate_geo_rows if row.get("geo_point_id")}
    candidate_cache_hits = read_candidate_cache_hits(candidate_point_ids)
    actual_cache_fingerprint = candidate_cache_fingerprint(candidate_cache_hits)
    expected_cache_fingerprint = candidate_manifest.get("geo_cache_fingerprint")
    if not expected_cache_fingerprint or actual_cache_fingerprint != expected_cache_fingerprint:
        raise ValueError(
            "current read-only GEO cache does not reproduce the pinned candidate manifest fingerprint "
            f"(actual={actual_cache_fingerprint}, expected={expected_cache_fingerprint})"
        )
    input_hashes["geo_point_cache"] = {
        "path": CACHE_PATH.as_posix(),
        "sha256": cache_before,
        "candidate_manifest_geo_cache_fingerprint": expected_cache_fingerprint,
        "candidate_manifest_fingerprint_reproduced": actual_cache_fingerprint,
    }

    coordinate_payload = read_json(ROOT / TASK02 / "coordinate_decisions.json")
    project_scope_payload = read_json(ROOT / TASK02 / "project_scope_overlay.json")
    strict_geo_payload = read_json(ROOT / TASK02 / "geo34_feature_overlay.json")
    candidate_projects = read_json(ROOT / EXPORT_ROOT / "candidate/project_candidates_frozen.json")
    map_points_payload = read_json(ROOT / PROJECT_MAP_POINTS)
    profile_rows = read_selected_records(ROOT / PROJECT_RECORDS, "detail_records", {
        "source_project_id", "name", "project_name_raw", "address", "location", "project_url", "source_url", "provenance",
    })
    core_locations = read_selected_records(ROOT / CORE_ROOT / "modeling_view.json", "records", CORE_LOCATION_FIELDS)
    cohort = read_json(ROOT / CORE_ROOT / "snapshot_cohort.json")
    admin_decisions = read_json(ROOT / ADMIN_ROOT / "reviewed_mapping_decisions.json")
    admin_proposal = read_json(ROOT / ADMIN_ROOT / "overlay_correction_proposal.json")
    admin_temporal = read_json(ROOT / "reference/administrative/temporal_v2/derived/manifest_v1.json")
    research = read_json(ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json")

    decision_rows = records(coordinate_payload, "coordinate_decisions")
    scope_rows = records(project_scope_payload, "project_scope_overlay")
    strict_rows = records(strict_geo_payload, "geo34_feature_overlay")
    decisions = unique_by_observation(decision_rows, "coordinate_decisions")
    scopes = unique_by_observation(scope_rows, "project_scope_overlay")
    strict_geo = unique_by_observation(strict_rows, "geo34_feature_overlay")
    core = unique_by_observation(core_locations, "core location selection")
    if not set(decisions) <= set(strict_geo):
        raise ValueError("pinned strict GEO overlay is missing cohort-B observation IDs")
    if not set(decisions) <= set(core):
        raise ValueError("core location labels are missing cohort-B observation IDs")
    full_candidate_overlay_rows = len(strict_geo)
    full_core_view_rows = len(core)
    strict_geo = {identifier: strict_geo[identifier] for identifier in decisions}
    core = {identifier: core[identifier] for identifier in decisions}
    if len(decisions) != 6263:
        raise ValueError(f"expected 6,263 core observations, got {len(decisions)}")
    if set(strict_geo[next(iter(strict_geo))].get("feature_values", {})) != set(GEO34_FIELDS):
        raise ValueError("pinned strict GEO field set differs from exact geo34 allowlist")
    for row in decision_rows:
        if row.get("partition") not in EXPECTED_PARTITION_COUNTS:
            raise ValueError(f"unrecognized split for {row.get('observation_id')}")
    partition_counts = Counter(row["partition"] for row in decision_rows)
    if dict(partition_counts) != EXPECTED_PARTITION_COUNTS:
        raise ValueError(f"core split counts changed: {dict(partition_counts)}")
    cohort_partitions = cohort.get("partitions", {})
    cohort_ids: dict[str, str] = {}
    for split, identifiers in cohort_partitions.items():
        if isinstance(identifiers, dict) and isinstance(identifiers.get("b_ids"), list):
            for identifier in identifiers["b_ids"]:
                cohort_ids[str(identifier)] = split
        elif isinstance(identifiers, list):
            for identifier in identifiers:
                cohort_ids[str(identifier)] = split
        elif isinstance(identifiers, dict):
            for identifier in identifiers:
                cohort_ids[str(identifier)] = split
    if cohort_ids and cohort_ids != {row["observation_id"]: row["partition"] for row in decision_rows}:
        raise ValueError("snapshot_cohort split mapping differs from pinned coordinate decisions")

    status_counts = Counter(row.get("current_status") for row in decision_rows)
    expected_status_counts = {
        "listing_valid": 5434, "project_map_proxy": 675,
        "project_city_mismatch": 71, "project_map_point_cross_city": 21, "unresolved": 62,
    }
    if dict(status_counts) != expected_status_counts:
        raise ValueError(f"coordinate status counts changed: {dict(status_counts)}")

    map_points = {str(row.get("source_project_id")): row for row in map_points_payload.get("records", [])}
    profiles = {str(row.get("source_project_id")): row for row in profile_rows}
    if len(map_points) != len(map_points_payload.get("records", [])) or len(profiles) != len(profile_rows):
        raise ValueError("duplicate project id in pinned project coordinate/profile inputs")
    listing_links, link_evidence = build_listing_project_links(candidate_projects)

    # All project coordinates used in any feature calculation must be tied to an
    # exact listing href anchor and a pinned project-detail paramsMap point.
    project_eval: dict[str, dict[str, Any]] = {}
    row_project_key: dict[str, str | None] = {}
    for identifier, decision in decisions.items():
        source_listing_id = str(decision.get("source_listing_id") or "")
        ids = listing_links.get(source_listing_id, set())
        decision_pid = project_key(decision.get("project_id"))
        if decision_pid and ids and decision_pid not in ids:
            row_project_key[identifier] = None
        elif len(ids) == 1:
            row_project_key[identifier] = next(iter(ids))
        elif decision_pid and decision_pid in ids:
            row_project_key[identifier] = decision_pid
        else:
            row_project_key[identifier] = None

    # TASK_02 has 675 candidate project-scope rows; require its row-level ID,
    # pin and explicit link to agree exactly with the separately pinned export.
    project_candidate_675: set[str] = set()
    for identifier, scope in scopes.items():
        key = project_key(scope.get("project_id"))
        if scope.get("verification_status") != "verified_project_scope_auxiliary" or scope.get("listing_valid_for_model") is not False or scope.get("scope_unit") != "project":
            raise ValueError(f"TASK_02 project-scope status changed: {identifier}")
        if not key or row_project_key.get(identifier) != key:
            raise ValueError(f"TASK_02 project link and frozen href evidence disagree: {identifier}")
        pin = map_points.get(key)
        profile = profiles.get(key)
        coord = scope.get("project_coordinate") or {}
        if not pin or not profile or pin.get("status") != "map_point_vietnam_plausible":
            raise ValueError(f"pinned project profile/map point missing for verified scope {identifier}")
        if (coord.get("latitude"), coord.get("longitude")) != (pin.get("latitude"), pin.get("longitude")):
            raise ValueError(f"TASK_02 project coordinate differs from project map point: {identifier}")
        project_candidate_675.add(identifier)

    # Re-review the other 154 rows.  Direct project href + profile address +
    # profile map pin + coarse locality agreement resolves the 71 city-label
    # mismatches.  A pinned cross-city conflict is never rescued.
    review_rows: list[dict[str, Any]] = []
    resolved_non_proxy: set[str] = set()
    for identifier, decision in decisions.items():
        status = decision.get("current_status")
        if status not in {"project_city_mismatch", "project_map_point_cross_city", "unresolved"}:
            continue
        key = row_project_key.get(identifier)
        profile = profiles.get(key or "")
        pin = map_points.get(key or "")
        location = core[identifier]
        address = (profile or {}).get("address") or (profile or {}).get("location")
        locality_match, locality_basis, locality_reason = address_city_match(location.get("city"), address)
        profile_provenance = (profile or {}).get("provenance") or {}
        pin_profile_match = bool(
            key and pin and profile
            and pin.get("source_project_id") == key
            and pin.get("status") == "map_point_vietnam_plausible"
            and pin.get("evidence_path") == "paramsMap.latitude/longitude"
            and pin.get("snapshot_path") == profile_provenance.get("snapshot_path")
            and pin.get("snapshot_sha256") == profile_provenance.get("snapshot_sha256")
            and project_url_key(profile.get("project_url")) == key
        )
        direct_link = bool(key and key in (listing_links.get(str(decision.get("source_listing_id") or ""), set())))
        offset_m = None
        original = decision.get("original_coordinate") or {}
        if pin and finite_number(original.get("latitude")) is not None and finite_number(original.get("longitude")) is not None:
            offset_m = haversine_m(
                float(pin["latitude"]), float(pin["longitude"]),
                float(original["latitude"]), float(original["longitude"]),
            )
        if status == "project_map_point_cross_city":
            outcome = "keep_missing_pin_address_conflict"
            reason = "source decision explicitly marks project map point cross-city; project pin conflicts with source locality and no independent approved coordinate correction exists"
            candidate_ok = False
        elif status == "project_city_mismatch" and direct_link and pin and profile and locality_match and pin_profile_match:
            outcome = "candidate_project_scope_resolved_city_label"
            reason = "explicit listing href, pinned project profile address and source project map point agree at city/locality scope; use only as project scope, not listing_valid"
            candidate_ok = True
            resolved_non_proxy.add(identifier)
        elif status == "unresolved":
            outcome = "keep_missing_no_pinned_project_coordinate"
            reason = "unresolved row has no complete direct-link + source profile + pinned project map point evidence; no ward centroid or street-name proxy used"
            candidate_ok = False
        else:
            outcome = "keep_missing_insufficient_project_evidence"
            reason = "project identity/address/map-point evidence does not pass the candidate review checks"
            candidate_ok = False
        review_rows.append({
            "observation_id": identifier,
            "source_listing_id": decision.get("source_listing_id"),
            "partition": decision.get("partition"),
            "property_cluster_id": decision.get("property_cluster_id"),
            "review_queue": status,
            "core_city_label": location.get("city"),
            "core_district_label": location.get("district"),
            "project_id": f"batdongsan:pj{key}" if key else decision.get("project_id"),
            "project_name_from_listing_evidence": decision.get("project_name"),
            "project_profile_address": address,
            "project_profile_url": (profile or {}).get("project_url"),
            "project_href_anchor_verified": direct_link,
            "project_href_evidence": link_evidence.get(str(decision.get("source_listing_id") or ""), []),
            "project_profile_available": profile is not None,
            "project_map_pin_available": pin is not None,
            "project_map_pin_evidence": ({
                "source": "candidate_manifest_project_map_points",
                "source_project_id": key,
                "snapshot_path": pin.get("snapshot_path"),
                "snapshot_sha256": pin.get("snapshot_sha256"),
                "evidence_path": pin.get("evidence_path"),
                "coordinate_key": normalize_point(pin.get("latitude"), pin.get("longitude"))[0],
                "coordinate_scope": "project",
            } if pin else None),
            "address_locality_match": locality_match,
            "address_locality_match_basis": locality_basis,
            "admin_compatibility_note": (
                "core label Binh Dinh and profile locality Quy Nhon/Gia Lai differ by temporal administrative labeling; no proposed mapping applied or treated as approved"
                if norm_text(location.get("city")) == "binh dinh" and address and "gia lai" in norm_text(address)
                else "core city/district label and source project address were compared verbatim after accent-insensitive normalization; no admin overlay was applied"
            ),
            "admin_mapping_applied": False,
            "admin_review_proposal_status": admin_proposal.get("approval_status"),
            "temporal_admin_reference": admin_temporal.get("dataset_version"),
            "source_listing_to_project_pin_distance_m_audit_only": offset_m,
            "candidate_decision": outcome,
            "candidate_fallback_allowed": candidate_ok,
            "missing_reason_if_not_allowed": None if candidate_ok else (
                "project_pin_cross_city_conflict" if status == "project_map_point_cross_city"
                else "project_coordinate_evidence_unavailable" if status == "unresolved"
                else "project_identity_or_address_evidence_insufficient"
            ),
            "evidence_summary": reason,
        })

    # Cross-check profile source details for every project ID actually used.
    needed_project_keys: set[str] = set()
    project_evidence_for_row: dict[str, dict[str, Any]] = {}
    for identifier, decision in decisions.items():
        status = decision.get("current_status")
        key = row_project_key.get(identifier)
        if not key:
            continue
        accepted = (
            identifier in project_candidate_675
            or identifier in resolved_non_proxy
            or status == "listing_valid"
        )
        # Strict rows with direct links are project-only diagnostics, but still
        # require the same project-source and locality checks.
        if not accepted or status not in {"listing_valid", "project_map_proxy", "project_city_mismatch"}:
            continue
        pin = map_points.get(key)
        profile = profiles.get(key)
        location = core[identifier]
        address = (profile or {}).get("address") or (profile or {}).get("location")
        locality_match, locality_basis, locality_reason = address_city_match(location.get("city"), address)
        profile_provenance = (profile or {}).get("provenance") or {}
        profile_pin_match = bool(
            key and pin and profile
            and pin.get("source_project_id") == key
            and pin.get("status") == "map_point_vietnam_plausible"
            and pin.get("evidence_path") == "paramsMap.latitude/longitude"
            and pin.get("snapshot_path") == profile_provenance.get("snapshot_path")
            and pin.get("snapshot_sha256") == profile_provenance.get("snapshot_sha256")
            and project_url_key(profile.get("project_url")) == key
        )
        if not pin or not profile or not locality_match or not profile_pin_match:
            continue
        point = normalize_point(pin.get("latitude"), pin.get("longitude"))
        if not point:
            raise ValueError(f"invalid project map coordinate for {identifier}")
        needed_project_keys.add(key)
        project_evidence_for_row[identifier] = {
            "project_key": key,
            "project_id": f"batdongsan:pj{key}",
            "coordinate_key": point[0],
            "coordinate_scope": "project",
            "project_name": profile.get("name") or profile.get("project_name_raw") or decision.get("project_name"),
            "project_address": address,
            "project_url": profile.get("project_url"),
            "map_point_snapshot_path": pin.get("snapshot_path"),
            "map_point_snapshot_sha256": pin.get("snapshot_sha256"),
            "map_point_evidence_path": pin.get("evidence_path"),
            "listing_project_href_evidence": link_evidence.get(str(decision.get("source_listing_id") or ""), []),
            "locality_match_basis": locality_basis,
            "locality_review_reason": locality_reason,
            "source_project_coordinate_raw": {"latitude": pin["latitude"], "longitude": pin["longitude"]},
            "strict_listing_coordinate_not_modified": True,
        }
    point_keys_all = {project_evidence_for_row[identifier]["coordinate_key"] for identifier in project_evidence_for_row}
    cache_rows = {
        key: {
            "geo_point_id": key,
            "feature_values": value["feature_values"],
            "feature_status": value["feature_status"],
            "osm_snapshot": value["osm_snapshot"],
            "generated_at": value["generated_at"],
            "computation_method": "candidate_manifest_cache_fingerprint_verified",
            "computation_run_id": None,
        }
        for key, value in candidate_cache_hits.items()
        if key in point_keys_all and value["osm_snapshot"] == GEO_SNAPSHOT
    }
    project_scope_candidates = project_candidate_675 | resolved_non_proxy
    fallback_ids_with_pin = {identifier for identifier in project_scope_candidates if identifier in project_evidence_for_row}
    points_to_recompute_by_city: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for identifier in fallback_ids_with_pin:
        evidence = project_evidence_for_row[identifier]
        point_id = evidence["coordinate_key"]
        if point_id in cache_rows:
            continue
        point = evidence["source_project_coordinate_raw"]
        city = str(core[identifier].get("city") or "UNKNOWN")
        points_to_recompute_by_city[city][point_id] = {
            "latitude": float(point["latitude"]),
            "longitude": float(point["longitude"]),
        }
    recomputed_rows = compute_from_pinned_layers(
        dict(points_to_recompute_by_city),
        ROOT / OSM_ROOT / "processed",
        tuple(geo_constants["FEATURE_FIELDS"]),
        args.run_id,
    )
    cache_rows.update(recomputed_rows)
    recomputed_point_keys = set(recomputed_rows)
    unavailable_strict_project_rows = []
    for identifier in list(project_evidence_for_row):
        key = project_evidence_for_row[identifier]["coordinate_key"]
        if key not in cache_rows:
            if decisions[identifier].get("current_status") == "listing_valid":
                unavailable_strict_project_rows.append(identifier)
                del project_evidence_for_row[identifier]
            else:
                raise ValueError(f"fallback project point lacks both a pinned cache entry and pinned-layer computation: {identifier}")
    point_keys = {project_evidence_for_row[identifier]["coordinate_key"] for identifier in project_evidence_for_row}
    cache_after = sha256_file(ROOT / CACHE_PATH)
    if cache_before != cache_after:
        raise ValueError("read-only geo point cache changed during task")
    missing_cache_keys = point_keys - set(cache_rows)
    if missing_cache_keys:
        raise ValueError(f"project pins missing exact geo-v4 cache entries: {len(missing_cache_keys)}")
    for point_id, cached in cache_rows.items():
        if not set(ALL_PROJECT_FIELDS) <= set(cached["feature_values"]) or not set(ALL_PROJECT_FIELDS) <= set(cached["feature_status"]):
            raise ValueError(f"GEO-v4 source row schema incomplete for {point_id}")

    # Prove exact cache equivalence on every project point also present in the
    # pinned strict overlay at the same normalized coordinate key.
    strict_by_point: dict[str, dict[str, Any]] = {}
    for row in strict_rows:
        if not row.get("strict_listing_geo"):
            continue
        provenance = row.get("feature_provenance", {})
        geo_point_id = next((provenance.get(field, {}).get("evidence", {}).get("geo_point_id") for field in GEO34_FIELDS if provenance.get(field, {}).get("evidence", {}).get("geo_point_id")), None)
        if geo_point_id:
            strict_by_point.setdefault(str(geo_point_id), row.get("feature_values", {}))
    overlap_points = sorted(point_keys & set(strict_by_point))
    overlap_comparisons = 0
    overlap_differences: list[dict[str, Any]] = []
    for point_id in overlap_points:
        cached = cache_rows[point_id]["feature_values"]
        for field in GEO34_FIELDS:
            overlap_comparisons += 1
            left, right = cached.get(field), strict_by_point[point_id].get(field)
            if isinstance(left, bool) or isinstance(right, bool) or left is None or right is None:
                equivalent = left == right
            else:
                tolerance = 0.5 if field.startswith("distance_") else 1e-6
                equivalent = math.isclose(float(left), float(right), abs_tol=tolerance, rel_tol=1e-9)
            if not equivalent:
                overlap_differences.append({"geo_point_id": point_id, "feature": field})
    if overlap_differences:
        raise ValueError(f"cache/strict same-coordinate equivalence failed: {overlap_differences[:3]}")

    missing_field_reason_counts: Counter[str] = Counter()
    project_feature_values: dict[str, dict[str, Any]] = {}
    project_feature_prov: dict[str, dict[str, Any]] = {}
    feature_value_by_row: dict[str, dict[str, Any]] = {}
    for identifier, evidence in project_evidence_for_row.items():
        point_id = evidence["coordinate_key"]
        cached = cache_rows[point_id]
        values: dict[str, Any] = {}
        provenance: dict[str, Any] = {}
        for field in GEO34_FIELDS:
            raw_value = cached["feature_values"].get(field)
            raw_status = cached["feature_status"].get(field)
            if raw_status == "available" and feature_valid(field, raw_value):
                value = raw_value
                reason = None
                status = "available"
            elif raw_status != "available":
                value = None
                status = "missing"
                reason = "source_or_layer_not_available"
            elif raw_value is None:
                value = None
                status = "missing"
                reason = "source_available_no_nearby_object_or_value"
            else:
                value = None
                status = "missing"
                reason = "invalid_value_or_out_of_range"
            values[field] = value
            if reason:
                missing_field_reason_counts[f"{field}:{reason}"] += 1
            provenance[field] = {
                "source": "osm_snapshot_vietnam-260916" if field_layer(field, geo_constants) != "configured_primary_center_registry" else "geo_v4_primary_center_registry",
                "layer": field_layer(field, geo_constants),
                "version": f"{GEO_SNAPSHOT}/{GEO_SCHEMA}",
                "formula_hash": formula_hash,
                "coordinate_scope": "project",
                "coordinate_key": point_id,
                "cache_generated_at": cached["generated_at"],
                "computation_method": cached.get("computation_method"),
                "computation_run_id": cached.get("computation_run_id"),
                "raw_source_status": raw_status,
                "status": status,
                "confidence": "medium" if status == "available" else "none",
                "missing_reason": reason,
            }
        for field in EXTERNAL_UNAVAILABLE_FIELDS:
            values[field] = None
            provenance[field] = {
                "source": "not_registered_in_pinned_GEO34_sources",
                "layer": None,
                "version": None,
                "formula_hash": None,
                "coordinate_scope": "project",
                "coordinate_key": point_id,
                "raw_source_status": "not_registered",
                "status": "missing",
                "confidence": "none",
                "missing_reason": "external_source_not_registered",
            }
            missing_field_reason_counts[f"{field}:external_source_not_registered"] += 1
        project_feature_values[identifier] = values
        project_feature_prov[identifier] = provenance
        feature_value_by_row[identifier] = values

    eligible_effective_project: set[str] = set()
    for identifier in project_scope_candidates:
        if identifier in project_evidence_for_row:
            eligible_effective_project.add(identifier)
    if len(project_candidate_675) != 675 or len(resolved_non_proxy) != 71:
        raise ValueError(f"project scope review differs from expected 675+71: {len(project_candidate_675)}+{len(resolved_non_proxy)}")
    if len(eligible_effective_project) != 746:
        raise ValueError(f"expected 746 eligible project fallbacks, got {len(eligible_effective_project)}")

    strict_count = 0
    strict_parity_rows = 0
    project_only_strict_rows = 0
    project_geo_records: list[dict[str, Any]] = []
    effective_records: list[dict[str, Any]] = []
    paired_feature_diffs: dict[str, list[float]] = {field: [] for field in GEO34_FIELDS}
    paired_feature_equal: Counter[str] = Counter()
    paired_feature_nonmissing: Counter[str] = Counter()
    project_pin_offset_by_row: dict[str, float] = {}

    for identifier in sorted(decisions):
        decision = decisions[identifier]
        strict_row = strict_geo[identifier]
        is_strict = bool(strict_row.get("strict_listing_geo"))
        if is_strict != (decision.get("current_status") == "listing_valid"):
            raise ValueError(f"strict GEO status mismatch at {identifier}")
        audit_base = {
            "observation_id": identifier,
            "source_listing_id": decision.get("source_listing_id"),
            "partition": decision.get("partition"),
            "property_cluster_id": decision.get("property_cluster_id"),
            "project_id": project_evidence_for_row.get(identifier, {}).get("project_id") or decision.get("project_id"),
            "coordinate_scope": "project" if identifier in project_evidence_for_row else "missing",
        }
        project_values = feature_value_by_row.get(identifier, {})
        project_prov = project_feature_prov.get(identifier, {})
        project_record = dict(audit_base)
        for field in GEO34_FIELDS:
            project_record[f"project_geo_{field}"] = project_values.get(field)
        for field in EXTERNAL_UNAVAILABLE_FIELDS:
            project_record[f"project_geo_{field}"] = None
        project_record["project_geo_feature_provenance"] = project_prov or {
            field: {
                "source": "not_registered_in_pinned_GEO34_sources" if field in EXTERNAL_UNAVAILABLE_FIELDS else ("osm_snapshot_vietnam-260916" if field_layer(field, geo_constants) != "configured_primary_center_registry" else "geo_v4_primary_center_registry"),
                "layer": None if field in EXTERNAL_UNAVAILABLE_FIELDS else field_layer(field, geo_constants),
                "version": None if field in EXTERNAL_UNAVAILABLE_FIELDS else f"{GEO_SNAPSHOT}/{GEO_SCHEMA}",
                "formula_hash": None if field in EXTERNAL_UNAVAILABLE_FIELDS else formula_hash,
                "coordinate_scope": "missing", "status": "missing", "confidence": "none",
                "missing_reason": (
                    "external_source_not_registered" if field in EXTERNAL_UNAVAILABLE_FIELDS
                    else "project_point_not_in_pinned_candidate_cache_fingerprint" if identifier in unavailable_strict_project_rows
                    else "project_coordinate_or_identity_unavailable"
                ),
            }
            for field in ALL_PROJECT_FIELDS
        }
        project_geo_records.append(project_record)

        effective: dict[str, Any] = {
            "observation_id": identifier,
            "source_listing_id": decision.get("source_listing_id"),
            "partition": decision.get("partition"),
            "property_cluster_id": decision.get("property_cluster_id"),
            "effective_geo_scope": "missing",
            "effective_geo_fallback_used": False,
            "project_geo_fallback_candidate_status": None,
            "feature_provenance": {},
        }
        if is_strict:
            strict_count += 1
            strict_values = strict_row.get("feature_values", {})
            effective["effective_geo_scope"] = "listing"
            for field in GEO34_FIELDS:
                value = strict_values.get(field)
                effective[f"effective_geo_{field}"] = value
                raw_prov = strict_row.get("feature_provenance", {}).get(field, {})
                effective["feature_provenance"][field] = {
                    "source": raw_prov.get("source"),
                    "layer": field_layer(field, geo_constants),
                    "version": f"{GEO_SNAPSHOT}/{GEO_SCHEMA}",
                    "formula_hash": formula_hash,
                    "coordinate_scope": "listing",
                    "status": "available" if value is not None or (field == "urban_rail_available" and isinstance(value, bool)) else "missing",
                    "confidence": raw_prov.get("confidence", "high" if value is not None else "none"),
                    "missing_reason": raw_prov.get("missing_reason"),
                }
            if all(effective[f"effective_geo_{field}"] == strict_values.get(field) for field in GEO34_FIELDS):
                strict_parity_rows += 1
        elif identifier in eligible_effective_project:
            effective["effective_geo_scope"] = "project"
            effective["effective_geo_fallback_used"] = True
            effective["project_geo_fallback_candidate_status"] = decision.get("current_status")
            evidence = project_evidence_for_row[identifier]
            effective["audit"] = {
                "project_id": evidence["project_id"],
                "project_coordinate_key": evidence["coordinate_key"],
            }
            for field in GEO34_FIELDS:
                value = project_values.get(field)
                effective[f"effective_geo_{field}"] = value
                pprov = project_prov[field]
                effective["feature_provenance"][field] = {
                    "source": pprov["source"], "layer": pprov["layer"],
                    "version": pprov["version"], "formula_hash": pprov["formula_hash"],
                    "coordinate_scope": "project", "status": pprov["status"],
                    "confidence": pprov["confidence"], "missing_reason": pprov["missing_reason"],
                }
        else:
            effective["project_geo_fallback_candidate_status"] = decision.get("current_status")
            for field in GEO34_FIELDS:
                effective[f"effective_geo_{field}"] = None
                effective["feature_provenance"][field] = {
                    "source": None, "layer": field_layer(field, geo_constants),
                    "version": f"{GEO_SNAPSHOT}/{GEO_SCHEMA}", "formula_hash": formula_hash,
                    "coordinate_scope": "missing", "status": "missing", "confidence": "none",
                    "missing_reason": (
                        "project_pin_cross_city_conflict" if decision.get("current_status") == "project_map_point_cross_city"
                        else "project_coordinate_evidence_unavailable"
                    ),
                }
        effective_records.append(effective)

        if is_strict and identifier in project_feature_values:
            project_only_strict_rows += 1
            lvals = strict_row.get("feature_values", {})
            pvals = project_values
            listing_coord = decision.get("original_coordinate") or {}
            evidence = project_evidence_for_row[identifier]
            if finite_number(listing_coord.get("latitude")) is not None and finite_number(listing_coord.get("longitude")) is not None:
                pin = map_points[evidence["project_key"]]
                project_pin_offset_by_row[identifier] = haversine_m(
                    float(listing_coord["latitude"]), float(listing_coord["longitude"]),
                    float(pin["latitude"]), float(pin["longitude"]),
                )
            for field in GEO34_FIELDS:
                a, b = lvals.get(field), pvals.get(field)
                if a is None or b is None:
                    continue
                paired_feature_nonmissing[field] += 1
                if a == b:
                    paired_feature_equal[field] += 1
                if isinstance(a, bool) and isinstance(b, bool):
                    paired_feature_diffs[field].append(0.0 if a == b else 1.0)
                else:
                    paired_feature_diffs[field].append(abs(float(a) - float(b)))

    if strict_count != 5434 or strict_parity_rows != 5434:
        raise ValueError(f"strict parity failure: rows={strict_count}, equal={strict_parity_rows}")
    if len(project_geo_records) != 6263 or len(effective_records) != 6263:
        raise ValueError("candidate GEO outputs must contain one row per core observation")
    project_geo_by_id = unique_by_observation(project_geo_records, "project_geo_overlay output")
    effective_by_id = unique_by_observation(effective_records, "effective_geo_candidate_view output")
    if set(project_geo_by_id) != set(decisions) or set(effective_by_id) != set(decisions):
        raise ValueError("output observation_id join is not 1:1")
    if sum(row["effective_geo_scope"] != "missing" for row in effective_records) != 6180:
        raise ValueError("effective GEO row coverage did not equal strict 5,434 + project 746")

    effective_zero_counts: Counter[str] = Counter()
    project_zero_counts: Counter[str] = Counter()
    effective_false_count = 0
    project_false_count = 0
    effective_missing_reason_counts: Counter[str] = Counter()
    project_missing_reason_counts: Counter[str] = Counter()
    for identifier, effective in effective_by_id.items():
        for field in GEO34_FIELDS:
            value = effective.get(f"effective_geo_{field}")
            provenance = effective.get("feature_provenance", {}).get(field, {})
            if provenance.get("status") == "available":
                if field == "urban_rail_available":
                    if not isinstance(value, bool):
                        raise ValueError(f"available rail availability flag is not boolean: {identifier}")
                    if value is False:
                        effective_false_count += 1
                else:
                    if not feature_valid(field, value):
                        raise ValueError(f"invalid available effective feature: {identifier}/{field}")
                    if value == 0:
                        effective_zero_counts[field] += 1
            else:
                if value is not None:
                    raise ValueError(f"missing effective feature is not null: {identifier}/{field}")
                if provenance.get("missing_reason"):
                    effective_missing_reason_counts[f"{field}:{provenance['missing_reason']}"] += 1
        project_record = project_geo_by_id[identifier]
        for field in GEO34_FIELDS:
            value = project_record.get(f"project_geo_{field}")
            provenance = project_record.get("project_geo_feature_provenance", {}).get(field, {})
            if provenance.get("status") == "available":
                if not feature_valid(field, value):
                    raise ValueError(f"invalid available project feature: {identifier}/{field}")
                if field == "urban_rail_available" and value is False:
                    project_false_count += 1
                elif field != "urban_rail_available" and value == 0:
                    project_zero_counts[field] += 1
            elif value is not None:
                raise ValueError(f"missing project feature is not null: {identifier}/{field}")
            elif provenance.get("missing_reason"):
                project_missing_reason_counts[f"{field}:{provenance['missing_reason']}"] += 1
        for field in EXTERNAL_UNAVAILABLE_FIELDS:
            if project_record.get(f"project_geo_{field}") is not None:
                raise ValueError(f"external unavailable feature was not kept null: {identifier}/{field}")
            reason = project_record.get("project_geo_feature_provenance", {}).get(field, {}).get("missing_reason")
            if reason != "external_source_not_registered":
                raise ValueError(f"external unavailable field has wrong missing reason: {identifier}/{field}")

    # Same-ID comparison of project-only and strict listing GEO, target-free.
    paired_diagnostics: dict[str, Any] = {}
    for field in GEO34_FIELDS:
        deltas = paired_feature_diffs[field]
        paired_diagnostics[field] = {
            "paired_nonmissing_rows": paired_feature_nonmissing[field],
            "exact_equal_rows": paired_feature_equal[field],
            "exact_equal_rate": (paired_feature_equal[field] / paired_feature_nonmissing[field]) if paired_feature_nonmissing[field] else None,
            "median_absolute_difference": quantile(deltas, 0.5),
            "p90_absolute_difference": quantile(deltas, 0.9),
            "difference_unit": "boolean_disagreement_0_1" if field == "urban_rail_available" else field_unit(field),
        }
    strict_pin_distances = list(project_pin_offset_by_row.values())
    review_by_status = Counter(row["review_queue"] for row in review_rows)
    review_outcomes = Counter(row["candidate_decision"] for row in review_rows)
    fallback_split_counts = Counter(decisions[identifier]["partition"] for identifier in eligible_effective_project)
    initial_675_split_counts = Counter(decisions[identifier]["partition"] for identifier in project_candidate_675)
    rescued_71_split_counts = Counter(decisions[identifier]["partition"] for identifier in resolved_non_proxy)
    fallback_city_counts = Counter(str(core[identifier].get("city") or "<missing>") for identifier in eligible_effective_project)
    summary_project_splits: dict[str, Counter[str]] = defaultdict(Counter)
    summary_project_support: Counter[str] = Counter()
    for identifier, evidence in project_evidence_for_row.items():
        key = evidence["project_key"]
        summary_project_support[key] += 1
        summary_project_splits[key][str(decisions[identifier].get("partition"))] += 1
    project_split_support = {
        key: {"splits": sorted(summary_project_splits[key]), "observation_count": summary_project_support[key]}
        for key in summary_project_support
    }
    projects_spanning_multiple_splits = sum(len(item["splits"]) > 1 for item in project_split_support.values())
    remaining_83 = {row["observation_id"] for row in decision_rows if row.get("current_status") in {"project_map_point_cross_city", "unresolved"}}
    if len(remaining_83) != 83:
        raise ValueError("expected 83 initially missing records to remain unresolved after review")

    # Detect concurrent changes to the pinned layers/code while the direct
    # recomputation was reading them.
    for relative_path, expected_hash in layer_hashes.items():
        if sha256_file(ROOT / relative_path) != expected_hash:
            raise ValueError(f"pinned GEO source layer changed during computation: {relative_path}")
    for relative_path, expected_hash in code_hashes.items():
        if sha256_file(ROOT / relative_path) != expected_hash:
            raise ValueError(f"GEO source code changed during computation: {relative_path}")

    # Per-feature coverage and paired location diagnostics; project-only strict
    # rows are descriptive and do not replace strict values.
    before_after_rows: list[dict[str, Any]] = []
    for field in GEO34_FIELDS:
        strict_nonmissing = sum(
            strict_geo[identifier].get("feature_values", {}).get(field) is not None
            or (field == "urban_rail_available" and isinstance(strict_geo[identifier].get("feature_values", {}).get(field), bool))
            for identifier in decisions
            if strict_geo[identifier].get("strict_listing_geo")
        )
        project_values_n = sum(
            project_feature_values.get(identifier, {}).get(field) is not None
            or (field == "urban_rail_available" and isinstance(project_feature_values.get(identifier, {}).get(field), bool))
            for identifier in decisions
        )
        effective_nonmissing = sum(
            effective_by_id[identifier].get(f"effective_geo_{field}") is not None
            or (field == "urban_rail_available" and isinstance(effective_by_id[identifier].get(f"effective_geo_{field}"), bool))
            for identifier in decisions
        )
        fallback_nonmissing = sum(
            effective_by_id[identifier]["effective_geo_fallback_used"]
            and (effective_by_id[identifier].get(f"effective_geo_{field}") is not None or (field == "urban_rail_available" and isinstance(effective_by_id[identifier].get(f"effective_geo_{field}"), bool)))
            for identifier in decisions
        )
        strict_project_nonmissing = sum(
            decisions[identifier].get("current_status") == "listing_valid"
            and project_feature_values.get(identifier, {}).get(field) is not None
            for identifier in decisions
        )
        before_after_rows.append({
            "feature": field,
            "model_allowlist": True,
            "strict_listing_geo_rows": 5434,
            "strict_nonmissing_rows": strict_nonmissing,
            "strict_coverage": strict_nonmissing / 5434,
            "project_geo_rows_with_pinned_link_and_point": len(project_feature_values),
            "project_geo_nonmissing_rows_all_linked": project_values_n,
            "project_geo_nonmissing_strict_linked_rows": strict_project_nonmissing,
            "effective_geo_nonmissing_rows": effective_nonmissing,
            "effective_geo_row_coverage_6263": effective_nonmissing / 6263,
            "effective_project_fallback_nonmissing_rows": fallback_nonmissing,
            "initial_675_project_proxy_rows": 675,
            "newly_resolved_71_city_address_rows": 71,
            "initial_missing_829_rows": 829,
            "remaining_cross_city_or_unresolved_rows": 83,
            "cache_available_zero_semantics": "retain 0 and False when raw source status is available; null only for unavailable/invalid values",
        })
    for field in EXTERNAL_UNAVAILABLE_FIELDS:
        before_after_rows.append({
            "feature": field,
            "model_allowlist": False,
            "strict_listing_geo_rows": 5434,
            "strict_nonmissing_rows": 0,
            "strict_coverage": 0.0,
            "project_geo_rows_with_pinned_link_and_point": len(project_feature_values),
            "project_geo_nonmissing_rows_all_linked": 0,
            "project_geo_nonmissing_strict_linked_rows": 0,
            "effective_geo_nonmissing_rows": 0,
            "effective_geo_row_coverage_6263": 0.0,
            "effective_project_fallback_nonmissing_rows": 0,
            "initial_675_project_proxy_rows": 675,
            "newly_resolved_71_city_address_rows": 71,
            "initial_missing_829_rows": 829,
            "remaining_cross_city_or_unresolved_rows": 83,
            "missing_reason": "external_source_not_registered",
            "audit_only_not_in_geo34_model_allowlist": True,
        })

    # Build coordinate registry keyed by exact source project ID and normalized
    # six-decimal point key; IDs stay outside the model feature matrix.
    project_registry: dict[str, dict[str, Any]] = {}
    observations_by_project: dict[str, list[str]] = defaultdict(list)
    strict_only_by_project: Counter[str] = Counter()
    fallback_by_project: Counter[str] = Counter()
    split_by_project: dict[str, Counter[str]] = defaultdict(Counter)
    for identifier, evidence in project_evidence_for_row.items():
        key = evidence["project_key"]
        observations_by_project[key].append(identifier)
        status = decisions[identifier].get("current_status")
        if status == "listing_valid":
            strict_only_by_project[key] += 1
        elif identifier in eligible_effective_project:
            fallback_by_project[key] += 1
        split_by_project[key][str(decisions[identifier].get("partition"))] += 1
    for key in sorted(needed_project_keys):
        profile = profiles[key]
        pin = map_points[key]
        point_id, normalized_lat, normalized_lon = normalize_point(pin.get("latitude"), pin.get("longitude"))
        project_registry[key] = {
            "project_id": f"batdongsan:pj{key}",
            "source_project_id": key,
            "project_name": profile.get("name") or profile.get("project_name_raw"),
            "source_project_address": profile.get("address") or profile.get("location"),
            "source_project_url": profile.get("project_url"),
            "coordinate_scope": "project",
            "coordinate_semantics": "paramsMap map pin; not listing_valid, not parcel/tower centroid",
            "raw_project_map_coordinate": {"latitude": pin["latitude"], "longitude": pin["longitude"]},
            "normalized_coordinate_key": point_id,
            "normalized_coordinate_used_for_geo_v4": {"latitude": normalized_lat, "longitude": normalized_lon},
            "project_profile_snapshot_path": pin.get("snapshot_path"),
            "project_profile_snapshot_sha256": pin.get("snapshot_sha256"),
            "coordinate_evidence_path": pin.get("evidence_path"),
            "evidence_confidence": "medium",
            "observation_ids_for_reproduction": sorted(observations_by_project[key]),
            "split_support_counts": dict(sorted(split_by_project[key].items())),
            "strict_project_only_observation_count": strict_only_by_project[key],
            "effective_fallback_observation_count": fallback_by_project[key],
        }

    # Feature dictionary is explicit about model vs unavailable audit-only fields.
    feature_dictionary: dict[str, Any] = {
        "schema_version": "avm-project-geo-feature-dictionary-v1",
        "geo34_allowlist": list(GEO34_FIELDS),
        "external_unavailable_audit_only": list(EXTERNAL_UNAVAILABLE_FIELDS),
        "features": {},
        "policy": {
            "zero_is_valid_when_source_status_available": True,
            "null_never_means_zero": True,
            "no_count_radius_inference": True,
            "project_coordinates_are_never_listing_valid": True,
            "formula_source": "src/avm/geo/pipeline.py and src/avm/geo/geometry.py",
            "formula_hash": formula_hash,
            "sources": {"osm_snapshot": GEO_SNAPSHOT, "geo_schema_version": GEO_SCHEMA},
        },
    }
    for field in GEO34_FIELDS:
        layer = field_layer(field, geo_constants)
        source_layers = (
            ["school", "university", "hospital", "mall", "park", "tourist_attraction", "cultural_poi", "hotel", "employment_poi"]
            if layer == "poi" else [layer]
        )
        feature_dictionary["features"][field] = {
            "project_geo_name": f"project_geo_{field}",
            "effective_geo_name": f"effective_geo_{field}",
            "unit": field_unit(field),
            "radius_m": field_radius_m(field, geo_constants),
            "source_layer": layer,
            "source_layer_files": source_layers,
            "source_version": f"{GEO_SNAPSHOT}/{GEO_SCHEMA}",
            "formula": field_formula(field),
            "formula_hash": formula_hash,
            "model_allowlist": True,
            "coordinate_scope": "listing for strict overlay; project for candidate sidecar fallback",
            "missing_policy": "null plus per-field provenance/missing_reason",
        }
    for field in EXTERNAL_UNAVAILABLE_FIELDS:
        feature_dictionary["features"][field] = {
            "project_geo_name": f"project_geo_{field}",
            "effective_geo_name": None,
            "unit": field_unit(field),
            "radius_m": field_radius_m(field, geo_constants),
            "source_layer": None,
            "source_version": None,
            "formula": None,
            "formula_hash": None,
            "model_allowlist": False,
            "audit_only": True,
            "status": "not_registered",
            "missing_reason": "external_source_not_registered",
        }

    admin_proposal_status = admin_proposal.get("approval_status")
    summary = {
        "schema_version": "avm-project-geo-candidate-summary-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "candidate_sidecar_ready_for_handoff_benchmark_not_run",
        "target_used": False,
        "target_field": "asking_price_vnd",
        "target_access_policy": "Core locations were selectively parsed; asking_price_vnd was skipped without decoding; no target values used.",
        "observation_counts": {
            "candidate_core": len(decisions),
            "source_core_view_rows_before_cohort_filter": full_core_view_rows,
            "source_geo_overlay_rows_before_cohort_filter": full_candidate_overlay_rows,
            "listing_valid_strict": strict_count,
            "initial_core_missing_geo": 829,
            "verified_project_proxy_675": len(project_candidate_675),
            "city_address_resolved_project_scope_71": len(resolved_non_proxy),
            "cross_city_rejected_21": 21,
            "unresolved_without_pinned_point_62": 62,
            "still_missing_after_review": len(remaining_83),
            "effective_geo_nonmissing_coordinate_scope_rows": 6180,
            "project_geo_rows_with_project_point_and_direct_link": len(project_evidence_for_row),
        },
        "split_counts": dict(sorted(partition_counts.items())),
        "fallback_split_counts": dict(sorted(fallback_split_counts.items())),
        "fallback_city_support_counts": dict(sorted(fallback_city_counts.items())),
        "initial_675_split_counts": dict(sorted(initial_675_split_counts.items())),
        "resolved_71_split_counts": dict(sorted(rescued_71_split_counts.items())),
        "coordinate_status_counts": dict(sorted(status_counts.items())),
        "project_identity_and_location": {
            "675_verified_proxy_observations": 675,
            "unique_project_ids_among_675": len({row_project_key[identifier] for identifier in project_candidate_675}),
            "unique_normalized_project_points_among_675": len({project_evidence_for_row[identifier]["coordinate_key"] for identifier in project_candidate_675}),
            "all_675_match_frozen_project_map_points_exactly": True,
            "all_675_have_exact_listing_href_evidence": True,
            "all_675_source_address_locality_supported": True,
            "71_city_mismatch_rows_reviewed": 71,
            "71_rows_city_address_supported": len(resolved_non_proxy),
            "admin_proposal_status": admin_proposal_status,
            "admin_mapping_applied": False,
            "21_cross_city_rows": "kept missing; the project pin/address conflict is not overwritten by project identity",
            "62_unresolved_rows": "kept missing; 14 have a candidate ID/href but no pinned profile/map point; 48 lack a direct project link",
        },
        "cache_equivalence": {
            "cache_file_sha256_before_after_equal": cache_before == cache_after,
            "candidate_manifest_geo_cache_fingerprint_expected": expected_cache_fingerprint,
            "candidate_manifest_geo_cache_fingerprint_reproduced": actual_cache_fingerprint,
            "p0_readiness_protected_cache_sha256": pinned_cache_hash,
            "strict_project_only_rows_skipped_outside_candidate_cache_fingerprint": len(unavailable_strict_project_rows),
            "exact_vietnam_260916_geo_v4_candidate_fingerprint_hits": len(point_keys - recomputed_point_keys),
            "direct_recomputed_project_point_keys_from_pinned_layers": len(recomputed_point_keys),
            "required_project_coordinate_keys": len(point_keys),
            "project_point_keys_overlapping_strict_overlay": len(overlap_points),
            "exact_feature_value_comparisons": overlap_comparisons,
            "exact_value_differences": len(overlap_differences),
            "same_coordinate_parity": "all overlapping feature values match the geo-v4 cache comparison tolerance (0.5 m for distances, 1e-6 absolute for other numeric values; booleans/status exact)",
            "limitation": "Candidate-fingerprint cache rows are reused only when the candidate manifest fingerprint is reproduced. New 71-row pins outside that fingerprint were directly recomputed with the pinned geo-v4 pipeline and OSM layers. Cache rows do not carry per-row formula hashes.",
        },
        "direct_recompute_method": {
            "pipeline": "src/avm/geo/pipeline.py GeoEnrichmentPipeline.enrich_one",
            "layer_loader": "src/avm/geo/loaders.py load_geojsonl",
            "source_script_contract": "scripts/enrich_batdongsan_national_geo.py",
            "snapshot": GEO_SNAPSHOT,
            "schema": GEO_SCHEMA,
            "all_processed_layer_files_hashed": True,
            "non_global_layer_extraction_window": "same per-city min/max latitude/longitude +/- 0.5 degrees used by pinned national GEO builder; data-loading window only, not a feature buffer or uncertainty radius",
            "global_layers_loaded_without_bbox": ["airport", "coast", "railway_station", "urban_rail_operational", "urban_rail_planned"],
            "persistent_cache_written": False,
        },
        "strict_geo_parity": {
            "strict_rows": strict_count,
            "unchanged_rows_exactly_equal_to_pinned_geo34_overlay": strict_parity_rows,
            "strict_overlay_input_modified": False,
        },
        "project_only_vs_listing_same_ids": {
            "strict_rows_with_direct_project_href_and_pinned_point": project_only_strict_rows,
            "project_only_vs_listing_feature_differences": paired_diagnostics,
            "listing_source_coordinate_to_project_pin_offset_m": {
                "n": len(strict_pin_distances),
                "median": quantile(strict_pin_distances, 0.5),
                "p90": quantile(strict_pin_distances, 0.9),
                "p95": quantile(strict_pin_distances, 0.95),
                "max": max(strict_pin_distances) if strict_pin_distances else None,
                "interpretation": "descriptive location sensitivity only; source listing coordinates not changed and project pins are not treated as listing coordinates",
            },
            "project_support": {
            "unique_project_ids_with_computed_project_geo": len(needed_project_keys),
                "projects_with_multi_listing_support": sum(len(n) > 1 for n in observations_by_project.values()),
            "projects_spanning_multiple_splits": projects_spanning_multiple_splits,
            "max_observations_per_project": max((len(v) for v in observations_by_project.values()), default=0),
                "tower_or_subdivision_coordinates_available": False,
                "sensitivity_radius_invented": False,
            },
        },
        "feature_coverage": {
            "field_level_rows": len(before_after_rows),
            "geo34_field_coverage": {row["feature"]: row["effective_geo_nonmissing_rows"] for row in before_after_rows if row["model_allowlist"]},
            "external_unavailable": {field: 0 for field in EXTERNAL_UNAVAILABLE_FIELDS},
            "missing_reason_counts": dict(sorted(missing_field_reason_counts.items())),
            "effective_missing_reason_counts": dict(sorted(effective_missing_reason_counts.items())),
            "project_overlay_missing_reason_counts": dict(sorted(project_missing_reason_counts.items())),
            "valid_zero_counts_effective": dict(sorted(effective_zero_counts.items())),
            "valid_zero_counts_project_only": dict(sorted(project_zero_counts.items())),
            "valid_false_urban_rail_available_effective": effective_false_count,
            "valid_false_urban_rail_available_project_only": project_false_count,
            "valid_zero_and_false_values_retained": True,
        },
        "research_notes_use": {
            "path": "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json",
            "sha256": input_hashes["research_notes"]["sha256"],
            "interpretation": "hypothesis source only; cited literature does not guarantee lift or suitability in Vietnam",
        },
        "benchmark": {
            "run_by_task_08": False,
            "estimator_selected_by_task_08": False,
            "test_target_accessed": False,
            "canonical_fold_manifest_sha256": input_hashes["fold_manifest"]["sha256"],
        },
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    project_geo_payload = {
        "schema_version": "avm-project-geo-candidate-overlay-v1",
        "status": "candidate_project_scope_features_not_listing_valid",
        "join_key": "observation_id",
        "target_included": False,
        "feature_allowlist": [f"project_geo_{field}" for field in GEO34_FIELDS],
        "audit_only_unavailable_fields": [f"project_geo_{field}" for field in EXTERNAL_UNAVAILABLE_FIELDS],
        "coordinate_scope_policy": "project map pin is not listing_valid and never changes source latitude/longitude",
        "records": project_geo_records,
    }
    effective_payload = {
        "schema_version": "avm-effective-geo-candidate-view-v1",
        "status": "candidate_effective_geo_for_benchmark_handoff_only",
        "join_key": "observation_id",
        "target_included": False,
        "feature_allowlist": [f"effective_geo_{field}" for field in GEO34_FIELDS],
        "audit_flags_not_ids": ["effective_geo_scope", "effective_geo_fallback_used"],
        "records": effective_records,
        "policy": {
            "strict_listing_geo_precedence": True,
            "project_scope_only_after_strict_missing": True,
            "cross_city_pin_conflict_stays_missing": True,
            "unresolved_without_pinned_project_coordinate_stays_missing": True,
            "project_and_listing_status_never_conflated": True,
            "project_id_and_observation_id_are_audit_join_fields_not_features": True,
        },
    }
    registry_payload = {
        "schema_version": "avm-project-coordinate-registry-v1",
        "coordinate_scope": "project",
        "coordinate_semantics": "paramsMap map pin; not listing_valid; not polygon/parcel/tower centroid",
        "coordinate_rounding_for_geo_cache": "6 decimal places, matching geo-v4 cache key",
        "projects": list(project_registry.values()),
    }
    review_payload = {
        "schema_version": "avm-project-coordinate-review154-v1",
        "status": "candidate_review_complete_no_historical_approval_inferred",
        "review_count": len(review_rows),
        "join_key": "observation_id",
        "admin_mapping_applied": False,
        "proposal_status": admin_proposal_status,
        "temporal_admin_reference": admin_temporal.get("dataset_version"),
        "counts_by_original_status": dict(sorted(review_by_status.items())),
        "counts_by_candidate_decision": dict(sorted(review_outcomes.items())),
        "records": review_rows,
    }
    feature_dictionary["run_summary"] = {
        "geo34_fields": len(GEO34_FIELDS),
        "external_unavailable_fields": len(EXTERNAL_UNAVAILABLE_FIELDS),
        "strict_rows": 5434,
        "project_fallback_rows": 746,
        "remaining_missing_rows": 83,
        "formula_source_hash": formula_hash,
    }
    handoff_payload = {
        "schema_version": "avm-project-geo-handoff-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "ready_for_05b_06b_04c_input_review; benchmark_not_run_here",
        "handoff_paths": {
            "project_geo_overlay.json": (OUTPUT_ROOT / args.run_id / "project_geo_overlay.json").as_posix(),
            "effective_geo_candidate_view.json": (OUTPUT_ROOT / args.run_id / "effective_geo_candidate_view.json").as_posix(),
            "project_coordinate_registry.json": (OUTPUT_ROOT / args.run_id / "project_coordinate_registry.json").as_posix(),
            "coordinate_review154.json": (OUTPUT_ROOT / args.run_id / "coordinate_review154.json").as_posix(),
            "coverage_before_after.csv": (OUTPUT_ROOT / args.run_id / "coverage_before_after.csv").as_posix(),
        },
        "benchmark_variants_for_05b_06b": {
            "A_strict": {
                "input_path": "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/geo_overlay.json",
                "input_sha256": input_hashes["baseline_geo_overlay"]["sha256"],
                "meaning": "strict listing_valid GEO, current missingness preserved",
            },
            "B_strict_plus_project_fallback": {
                "input_path": (OUTPUT_ROOT / args.run_id / "effective_geo_candidate_view.json").as_posix(),
                "input_sha256_after_write": "see manifest outputs",
                "allowlist": [f"effective_geo_{field}" for field in GEO34_FIELDS],
                "flags": ["effective_geo_scope", "effective_geo_fallback_used"],
                "meaning": "strict listing GEO first; verified project-scope fallback only when strict GEO is absent; flags are separate from the GEO feature matrix and require canonical benchmark contract review",
            },
            "C_project_only_if_canonical_contract_allows": {
                "input_path": (OUTPUT_ROOT / args.run_id / "project_geo_overlay.json").as_posix(),
                "input_sha256_after_write": "see manifest outputs",
                "allowlist": [f"project_geo_{field}" for field in GEO34_FIELDS],
                "meaning": "project-coordinate features for eligible strict-linked rows and accepted project-only fallbacks; use scope/status separately; do not copy a same-name project's values absent href+pin evidence",
            },
        },
        "comparison_requirements": {
            "same_observation_ids": 6263,
            "same_folds": FOLD_MANIFEST.as_posix(),
            "same_folds_sha256": input_hashes["fold_manifest"]["sha256"],
            "same_model_config_encoding_and_flags": "canonical TASK_05/06 contract; do not tune estimator or encoding inside TASK_08",
            "train_protocol": "property_cluster_id grouped OOF; target-derived references require inner OOF/leave-cluster-out; fit transforms in fold",
            "validation_protocol": "apply train-fit transforms only",
            "test_protocol": "do not read/use test targets; existing test exposure is known",
            "retain_original_missing_group": "report the original 829 rows and the initial 675 proxy cohort separately after fallback; do not redefine cohorts to improve metrics",
            "report_metrics": ["MAPE", "MdAPE", "MAE", "p90", "p95", "p99", "max", "within20", "paired cluster CI", "support by city/project"],
            "benchmark_authority": "TASK_05b/TASK_06b using canonical estimator/config only",
        },
        "research_note": "research_notes.json is a source of hypotheses only; it does not ensure effectiveness or lift in Vietnam.",
    }

    files = {
        "project_geo_overlay.json": project_geo_payload,
        "effective_geo_candidate_view.json": effective_payload,
        "project_coordinate_registry.json": registry_payload,
        "coordinate_review154.json": review_payload,
        "feature_dictionary.json": feature_dictionary,
        "handoff.json": handoff_payload,
        "summary.json": summary,
    }
    for filename, payload in files.items():
        write_json(out_dir / filename, payload)
    with (out_dir / "coverage_before_after.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in before_after_rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(before_after_rows)

    changes_text = (
        "Added a task-isolated project-coordinate GEO candidate builder and its outputs.\n"
        "Strict baseline and original strict GEO overlay were not modified.\n"
        "Project coordinates are labeled scope=project; no source listing coordinates were changed or promoted to listing_valid.\n"
        "Candidate-only review resolved 71 address-supported project-city labels; the 21 cross-city pins and 62 rows without pinned project points remain missing.\n"
        "No model, estimator, target-derived feature, or benchmark was run.\n"
    )
    checks_text = (
        "PASS: pinned input SHA256 checks.\n"
        "PASS: project map-point and project-profile inputs use the explicitly pinned candidate build.\n"
        "PASS: 6,263 unique observation_id rows and train/validation/test split counts.\n"
        "PASS: strict GEO 5,434-row parity with the pinned geo34 overlay.\n"
        f"PASS: project cache fingerprint hits {len(point_keys - recomputed_point_keys)} and direct pinned-layer recomputes {len(recomputed_point_keys)}; same-point strict parity {overlap_comparisons} fields, {len(overlap_differences)} differences.\n"
        "PASS: valid source zeros and boolean False retained; unavailable values remain null with reason.\n"
        "PASS: no target values decoded or used; no test target EDA/tuning/benchmark.\n"
        "PASS: candidate output ID/schema/split/provenance/range/zero checks and artifact hashes.\n"
        "PASS: read-only cache hash unchanged; source lat/lon and frozen/baseline artifacts untouched.\n"
    )
    limitations_text = (
        "Project map pins are not listing/tower coordinates and may not represent large or multi-subdivision projects.\n"
        "Project map-point evidence is source-page paramsMap latitude/longitude; it is not a polygon centroid.\n"
        "The six external/audit fields remain unavailable and are excluded from the geo34 model allowlist.\n"
        "Project fallback is candidate-only; the address locality check is a source-text compatibility check, not an approved administrative remapping.\n"
        "The 21 cross-city observations remain missing; 62 unresolved observations remain missing (including 14 with a project href but no pinned profile/map point).\n"
        "Cache formula hashes are not stored per cache row; candidate-manifest fingerprint and same-coordinate strict parity support reuse, while newly introduced mismatch pins are recomputed from pinned source layers using the national GEO builder's per-city extraction window.\n"
        "No accuracy lift can be claimed until canonical TASK_05b/TASK_06b benchmark results are produced.\n"
    )
    (out_dir / "changes.txt").write_text(changes_text, encoding="utf-8")
    (out_dir / "checks.txt").write_text(checks_text, encoding="utf-8")
    (out_dir / "limitations.txt").write_text(limitations_text, encoding="utf-8")

    output_hashes = {
        path.name: sha256_file(path)
        for path in sorted(out_dir.iterdir()) if path.is_file()
    }
    handoff_payload["benchmark_variants_for_05b_06b"]["B_strict_plus_project_fallback"]["input_sha256_after_write"] = output_hashes["effective_geo_candidate_view.json"]
    handoff_payload["benchmark_variants_for_05b_06b"]["C_project_only_if_canonical_contract_allows"]["input_sha256_after_write"] = output_hashes["project_geo_overlay.json"]
    handoff_payload["handoff_paths"] = {
        "project_geo_overlay.json": {"path": (OUTPUT_ROOT / args.run_id / "project_geo_overlay.json").as_posix(), "sha256": output_hashes["project_geo_overlay.json"]},
        "effective_geo_candidate_view.json": {"path": (OUTPUT_ROOT / args.run_id / "effective_geo_candidate_view.json").as_posix(), "sha256": output_hashes["effective_geo_candidate_view.json"]},
        "project_coordinate_registry.json": {"path": (OUTPUT_ROOT / args.run_id / "project_coordinate_registry.json").as_posix(), "sha256": output_hashes["project_coordinate_registry.json"]},
        "coordinate_review154.json": {"path": (OUTPUT_ROOT / args.run_id / "coordinate_review154.json").as_posix(), "sha256": output_hashes["coordinate_review154.json"]},
        "coverage_before_after.csv": {"path": (OUTPUT_ROOT / args.run_id / "coverage_before_after.csv").as_posix(), "sha256": output_hashes["coverage_before_after.csv"]},
    }
    write_json(out_dir / "handoff.json", handoff_payload)
    output_hashes["handoff.json"] = sha256_file(out_dir / "handoff.json")

    # Re-read output contracts and hashes; no additional test suite is invoked.
    written_project = read_json(out_dir / "project_geo_overlay.json")
    written_effective = read_json(out_dir / "effective_geo_candidate_view.json")
    written_review = read_json(out_dir / "coordinate_review154.json")
    if len(unique_by_observation(written_project["records"], "written project overlay")) != 6263:
        raise ValueError("written project overlay failed ID count check")
    if len(unique_by_observation(written_effective["records"], "written effective view")) != 6263:
        raise ValueError("written effective view failed ID count check")
    if written_review.get("review_count") != 154:
        raise ValueError("written coordinate review count mismatch")
    for filename, expected in output_hashes.items():
        actual = sha256_file(out_dir / filename)
        if actual != expected:
            raise ValueError(f"output hash changed after write: {filename}")
    manifest = {
        "schema_version": "avm-project-geo-candidate-manifest-v1",
        "status": "complete_candidate_sidecar_no_benchmark",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "input_hashes": input_hashes,
        "source_hashes": {
            "task_script_sha256": sha256_file(ROOT / "scripts/project_geo_candidate.py"),
            "geo_formula_code": code_hashes,
            "geo_formula_bundle_sha256": formula_hash,
            "processed_osm_layers_and_extraction_metadata": layer_hashes,
            "read_only_geo_cache_sha256_before": cache_before,
            "read_only_geo_cache_sha256_after": cache_after,
            "project_map_points_sha256": input_hashes["project_map_points"]["sha256"],
            "project_source_records_sha256": input_hashes["project_source_records"]["sha256"],
        },
        "schema_versions": {
            "candidate_dataset": "batdongsan-national-avm-v1.14-32bad1199895",
            "project_map_points": "candidate_builds/v0434/20261005T035332Z",
            "osm_snapshot": GEO_SNAPSHOT,
            "geo_schema": GEO_SCHEMA,
            "project_geo_overlay": written_project["schema_version"],
            "effective_geo_candidate_view": written_effective["schema_version"],
            "coordinate_review": written_review["schema_version"],
        },
        "counts": {
            "core_rows": 6263,
            "strict_rows": 5434,
            "project_fallback_rows": 746,
            "remaining_missing_rows": 83,
            "coordinate_review_rows": 154,
            "unique_project_map_points_used": len(needed_project_keys),
            "geo34_fields": len(GEO34_FIELDS),
            "audit_external_unavailable_fields": len(EXTERNAL_UNAVAILABLE_FIELDS),
        },
        "outputs": {
            filename: {"path": (OUTPUT_ROOT / args.run_id / filename).as_posix(), "sha256": digest}
            for filename, digest in sorted(output_hashes.items())
        },
        "policies": {
            "target_used": False,
            "test_target_used": False,
            "strict_overlay_modified": False,
            "geo_cache_modified": False,
            "source_lat_lon_modified": False,
            "project_scope_promoted_to_listing_valid": False,
            "admin_proposed_history_marked_approved": False,
            "model_or_benchmark_run": False,
            "research_notes_guarantee_effectiveness": False,
        },
    }
    write_json(out_dir / "manifest.json", manifest)
    print(json.dumps({"output_dir": out_dir.relative_to(ROOT).as_posix(), "summary": summary["observation_counts"], "outputs": {k: v["sha256"] for k, v in manifest["outputs"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
