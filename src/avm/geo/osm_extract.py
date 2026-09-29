"""Streaming OSM PBF extraction with area/multipolygon assembly.

The extractor deliberately writes newline-delimited features instead of
materializing a national GeoDataFrame. AreaManager performs a relation first
pass and a location-aware second pass so outer rings, inner holes and
MultiPolygon geometry are assembled without hand-built topology.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .loaders import classify_osm_tags

OUTPUT_LAYERS = (
    "major_road",
    "railway_station",
    "urban_rail_operational",
    "urban_rail_planned",
    "airport",
    "school",
    "university",
    "hospital",
    "mall",
    "park",
    "green_land",
    "lake",
    "river",
    "water",
    "coast",
    "industrial",
    "commercial",
    "tourist_attraction",
    "hotel",
    "cultural_poi",
    "employment_poi",
)

AREA_LAYERS = {
    "green_land",
    "lake",
    "water",
    "industrial",
    "commercial",
}


def extract_osm_layers(
    pbf_path: Path | str,
    output_dir: Path | str,
    *,
    locations: bool = True,
) -> dict[str, Any]:
    """Stream needed objects from a local PBF into separate GeoJSONL files."""

    try:
        import osmium  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OSM extraction requires the local 'osmium' package"
        ) from exc

    pbf = Path(pbf_path)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    writers = {
        layer: _LayerWriter(target_dir / f"{layer}.geojsonl") for layer in OUTPUT_LAYERS
    }
    stats: Counter[str] = Counter()
    relation_candidates: dict[int, dict[str, Any]] = {}
    resolved_relation_ids: set[int] = set()
    invalid_relation_ids: set[int] = set()

    class Handler(osmium.SimpleHandler):  # type: ignore[misc, valid-type]
        def node(self, obj: Any) -> None:
            stats["nodes_seen"] += 1
            geometry = _point_geometry(obj)
            if geometry is not None:
                self._emit(obj, "node", geometry)

        def way(self, obj: Any) -> None:
            stats["ways_seen"] += 1
            # AreaManager emits closed ways through area(); emitting their raw
            # polygon here would duplicate the assembled representation.
            geometry = _way_geometry(obj, include_areas=False)
            if geometry is not None:
                self._emit(obj, "way", geometry)

        def relation(self, obj: Any) -> None:
            stats["relations_seen"] += 1
            tags = _tags(obj)
            layers = _relation_layers(tags)
            if layers:
                relation_id = int(obj.id)
                relation_candidates[relation_id] = {
                    "osm_id": relation_id,
                    "osm_type": "relation",
                    "candidate_layers": sorted(layers),
                    "tags": tags,
                }
                stats["relations_v1_relevant"] += 1
                for layer in layers:
                    stats[f"relation_candidate_{layer}"] += 1

        def area(self, obj: Any) -> None:
            stats["areas_assembled"] += 1
            geometry = _area_geometry(obj)
            osm_type = "way" if obj.from_way() else "relation"
            osm_id = int(obj.orig_id())
            if geometry is None:
                stats["areas_geometry_invalid"] += 1
                if osm_type == "relation":
                    invalid_relation_ids.add(osm_id)
                return
            if osm_type == "relation":
                resolved_relation_ids.add(osm_id)
            self._emit(obj, osm_type, geometry, source_id=osm_id)

        def _emit(
            self,
            obj: Any,
            osm_type: str,
            geometry: dict[str, Any],
            *,
            source_id: int | None = None,
        ) -> None:
            tags = _tags(obj)
            layers = _layers_for(tags, geometry)
            for layer, operational in layers:
                feature = _feature(
                    obj,
                    osm_type,
                    geometry,
                    tags,
                    layer,
                    operational,
                    source_id=source_id,
                )
                writers[layer].write(feature)
                stats[f"written_{layer}"] += 1

    handler = Handler()
    try:
        handler.apply_file(str(pbf), locations=locations)
    finally:
        for writer in writers.values():
            writer.close()
    for writer in writers.values():
        writer.finalize()
    stats["pbf_size_bytes"] = pbf.stat().st_size
    stats["layers_written"] = sum(
        value > 0 for key, value in stats.items() if key.startswith("written_")
    )
    unresolved = sorted(set(relation_candidates) - resolved_relation_ids)
    stats["relations_geometry_unavailable"] = len(unresolved)
    stats["relations_non_relevant"] = max(
        0, stats["relations_seen"] - stats["relations_v1_relevant"]
    )
    stats["relations_resolved"] = len(
        set(relation_candidates).intersection(resolved_relation_ids)
    )
    stats["relations_invalid_quarantine"] = len(
        set(unresolved).intersection(invalid_relation_ids)
    )
    quarantine = []
    for relation_id in unresolved:
        record = relation_candidates[relation_id] | {
            "reason": (
                "malformed_or_unassembled_geometry"
                if relation_id in invalid_relation_ids
                else "area_assembly_unavailable"
            )
        }
        quarantine.append(record)
    quarantine_path = target_dir / "relation_quarantine.json"
    quarantine_path.write_text(
        json.dumps(quarantine, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stats["relation_quarantine_path"] = str(quarantine_path)
    return dict(stats)


class _LayerWriter:
    def __init__(self, path: Path) -> None:
        self.final_path = path
        self.partial_path = path.with_suffix(path.suffix + ".partial")
        self.handle = self.partial_path.open("w", encoding="utf-8", newline="\n")
        self.count = 0

    def write(self, feature: dict[str, Any]) -> None:
        self.handle.write(
            json.dumps(feature, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self.count += 1

    def close(self) -> None:
        self.handle.close()

    def finalize(self) -> None:
        self.partial_path.replace(self.final_path)


def _feature(
    obj: Any,
    osm_type: str,
    geometry: dict[str, Any],
    tags: dict[str, str],
    layer: str,
    operational: bool | None,
    *,
    source_id: int | None = None,
) -> dict[str, Any]:
    name = tags.get("name") or tags.get("name:vi") or tags.get("official_name")
    subcategory = next(
        (
            f"{key}={tags[key]}"
            for key in (
                "amenity",
                "shop",
                "leisure",
                "landuse",
                "natural",
                "waterway",
                "tourism",
                "historic",
                "highway",
                "railway",
                "aeroway",
                "office",
            )
            if tags.get(key)
        ),
        None,
    )
    return {
        "type": "Feature",
        "id": f"{osm_type}/{source_id if source_id is not None else obj.id}",
        "properties": {
            "osm_id": int(source_id if source_id is not None else obj.id),
            "osm_type": osm_type,
            "layer": layer,
            "category": layer,
            "subcategory": subcategory,
            "name": name,
            "operational": operational,
            "tags": tags,
        },
        "geometry": geometry,
    }


def _layers_for(
    tags: dict[str, str], geometry: dict[str, Any]
) -> list[tuple[str, bool | None]]:
    categories = classify_osm_tags(tags)
    geometry_type = geometry["type"]
    is_area = geometry_type in {"Polygon", "MultiPolygon"}
    layers: set[str] = set()
    for category in categories:
        if category in AREA_LAYERS and not is_area:
            continue
        if category == "major_road" and geometry_type not in {
            "LineString",
            "MultiLineString",
        }:
            continue
        if category == "river" and geometry_type not in {
            "LineString",
            "MultiLineString",
        }:
            continue
        if category == "coast" and geometry_type not in {
            "LineString",
            "MultiLineString",
        }:
            continue
        if category == "poi":
            continue
        if category == "urban_rail_station":
            continue
        layers.add(category)
    urban_layer = _urban_rail_layer(tags)
    if urban_layer:
        layers.add(urban_layer)
    operational = _operational(tags)
    return [
        (layer, operational if layer.startswith("urban_rail_") else None)
        for layer in sorted(layers)
    ]


def _urban_rail_layer(tags: dict[str, str]) -> str | None:
    railway = tags.get("railway", "")
    station = tags.get("station", "")
    public_transport = tags.get("public_transport", "")
    is_urban = (
        railway in {"subway", "light_rail", "tram"}
        or station
        in {
            "subway",
            "light_rail",
            "tram",
            "monorail",
        }
        or (
            public_transport == "station"
            and station in {"subway", "light_rail", "tram"}
        )
    )
    if not is_urban:
        return None
    if _operational(tags) is False:
        return "urban_rail_planned"
    if _operational(tags) is True:
        return "urban_rail_operational"
    return None


def _operational(tags: dict[str, str]) -> bool | None:
    planned_values = {"construction", "proposed", "planned", "abandoned", "disused"}
    status_values = {
        str(tags.get(key, "")).lower()
        for key in ("railway", "construction", "proposed", "status", "state")
    }
    if (
        tags.get("construction")
        or tags.get("proposed")
        or status_values & planned_values
    ):
        return False
    if tags.get("railway") in {"subway", "light_rail", "tram"} or tags.get(
        "station"
    ) in {
        "subway",
        "light_rail",
        "tram",
        "monorail",
    }:
        return True
    return None


def _point_geometry(obj: Any) -> dict[str, Any] | None:
    try:
        if not obj.location.valid():
            return None
        return {"type": "Point", "coordinates": [obj.location.lon, obj.location.lat]}
    except (AttributeError, RuntimeError):
        return None


def _way_geometry(obj: Any, *, include_areas: bool = True) -> dict[str, Any] | None:
    coordinates = []
    for node in obj.nodes:
        try:
            if not node.location.valid():
                return None
            coordinates.append([node.lon, node.lat])
        except (AttributeError, RuntimeError):
            return None
    if len(coordinates) < 2:
        return None
    tags = {str(key): str(value) for key, value in obj.tags}
    if include_areas and _is_area(tags, coordinates):
        if coordinates[0] != coordinates[-1]:
            coordinates.append(coordinates[0])
        return {"type": "Polygon", "coordinates": [coordinates]}
    if not include_areas and _is_area(tags, coordinates):
        return None
    return {"type": "LineString", "coordinates": coordinates}


def _area_geometry(obj: Any) -> dict[str, Any] | None:
    try:
        from osmium.geom import GeoJSONFactory  # type: ignore[import-not-found]

        geometry = json.loads(GeoJSONFactory().create_multipolygon(obj))
        return geometry if geometry.get("type") in {"Polygon", "MultiPolygon"} else None
    except (AttributeError, RuntimeError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _tags(obj: Any) -> dict[str, str]:
    return {str(key): str(value) for key, value in obj.tags}


def _relation_layers(tags: dict[str, str]) -> set[str]:
    relation_type = tags.get("type", "")
    if relation_type not in {"multipolygon", "boundary"}:
        return set()
    return {
        layer
        for layer, _ in _layers_for(tags, {"type": "Polygon"})
        if layer in OUTPUT_LAYERS
    }


def _is_area(tags: dict[str, str], coordinates: list[list[float]]) -> bool:
    if tags.get("area") == "no" or tags.get("highway"):
        return False
    area_keys = {
        "landuse",
        "natural",
        "leisure",
        "aeroway",
        "building",
        "shop",
        "amenity",
        "tourism",
        "historic",
    }
    return coordinates[0] == coordinates[-1] and bool(area_keys.intersection(tags))
