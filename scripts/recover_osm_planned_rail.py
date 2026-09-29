"""Recover planned urban-rail objects from the local PBF only."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from avm.geo.osm_extract import (
    _feature,
    _point_geometry,
    _urban_rail_layer,
    _way_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
PBF = ROOT / "data/external/osm/vietnam-260916.osm.pbf"
OUTPUT = ROOT / "data/external/osm/processed/urban_rail_planned.geojsonl"


def main() -> None:
    try:
        import osmium  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("Local osmium package is required") from exc

    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".recovered")
    counts = Counter()
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:

        class Handler(osmium.SimpleHandler):  # type: ignore[misc, valid-type]
            def node(self, obj: object) -> None:
                geometry = _point_geometry(obj)
                self._write(obj, "node", geometry)

            def way(self, obj: object) -> None:
                geometry = _way_geometry(obj)
                self._write(obj, "way", geometry)

            def _write(self, obj: object, osm_type: str, geometry: dict | None) -> None:
                if geometry is None:
                    return
                tags = {str(key): str(value) for key, value in obj.tags}  # type: ignore[attr-defined]
                if _urban_rail_layer(tags) != "urban_rail_planned":
                    return
                item = _feature(
                    obj,
                    osm_type,
                    geometry,
                    tags,
                    "urban_rail_planned",
                    False,
                )
                handle.write(
                    json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                counts[osm_type] += 1

        handler = Handler()
        rail_filter = osmium.filter.KeyFilter(
            "railway", "construction", "proposed", "status", "state", "station"
        )
        handler.apply_file(str(PBF), locations=True, filters=[rail_filter])
    temporary.replace(OUTPUT)
    print(json.dumps(dict(counts), sort_keys=True))


if __name__ == "__main__":
    main()
