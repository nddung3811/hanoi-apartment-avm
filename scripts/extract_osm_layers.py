"""Extract Geo V1 layers with pyosmium area/multipolygon assembly."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from avm.geo.osm_extract import extract_osm_layers

ROOT = Path(__file__).resolve().parents[1]
PBF = ROOT / "data/external/osm/vietnam-260916.osm.pbf"
OUTPUT = ROOT / "data/external/osm/processed"


def main() -> None:
    if not PBF.exists():
        raise SystemExit(f"Missing local PBF: {PBF}")
    stats = extract_osm_layers(PBF, OUTPUT, locations=True)
    metadata = {
        "schema_version": "osm-v2-area-assembly-metadata",
        "area_assembly": "pyosmium.AreaManager with outer/inner rings",
        "source_file": str(PBF),
        "processed_dir": str(OUTPUT),
        "extracted_at_utc": datetime.now(UTC).isoformat(),
        "locations_enabled": True,
        "stats": stats,
    }
    (OUTPUT / "extraction_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
