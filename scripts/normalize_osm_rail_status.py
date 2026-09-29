"""Correct rail status layers using explicit construction/proposed tags."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/external/osm/processed"
OPERATIONAL = PROCESSED / "urban_rail_operational.geojsonl"
PLANNED = PROCESSED / "urban_rail_planned.geojsonl"


def main() -> None:
    operational: list[dict] = []
    planned: list[dict] = []
    counts = Counter()
    if PLANNED.exists():
        with PLANNED.open(encoding="utf-8") as handle:
            planned.extend(json.loads(line) for line in handle if line.strip())
    with OPERATIONAL.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            tags = item.get("properties", {}).get("tags", {})
            status_values = {
                str(tags.get(key, "")).lower()
                for key in ("railway", "construction", "proposed", "status", "state")
            }
            if (
                tags.get("construction")
                or tags.get("proposed")
                or status_values
                & {"construction", "proposed", "planned", "abandoned", "disused"}
            ):
                item["properties"]["category"] = "urban_rail_planned"
                item["properties"]["layer"] = "urban_rail_planned"
                item["properties"]["operational"] = False
                planned.append(item)
                counts["planned"] += 1
            else:
                item["properties"]["category"] = "urban_rail_operational"
                item["properties"]["layer"] = "urban_rail_operational"
                item["properties"]["operational"] = True
                operational.append(item)
                counts["operational"] += 1
    _write_lines(OPERATIONAL, operational)
    planned_by_id = {item["id"]: item for item in planned}
    _write_lines(PLANNED, list(planned_by_id.values()))
    metadata_path = PROCESSED / "extraction_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["stats"]["written_urban_rail_operational"] = counts["operational"]
    metadata["stats"]["written_urban_rail_planned"] = len(planned_by_id)
    metadata["rail_status_normalized"] = {
        "method": "explicit construction/proposed/status/state values",
        "counts": {
            "operational": len(operational),
            "planned": len(planned_by_id),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(dict(counts), sort_keys=True))


def _write_lines(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".normalized")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    temporary.replace(path)


if __name__ == "__main__":
    main()
