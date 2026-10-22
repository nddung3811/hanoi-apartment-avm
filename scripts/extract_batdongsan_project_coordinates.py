"""Extract project map points from frozen Batdongsan project HTML offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_POINT = re.compile(
    r"\bparamsMap\s*=\s*\{.{0,300}?\blatitude\s*:\s*"
    r"(?P<lat>-?\d+(?:\.\d+)?).{0,150}?\blongitude\s*:\s*"
    r"(?P<lon>-?\d+(?:\.\d+)?)",
    re.S,
)


def extract(records_path: Path, html_dir: Path) -> dict:
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    records = []
    statuses: Counter[str] = Counter()
    for project in payload["detail_records"]:
        provenance = project["provenance"]
        snapshot = html_dir / provenance["snapshot_path"]
        content = snapshot.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != provenance["snapshot_sha256"]:
            raise ValueError(f"Project HTML hash changed: {snapshot}")
        matches = {
            (float(match["lat"]), float(match["lon"]))
            for match in MAP_POINT.finditer(content.decode("utf-8", errors="replace"))
        }
        status = "missing_map_point"
        point = None
        if len(matches) > 1:
            status = "conflicting_map_points"
        elif matches:
            latitude, longitude = next(iter(matches))
            if 8.0 <= latitude <= 24.0 and 102.0 <= longitude <= 110.0:
                status = "map_point_vietnam_plausible"
                point = (latitude, longitude)
            else:
                status = "map_point_outside_vietnam"
        statuses[status] += 1
        records.append(
            {
                "source_project_id": str(project["source_project_id"]),
                "latitude": point[0] if point else None,
                "longitude": point[1] if point else None,
                "status": status,
                "snapshot_path": provenance["snapshot_path"],
                "snapshot_sha256": digest,
                "evidence_path": "paramsMap.latitude/longitude",
            }
        )
    if len(records) != len({row["source_project_id"] for row in records}):
        raise ValueError("Duplicate source_project_id in project records")
    return {
        "schema_version": "batdongsan-project-map-points-v1",
        "project_records_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
        "counts": dict(statuses),
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-records", required=True, type=Path)
    parser.add_argument("--html-dir", type=Path, default=ROOT / "data/raw/project_html")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = extract(args.project_records, args.html_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "counts": result["counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
