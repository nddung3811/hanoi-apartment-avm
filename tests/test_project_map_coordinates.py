"""Project map points remain tied to verified saved HTML."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).parents[1] / "scripts/extract_batdongsan_project_coordinates.py"
)
SPEC = importlib.util.spec_from_file_location("project_map_coordinates", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

GEO_PATH = Path(__file__).parents[1] / "scripts/enrich_batdongsan_national_geo.py"
GEO_SPEC = importlib.util.spec_from_file_location("national_geo", GEO_PATH)
assert GEO_SPEC and GEO_SPEC.loader
GEO_MODULE = importlib.util.module_from_spec(GEO_SPEC)
GEO_SPEC.loader.exec_module(GEO_MODULE)


def test_geo_accepts_only_valid_listing_or_project_map_proxy() -> None:
    assert GEO_MODULE._geo_eligible(
        {"geo_point_id": "21.000000,105.800000", "coordinate_quality": "valid"}
    )
    assert GEO_MODULE._geo_eligible(
        {
            "geo_point_id": "21.000000,105.800000",
            "coordinate_quality": "city_mismatch",
            "coordinate_resolution_status": "project_map_proxy",
        }
    )
    assert not GEO_MODULE._geo_eligible(
        {"geo_point_id": "21.000000,105.800000", "coordinate_quality": "city_mismatch"}
    )


def test_extracts_saved_map_point_and_checks_html_hash(tmp_path: Path) -> None:
    html_dir = tmp_path / "html"
    html_dir.mkdir()
    html = html_dir / "pj77.html"
    html.write_text(
        '<script>var paramsMap = {mapId:"project-map", latitude: 21.0, '
        'longitude: 105.8, title:"Demo"};</script>',
        encoding="utf-8",
    )
    records = tmp_path / "projects.json"
    records.write_text(
        json.dumps(
            {
                "detail_records": [
                    {
                        "source_project_id": "77",
                        "provenance": {
                            "snapshot_path": html.name,
                            "snapshot_sha256": hashlib.sha256(
                                html.read_bytes()
                            ).hexdigest(),
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = MODULE.extract(records, html_dir)
    assert result["counts"] == {"map_point_vietnam_plausible": 1}
    assert result["records"][0]["latitude"] == 21.0
    html.write_text(html.read_text(encoding="utf-8") + "changed", encoding="utf-8")
    with pytest.raises(ValueError, match="HTML hash changed"):
        MODULE.extract(records, html_dir)
