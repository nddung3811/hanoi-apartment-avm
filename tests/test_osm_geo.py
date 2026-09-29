# ruff: noqa: E501

from pathlib import Path

from avm.geo.loaders import classify_osm_tags, load_geojsonl
from avm.geo.osm_extract import extract_osm_layers

TINY_OSM = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="geo-test">
  <node id="1" lat="21.0000" lon="105.0000"><tag k="amenity" v="school"/><tag k="name" v="Test School"/></node>
  <node id="2" lat="21.0010" lon="105.0000"><tag k="amenity" v="hospital"/></node>
  <node id="3" lat="21.0020" lon="105.0000"><tag k="railway" v="station"/><tag k="station" v="subway"/></node>
  <node id="4" lat="21.0030" lon="105.0000"><tag k="railway" v="subway"/><tag k="construction" v="subway"/></node>
  <node id="5" lat="21.0040" lon="105.0000"><tag k="office" v="company"/></node>
  <node id="6" lat="21.0050" lon="105.0000"/>
  <node id="7" lat="21.0060" lon="105.0000"/>
  <node id="8" lat="21.0060" lon="105.0010"/>
  <node id="9" lat="21.0050" lon="105.0010"/>
  <way id="10"><nd ref="6"/><nd ref="7"/><tag k="highway" v="primary"/></way>
  <way id="11"><nd ref="6"/><nd ref="7"/><nd ref="8"/><nd ref="9"/><nd ref="6"/><tag k="leisure" v="park"/><tag k="name" v="Test Park"/></way>
  <way id="12"><nd ref="6"/><nd ref="7"/><nd ref="8"/><nd ref="9"/><nd ref="6"/><tag k="natural" v="water"/><tag k="water" v="lake"/></way>
</osm>
"""

MULTIPOLYGON_OSM = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="geo-test">
  <node id="101" lat="21.0000" lon="105.0000"/>
  <node id="102" lat="21.0000" lon="105.0100"/>
  <node id="103" lat="21.0100" lon="105.0100"/>
  <node id="104" lat="21.0100" lon="105.0000"/>
  <node id="105" lat="21.0020" lon="105.0020"/>
  <node id="106" lat="21.0020" lon="105.0040"/>
  <node id="107" lat="21.0040" lon="105.0040"/>
  <node id="108" lat="21.0040" lon="105.0020"/>
  <way id="501">
    <nd ref="101"/><nd ref="102"/><nd ref="103"/><nd ref="104"/><nd ref="101"/>
  </way>
  <way id="502">
    <nd ref="105"/><nd ref="106"/><nd ref="107"/><nd ref="108"/><nd ref="105"/>
  </way>
  <relation id="900" type="multipolygon">
    <member type="way" ref="501" role="outer"/>
    <member type="way" ref="502" role="inner"/>
    <tag k="type" v="multipolygon"/><tag k="natural" v="water"/>
    <tag k="water" v="lake"/><tag k="name" v="Lake With Hole"/>
  </relation>
  <relation id="901" type="multipolygon">
    <member type="way" ref="999" role="outer"/>
    <tag k="type" v="multipolygon"/><tag k="natural" v="water"/>
    <tag k="water" v="lake"/><tag k="name" v="Broken Lake"/>
  </relation>
</osm>
"""


def test_osm_tag_mapping_keeps_high_level_and_wildcard_categories() -> None:
    categories = classify_osm_tags(
        {"amenity": "school", "office": "company", "highway": "primary"}
    )
    assert {"school", "employment_poi", "major_road", "poi"} <= categories


def test_streaming_pbf_style_extraction_and_bbox_loader(tmp_path: Path) -> None:
    source = tmp_path / "tiny.osm"
    source.write_text(TINY_OSM, encoding="utf-8")
    output = tmp_path / "processed"
    stats = extract_osm_layers(source, output)

    assert stats["nodes_seen"] == 9
    assert stats["written_school"] == 1
    assert stats["written_major_road"] == 1
    assert stats["written_urban_rail_operational"] == 1
    assert stats["written_urban_rail_planned"] == 1
    assert stats["written_park"] == 1
    assert stats["written_water"] == 1

    school_path = output / "school.geojsonl"
    assert len(load_geojsonl(school_path, bbox=(20.9, 21.1, 104.9, 105.1))) == 1
    assert load_geojsonl(school_path, bbox=(10.0, 11.0, 106.0, 107.0)) == []

    operational = load_geojsonl(output / "urban_rail_operational.geojsonl")
    planned = load_geojsonl(output / "urban_rail_planned.geojsonl")
    assert [feature.name for feature in operational] == [None]
    assert planned[0].operational is False


def test_area_assembly_preserves_multipolygon_hole_and_quarantines_invalid(
    tmp_path: Path,
) -> None:
    source = tmp_path / "multipolygon.osm"
    source.write_text(MULTIPOLYGON_OSM, encoding="utf-8")
    output = tmp_path / "processed"
    stats = extract_osm_layers(source, output)

    assert stats["relations_seen"] == 2
    assert stats["relations_v1_relevant"] == 2
    assert stats["relations_resolved"] == 1
    assert stats["relations_geometry_unavailable"] == 1
    assert stats["relations_invalid_quarantine"] == 0

    water = load_geojsonl(output / "water.geojsonl")
    relation_water = [feature for feature in water if feature.feature_id == "relation/900"]
    assert len(relation_water) == 1
    assert relation_water[0].geometry_type in {"Polygon", "MultiPolygon"}
    assert relation_water[0].coordinates
    if relation_water[0].geometry_type == "Polygon":
        assert len(relation_water[0].coordinates) == 2
    else:
        assert len(relation_water[0].coordinates[0]) == 2
    assert relation_water[0].tags["natural"] == "water"

    quarantine = (output / "relation_quarantine.json").read_text(encoding="utf-8")
    assert '"osm_id": 901' in quarantine
