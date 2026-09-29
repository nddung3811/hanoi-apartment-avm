"""Central configuration for national geospatial enrichment.

The tag rules are intentionally data rather than function branches.  A future
OSM refresh can therefore change classification in one place and preserve raw
tags on every feature for later reclassification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TagRule:
    """One exact OSM tag rule."""

    key: str
    values: tuple[str, ...]
    category: str


@dataclass(frozen=True, slots=True)
class UrbanCenter:
    """Configurable urban center registry record."""

    center_id: str
    name: str
    province: str | None
    city: str | None
    latitude: float
    longitude: float
    role: str = "primary"


def _rule(key: str, values: str | tuple[str, ...], category: str) -> TagRule:
    return TagRule(key, (values,) if isinstance(values, str) else values, category)


# These are the only classification rules used by the OSM loaders.
OSM_TAG_RULES: Mapping[str, tuple[TagRule, ...]] = {
    "school": (_rule("amenity", "school", "school"),),
    "university": (_rule("amenity", "university", "university"),),
    "hospital": (_rule("amenity", ("hospital", "clinic"), "hospital"),),
    "mall": (_rule("shop", "mall", "mall"),),
    "park": (_rule("leisure", ("park", "garden", "nature_reserve"), "park"),),
    "green_land": (
        _rule(
            "landuse",
            ("forest", "meadow", "grass", "recreation_ground"),
            "green_land",
        ),
        _rule("natural", ("wood", "scrub"), "green_land"),
        _rule("leisure", ("park", "garden", "nature_reserve"), "green_land"),
    ),
    "lake": (
        _rule("natural", "water", "lake"),
        _rule("water", ("lake", "pond", "reservoir"), "lake"),
    ),
    "water": (_rule("natural", "water", "water"),),
    "river": (_rule("waterway", ("river", "stream", "canal"), "river"),),
    "coast": (_rule("natural", "coastline", "coast"),),
    "industrial": (_rule("landuse", "industrial", "industrial"),),
    "commercial": (_rule("landuse", "commercial", "commercial"),),
    "employment_poi": (
        _rule("office", "*", "employment_poi"),
        _rule("amenity", ("business_centre", "coworking_space"), "employment_poi"),
    ),
    "major_road": (
        _rule(
            "highway",
            (
                "motorway",
                "trunk",
                "primary",
                "motorway_link",
                "trunk_link",
                "primary_link",
            ),
            "major_road",
        ),
    ),
    "railway_station": (_rule("railway", ("station", "halt"), "railway_station"),),
    "urban_rail_station": (
        _rule("railway", ("station", "halt", "subway_entrance"), "urban_rail_station"),
    ),
    "airport": (_rule("aeroway", ("aerodrome", "airport"), "airport"),),
    "tourist_attraction": (
        _rule(
            "tourism",
            ("attraction", "viewpoint", "theme_park", "zoo"),
            "tourist_attraction",
        ),
    ),
    "hotel": (_rule("tourism", ("hotel", "motel", "guest_house", "hostel"), "hotel"),),
    "cultural_poi": (
        _rule("tourism", ("museum", "gallery"), "cultural_poi"),
        _rule("amenity", ("theatre", "arts_centre"), "cultural_poi"),
        _rule("historic", ("monument", "memorial", "heritage"), "cultural_poi"),
        _rule("heritage", ("1", "2", "3"), "cultural_poi"),
    ),
    "poi": (
        _rule(
            "amenity",
            ("school", "university", "hospital", "clinic", "theatre", "arts_centre"),
            "poi",
        ),
        _rule("shop", "mall", "poi"),
        _rule("leisure", ("park", "garden", "nature_reserve"), "poi"),
        _rule(
            "tourism",
            ("attraction", "viewpoint", "theme_park", "zoo", "museum", "gallery"),
            "poi",
        ),
        _rule("office", "*", "poi"),
        _rule("historic", ("monument", "memorial", "heritage"), "poi"),
    ),
}


# This is a replaceable seed registry, not a Hanoi-only constant.  Projects
# can pass their own national registry to GeoEnrichmentPipeline.
DEFAULT_CENTER_REGISTRY: tuple[UrbanCenter, ...] = (
    UrbanCenter(
        "vn-hn-core", "Hanoi urban core", "Hà Nội", "Hà Nội", 21.0285, 105.8542
    ),
    UrbanCenter(
        "vn-hcm-core",
        "Ho Chi Minh City urban core",
        "Hồ Chí Minh",
        "Hồ Chí Minh",
        10.7769,
        106.7009,
    ),
    UrbanCenter(
        "vn-dn-core", "Da Nang urban core", "Đà Nẵng", "Đà Nẵng", 16.0544, 108.2022
    ),
    UrbanCenter(
        "vn-hp-core",
        "Hai Phong urban core",
        "Hải Phòng",
        "Hải Phòng",
        20.8449,
        106.6881,
    ),
    UrbanCenter(
        "vn-ct-core", "Can Tho urban core", "Cần Thơ", "Cần Thơ", 10.0452, 105.7469
    ),
)


POI_CATEGORIES = (
    "education",
    "healthcare",
    "retail",
    "green",
    "transport",
    "tourism",
    "culture",
    "employment",
    "daily_amenity",
)

BUFFER_RADIUS_M = {
    "1km": 1_000.0,
    "2km": 2_000.0,
    "3km": 3_000.0,
}
