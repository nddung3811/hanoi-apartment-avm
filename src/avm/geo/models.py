"""Typed records for external geospatial layers and project metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class GeoFeature:
    """One de-duplicated external feature, retaining raw source tags."""

    feature_id: str
    layer: str
    category: str
    name: str | None
    latitude: float | None
    longitude: float | None
    geometry_type: str = "Point"
    coordinates: Any = None
    tags: Mapping[str, Any] = field(default_factory=dict)
    operational: bool | None = None
    source: str | None = None


@dataclass(frozen=True, slots=True)
class ProjectMetadata:
    """Future national project registry schema, independent of a crawler."""

    project_id: str | None = None
    project_name_normalized: str | None = None
    developer_id: str | None = None
    developer_foreign_flag: bool | None = None
    latitude: float | None = None
    longitude: float | None = None
    province: str | None = None
    city: str | None = None
    district: str | None = None
    handover_date: date | None = None
    handover_year: int | None = None
    number_towers: int | None = None
    number_units: int | None = None
    project_land_area_m2: float | None = None
    mixed_use_flag: bool | None = None
    pool_flag: bool | None = None

    def derived_for_listing(
        self, listing_date: date | datetime | str | None
    ) -> dict[str, Any]:
        """Derive historical age without consulting the current calendar year."""

        parsed_listing = _parse_date(listing_date)
        handover = self.handover_date
        if handover is None and self.handover_year is not None:
            handover = date(self.handover_year, 1, 1)
        age_days = (
            (parsed_listing - handover).days if parsed_listing and handover else None
        )
        return {
            "project_age_at_listing": age_days,
            "project_age_at_listing_days": age_days,
            "project_handover_date": handover.isoformat() if handover else None,
        }


@dataclass(slots=True)
class RasterLayer:
    """Optional raster adapter; no raster package is required for the core."""

    name: str
    path: Path
    available: bool
    reason: str | None = None
    _dataset: Any = None

    def mean_within(
        self, latitude: float, longitude: float, radius_m: float
    ) -> float | None:
        if not self.available or self._dataset is None:
            return None
        return self._dataset.mean_within(latitude, longitude, radius_m)


@dataclass(slots=True)
class GeoDataCatalog:
    """Offline layers plus the indexes built once for a batch run."""

    layers: dict[str, list[GeoFeature]] = field(default_factory=dict)
    rasters: dict[str, RasterLayer] = field(default_factory=dict)
    unavailable_sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    indexes: dict[str, Any] = field(default_factory=dict, repr=False)

    def add_features(self, layer: str, features: list[GeoFeature]) -> None:
        self.layers.setdefault(layer, []).extend(features)
        self.indexes.pop(layer, None)

    def register_unavailable(
        self,
        name: str,
        *,
        source: str,
        purpose: str,
        expected_file: str,
        approximate_size: str,
        required: bool,
    ) -> None:
        self.unavailable_sources[name] = {
            "source": source,
            "purpose": purpose,
            "expected_file": expected_file,
            "approximate_size": approximate_size,
            "required": required,
            "available_locally": False,
        }

    def all_features(self, layer: str) -> list[GeoFeature]:
        return self.layers.get(layer, [])

    def source_coverage(self) -> dict[str, dict[str, Any]]:
        result = {}
        for name, features in sorted(self.layers.items()):
            result[name] = {
                "available": bool(features),
                "feature_count": len(features),
                "source_files": sorted({f.source for f in features if f.source}),
            }
        for name, detail in sorted(self.unavailable_sources.items()):
            result.setdefault(name, detail | {"feature_count": 0})
        for name, raster in sorted(self.rasters.items()):
            result[name] = {
                "available": raster.available,
                "path": str(raster.path),
                "reason": raster.reason,
            }
        return result


def _parse_date(value: date | datetime | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None
