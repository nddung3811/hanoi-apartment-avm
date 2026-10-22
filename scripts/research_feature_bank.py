# ruff: noqa: E501

"""Feature-bank definitions and leakage-safe static feature materialization.

This module is intentionally separate from the official AVM pipeline.  It only
builds candidate, target-free feature rows and a literature-backed catalog for
TASK_06.  Target-derived reference features are created by the experiment
driver, inside the fit scope and with inner OOF.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

GEO_BASELINE_15 = [
    "distance_primary_center_m",
    "distance_major_road_m",
    "distance_airport_m",
    "distance_coast_m",
    "distance_lake_m",
    "distance_river_m",
    "poi_density_1km",
    "poi_diversity_1km",
    "road_density_1km",
    "parks_1km",
    "schools_1km",
    "hospitals_2km",
    "malls_3km",
    "urban_rail_stations_2km",
    "cultural_pois_3km",
]

GEO_ADDITIONAL_19 = [
    "commercial_land_share_3km",
    "distance_cultural_poi_m",
    "distance_hospital_m",
    "distance_industrial_zone_m",
    "distance_mall_m",
    "distance_operational_urban_rail_m",
    "distance_park_m",
    "distance_railway_station_m",
    "distance_school_m",
    "distance_tourist_attraction_m",
    "distance_university_m",
    "employment_poi_density_3km",
    "green_share_1km",
    "hotels_3km",
    "industrial_land_share_3km",
    "tourist_attractions_3km",
    "universities_3km",
    "urban_rail_available",
    "water_share_1km",
]

STRUCTURAL = ["area_m2_log1p", "bedrooms", "bathrooms", "city", "district"]
ADMIN_CANDIDATE = [
    "legacy_district_key",
    "current_province_code",
    "current_ward_code",
    "mapping_status",
    "mapping_confidence",
    "admin_candidate_count_log1p",
    "admin_ambiguity_flag",
    "admin_conflict_flag",
    "admin_missing_flag",
]
REFERENCE_FEATURES = [
    "reference_ppsqm_log",
    "reference_support_clusters_log1p",
    "reference_fallback_level",
    "reference_dispersion_iqr_log",
    "area_times_reference_price_log",
]

TRANSFORM_FEATURES = [
    "area_per_bedroom",
    "bathrooms_per_bedroom",
    "green_x_road_density",
    "green_x_industrial_share",
    "city_x_accessibility_band",
    "amenity_x_area_log1p",
]
CONTEXT_FEATURES = [
    "spatial_cell_02deg",
    "accepted_coordinate_flag",
    "city_x_spatial_cell_02deg",
]

PAPER_URLS = {
    "R1": "https://proceedings.neurips.cc/paper_files/paper/2021/hash/5fe8fdc79ce292c39c5f209d734b7206-Abstract.html",
    "R2": "https://arxiv.org/abs/1105.0828",
    "R3": "https://arxiv.org/abs/2311.11812",
    "R4": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0318701",
    "D1": "https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html",
    "D2": "https://scikit-learn.org/stable/modules/impute.html",
}


def _source(
    source: str,
    scope: str,
    point_in_time: str,
    leakage_risk: str,
    citations: Iterable[str],
    hypothesis: str,
) -> dict[str, Any]:
    return {
        "source": source,
        "scope": scope,
        "coverage": {
            "definition": "non-null candidate value after source/status gate",
            "computed_in_run": True,
        },
        "point_in_time": point_in_time,
        "leakage_risk": leakage_risk,
        "citation": [{"id": ref, "url": PAPER_URLS.get(ref)} for ref in citations],
        "hypothesis": hypothesis,
    }


def build_feature_catalog() -> dict[str, Any]:
    """Return the catalog before run-specific coverage is attached."""

    features: list[dict[str, Any]] = []

    for name, unit, citations, hypothesis in [
        (
            "area_m2_log1p",
            "log1p(m²)",
            ("R4",),
            "Area has a nonlinear relation with asking price.",
        ),
        (
            "bedrooms",
            "count",
            ("R4",),
            "Room count captures structural/product segmentation.",
        ),
        ("bathrooms", "count", ("R4",), "Bathrooms may carry nonlinear amenity value."),
        ("city", "categorical string", ("R4",), "Market level differs across cities."),
        (
            "district",
            "legacy/source categorical string",
            ("R4",),
            "Micro-location remains useful within city.",
        ),
    ]:
        features.append(
            {
                "name": name,
                "block": "baseline",
                "dtype": "numeric"
                if name.endswith(("log1p", "bedrooms", "bathrooms"))
                else "categorical",
                "unit": unit,
                **_source(
                    "core modeling_view",
                    "core B; source labels preserved",
                    "snapshot source only; no temporal feature use",
                    "low: no target-derived value",
                    citations,
                    hypothesis,
                ),
            }
        )

    for name in GEO_BASELINE_15 + GEO_ADDITIONAL_19:
        is_distance = name.startswith("distance_")
        unit = (
            "metres"
            if is_distance
            else (
                "count/density/share/index"
                if not name.endswith("available")
                else "binary"
            )
        )
        block = "geo_baseline15" if name in GEO_BASELINE_15 else "geo_additional19"
        features.append(
            {
                "name": name,
                "block": block,
                "dtype": "numeric",
                "unit": unit,
                **_source(
                    "geo34_feature_overlay; OSM snapshot vietnam-260916",
                    "listing_valid coordinate only; proxy/project coordinates are UNKNOWN",
                    "current OSM snapshot; not historical opening proof",
                    "medium: coordinate acceptance and current-map availability",
                    ("R3", "R4"),
                    "Several service/accessibility scales may complement structural features; foreign results are a hypothesis only."
                    if block == "geo_baseline15"
                    else "Additional service/land-use fields may add signal beyond the legacy 15-field GEO block.",
                ),
            }
        )

    admin_hypothesis = "Candidate administrative recoding may reduce category fragmentation, while preserving source legacy labels."
    for name in ADMIN_CANDIDATE:
        features.append(
            {
                "name": name,
                "block": "admin_candidate",
                "dtype": "categorical"
                if name
                in {
                    "legacy_district_key",
                    "current_province_code",
                    "current_ward_code",
                    "mapping_status",
                    "mapping_confidence",
                }
                else "numeric",
                "unit": "categorical string"
                if name
                in {
                    "legacy_district_key",
                    "current_province_code",
                    "current_ward_code",
                    "mapping_status",
                    "mapping_confidence",
                }
                else "flag/count",
                **_source(
                    "administrative_feature_overlay",
                    "candidate-only resolved rows with evidence; approval remains proposed",
                    "current administrative reference epoch; not a historical observation claim",
                    "medium-high: proposed/split/conflict status must remain visible",
                    ("A1",),
                    admin_hypothesis,
                ),
            }
        )

    for name, unit, hypothesis in [
        (
            "area_per_bedroom",
            "m²/bedroom",
            "Area intensity may distinguish studio/bedroom products; guard bedroom=0/missing.",
        ),
        (
            "bathrooms_per_bedroom",
            "bathrooms/bedroom",
            "Bathroom intensity may represent product quality; guard bedroom=0/missing.",
        ),
        (
            "green_x_road_density",
            "share × density",
            "Green/road context may be conditional rather than monotonic.",
        ),
        (
            "green_x_industrial_share",
            "share × share",
            "Green and industrial context may interact.",
        ),
        (
            "city_x_accessibility_band",
            "categorical interaction",
            "Accessibility effect may differ by city.",
        ),
        (
            "amenity_x_area_log1p",
            "count/density × log1p(m²)",
            "Amenity relevance may vary with unit scale.",
        ),
    ]:
        features.append(
            {
                "name": name,
                "block": "transforms_interactions",
                "dtype": "categorical" if name.endswith("band") else "numeric",
                "unit": unit,
                **_source(
                    "candidate-derived transform from accepted core/GEO fields",
                    "fit on row-level static values; no target",
                    "same as source feature; no extra temporal claim",
                    "medium: guard zero denominators and avoid unsupported monotonicity",
                    ("R3", "R4"),
                    hypothesis,
                ),
            }
        )

    for name, dtype, unit, hypothesis in [
        (
            "spatial_cell_02deg",
            "categorical",
            "coarse coordinate cell",
            "A coarse accepted-coordinate cell may capture context without using project proxies.",
        ),
        (
            "accepted_coordinate_flag",
            "numeric",
            "binary",
            "Missing coordinate scope may be a collection-process signal; it is not imputed truth.",
        ),
        (
            "city_x_spatial_cell_02deg",
            "categorical",
            "categorical interaction",
            "Spatial context should be interpreted within city.",
        ),
    ]:
        features.append(
            {
                "name": name,
                "block": "multiscale_context",
                "dtype": dtype,
                "unit": unit,
                **_source(
                    "accepted listing coordinates in candidate/GEO overlay",
                    "listing_valid only; UNKNOWN otherwise",
                    "current coordinate snapshot",
                    "medium: coarse cell is descriptive and requires spatial stress validation",
                    ("R3",),
                    hypothesis,
                ),
            }
        )

    for name, unit, hypothesis in [
        (
            "reference_ppsqm_log",
            "log(VND/m²)",
            "A comparable asking-price reference may reduce local level error if support is sufficient.",
        ),
        (
            "reference_support_clusters_log1p",
            "log1p(unique clusters)",
            "Support should distinguish robust from weak reference groups.",
        ),
        (
            "reference_fallback_level",
            "ordinal hierarchy level",
            "Project-to-city fallback makes coverage explicit rather than filling with a global value silently.",
        ),
        (
            "reference_dispersion_iqr_log",
            "log1p(IQR VND/m²)",
            "Dispersion can signal uncertainty in comparable references.",
        ),
        (
            "area_times_reference_price_log",
            "log(VND)",
            "Area times reference unit price is a structured local-level candidate.",
        ),
    ]:
        features.append(
            {
                "name": name,
                "block": "references",
                "dtype": "numeric",
                "unit": unit,
                **_source(
                    "inner-OOF target-derived reference builder",
                    "fit rows only; query cluster and same-listing revisions excluded",
                    "snapshot availability only; no claim that reference precedes listing",
                    "high: strict inner OOF/validation train-only required",
                    ("R4",),
                    hypothesis,
                ),
            }
        )

    for name, unit, hypothesis in [
        (
            "view/corner/parking/renovation/product_type",
            "structured semantics",
            "Listing semantics may explain residual product differences.",
        ),
        (
            "age_at_listing/floor_relative",
            "years/relative floor",
            "Accepted metadata could explain lifecycle/floor position.",
        ),
    ]:
        features.append(
            {
                "name": name,
                "block": "semantics_deferred",
                "dtype": "mixed",
                "unit": unit,
                "status": "DEFERRED_BLOCKED",
                **_source(
                    "semantics03 handoff",
                    "not benchmarked until 03b field-level audit",
                    "not established",
                    "high: claim scope and field audit gate not passed",
                    ("R4",),
                    hypothesis,
                ),
            }
        )

    formula_by_name = {
        "area_m2_log1p": "log1p(max(area_m2, 0))",
        "admin_candidate_count_log1p": "log1p(max(candidate_count, 0))",
        "area_per_bedroom": "log_area_m2 / bedrooms when bedrooms > 0 else missing",
        "bathrooms_per_bedroom": "bathrooms / bedrooms when bedrooms > 0 else missing",
        "green_x_road_density": "green_share_1km * road_density_1km",
        "green_x_industrial_share": "green_share_1km * industrial_land_share_3km",
        "city_x_accessibility_band": "city + bucket(distance_primary_center_m)",
        "amenity_x_area_log1p": "poi_density_1km * log_area_m2",
        "spatial_cell_02deg": "floor(latitude / 0.02) + ':' + floor(longitude / 0.02)",
        "accepted_coordinate_flag": "1 if coordinate_resolution_status == listing_valid else 0",
        "city_x_spatial_cell_02deg": "city + ':' + spatial_cell_02deg",
        "reference_ppsqm_log": "log(median asking_price_vnd / area_m2 from fit reference rows)",
        "reference_support_clusters_log1p": "log1p(unique property clusters in selected reference group)",
        "reference_fallback_level": "0 project, 1 legacy district, 2 city, 3 global",
        "reference_dispersion_iqr_log": "log1p(IQR asking_price_vnd / area_m2 in selected group)",
        "area_times_reference_price_log": "log(area_m2 * reference_ppsqm)",
    }
    for spec in features:
        spec.setdefault(
            "formula", formula_by_name.get(spec["name"], "identity/source value")
        )

    return {
        "schema_version": "luna-task06-feature-catalog-v1",
        "research_notes_role": "hypothesis source only; no foreign-study result is a Vietnam effectiveness guarantee",
        "features": features,
        "bundles": {
            "B0": {
                "status": "benchmark",
                "description": "baseline structural fields + GEO baseline15",
                "blocks": ["baseline", "geo_baseline15"],
            },
            "B1": {
                "status": "benchmark",
                "description": "B0 + candidate administrative fields; raw legacy retained",
                "blocks": ["baseline", "geo_baseline15", "admin_candidate"],
            },
            "B2": {
                "status": "benchmark",
                "description": "B1 + GEO additional19 = 34 GEO fields total",
                "blocks": [
                    "baseline",
                    "geo_baseline15",
                    "admin_candidate",
                    "geo_additional19",
                ],
            },
            "B3": {
                "status": "DEFERRED_BLOCKED",
                "description": "unit/listing semantics; excluded by semantics03 gate",
                "blocks": ["semantics_deferred"],
            },
            "B4": {
                "status": "benchmark",
                "description": "B2 + guarded transforms/interactions",
                "blocks": [
                    "baseline",
                    "geo_baseline15",
                    "admin_candidate",
                    "geo_additional19",
                    "transforms_interactions",
                ],
            },
            "B5": {
                "status": "benchmark",
                "description": "B4 + accepted-coordinate coarse context",
                "blocks": [
                    "baseline",
                    "geo_baseline15",
                    "admin_candidate",
                    "geo_additional19",
                    "transforms_interactions",
                    "multiscale_context",
                ],
            },
            "B6": {
                "status": "benchmark",
                "description": "B5 + inner-OOF comparable references",
                "blocks": [
                    "baseline",
                    "geo_baseline15",
                    "admin_candidate",
                    "geo_additional19",
                    "transforms_interactions",
                    "multiscale_context",
                    "references",
                ],
            },
        },
    }


def attach_coverage(
    catalog: dict[str, Any], rows: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    """Attach target-free row coverage without mutating the input object."""

    row_list = list(rows)
    total = len(row_list)
    output = {**catalog, "features": []}
    for spec in catalog["features"]:
        name = spec["name"]
        present = sum(
            _is_present(row.get("feature_values", {}).get(name)) for row in row_list
        )
        copy = dict(spec)
        copy["coverage"] = {
            "rows": total,
            "non_null": present,
            "rate": present / total if total else 0.0,
        }
        output["features"].append(copy)
    return output


def build_static_overlay(
    core_records: Iterable[Mapping[str, Any]],
    candidate_records: Iterable[Mapping[str, Any]],
    geo_records: Iterable[Mapping[str, Any]],
    admin_records: Iterable[Mapping[str, Any]],
    partition_by_id: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Join original core/candidate with each overlay at observation grain."""

    core_records = list(core_records)
    candidate_records = list(candidate_records)
    geo_records = list(geo_records)
    admin_records = list(admin_records)
    candidate_by_id = {str(row["observation_id"]): row for row in candidate_records}
    geo_by_id = {str(row["observation_id"]): row for row in geo_records}
    admin_by_id = {str(row["observation_id"]): row for row in admin_records}
    if len(geo_by_id) != len(list(geo_records)):
        raise ValueError("GEO overlay has duplicate observation_id")
    if len(admin_by_id) != len(list(admin_records)):
        raise ValueError("admin overlay has duplicate observation_id")

    output: list[dict[str, Any]] = []
    for core in core_records:
        oid = str(core["observation_id"])
        candidate = candidate_by_id.get(oid, {})
        geo = geo_by_id.get(oid)
        admin = admin_by_id.get(oid)
        if geo is None or admin is None:
            raise ValueError(f"missing overlay row for {oid}")

        strict_geo = (
            bool(geo.get("strict_listing_geo"))
            and geo.get("geo_coordinate_status") == "listing_valid"
        )
        geo_values = dict(geo.get("feature_values") or {}) if strict_geo else {}
        for name in GEO_BASELINE_15 + GEO_ADDITIONAL_19:
            if not strict_geo:
                geo_values[name] = None

        resolved_admin = (
            admin.get("mapping_status") == "RESOLVED_CANDIDATE"
            and not bool(admin.get("ambiguity_flag"))
            and not bool(admin.get("conflict_flag"))
            and bool(admin.get("mapping_evidence"))
        )
        lat = candidate.get("listing_latitude", candidate.get("latitude"))
        lon = candidate.get("listing_longitude", candidate.get("longitude"))
        cell = _spatial_cell(lat, lon) if strict_geo else None
        feature_values: dict[str, Any] = {
            "area_m2_log1p": _log1p(candidate.get("area_m2", core.get("area_m2"))),
            "bedrooms": _number(core.get("bedrooms")),
            "bathrooms": _number(core.get("bathrooms")),
            "city": _category(core.get("city")),
            "district": _category(core.get("district")),
            **geo_values,
            "legacy_district_key": _category(admin.get("legacy_district_key")),
            "current_province_code": _category(admin.get("current_province_code"))
            if resolved_admin
            else None,
            "current_ward_code": _category(admin.get("current_ward_code"))
            if resolved_admin
            else None,
            "mapping_status": _category(admin.get("mapping_status"))
            if resolved_admin
            else "UNKNOWN",
            "mapping_confidence": _category(admin.get("mapping_confidence"))
            if resolved_admin
            else "UNKNOWN",
            "admin_candidate_count_log1p": _log1p(admin.get("candidate_count")),
            "admin_ambiguity_flag": int(bool(admin.get("ambiguity_flag"))),
            "admin_conflict_flag": int(bool(admin.get("conflict_flag"))),
            "admin_missing_flag": int(
                bool(admin.get("missing_flag")) or not resolved_admin
            ),
            "spatial_cell_02deg": cell,
            "accepted_coordinate_flag": int(strict_geo),
            "city_x_spatial_cell_02deg": f"{_category(core.get('city'))}::{cell}"
            if cell
            else None,
        }
        feature_values["project_key_for_reference"] = _reference_project_key(candidate)
        feature_values["legacy_key_for_reference"] = _category(
            admin.get("legacy_district_key")
        )

        provenance = {
            "source": "original core + candidate + pinned admin/GEO overlays",
            "static": {
                "status": "core_authoritative_target_free",
                "confidence": "source_preserved",
                "missing_reason": "source field missing"
                if any(
                    feature_values.get(name) is None
                    for name in ("area_m2_log1p", "bedrooms", "bathrooms")
                )
                else None,
                "evidence": {"observation_id": oid},
            },
            "geo": {
                "source": geo.get("feature_provenance") if strict_geo else None,
                "resolution_status": geo.get("geo_coordinate_status"),
                "missing_reason": None
                if strict_geo
                else geo.get("geo_coordinate_status", "not_listing_valid"),
                "valid0_and_null_separate": True,
            },
            "admin": {
                "approval_status": admin.get("approval_status"),
                "mapping_status": admin.get("mapping_status"),
                "missing_reason": None
                if resolved_admin
                else (admin.get("missing_reason") or "unresolved_or_proposed_conflict"),
                "candidate_only": True,
            },
            "reference_keys": {
                "project": "candidate project identity retained only for fit-time reference grouping; never direct X",
                "legacy_district": "raw legacy key retained; no current district rewrite",
            },
        }
        output.append(
            {
                "observation_id": oid,
                "source_listing_id": core.get("source_listing_id"),
                "property_cluster_id": core.get("property_cluster_id"),
                "partition": partition_by_id.get(oid, "excluded_or_noncore"),
                "feature_values": feature_values,
                "feature_provenance": provenance,
            }
        )
    if len({row["observation_id"] for row in output}) != len(output):
        raise ValueError("static overlay has duplicate observation_id")
    return output


def materialize_bundle_row(
    row: Mapping[str, Any],
    bundle: str,
    reference_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Materialize one model row; reference values are supplied by the driver."""

    values = row["feature_values"]
    out: dict[str, Any] = {
        name: values.get(name) for name in STRUCTURAL + GEO_BASELINE_15
    }
    if bundle in {"B1", "B2", "B4", "B5", "B6"}:
        out.update({name: values.get(name) for name in ADMIN_CANDIDATE})
    if bundle in {"B2", "B4", "B5", "B6"}:
        out.update({name: values.get(name) for name in GEO_ADDITIONAL_19})
    if bundle in {"B4", "B5", "B6"}:
        out.update(_transform_values(values))
    if bundle in {"B5", "B6"}:
        out.update({name: values.get(name) for name in CONTEXT_FEATURES})
    if bundle == "B6" and reference_values:
        out.update(reference_values)
    return out


def _transform_values(values: Mapping[str, Any]) -> dict[str, Any]:
    bedrooms = _number(values.get("bedrooms"))
    area = _number(values.get("area_m2_log1p"))
    brooms = _number(values.get("bathrooms"))
    green = _number(values.get("green_share_1km"))
    road = _number(values.get("road_density_1km"))
    industrial = _number(values.get("industrial_land_share_3km"))
    center = _number(values.get("distance_primary_center_m"))
    poi = _number(values.get("poi_density_1km"))
    city = _category(values.get("city"))
    return {
        "area_per_bedroom": area / bedrooms
        if area is not None and bedrooms and bedrooms > 0
        else None,
        "bathrooms_per_bedroom": brooms / bedrooms
        if brooms is not None and bedrooms and bedrooms > 0
        else None,
        "green_x_road_density": green * road
        if green is not None and road is not None
        else None,
        "green_x_industrial_share": green * industrial
        if green is not None and industrial is not None
        else None,
        "city_x_accessibility_band": f"{city}::{_distance_band(center)}"
        if center is not None
        else None,
        "amenity_x_area_log1p": poi * area
        if poi is not None and area is not None
        else None,
    }


def _is_present(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _log1p(value: Any) -> float | None:
    number = _number(value)
    return math.log1p(number) if number is not None and number >= 0 else None


def _category(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _reference_project_key(candidate: Mapping[str, Any]) -> str | None:
    project = candidate.get("project_id") or candidate.get("project_name_key")
    confidence = str(candidate.get("project_match_confidence") or "").lower()
    if project and confidence in {"high", "very_high", "verified"}:
        return str(project)
    return None


def _spatial_cell(latitude: Any, longitude: Any, step: float = 0.02) -> str | None:
    lat = _number(latitude)
    lon = _number(longitude)
    if lat is None or lon is None:
        return None
    return f"{math.floor(lat / step)}:{math.floor(lon / step)}"


def _distance_band(distance: float | None) -> str:
    if distance is None:
        return "UNKNOWN"
    if distance < 1000:
        return "0_1km"
    if distance < 3000:
        return "1_3km"
    if distance < 7000:
        return "3_7km"
    return "7km_plus"
