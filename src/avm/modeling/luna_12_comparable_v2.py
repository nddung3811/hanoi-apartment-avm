"""Leakage-audited comparable/reference variants for TASK 12.

The module owns only the comparable-v2 experiment.  It keeps the locked U0
estimator and fold IDs, while replacing the reference engine inside each
outer-fit with a fit-scoped, inner-OOF-safe implementation.  Test rows are not
accepted by the public loaders in this module.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from avm.modeling import geo_features_v3, reference_features, snapshot_features_v3

F2_FEATURE_SET = "F2-GEO-location-poi"
VARIANTS = ("U0", "C1", "C2", "C3")
INNER_FOLDS = 5
SEED = 42
STRUCTURE_K = 20
SPATIAL_K = 20
SPATIAL_RADIUS_M = 2_000.0
MIN_COMPARABLE_CLUSTERS = 3
SHRINKAGE_CONSTANT = 5.0
LIGHTGBM_CONFIG = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "objective": "regression",
    "random_state": 42,
    "n_jobs": 1,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}
RELIABILITY_NUMERIC_FIELDS = (
    "reference_iqr_logppsqm",
    "reference_mad_logppsqm",
    "reference_dispersion_logppsqm",
    "reference_shrinkage_weight",
)


def sha256_file(path: Any) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _present(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().casefold() != "unknown"
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _positive(value: Any) -> float | None:
    if not _present(value):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _text(value: Any) -> str | None:
    if not _present(value):
        return None
    return str(value).strip()


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _fold_by_cluster(cluster_ids: set[str], *, n_splits: int = INNER_FOLDS) -> dict[str, int]:
    ordered = sorted(
        cluster_ids,
        key=lambda cluster: (
            hashlib.sha256(f"{SEED}:{cluster}".encode()).hexdigest(),
            cluster,
        ),
    )
    count = min(n_splits, len(ordered))
    return {cluster: index % count for index, cluster in enumerate(ordered)} if count else {}


def _row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    observation_id = str(row["observation_id"])
    cluster_id = _text(row.get("property_cluster_id"))
    if cluster_id is None:
        raise ValueError(f"Missing property_cluster_id: {observation_id}")
    listing_id = _text(row.get("source_listing_id")) or ""
    return cluster_id, listing_id, observation_id


def _trusted_model_row(row: dict[str, Any]) -> dict[str, Any]:
    """Use the locked F1 adapter's values without changing its source scope."""

    return snapshot_features_v3.reference_rows_for_model([row])[0]


@dataclass(frozen=True)
class Comparable:
    observation_id: str
    cluster_id: str
    listing_id: str
    project_id: str | None
    city: str | None
    district: str | None
    area_m2: float
    bedrooms: float | None
    log_ppsqm: float
    latitude: float | None
    longitude: float | None


@dataclass(frozen=True)
class Cell:
    level: str
    key: Any
    rows: tuple[Comparable, ...]
    median_log: float
    support_clusters: int
    iqr_log: float
    mad_log: float
    dispersion_log: float


def _representative_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen: dict[str, tuple[tuple[str, str], dict[str, Any]]] = {}
    for row in rows:
        cluster, listing, observation = _row_key(row)
        key = (listing, observation)
        if cluster not in chosen or key < chosen[cluster][0]:
            chosen[cluster] = (key, row)
    return [chosen[key][1] for key in sorted(chosen)]


def _to_comparables(rows: Iterable[dict[str, Any]]) -> list[Comparable]:
    result: list[Comparable] = []
    for raw in _representative_rows(rows):
        raw = _trusted_model_row(raw)
        cluster, listing, observation = _row_key(raw)
        area = _positive(raw.get("area_m2"))
        target = _positive(raw.get("asking_price_vnd"))
        if area is None or target is None:
            continue
        project = _text(raw.get("project_id"))
        city = _text(raw.get("city"))
        district = _text(raw.get("district"))
        bedrooms = float(raw["bedrooms"]) if _positive(raw.get("bedrooms")) is not None else None
        latitude = _finite_or_none((raw.get("_geo_coordinate") or {}).get("latitude"))
        longitude = _finite_or_none((raw.get("_geo_coordinate") or {}).get("longitude"))
        result.append(
            Comparable(
                observation_id=observation,
                cluster_id=cluster,
                listing_id=listing,
                project_id=project,
                city=city,
                district=district,
                area_m2=area,
                bedrooms=bedrooms,
                log_ppsqm=math.log(target / area),
                latitude=latitude,
                longitude=longitude,
            )
        )
    return result


def _cell(level: str, key: Any, rows: list[Comparable]) -> Cell:
    values = np.asarray([row.log_ppsqm for row in rows], dtype=float)
    median_log = float(np.median(values))
    return Cell(
        level=level,
        key=key,
        rows=tuple(rows),
        median_log=median_log,
        support_clusters=len({row.cluster_id for row in rows}),
        iqr_log=float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
        mad_log=float(np.median(np.abs(values - median_log))),
        dispersion_log=float(np.std(values, ddof=0)),
    )


def _key_for(row: dict[str, Any] | Comparable, level: str) -> Any:
    project = row.project_id if isinstance(row, Comparable) else (_text(row.get("_reference_project_id")) or _text(row.get("project_id")))
    city = row.city if isinstance(row, Comparable) else _text(row.get("city"))
    district = row.district if isinstance(row, Comparable) else _text(row.get("district"))
    if level == "project":
        return project
    if level == "city_district":
        return (city, district) if city is not None and district is not None else None
    if level == "city":
        return city
    if level == "global":
        return "__global__"
    raise ValueError(level)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    value = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(min(1.0, value)))


def _structure_distance(query: dict[str, Any], candidate: Comparable) -> tuple[float, bool] | None:
    area_q = _positive(query.get("area_m2"))
    if area_q is None or candidate.area_m2 <= 0:
        return None
    distance = abs(math.log(area_q / candidate.area_m2))
    bed_q = float(query["bedrooms"]) if _positive(query.get("bedrooms")) is not None else None
    missing_bed = bed_q is None or candidate.bedrooms is None
    if not missing_bed:
        distance += 0.25 * abs(bed_q - candidate.bedrooms)
    return distance, missing_bed


class ReferenceEngine:
    """Fit-scoped C1/C2/C3 reference engine with explicit audit counters."""

    def __init__(self, fit_rows: list[dict[str, Any]], *, coords: dict[str, tuple[float, float, str]]):
        self.fit_rows = fit_rows
        self.comparables = _to_comparables(fit_rows)
        self.fit_cluster_ids = {row.cluster_id for row in self.comparables}
        self.fit_listing_ids = {row.listing_id for row in self.comparables if row.listing_id}
        self._all_cells = self._cells(self.comparables)
        self.coords = coords
        self.audit = {
            "fit_rows": len(fit_rows),
            "fit_clusters": len({row.cluster_id for row in self.comparables}),
            "same_listing_exclusions": 0,
            "query_cluster_exclusions": 0,
            "inner_fold_overlap": 0,
            "structure_queries": 0,
            "structure_fallback_queries": 0,
            "spatial_queries": 0,
            "spatial_fallback_queries": 0,
            "spatial_candidate_rows_within_radius": 0,
            "spatial_selected_rows": 0,
        }

    def _eligible(self, query: dict[str, Any]) -> list[Comparable]:
        query_cluster, query_listing, _ = _row_key(query)
        if query_cluster not in self.fit_cluster_ids and (
            not query_listing or query_listing not in self.fit_listing_ids
        ):
            return self.comparables
        eligible = []
        for candidate in self.comparables:
            if candidate.cluster_id == query_cluster:
                self.audit["query_cluster_exclusions"] += 1
                continue
            if query_listing and candidate.listing_id == query_listing:
                self.audit["same_listing_exclusions"] += 1
                continue
            eligible.append(candidate)
        return eligible

    @staticmethod
    def _cells(comparables: list[Comparable]) -> dict[tuple[str, Any], Cell]:
        groups: dict[tuple[str, Any], list[Comparable]] = defaultdict(list)
        for row in comparables:
            for level in ("project", "city_district", "city", "global"):
                key = _key_for(row, level)
                if key is not None:
                    groups[(level, key)].append(row)
        return {group: _cell(group[0], group[1], rows) for group, rows in groups.items()}

    @staticmethod
    def _hierarchy_reference(
        query: dict[str, Any], cells: dict[tuple[str, Any], Cell]
    ) -> dict[str, Any]:
        available: list[Cell] = []
        for level in ("project", "city_district", "city", "global"):
            key = _key_for(query, level)
            if key is not None and (level, key) in cells:
                available.append(cells[(level, key)])
        if not available:
            return {
                "reference_ppsqm_log": None,
                "fallback_level": None,
                "support_clusters": 0,
                "iqr_logppsqm": None,
                "mad_logppsqm": None,
                "dispersion_logppsqm": None,
                "shrinkage_weight": None,
                "unshrunk_logmedian": None,
                "missing": True,
            }
        selected = available[0]
        parent = available[1] if len(available) > 1 else None
        weight = (
            selected.support_clusters / (selected.support_clusters + SHRINKAGE_CONSTANT)
            if parent is not None
            else 1.0
        )
        estimate = selected.median_log if parent is None else weight * selected.median_log + (1 - weight) * parent.median_log
        return {
            "reference_ppsqm_log": float(estimate),
            "fallback_level": selected.level,
            "support_clusters": selected.support_clusters,
            "iqr_logppsqm": selected.iqr_log,
            "mad_logppsqm": selected.mad_log,
            "dispersion_logppsqm": selected.dispersion_log,
            "shrinkage_weight": float(weight),
            "unshrunk_logmedian": selected.median_log,
            "missing": False,
        }

    def c1(self, query: dict[str, Any], eligible: list[Comparable] | None = None) -> dict[str, Any]:
        eligible = eligible if eligible is not None else self._eligible(query)
        cells = self._all_cells if eligible is self.comparables else self._cells(eligible)
        result = self._hierarchy_reference(query, cells)
        result.update(
            {
                "reference_level_v2": result["fallback_level"],
                "structure_distance_missing_bed": False,
                "structure_candidate_count": 0,
                "structure_selected_count": 0,
                "spatial_candidate_count_within_radius": 0,
                "spatial_selected_count": 0,
                "spatial_distance_max_m": None,
            }
        )
        return result

    def _structure_pool(self, query: dict[str, Any], eligible: list[Comparable]) -> tuple[list[Comparable], bool]:
        project = _text(query.get("_reference_project_id")) or _text(query.get("project_id"))
        candidates = [row for row in eligible if project is not None and row.project_id == project]
        scored = [(item, _structure_distance(query, item)) for item in candidates]
        scored = [(item, distance) for item, distance in scored if distance is not None]
        missing_bed = any(distance[1] for _, distance in scored)
        scored.sort(key=lambda pair: (pair[1][0], pair[0].cluster_id, pair[0].observation_id))
        unique: dict[str, Comparable] = {}
        for item, _distance in scored:
            unique.setdefault(item.cluster_id, item)
        return list(unique.values())[:STRUCTURE_K], missing_bed

    def c2(self, query: dict[str, Any], eligible: list[Comparable] | None = None) -> dict[str, Any]:
        eligible = eligible if eligible is not None else self._eligible(query)
        base = self.c1(query, eligible)
        structure, missing_bed = self._structure_pool(query, eligible)
        self.audit["structure_queries"] += 1
        if len(structure) < MIN_COMPARABLE_CLUSTERS:
            self.audit["structure_fallback_queries"] += 1
            base.update(
                {
                    "reference_level_v2": "c1_hierarchy_fallback",
                    "structure_distance_missing_bed": missing_bed,
                    "structure_candidate_count": len(structure),
                    "structure_selected_count": 0,
                }
            )
            return base
        matched = _cell("project_structure_match", _text(query.get("project_id")), structure)
        parent_log = base.get("reference_ppsqm_log")
        weight = matched.support_clusters / (matched.support_clusters + SHRINKAGE_CONSTANT)
        estimate = matched.median_log if parent_log is None else weight * matched.median_log + (1 - weight) * parent_log
        result = {
            "reference_ppsqm_log": float(estimate),
            "fallback_level": base.get("fallback_level"),
            "support_clusters": matched.support_clusters,
            "iqr_logppsqm": matched.iqr_log,
            "mad_logppsqm": matched.mad_log,
            "dispersion_logppsqm": matched.dispersion_log,
            "shrinkage_weight": float(weight),
            "unshrunk_logmedian": matched.median_log,
            "missing": False,
            "reference_level_v2": "project_structure_match",
            "structure_distance_missing_bed": missing_bed,
            "structure_candidate_count": len(structure),
            "structure_selected_count": len(structure),
            "spatial_candidate_count_within_radius": 0,
            "spatial_selected_count": 0,
            "spatial_distance_max_m": None,
        }
        return result

    def c3(self, query: dict[str, Any], eligible: list[Comparable] | None = None) -> dict[str, Any]:
        eligible = eligible if eligible is not None else self._eligible(query)
        c2 = self.c2(query, eligible)
        if c2["reference_level_v2"] != "c1_hierarchy_fallback":
            return c2
        city = _text(query.get("city"))
        query_coordinate = self.coords.get(str(query["observation_id"]))
        if city is None or query_coordinate is None:
            self.audit["spatial_fallback_queries"] += 1
            return c2
        qlat, qlon, _scope = query_coordinate
        candidates: list[tuple[Comparable, float, float, bool]] = []
        for item in eligible:
            if item.city != city:
                continue
            candidate_coordinate = self.coords.get(item.observation_id)
            if candidate_coordinate is None:
                continue
            distance_m = _haversine_m(qlat, qlon, candidate_coordinate[0], candidate_coordinate[1])
            if distance_m > SPATIAL_RADIUS_M:
                continue
            structure = _structure_distance(query, item)
            if structure is None:
                continue
            candidates.append((item, structure[0] + distance_m / 2000.0, distance_m, structure[1]))
        unique: dict[str, tuple[Comparable, float, float, bool]] = {}
        for item, score, distance_m, missing_bed in sorted(
            candidates, key=lambda part: (part[1], part[0].cluster_id, part[0].observation_id)
        ):
            unique.setdefault(item.cluster_id, (item, score, distance_m, missing_bed))
        selected = list(unique.values())[:SPATIAL_K]
        self.audit["spatial_queries"] += 1
        self.audit["spatial_candidate_rows_within_radius"] += len(unique)
        if len(selected) < MIN_COMPARABLE_CLUSTERS:
            self.audit["spatial_fallback_queries"] += 1
            c2.update(
                {
                    "spatial_candidate_count_within_radius": len(unique),
                    "spatial_selected_count": 0,
                }
            )
            return c2
        rows = [item for item, _score, _distance, _missing_bed in selected]
        matched = _cell("spatial_neighborhood", city, rows)
        parent_log = c2.get("reference_ppsqm_log")
        weight = matched.support_clusters / (matched.support_clusters + SHRINKAGE_CONSTANT)
        estimate = matched.median_log if parent_log is None else weight * matched.median_log + (1 - weight) * parent_log
        missing_bed = any(part[3] for part in selected)
        self.audit["spatial_selected_rows"] += len(selected)
        return {
            "reference_ppsqm_log": float(estimate),
            "fallback_level": c2.get("fallback_level"),
            "support_clusters": matched.support_clusters,
            "iqr_logppsqm": matched.iqr_log,
            "mad_logppsqm": matched.mad_log,
            "dispersion_logppsqm": matched.dispersion_log,
            "shrinkage_weight": float(weight),
            "unshrunk_logmedian": matched.median_log,
            "missing": False,
            "reference_level_v2": "spatial_neighborhood",
            "structure_distance_missing_bed": missing_bed,
            "structure_candidate_count": c2.get("structure_candidate_count", 0),
            "structure_selected_count": c2.get("structure_selected_count", 0),
            "spatial_candidate_count_within_radius": len(unique),
            "spatial_selected_count": len(selected),
            "spatial_distance_max_m": max(part[2] for part in selected),
        }

    def transform(self, query_rows: list[dict[str, Any]], variant: str) -> dict[str, dict[str, Any]]:
        if variant not in {"C1", "C2", "C3"}:
            raise ValueError(f"Custom reference variant required: {variant}")
        result = {}
        for query in query_rows:
            eligible = self._eligible(query)
            item = self.c1(query, eligible) if variant == "C1" else self.c2(query, eligible)
            if variant == "C3":
                item = self.c3(query, eligible)
            area = _positive(query.get("area_m2"))
            log_ref = item.get("reference_ppsqm_log")
            item["baseline_total_price_vnd"] = (
                math.exp(math.log(area) + log_ref) if area is not None and log_ref is not None else None
            )
            item["reference_support_clusters_log1p"] = math.log1p(item["support_clusters"])
            item["area_times_reference_price_log"] = (
                math.log(item["baseline_total_price_vnd"])
                if item["baseline_total_price_vnd"] is not None
                else None
            )
            item["observation_id"] = str(query["observation_id"])
            item["property_cluster_id"] = str(query["property_cluster_id"])
            item["reference_variant"] = variant
            result[item["observation_id"]] = item
        return result


def cross_fitted_references(
    rows: list[dict[str, Any]], *, variant: str
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Create inner-OOF references for exactly one outer-fit pool."""

    clusters = {str(row["property_cluster_id"]) for row in rows}
    fold_by_cluster = _fold_by_cluster(clusters)
    output: dict[str, dict[str, Any]] = {}
    audits: list[dict[str, Any]] = []
    for fold in sorted(set(fold_by_cluster.values())):
        held = {cluster for cluster, fold_id in fold_by_cluster.items() if fold_id == fold}
        fit_rows = [row for row in rows if str(row["property_cluster_id"]) not in held]
        query_rows = [row for row in rows if str(row["property_cluster_id"]) in held]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
        query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
        if fit_clusters & query_clusters:
            raise AssertionError("inner reference cluster overlap")
        engine = ReferenceEngine(fit_rows, coords=coordinate_map(fit_rows + query_rows))
        refs = engine.transform(query_rows, variant)
        output.update(refs)
        audits.append(
            {
                "fold": fold,
                "fit_rows": len(fit_rows),
                "query_rows": len(query_rows),
                "fit_clusters": len(fit_clusters),
                "query_clusters": len(query_clusters),
                "cluster_overlap_count": len(fit_clusters & query_clusters),
                "query_targets_in_reference_inputs": False,
                "engine_audit": engine.audit,
            }
        )
    if set(output) != {str(row["observation_id"]) for row in rows}:
        raise ValueError("Inner cross-fit references do not cover exactly the outer-fit IDs")
    return output, audits


def coordinate_map(rows: Iterable[dict[str, Any]]) -> dict[str, tuple[float, float, str]]:
    result: dict[str, tuple[float, float, str]] = {}
    for row in rows:
        coordinate = row.get("_reference_coordinate")
        if isinstance(coordinate, dict):
            lat = _finite_or_none(coordinate.get("latitude"))
            lon = _finite_or_none(coordinate.get("longitude"))
            scope = str(coordinate.get("scope") or "unknown")
            if lat is not None and lon is not None:
                result[str(row["observation_id"])] = (lat, lon, scope)
    return result


def reference_rows_for_model(
    rows: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        copy = dict(row)
        copy["_custom_reference"] = refs[str(row["observation_id"])]
        result.append(copy)
    return result


def raw_matrix(
    rows: list[dict[str, Any]],
    *,
    fit_rows: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
    include_reliability: bool,
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    base_numeric, base_categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    fit_state = snapshot_features_v3.SnapshotFeatureStateV3.fit(
        fit_rows, F2_FEATURE_SET, smoothing_strength=0.0, seed=SEED
    )
    numeric_columns = tuple(base_numeric) + (RELIABILITY_NUMERIC_FIELDS if include_reliability else ())
    categorical_columns = tuple(base_categorical)
    matrix: list[list[Any]] = []
    for row in rows:
        area = _positive(row.get("area_m2"))
        if area is None:
            raise ValueError(f"Invalid area for {row['observation_id']}")
        city = snapshot_features_v3._category(row.get("city"))
        district = snapshot_features_v3._category(row.get("district"))
        values: dict[str, Any] = {
            "area_log": math.log(area),
            "bedrooms": snapshot_features_v3._optional_number(row.get("bedrooms")),
            "bathrooms": snapshot_features_v3._optional_number(row.get("bathrooms")),
            "district": district,
            "city": city,
        }
        for field in (
            "listing_floor", "listing_furniture", "listing_legal_status_claim",
            "listing_house_orientation", "listing_balcony_orientation", "area_basis",
        ):
            values[field] = snapshot_features_v3._category(snapshot_features_v3._trusted_value(row, field))
        project_id = snapshot_features_v3._trusted_project_id(row)
        support = fit_state.project_cluster_support.get(project_id or "", 0)
        values["project_cluster_count_log1p"] = math.log1p(support)
        values["project_id"] = project_id if project_id and support >= snapshot_features_v3.PROJECT_RARE_MIN_CLUSTERS else ("RARE_PROJECT" if project_id else "UNKNOWN")
        values["listing_building_tower"] = snapshot_features_v3._category(snapshot_features_v3._trusted_value(row, "listing_building_tower"))
        reference = refs[str(row["observation_id"])]
        ppsqm_log = reference.get("reference_ppsqm_log")
        values["reference_ppsqm_log"] = ppsqm_log if ppsqm_log is not None else math.nan
        values["reference_support_clusters_log1p"] = reference.get("reference_support_clusters_log1p", math.nan)
        values["reference_fallback_level"] = reference.get("fallback_level") or "UNKNOWN"
        values["area_times_reference_price_log"] = reference.get("area_times_reference_price_log", math.nan)
        if include_reliability:
            values["reference_iqr_logppsqm"] = reference.get("iqr_logppsqm", math.nan)
            values["reference_mad_logppsqm"] = reference.get("mad_logppsqm", math.nan)
            values["reference_dispersion_logppsqm"] = reference.get("dispersion_logppsqm", math.nan)
            values["reference_shrinkage_weight"] = reference.get("shrinkage_weight", math.nan)
        geo_values = row.get("_geo_values") or {}
        for field in list(geo_features_v3.LOCATION_FIELDS) + list(geo_features_v3.POI_FIELDS):
            values[field] = _finite_or_none(geo_values.get(field))
        matrix.append(
            [values.get(column, math.nan) for column in numeric_columns]
            + [float(district == "UNKNOWN")]
            + [values.get(column, "UNKNOWN") for column in categorical_columns]
        )
    return np.asarray(matrix, dtype=object), numeric_columns, categorical_columns


def fit_predict(
    fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], *, refs_fit: dict[str, dict[str, Any]], refs_query: dict[str, dict[str, Any]], include_reliability: bool
) -> np.ndarray:
    from lightgbm import LGBMRegressor
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import MissingIndicator, SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    fit_matrix, numeric, categorical = raw_matrix(fit_rows, fit_rows=fit_rows, refs=refs_fit, include_reliability=include_reliability)
    query_matrix, _, _ = raw_matrix(query_rows, fit_rows=fit_rows, refs=refs_query, include_reliability=include_reliability)
    numeric_indices = list(range(len(numeric)))
    categorical_indices = list(range(len(numeric) + 1, len(numeric) + 1 + len(categorical)))
    preprocess = ColumnTransformer(
        [
            ("numeric", Pipeline([( "imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler())]), numeric_indices),
            ("numeric_missing", MissingIndicator(features="all"), numeric_indices),
            ("district_missing", "passthrough", [len(numeric)]),
            ("categorical", Pipeline([( "imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")), ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_indices),
        ],
        sparse_threshold=0,
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LGBMRegressor(**LIGHTGBM_CONFIG)),
        ]
    )
    target = np.asarray([float(row["asking_price_vnd"]) for row in fit_rows], dtype=float)
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Training target must be finite and positive")
    model.fit(fit_matrix, np.log(target))
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = np.exp(model.predict(query_matrix))
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("Prediction must be finite and positive")
    return prediction


def metrics(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    truth = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    pred = np.asarray(predictions, dtype=float)
    if len(truth) != len(pred) or not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("Metric target alignment failed")
    ape = np.abs(pred - truth) / truth * 100.0
    ae = np.abs(pred - truth)
    total = float(np.sum((truth - np.mean(truth)) ** 2))
    return {
        "N": int(len(rows)),
        "MAPE_pct": float(np.mean(ape)),
        "MdAPE_pct": float(np.median(ape)),
        "MAE_vnd": float(np.mean(ae)),
        "MdAE_vnd": float(np.median(ae)),
        "R2": float(1 - np.sum((pred - truth) ** 2) / total) if total > 0 else None,
        "p90_APE_pct": float(np.quantile(ape, 0.90)),
        "p95_APE_pct": float(np.quantile(ape, 0.95)),
        "p99_APE_pct": float(np.quantile(ape, 0.99)),
        "max_APE_pct": float(np.max(ape)),
        "within10_pct": float(np.mean(ape <= 10) * 100),
        "within20_pct": float(np.mean(ape <= 20) * 100),
        "within30_pct": float(np.mean(ape <= 30) * 100),
    }


def cluster_weighted_metrics(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["property_cluster_id"])].append(index)
    group_metrics = [metrics([rows[i] for i in indices], predictions[indices]) for indices in groups.values()]
    keys = ("MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within10_pct", "within20_pct", "within30_pct")
    return {"clusters": len(group_metrics), **{key: float(np.mean([item[key] for item in group_metrics])) for key in keys}}


def paired_cluster_bootstrap(
    rows: list[dict[str, Any]], base: np.ndarray, candidate: np.ndarray, *, n_bootstrap: int = 1000
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["property_cluster_id"])].append(index)
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    deltas: dict[str, list[float]] = {"MAPE_pct": [], "MAE_vnd": [], "cluster_weighted_MAPE_pct": [], "cluster_weighted_MAE_vnd": []}
    truth = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    base_ape = np.abs((base - truth) / truth) * 100.0
    candidate_ape = np.abs((candidate - truth) / truth) * 100.0
    base_ae = np.abs(base - truth)
    candidate_ae = np.abs(candidate - truth)
    base_mape_by_key = {key: float(np.mean(base_ape[indices])) for key, indices in groups.items()}
    candidate_mape_by_key = {key: float(np.mean(candidate_ape[indices])) for key, indices in groups.items()}
    base_mae_by_key = {key: float(np.mean(base_ae[indices])) for key, indices in groups.items()}
    candidate_mae_by_key = {key: float(np.mean(candidate_ae[indices])) for key, indices in groups.items()}
    for _ in range(n_bootstrap):
        selected = rng.choice(keys, size=len(keys), replace=True)
        selected_list = [str(key) for key in selected]
        indices = np.fromiter((index for key in selected_list for index in groups[key]), dtype=int)
        deltas["MAPE_pct"].append(float(np.mean(candidate_ape[indices]) - np.mean(base_ape[indices])))
        deltas["MAE_vnd"].append(float(np.mean(candidate_ae[indices]) - np.mean(base_ae[indices])))
        deltas["cluster_weighted_MAPE_pct"].append(float(np.mean([candidate_mape_by_key[key] - base_mape_by_key[key] for key in selected_list])))
        deltas["cluster_weighted_MAE_vnd"].append(float(np.mean([candidate_mae_by_key[key] - base_mae_by_key[key] for key in selected_list])))
    observed = {
        "MAPE_pct": float(np.mean(candidate_ape) - np.mean(base_ape)),
        "MAE_vnd": float(np.mean(candidate_ae) - np.mean(base_ae)),
        "cluster_weighted_MAPE_pct": float(np.mean([candidate_mape_by_key[key] - base_mape_by_key[key] for key in keys])),
        "cluster_weighted_MAE_vnd": float(np.mean([candidate_mae_by_key[key] - base_mae_by_key[key] for key in keys])),
    }
    return {
        "N": len(rows),
        "clusters": len(keys),
        "n_bootstrap": n_bootstrap,
        "seed": SEED,
        "pairing": "same property_cluster resample; candidate minus U0",
        "observed_delta": observed,
        "delta_ci_95": {key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] for key, values in deltas.items()},
    }


def slice_metrics(rows: list[dict[str, Any]], predictions: dict[str, np.ndarray], *, base_refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    slices: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        slices["city"][str(row.get("city") or "UNKNOWN")].append(index)
        geo_status = (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status")
        slices["original_geo_scope"]["GEO_present" if geo_status == "listing_valid" else "GEO_missing"].append(index)
        support = int(base_refs[str(row["observation_id"])].get("support_clusters", 0))
        slices["original_reference_support"]["support_ge5" if support >= 5 else "support_lt5"].append(index)
        level = base_refs[str(row["observation_id"])].get("fallback_level") or "unavailable"
        slices["original_reference_level"][str(level)].append(index)
        area = _positive(row.get("area_m2")) or 0.0
        slices["area_tail"]["area_ge_p90" if area >= 150 else "area_lt_150"].append(index)
        slices["project_seen_status"]["seen_project" if _text(row.get("project_id")) else "unseen_project"].append(index)
    return {
        slice_name: {
            key: {
                variant: metrics([rows[i] for i in indices], pred[indices])
                for variant, pred in predictions.items()
            }
            for key, indices in sorted(groups.items())
        }
        for slice_name, groups in slices.items()
    }


def feature_order(include_reliability: bool) -> dict[str, Any]:
    numeric, categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    return {
        "raw_numeric": list(numeric) + (list(RELIABILITY_NUMERIC_FIELDS) if include_reliability else []),
        "district_missing_position": len(numeric) + len(RELIABILITY_NUMERIC_FIELDS if include_reliability else ()),
        "raw_categorical": list(categorical),
        "matrix_dtype": "object",
        "transformation": "fit-fold median imputer + StandardScaler + all numeric missing indicators + district_missing + fit-fold UNKNOWN one-hot",
    }


__all__ = [
    "F2_FEATURE_SET",
    "INNER_FOLDS",
    "LIGHTGBM_CONFIG",
    "MIN_COMPARABLE_CLUSTERS",
    "RELIABILITY_NUMERIC_FIELDS",
    "SEED",
    "VARIANTS",
    "ReferenceEngine",
    "cluster_weighted_metrics",
    "coordinate_map",
    "cross_fitted_references",
    "feature_order",
    "fit_predict",
    "metrics",
    "paired_cluster_bootstrap",
    "raw_matrix",
    "reference_features",
    "reference_rows_for_model",
    "sha256_file",
    "slice_metrics",
]
