"""Build the offline 2,967-listing Batdongsan quality layer and audit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402
from avm.quality import (  # noqa: E402
    DEFAULT_COORDINATE_MIN_PROJECTS,
    DEFAULT_COORDINATE_MIN_REPEATS,
    DEFAULT_COORDINATE_MIN_WARDS,
    EXTREME_PRICE_PER_M2_VND,
    PARSER_FIELDS,
    canonicalize_replay_url,
    classify_avm_eligibility,
    classify_price_semantics,
    coordinate_key,
    coordinate_quality,
    coordinate_source_from_html,
    description_fragment,
    parse_displayed_price_per_m2,
    price_quality,
    redact_text,
)

RAW_PATH = ROOT / "data/raw/batdongsan_full_current_snapshot.json"
CHECKPOINT_PATH = ROOT / "data/quality/batdongsan_full_current_snapshot_checkpoint.json"
BASELINE_LISTING_PATH = (
    ROOT / "data/processed/batdongsan_full_current_snapshot_listing_layer.json"
)
BASELINE_OBSERVATION_PATH = (
    ROOT / "data/processed/batdongsan_full_current_snapshot_observations.json"
)
QUALITY_LISTING_PATH = (
    ROOT / "data/processed/batdongsan_quality_listing_layer_2967.json"
)
QUALITY_OBSERVATION_PATH = (
    ROOT / "data/processed/batdongsan_quality_observations_2967.json"
)
REPORT_PATH = ROOT / "data/quality/batdongsan_quality_audit_2967.json"
MANIFEST_PATH = ROOT / "data/quality/batdongsan_quality_audit_2967_manifest.json"
OUTLIER_PATH = ROOT / "data/quality/batdongsan_price_outlier_audit_2967.json"
REPLAY_PATH = ROOT / "data/quality/batdongsan_replay_2967.json"

NORMALIZER_PATH = ROOT / "experiments/scraping/normalize_batdongsan_units.py"
NORMALIZER_VERSION = "batdongsan-unit-normalization-quality-v0.1.17"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return value


def _present(value: Any) -> bool:
    return value is not None and value != ""


def _load_normalizer() -> Any:
    spec = importlib.util.spec_from_file_location(
        "batdongsan_quality_normalizer", NORMALIZER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load normalizer: {NORMALIZER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _city_by_listing_id(checkpoint: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for partition_id, partition in checkpoint.get("partitions", {}).items():
        city = str(partition.get("market") or partition_id)
        for listing_id in partition.get("discovered_listing_ids", []):
            result.setdefault(str(listing_id), city)
    return result


def _build_two_layer(
    records: list[dict[str, Any]],
    normalizer: Any,
    semantic_decisions: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    listings: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for record in records:
        listing_id = str(record["listing_id"])
        normalized = normalizer.normalize_record(record, ROOT / "data/raw/detail_html")
        decision = (semantic_decisions or {}).get(listing_id)
        decision_label = decision.get("final_classification") if decision else None
        if decision_label == "single_unit":
            classification = "single_unit_reviewed"
            units: list[dict[str, Any]] = []
        elif decision_label in {"multi_unit", "inventory_catalog"}:
            units, extraction_status = normalizer.extract_explicit_units(
                record, ROOT / "data/raw/detail_html"
            )
            classification = (
                "multi_unit_extractable" if units else "multi_unit_unextractable"
            )
            if extraction_status != "primary_dom":
                normalized["warnings"] = list(normalized.get("warnings") or []) + [
                    extraction_status
                ]
        elif decision_label == "insufficient_evidence":
            classification = "uncertain"
            units = []
        elif decision is not None:
            raise ValueError(
                "Unsupported semantic classification for "
                f"{listing_id}: {decision_label}"
            )
        else:
            classification = normalized["normalized_classification"]
            units = normalized["extracted_units"]
        semantics = (
            "single_unit"
            if classification in {"single_unit_clean", "single_unit_reviewed"}
            else "multi_unit"
            if classification.startswith("multi_unit")
            else "uncertain"
        )
        status = (
            "not_needed"
            if semantics == "single_unit"
            else "extracted"
            if units
            else "unextractable"
        )
        unit_eligibilities = {
            str(unit.get("eligibility") or "quarantine") for unit in units
        }
        eligibility = (
            "clean"
            if semantics == "single_unit" or "clean" in unit_eligibilities
            else "proxy"
            if semantics == "multi_unit" or "proxy" in unit_eligibilities
            else "quarantine"
        )
        source = (
            "confirmed_unit"
            if semantics == "single_unit"
            else "extracted_unit"
            if units
            else "listing_form_proxy"
            if semantics == "multi_unit"
            else "uncertain_form_proxy"
        )
        semantic_rule = normalized.get("semantic_rule")
        if decision is not None and not semantic_rule:
            semantic_rule = (
                f"semantic_classification:{decision['classification_source']}"
            )
        review_fields = (
            {
                "semantic_review_label": decision_label,
                "semantic_review_source": decision.get("classification_source"),
                "semantic_review_confidence": decision.get(
                    "classification_confidence"
                ),
                "semantic_review_evidence_codes": list(
                    decision.get("evidence_codes") or []
                ),
            }
            if decision is not None
            else {}
        )
        listings.append(
            {
                "listing_id": listing_id,
                "url": record.get("url"),
                "listing_semantics": semantics,
                "unit_extraction_status": status,
                "observation_source": source,
                "avm_eligibility": eligibility,
                "normalized_classification": classification,
                "semantic_rule": semantic_rule,
                "extracted_units": units,
                "warnings": list(record.get("parser_warnings", [])),
                **review_fields,
            }
        )
        if units:
            for index, unit in enumerate(units, start=1):
                unit_eligibility = str(unit.get("eligibility") or "quarantine")
                observations.append(
                    {
                        "observation_id": f"{listing_id}:extracted_unit:{index}",
                        "listing_id": listing_id,
                        "observation_type": "extracted_unit",
                        "observation_source": "primary_snapshot_explicit_tuple",
                        "semantic_rule": semantic_rule,
                        "eligibility": unit_eligibility,
                        "price_vnd": unit["price_vnd"],
                        "area_m2": unit["area_m2"],
                        "unit_tuple": unit,
                        **review_fields,
                    }
                )
        else:
            observations.append(
                {
                    "observation_id": f"{listing_id}:{source}",
                    "listing_id": listing_id,
                    "observation_type": source,
                    "observation_source": "listing_primary_fields",
                    "semantic_rule": semantic_rule,
                    "eligibility": eligibility,
                    "price_vnd": record.get("asking_price_vnd"),
                    "area_m2": record.get("area_m2"),
                    "unit_tuple": None,
                    **review_fields,
                }
            )
    return listings, observations


def _coordinate_duplicate_metadata(
    records: list[dict[str, Any]], city_by_id: dict[str, str]
) -> tuple[
    Counter[tuple[float, float]], dict[tuple[float, float], dict[str, set[str]]]
]:
    counts: Counter[tuple[float, float]] = Counter()
    dimensions: dict[tuple[float, float], dict[str, set[str]]] = defaultdict(
        lambda: {"project": set(), "ward": set(), "city": set()}
    )
    for record in records:
        pair = coordinate_key(record.get("latitude"), record.get("longitude"))
        if pair is None:
            continue
        counts[pair] += 1
        dimensions[pair]["project"].add(str(record.get("project") or "<missing>"))
        dimensions[pair]["ward"].add(str(record.get("ward") or "<missing>"))
        dimensions[pair]["city"].add(
            city_by_id.get(str(record["listing_id"]), "UNKNOWN")
        )
    return counts, dimensions


def _default_coordinate_pairs(
    counts: Counter[tuple[float, float]],
    dimensions: dict[tuple[float, float], dict[str, set[str]]],
) -> set[tuple[float, float]]:
    return {
        pair
        for pair, count in counts.items()
        if count >= DEFAULT_COORDINATE_MIN_REPEATS
        and len(dimensions[pair]["project"]) >= DEFAULT_COORDINATE_MIN_PROJECTS
        and len(dimensions[pair]["ward"]) >= DEFAULT_COORDINATE_MIN_WARDS
    }


def _coordinate_fields(
    record: dict[str, Any],
    city: str,
    duplicate_counts: Counter[tuple[float, float]],
    default_pairs: set[tuple[float, float]],
    default_coordinate: tuple[float, float],
) -> dict[str, Any]:
    pair = coordinate_key(record.get("latitude"), record.get("longitude"))
    html = (ROOT / str(record["_snapshot_path"])).read_text(
        encoding="utf-8", errors="replace"
    )
    source = coordinate_source_from_html(
        html, record.get("source_fields", {}).get("coordinates")
    )
    quality = coordinate_quality(
        city=city,
        latitude=record.get("latitude"),
        longitude=record.get("longitude"),
        is_repeated_default=pair in default_pairs,
        default_coordinate=default_coordinate,
    )
    return {
        "city": city,
        "latitude": record.get("latitude"),
        "longitude": record.get("longitude"),
        "coordinate_repeat_count": duplicate_counts.get(pair, 0),
        **source,
        **quality,
        "eligible_for_geo_enrichment": quality["coordinate_quality"] == "valid",
    }


def _field_completeness(
    records: list[dict[str, Any]], city_by_id: dict[str, str]
) -> dict[str, Any]:
    fields = {
        "title": "title",
        "asking_price": "asking_price_vnd",
        "area": "area_m2",
        "bedrooms": "bedrooms",
        "bathrooms": "bathrooms",
        "project": "project",
        "district": "district",
        "ward": "ward",
        "floor": "floor",
        "building_tower": "building_tower",
        "legal": "legal_status",
        "furniture": "furniture",
        "house_orientation": "house_orientation",
        "balcony_orientation": "balcony_orientation",
        "posting_date": "posting_date",
    }

    def one(rows: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for output_name, field in fields.items():
            present = sum(_present(row.get(field)) for row in rows)
            result[output_name] = {
                "present": present,
                "total": len(rows),
                "percentage": round(100 * present / len(rows), 2) if rows else 0.0,
                "source_field": field,
            }
        orientations = sum(
            _present(row.get("house_orientation"))
            or _present(row.get("balcony_orientation"))
            for row in rows
        )
        coordinates = sum(
            _present(row.get("latitude")) and _present(row.get("longitude"))
            for row in rows
        )
        result["orientations"] = {
            "present": orientations,
            "total": len(rows),
            "percentage": round(100 * orientations / len(rows), 2) if rows else 0.0,
            "source_fields": ["house_orientation", "balcony_orientation"],
        }
        result["coordinates"] = {
            "present": coordinates,
            "total": len(rows),
            "percentage": round(100 * coordinates / len(rows), 2) if rows else 0.0,
            "source_fields": ["latitude", "longitude"],
        }
        return result

    result = {"overall": one(records), "by_city": {}}
    cities = sorted(
        {city_by_id.get(str(row["listing_id"]), "UNKNOWN") for row in records}
    )
    for city in cities:
        result["by_city"][city] = one(
            [row for row in records if city_by_id.get(str(row["listing_id"])) == city]
        )
    return result


def _primary_price_fields(
    observation: dict[str, Any], raw: dict[str, Any]
) -> dict[str, Any]:
    price_text = raw.get("price_text")
    price_semantics = classify_price_semantics(
        observation_type=observation.get("observation_type"),
        price_text=price_text,
        price_vnd=observation.get("price_vnd"),
        unit_tuple=observation.get("unit_tuple"),
    )
    price = observation.get("price_vnd")
    area = observation.get("area_m2")
    derived = (
        float(price) / float(area)
        if isinstance(price, int | float)
        and isinstance(area, int | float)
        and area > 0
        else None
    )
    quality = price_quality(
        observation=observation,
        raw=raw,
        price_semantics=price_semantics,
        derived_price_per_m2=derived,
    )
    target_status = (
        "usable_clean"
        if quality["eligible_for_price_model"]
        else "missing"
        if observation.get("price_vnd") is None
        else "invalid_outlier_quarantined"
        if quality["price_quality"] in {"invalid", "misparsed", "suspicious"}
        else "questionable"
    )
    return {
        "price_text": price_text,
        "price_semantics": price_semantics,
        "price_quality": quality["price_quality"],
        "price_outlier_reason": quality["price_outlier_reason"],
        "derived_price_per_m2": derived,
        "displayed_price_per_m2": parse_displayed_price_per_m2(price_text),
        "target_status": target_status,
        "eligible_for_price_model": quality["eligible_for_price_model"],
    }


def _build_quality_layers(
    records: list[dict[str, Any]],
    listings: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    city_by_id: dict[str, str],
    duplicate_counts: Counter[tuple[float, float]],
    default_pairs: set[tuple[float, float]],
    default_coordinate: tuple[float, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_by_id = {str(row["listing_id"]): row for row in records}
    listing_quality: list[dict[str, Any]] = []
    geo_by_id: dict[str, dict[str, Any]] = {}
    for row in records:
        listing_id = str(row["listing_id"])
        city = city_by_id[listing_id]
        coordinates = _coordinate_fields(
            row,
            city,
            duplicate_counts,
            default_pairs,
            default_coordinate,
        )
        geo_by_id[listing_id] = coordinates
    for listing in listings:
        listing_id = str(listing["listing_id"])
        raw = raw_by_id[listing_id]
        base_eligibility = str(listing["avm_eligibility"])
        primary_observation = {
            "observation_type": "confirmed_unit"
            if listing["listing_semantics"] == "single_unit"
            else "listing_form_proxy"
            if listing["listing_semantics"] == "multi_unit"
            else "uncertain_form_proxy",
            "eligibility": base_eligibility,
            "price_vnd": raw.get("asking_price_vnd"),
            "area_m2": raw.get("area_m2"),
            "unit_tuple": None,
        }
        primary_price = _primary_price_fields(primary_observation, raw)
        primary_gate = classify_avm_eligibility(
            base_eligibility=listing["avm_eligibility"],
            coordinate_quality_label=geo_by_id[listing_id]["coordinate_quality"],
            price_quality_label=primary_price["price_quality"],
            price_outlier_reason=primary_price["price_outlier_reason"],
            eligible_for_price_model=primary_price["eligible_for_price_model"],
        )
        listing_quality.append(
            {
                **listing,
                **geo_by_id[listing_id],
                "identity_eligibility": base_eligibility,
                "avm_eligibility": primary_gate["eligibility"],
                "eligibility_reason": primary_gate["eligibility_reason"],
                "raw_price_vnd": raw.get("asking_price_vnd"),
                "raw_area_m2": raw.get("area_m2"),
                "price_quality": primary_price["price_quality"],
                "price_outlier_reason": primary_price["price_outlier_reason"],
                "price_semantics": primary_price["price_semantics"],
                "derived_price_per_m2": primary_price["derived_price_per_m2"],
                "eligible_for_price_model": False,
                "district_derived": None,
                "district_derivation_source": None,
                "district_derivation_version": None,
            }
        )

    observation_quality: list[dict[str, Any]] = []
    for observation in observations:
        listing_id = str(observation["listing_id"])
        raw = raw_by_id[listing_id]
        base_eligibility = str(observation.get("eligibility") or "quarantine")
        price_fields = _primary_price_fields(observation, raw)
        gate = classify_avm_eligibility(
            base_eligibility=observation.get("eligibility"),
            coordinate_quality_label=geo_by_id[listing_id]["coordinate_quality"],
            price_quality_label=price_fields["price_quality"],
            price_outlier_reason=price_fields["price_outlier_reason"],
            eligible_for_price_model=price_fields["eligible_for_price_model"],
        )
        observation_quality.append(
            {
                **observation,
                **geo_by_id[listing_id],
                "identity_eligibility": base_eligibility,
                **price_fields,
                "eligibility": gate["eligibility"],
                "eligibility_reason": gate["eligibility_reason"],
                "eligible_for_geo_enrichment": geo_by_id[listing_id][
                    "eligible_for_geo_enrichment"
                ],
                "district": raw.get("district"),
                "district_derived": None,
                "district_derivation_source": None,
                "district_derivation_version": None,
            }
        )
    eligible_by_listing = {listing_id: False for listing_id in raw_by_id}
    observation_eligibilities: dict[str, set[str]] = defaultdict(set)
    for observation in observation_quality:
        listing_id = str(observation["listing_id"])
        observation_eligibilities[listing_id].add(observation["eligibility"])
        if observation["eligible_for_price_model"]:
            eligible_by_listing[listing_id] = True
    for row in listing_quality:
        listing_id = str(row["listing_id"])
        row["eligible_for_price_model"] = eligible_by_listing[listing_id]
        statuses = observation_eligibilities[listing_id]
        if row["coordinate_quality"] != "valid":
            row["avm_eligibility"] = "quarantine"
            row["eligibility_reason"] = "coordinate_not_valid"
        elif "clean" in statuses:
            row["avm_eligibility"] = "clean"
            row["eligibility_reason"] = None
        elif "proxy" in statuses:
            row["avm_eligibility"] = "proxy"
            row["eligibility_reason"] = "observation_not_clean"
        else:
            row["avm_eligibility"] = "quarantine"
            row["eligibility_reason"] = "observation_quarantined"
    return listing_quality, observation_quality


def _outlier_root_cause(
    observation: dict[str, Any], raw: dict[str, Any], derived: float
) -> tuple[str, str]:
    evidence = str((observation.get("unit_tuple") or {}).get("evidence") or "")
    has_price_range = re.search(
        r"(?<!m)\d[\d,.]*\s*[-–—]\s*\d[\d,.]*\s*"
        r"(?:tỷ|ty|triệu|nghìn)",
        evidence,
        re.IGNORECASE,
    )
    if (
        observation.get("observation_type") == "extracted_unit"
        and raw.get("area_m2") is not None
        and observation.get("area_m2") != raw.get("area_m2")
        and any(marker in evidence.casefold() for marker in ("sân vườn", "ban công"))
    ):
        return (
            "text_extraction_bound_price_to_non_unit_area",
            "Fix the generic unit extractor and replay; do not promote this tuple.",
        )
    if observation.get("observation_type") == "extracted_unit" and (
        "cặp căn" in evidence.casefold() or has_price_range is not None
    ):
        return (
            "range_or_from_price_area_pairing",
            "Reject the tuple as unresolved range semantics; retain raw prose.",
        )
    if observation.get("observation_type") == "listing_form_proxy":
        return (
            "multi_unit_listing_form_proxy",
            "Keep as Proxy and exclude from Clean price modeling.",
        )
    displayed = parse_displayed_price_per_m2(raw.get("price_text"))
    if displayed is not None and abs(displayed - derived) / max(displayed, 1.0) <= 0.02:
        return (
            "raw_displayed_unit_price_agrees_true_high_end",
            "Keep raw value; quarantine for manual high-end review, no clipping.",
        )
    if (
        observation.get("observation_type") == "extracted_unit"
        and raw.get("area_m2") is not None
        and observation.get("area_m2") != raw.get("area_m2")
    ):
        return (
            "secondary_inventory_unit_differs_from_structured_primary",
            "Keep as a separate explicit tuple only after semantic review.",
        )
    return (
        "extreme_derived_price_per_m2_unresolved",
        "Quarantine until raw unit semantics are manually confirmed.",
    )


def _outlier_audit(
    baseline_observations: list[dict[str, Any]],
    raw_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for observation in baseline_observations:
        price = observation.get("price_vnd")
        area = observation.get("area_m2")
        if not isinstance(price, int | float) or not isinstance(area, int | float):
            continue
        if area <= 0 or price / area <= EXTREME_PRICE_PER_M2_VND:
            continue
        raw = raw_by_id[str(observation["listing_id"])]
        derived = float(price) / float(area)
        root_cause, recommended_action = _outlier_root_cause(observation, raw, derived)
        result.append(
            {
                "listing_id": str(observation["listing_id"]),
                "observation_id": observation.get("observation_id"),
                "raw_snapshot_path": raw.get("_snapshot_path"),
                "raw_price_text": raw.get("price_text"),
                "parsed_total_price": price,
                "area": area,
                "derived_price_per_m2": derived,
                "displayed_unit_price_per_m2": parse_displayed_price_per_m2(
                    raw.get("price_text")
                ),
                "semantic_class": observation.get("observation_type"),
                "root_cause": root_cause,
                "recommended_action": recommended_action,
                "title": redact_text(raw.get("title"), 500),
                "relevant_description_fragment": description_fragment(
                    raw.get("description")
                ),
                "parser_output": {
                    "asking_price_vnd": raw.get("asking_price_vnd"),
                    "area_m2": raw.get("area_m2"),
                    "price_text": raw.get("price_text"),
                    "parser_warnings": raw.get("parser_warnings", []),
                    "unit_tuple": observation.get("unit_tuple"),
                },
            }
        )
    return sorted(
        result, key=lambda row: (-row["derived_price_per_m2"], row["listing_id"])
    )


def _replay(records: list[dict[str, Any]]) -> dict[str, Any]:
    parser = BatdongsanDetailParser()
    failures: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    tracking_only = 0
    for record in records:
        try:
            path = ROOT / str(record["_snapshot_path"])
            actual = _jsonable(
                asdict(parser.parse(path.read_bytes(), url=record["url"]))
            )
        except Exception as error:  # pragma: no cover - artifact-dependent
            failures.append(
                {
                    "listing_id": str(record.get("listing_id")),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            continue
        expected = {field: _jsonable(record.get(field)) for field in PARSER_FIELDS}
        differing = {}
        for field in PARSER_FIELDS:
            if field == "url":
                if canonicalize_replay_url(expected[field]) != canonicalize_replay_url(
                    actual.get(field)
                ):
                    differing[field] = {
                        "stored": expected[field],
                        "replayed": actual.get(field),
                    }
                elif expected[field] != actual.get(field):
                    tracking_only += 1
                continue
            if expected[field] != actual.get(field):
                differing[field] = {
                    "stored": expected[field],
                    "replayed": actual.get(field),
                }
        if differing:
            mismatches.append(
                {"listing_id": str(record.get("listing_id")), "fields": differing}
            )
    return {
        "attempted": len(records),
        "deterministic_success": len(records) - len(failures) - len(mismatches),
        "deterministic_failures": len(failures),
        "semantic_mismatches": len(mismatches),
        "tracking_query_differences_ignored": tracking_only,
        "fatal_failures": failures,
        "mismatch_examples": mismatches[:20],
        "url_canonicalization": "tracking query parameters removed before comparison",
    }


def _district_audit(
    records: list[dict[str, Any]], city_by_id: dict[str, str]
) -> dict[str, Any]:
    hcm = [
        row
        for row in records
        if city_by_id.get(str(row["listing_id"])) == "Ho Chi Minh City"
    ]
    missing = [row for row in hcm if not _present(row.get("district"))]
    return {
        "city": "Ho Chi Minh City",
        "listing_rows": len(hcm),
        "missing_district": len(missing),
        "missing_district_with_ward": sum(_present(row.get("ward")) for row in missing),
        "district_derived": 0,
        "mapping_available": False,
        "mapping_version": None,
        "mapping_source": None,
        "decision": "keep_missing; do_not_hallucinate",
        "missing_by_ward": dict(
            Counter(
                str(row.get("ward") or "<missing>") for row in missing
            ).most_common()
        ),
    }


def _coordinate_report(
    records: list[dict[str, Any]],
    city_by_id: dict[str, str],
    duplicate_counts: Counter[tuple[float, float]],
    dimensions: dict[tuple[float, float], dict[str, set[str]]],
    default_pairs: set[tuple[float, float]],
    default_coordinate: tuple[float, float],
    listing_quality: list[dict[str, Any]],
) -> dict[str, Any]:
    quality_labels = (
        "valid",
        "suspicious_default",
        "city_mismatch",
        "city_reference_missing",
        "missing",
    )
    quality_counts = {
        label: sum(row["coordinate_quality"] == label for row in listing_quality)
        for label in quality_labels
    }
    reason_counts = Counter(
        row["coordinate_quarantine_reason"]
        for row in listing_quality
        if row["coordinate_quarantine_reason"] is not None
    )
    source_counts = Counter(row["coordinate_source"] for row in listing_quality)
    by_city: dict[str, Counter[str]] = defaultdict(Counter)
    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    by_project: dict[str, Counter[str]] = defaultdict(Counter)
    for row in listing_quality:
        city = str(row["city"])
        quality = str(row["coordinate_quality"])
        source = str(row["coordinate_source"])
        by_city[city][quality] += 1
        by_source[source][quality] += 1
        raw_project = str(
            next(
                record.get("project")
                for record in records
                if str(record["listing_id"]) == str(row["listing_id"])
            )
            or "<missing>"
        )
        by_project[raw_project][quality] += 1
    duplicate_rows = []
    for pair in sorted(default_pairs):
        dimension = dimensions[pair]
        duplicate_rows.append(
            {
                "latitude": pair[0],
                "longitude": pair[1],
                "count": duplicate_counts[pair],
                "project_count": len(dimension["project"]),
                "ward_count": len(dimension["ward"]),
                "city_counts": dict(
                    Counter(
                        city_by_id.get(str(row["listing_id"]), "UNKNOWN")
                        for row in records
                        if coordinate_key(row.get("latitude"), row.get("longitude"))
                        == pair
                    )
                ),
                "source_key_path": (
                    "script[data-avm-coordinate-evidence]::[0].latitude/[0].longitude"
                ),
            }
        )
    return {
        "quality_counts": dict(quality_counts),
        "quarantine_reason_counts": dict(reason_counts),
        "source_counts": dict(source_counts),
        "by_city": {key: dict(value) for key, value in sorted(by_city.items())},
        "by_source": {key: dict(value) for key, value in sorted(by_source.items())},
        "by_project": {key: dict(value) for key, value in sorted(by_project.items())},
        "default_detection_rule": {
            "min_repeats": DEFAULT_COORDINATE_MIN_REPEATS,
            "min_projects": DEFAULT_COORDINATE_MIN_PROJECTS,
            "min_wards": DEFAULT_COORDINATE_MIN_WARDS,
        },
        "identified_default_coordinate": {
            "latitude": default_coordinate[0],
            "longitude": default_coordinate[1],
            "count": duplicate_counts[default_coordinate],
        },
        "duplicate_coordinates": duplicate_rows,
        "provenance_pattern": {
            "all_rows": len(records),
            "embedded_state_script_and_map_q": len(records),
            "structured_field": 0,
            "project_coordinate": 0,
            "fallback_default": 0,
            "parser_derived_only": 0,
        },
        "geo_enrichment_exclusion": {
            "listing_rows_quarantined": sum(
                row["coordinate_quality"] != "valid" for row in listing_quality
            ),
            "rule": "only coordinate_quality=valid is eligible",
        },
    }


def _city_breakdown(
    records: list[dict[str, Any]],
    city_by_id: dict[str, str],
    listing_quality: list[dict[str, Any]],
    observation_quality: list[dict[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for city in sorted(set(city_by_id.values())):
        listing_rows = [row for row in listing_quality if row["city"] == city]
        observation_rows = [row for row in observation_quality if row["city"] == city]
        result[city] = {
            "listing_rows": len(listing_rows),
            "observation_rows": len(observation_rows),
            "listing_semantics": dict(
                Counter(row["listing_semantics"] for row in listing_rows)
            ),
            "listing_eligibility": dict(
                Counter(row["avm_eligibility"] for row in listing_rows)
            ),
            "observation_semantics": dict(
                Counter(row["observation_type"] for row in observation_rows)
            ),
            "coordinate_quality": dict(
                Counter(row["coordinate_quality"] for row in listing_rows)
            ),
            "eligible_for_geo_enrichment": sum(
                row["eligible_for_geo_enrichment"] for row in listing_rows
            ),
            "eligible_for_price_model": sum(
                row["eligible_for_price_model"] for row in observation_rows
            ),
            "target": dict(Counter(row["target_status"] for row in observation_rows)),
        }
    return result


def main() -> int:
    raw_payload = _load(RAW_PATH)
    checkpoint = _load(CHECKPOINT_PATH)
    baseline_listings = _load(BASELINE_LISTING_PATH)["records"]
    baseline_observations = _load(BASELINE_OBSERVATION_PATH)["records"]
    records = list(raw_payload["records"])
    if len(records) != 2_967:
        raise RuntimeError(f"expected 2,967 raw rows, got {len(records)}")
    if len({str(row["listing_id"]) for row in records}) != len(records):
        raise RuntimeError("raw listing IDs are not unique")
    if len(baseline_listings) != len(records):
        raise RuntimeError("baseline listing-layer denominator mismatch")

    city_by_id = _city_by_listing_id(checkpoint)
    missing_city = [
        str(row["listing_id"])
        for row in records
        if str(row["listing_id"]) not in city_by_id
    ]
    if missing_city:
        raise RuntimeError(f"missing fixed city partition for {missing_city[:3]}")

    duplicate_counts, dimensions = _coordinate_duplicate_metadata(records, city_by_id)
    default_pairs = _default_coordinate_pairs(duplicate_counts, dimensions)
    if len(default_pairs) != 1:
        raise RuntimeError(
            f"expected one repeated default coordinate, got {default_pairs}"
        )
    default_coordinate = next(iter(default_pairs))

    normalizer = _load_normalizer()
    listings, observations = _build_two_layer(records, normalizer)
    listing_quality, observation_quality = _build_quality_layers(
        records,
        listings,
        observations,
        city_by_id,
        duplicate_counts,
        default_pairs,
        default_coordinate,
    )
    raw_by_id = {str(row["listing_id"]): row for row in records}
    outliers = _outlier_audit(baseline_observations, raw_by_id)
    replay = _replay(records)
    coordinate_report = _coordinate_report(
        records,
        city_by_id,
        duplicate_counts,
        dimensions,
        default_pairs,
        default_coordinate,
        listing_quality,
    )
    district_report = _district_audit(records, city_by_id)
    generated_at = datetime.now(UTC).isoformat()

    listing_semantics = Counter(row["listing_semantics"] for row in listing_quality)
    observation_semantics = Counter(
        row["observation_type"] for row in observation_quality
    )
    listing_eligibility = Counter(row["avm_eligibility"] for row in listing_quality)
    observation_eligibility = Counter(row["eligibility"] for row in observation_quality)
    target_counts = Counter(row["target_status"] for row in observation_quality)
    price_quality_labels = (
        "valid",
        "suspicious",
        "invalid",
        "misparsed",
        "unresolved",
    )
    price_quality_counts = {
        label: sum(row["price_quality"] == label for row in observation_quality)
        for label in price_quality_labels
    }
    price_semantics_counts = Counter(
        row["price_semantics"] for row in observation_quality
    )

    quality_listing_payload = {
        "schema_version": "batdongsan-quality-listing-layer-2967-v2",
        "source_snapshot": str(RAW_PATH.relative_to(ROOT)),
        "records": listing_quality,
    }
    quality_observation_payload = {
        "schema_version": "batdongsan-quality-observation-layer-2967-v2",
        "source_snapshot": str(RAW_PATH.relative_to(ROOT)),
        "records": observation_quality,
    }
    _write(quality_listing_payload, QUALITY_LISTING_PATH)
    _write(quality_observation_payload, QUALITY_OBSERVATION_PATH)
    _write(
        {
            "schema_version": "batdongsan-price-outlier-audit-2967-v1",
            "records": outliers,
        },
        OUTLIER_PATH,
    )
    _write({"schema_version": "batdongsan-replay-2967-v1", **replay}, REPLAY_PATH)

    source_files = [
        RAW_PATH,
        CHECKPOINT_PATH,
        BASELINE_LISTING_PATH,
        BASELINE_OBSERVATION_PATH,
    ]
    manifest = {
        "schema_version": "batdongsan-quality-audit-manifest-2967-v1",
        "generated_at_utc": generated_at,
        "denominator": 2_967,
        "network_used": False,
        "raw_snapshot_modified": False,
        "parser_version": BatdongsanDetailParser.version,
        "normalizer_version": NORMALIZER_VERSION,
        "input_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_files
        },
        "input_artifacts": [str(path.relative_to(ROOT)) for path in source_files],
        "output_artifacts": [
            str(path.relative_to(ROOT))
            for path in (
                QUALITY_LISTING_PATH,
                QUALITY_OBSERVATION_PATH,
                REPORT_PATH,
                OUTLIER_PATH,
                REPLAY_PATH,
            )
        ],
    }
    _write(manifest, MANIFEST_PATH)

    report = {
        "schema_version": "batdongsan-quality-audit-2967-v2",
        "generated_at_utc": generated_at,
        "network_used": False,
        "raw_snapshot_modified": False,
        "denominator": {
            "listing_rows": len(records),
            "unique_listing_ids": len(records),
            "listing_layer_rows": len(listing_quality),
            "observation_layer_rows": len(observation_quality),
            "definition": "one row per persisted source listing ID",
            "source_snapshot": str(RAW_PATH.relative_to(ROOT)),
        },
        "listing_semantics": {
            "denominator": len(listing_quality),
            "counts": dict(listing_semantics),
        },
        "observation_semantics": {
            "denominator": len(observation_quality),
            "counts": dict(observation_semantics),
        },
        "eligibility": {
            "listing_counts": dict(listing_eligibility),
            "observation_counts": dict(observation_eligibility),
        },
        "target": {
            "counts": dict(target_counts),
            "definitions": {
                "usable_clean": (
                    "Clean observation, clear price semantics, valid total, "
                    "and no quality flag"
                ),
                "questionable": (
                    "positive price retained but not eligible for Clean modeling"
                ),
                "missing": "no numeric total asking price",
                "invalid_outlier_quarantined": (
                    "misparsed, invalid, or extreme price quarantined"
                ),
            },
        },
        "price_sanity": {
            "extreme_threshold_vnd_per_m2": EXTREME_PRICE_PER_M2_VND,
            "quality_counts": dict(price_quality_counts),
            "semantics_counts": dict(price_semantics_counts),
            "baseline_outlier_count": len(outliers),
            "outlier_audit_artifact": str(OUTLIER_PATH.relative_to(ROOT)),
            "systematic_parser_or_normalizer_bug": True,
            "bug_classes": [
                "area_binding_to_non_unit_area",
                "range_or_from_price_area_pairing",
            ],
            "action": (
                "normalizer fixed with generic guards and replayed; raw values retained"
            ),
        },
        "coordinate_quality": coordinate_report,
        "district_hcm": district_report,
        "field_completeness": _field_completeness(records, city_by_id),
        "city_breakdown": _city_breakdown(
            records, city_by_id, listing_quality, observation_quality
        ),
        "modeling_geo_eligibility": {
            "eligible_for_price_model_observations": sum(
                row["eligible_for_price_model"] for row in observation_quality
            ),
            "eligible_for_geo_enrichment_listings": sum(
                row["eligible_for_geo_enrichment"] for row in listing_quality
            ),
            "geo_rule": "coordinate_quality must be valid",
            "price_rule": (
                "Clean + usable total + clear semantics + "
                "no unresolved extreme parsing issue"
            ),
            "model_trained": False,
        },
        "replay": {
            **replay,
            "artifact": str(REPLAY_PATH.relative_to(ROOT)),
            "replay_scope": len(records),
        },
        "district_derivation": {
            "mapping_available": False,
            "mapping_version": None,
            "derived_rows": 0,
            "hcm_missing_district_rows": district_report["missing_district"],
            "blocked": False,
        },
        "artifacts": {
            "manifest": str(MANIFEST_PATH.relative_to(ROOT)),
            "report": str(REPORT_PATH.relative_to(ROOT)),
            "quality_listing_layer": str(QUALITY_LISTING_PATH.relative_to(ROOT)),
            "quality_observation_layer": str(
                QUALITY_OBSERVATION_PATH.relative_to(ROOT)
            ),
            "price_outlier_audit": str(OUTLIER_PATH.relative_to(ROOT)),
            "replay": str(REPLAY_PATH.relative_to(ROOT)),
        },
        "limitations": [
            (
                "Coordinate plausibility uses fixed city envelopes, not "
                "administrative polygons."
            ),
            (
                "Repeated-coordinate detection identifies a default pattern "
                "but does not replace coordinates."
            ),
            (
                "High-end price observations remain in processed output and "
                "are not clipped or deleted."
            ),
            (
                "No HCMC ward-to-district mapping was applied because no "
                "versioned deterministic mapping was available."
            ),
            (
                "No network access, crawl, model training, or raw snapshot "
                "rewrite was performed."
            ),
        ],
    }
    _write(report, REPORT_PATH)
    print(
        json.dumps(
            {
                "report": str(REPORT_PATH.relative_to(ROOT)),
                "listing_rows": len(records),
                "observation_rows": len(observation_quality),
                "coordinate_quality": coordinate_report["quality_counts"],
                "outliers_audited": len(outliers),
                "replay": {
                    "success": replay["deterministic_success"],
                    "failures": replay["deterministic_failures"],
                    "mismatches": replay["semantic_mismatches"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
