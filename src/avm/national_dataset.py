"""Freeze audited Batdongsan observations and build conservative AVM inputs."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from avm.geo.cache import normalize_coordinate
from avm.geo.pipeline import FEATURE_FIELDS
from avm.timestamp_evidence import (
    VERIFIED_TIMESTAMP_PROVENANCE,
    evaluate_timestamp_evidence,
    parse_timestamp_evidence,
    timestamp_evidence_summary,
)

VERSION = "batdongsan-national-avm-v1.6"
ROOT = Path(__file__).resolve().parents[2]
MATCH_TITLE_JACCARD = 0.85
REVIEW_TITLE_JACCARD = 0.45
STOPWORDS = {"ban", "can", "ho", "gia", "ty", "m2", "chinh", "chu", "gap"}


def _fold(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("đ", "d")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _tokens(value: object) -> set[str]:
    return set(_fold(value).split()) - STOPWORDS


def _similarity(left: object, right: object) -> float:
    a, b = _tokens(left), _tokens(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("records"), list):
        raise ValueError(f"Expected records artifact: {path}")
    return value


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stable_read(path: Path) -> tuple[bytes, str]:
    first = path.read_bytes()
    second = path.read_bytes()
    if _digest(first) != _digest(second):
        raise RuntimeError(f"Input changed during freeze: {path}")
    return first, _digest(first)


def _explicit_project_ids(candidates: dict[str, Any]) -> dict[str, set[str]]:
    by_listing: dict[str, set[str]] = defaultdict(set)
    for candidate in candidates.get("candidates", []):
        project_id = str(candidate["source_project_id"])
        for evidence in candidate.get("evidence", []):
            stem = Path(str(evidence.get("snapshot_path", ""))).stem
            match = re.match(r"(\d+)", stem)
            if match:
                by_listing[match.group(1)].add(project_id)
    return by_listing


def build_dataset(
    *,
    raw_path: Path,
    quality_listing_path: Path,
    quality_observation_path: Path,
    candidates_path: Path,
    project_records_path: Path,
    output_dir: Path,
    observed_at: str | None = None,
    geo_cache_path: Path | None = None,
    identity_review_path: Path | None = None,
    timestamp_evidence_path: Path | None = None,
) -> dict[str, Any]:
    """Build a frozen cohort; uncertain identity and time stay explicit."""

    if observed_at is not None:
        raise ValueError(
            "--observed-at is disabled for national datasets; use per-listing "
            "--timestamp-evidence with an independent source record"
        )

    inputs = {
        "raw": raw_path,
        "quality_listing": quality_listing_path,
        "quality_observation": quality_observation_path,
        "project_candidates": candidates_path,
        "project_records": project_records_path,
    }
    if identity_review_path is not None:
        inputs["identity_review"] = identity_review_path
    if timestamp_evidence_path is not None:
        inputs["timestamp_evidence"] = timestamp_evidence_path
    contents = {name: _stable_read(path) for name, path in inputs.items()}
    payloads = {name: json.loads(content) for name, (content, _) in contents.items()}
    raw_by_id = {str(row["listing_id"]): row for row in payloads["raw"]["records"]}
    listing_by_id = {
        str(row["listing_id"]): row for row in payloads["quality_listing"]["records"]
    }
    if timestamp_evidence_path is not None:
        raw_ids = [str(row["listing_id"]) for row in payloads["raw"]["records"]]
        listing_ids = [
            str(row["listing_id"]) for row in payloads["quality_listing"]["records"]
        ]
        if len(raw_ids) != len(set(raw_ids)):
            raise ValueError(
                "Duplicate listing IDs in raw artifact with timestamp evidence"
            )
        if len(listing_ids) != len(set(listing_ids)):
            raise ValueError(
                "Duplicate listing IDs in quality listing artifact with timestamp "
                "evidence"
            )
    observations = payloads["quality_observation"]["records"]
    ids = [str(row["observation_id"]) for row in observations]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate observation IDs in quality artifact")
    missing = {str(row["listing_id"]) for row in observations} - (
        raw_by_id.keys() & listing_by_id.keys()
    )
    if missing:
        raise ValueError(f"Quality IDs missing raw/listing rows: {sorted(missing)[:5]}")
    timestamp_evidence_sha: str | None = None
    timestamp_evidence_by_listing: dict[str, dict[str, Any]] = {}
    timestamp_evidence_results: dict[str, dict[str, Any]] = {}
    if timestamp_evidence_path is not None:
        evidence_bytes, timestamp_evidence_sha = contents["timestamp_evidence"]
        timestamp_evidence_by_listing = parse_timestamp_evidence(evidence_bytes)
        timestamp_evidence_results = evaluate_timestamp_evidence(
            raw_by_id,
            timestamp_evidence_by_listing,
            workspace_root=ROOT,
        )
        rejected = {
            listing_id: result["status"]
            for listing_id, result in timestamp_evidence_results.items()
            if result["status"] not in {"verified", "crawler_time_agrees"}
        }
        if rejected:
            raise ValueError(
                "Timestamp evidence failed closed for listing(s): "
                f"{dict(list(list(rejected.items())[:10]))}"
            )
    explicit_ids = _explicit_project_ids(payloads["project_candidates"])
    details = {
        str(row["source_project_id"]): row
        for row in payloads["project_records"].get("detail_records", [])
    }
    registry: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    raw_frozen: dict[str, dict[str, Any]] = {}
    for obs in observations:
        listing_id = str(obs["listing_id"])
        raw = raw_by_id[listing_id]
        snapshot_path = raw.get("_snapshot_path")
        snapshot_file = (
            ROOT / str(snapshot_path).replace("\\", "/") if snapshot_path else None
        )
        row_observed_at = None
        row_time_source = "snapshot_file_mtime_provisional"
        evidence_result = timestamp_evidence_results.get(listing_id)
        if raw.get("crawl_time"):
            parsed_crawl_time = datetime.fromisoformat(
                str(raw["crawl_time"]).replace("Z", "+00:00")
            )
            if parsed_crawl_time.tzinfo is None:
                raise ValueError(f"Naive crawl_time for listing {listing_id}")
            row_observed_at = parsed_crawl_time.astimezone(UTC).isoformat()
            row_time_source = "crawler_acquisition_time"
        elif (
            evidence_result is not None
            and evidence_result["status"] == "verified"
        ):
            row_observed_at = evidence_result["acquired_at_utc"]
            row_time_source = VERIFIED_TIMESTAMP_PROVENANCE
        if row_observed_at is None and snapshot_file and snapshot_file.exists():
            row_observed_at = datetime.fromtimestamp(
                snapshot_file.stat().st_mtime, UTC
            ).isoformat()
        raw_frozen[listing_id] = raw
        project_name = raw.get("project")
        project_key = _fold(project_name)
        candidate_ids = explicit_ids.get(listing_id, set())
        source_project_id = (
            next(iter(candidate_ids)) if len(candidate_ids) == 1 else None
        )
        project_id = f"batdongsan:pj{source_project_id}" if source_project_id else None
        if project_id:
            entry = registry.setdefault(
                project_id,
                {
                    "project_id": project_id,
                    "source_project_id": source_project_id,
                    "aliases": set(),
                    "cities": set(),
                    "districts": set(),
                    "wards": set(),
                    "source_project_record": details.get(source_project_id),
                    "listing_support": 0,
                    "listing_ids": set(),
                    "match_confidence": 1.0,
                    "match_method": "explicit_project_href",
                },
            )
            if project_name:
                entry["aliases"].add(str(project_name))
            for field, value in (
                ("cities", obs.get("city")),
                ("districts", obs.get("district") or raw.get("district")),
                ("wards", raw.get("ward")),
            ):
                if value:
                    entry[field].add(str(value))
            if listing_id not in entry["listing_ids"]:
                entry["listing_ids"].add(listing_id)
                entry["listing_support"] += 1
        point = (
            normalize_coordinate(obs.get("latitude"), obs.get("longitude"))
            if obs.get("coordinate_quality") == "valid"
            else None
        )
        original_eligibility = str(obs.get("eligibility", "quarantine")).lower()
        target_quality = (
            "clean" if obs.get("target_status") == "usable_clean" else "unresolved"
        )
        rows.append(
            {
                "observation_id": str(obs["observation_id"]),
                "source": "batdongsan",
                "source_listing_id": listing_id,
                "observed_at": row_observed_at,
                "observed_at_provenance": row_time_source,
                "timestamp_evidence_status": (
                    evidence_result["status"] if evidence_result else "not_provided"
                ),
                "timestamp_evidence_source": (
                    evidence_result.get("evidence_source") if evidence_result else None
                ),
                "timestamp_evidence_snapshot_sha256": (
                    evidence_result.get("snapshot_sha256") if evidence_result else None
                ),
                "timestamp_evidence_input_sha256": timestamp_evidence_sha,
                "city": obs.get("city"),
                "district": obs.get("district") or raw.get("district"),
                "ward": raw.get("ward"),
                "avm_eligibility": original_eligibility,
                "quality_eligibility": original_eligibility,
                "identity_eligibility": str(
                    obs.get("identity_eligibility", original_eligibility)
                ),
                "target_quality": target_quality,
                "asking_price_vnd": obs.get("price_vnd"),
                "area_m2": obs.get("area_m2"),
                "bedrooms": raw.get("bedrooms"),
                "bathrooms": raw.get("bathrooms"),
                "project_name_raw": project_name,
                "project_name_key": project_key or None,
                "project_id": project_id,
                "project_match_method": "explicit_project_href"
                if project_id
                else "unresolved",
                "project_match_confidence": 1.0 if project_id else 0.0,
                "project_metadata": details.get(source_project_id),
                "geo_point_id": point.geo_point_id if point else None,
                "geo_status": "cache_or_enrichment_pending"
                if point
                else "coordinate_quarantined",
                "coordinate_quality": obs.get("coordinate_quality"),
                "latitude": obs.get("latitude"),
                "longitude": obs.get("longitude"),
                "property_cluster_id": f"bds:listing:{listing_id}",
                "property_cluster_confidence": 0.5,
                "identity_status": "singleton_unverified",
                "title_for_identity": raw.get("title"),
                "floor_for_identity": raw.get("floor"),
                "tower_for_identity": raw.get("building_tower"),
                "provenance": {
                    "raw_snapshot_path": snapshot_path,
                    "raw_parser_version": raw.get("parser_version"),
                    "quality_observation_id": obs["observation_id"],
                    "quality_listing_id": listing_id,
                    "project_evidence": sorted(candidate_ids),
                    "timestamp_evidence": evidence_result,
                },
            }
        )

    edges = _identity_edges(rows)
    if identity_review_path is not None:
        _apply_identity_review(
            rows, edges, payloads["identity_review"].get("records", [])
        )
    pending_ids = {
        listing_id
        for edge in edges
        if edge["human_review"] == "PENDING"
        for listing_id in edge["listing_ids"]
    }
    possible_ids = {
        listing_id
        for edge in edges
        if edge["human_review"] == "POSSIBLE"
        for listing_id in edge["listing_ids"]
    }
    for row in rows:
        if row["source_listing_id"] in pending_ids | possible_ids:
            row["identity_status"] = (
                "review_pending"
                if row["source_listing_id"] in pending_ids
                else "review_possible"
            )
            if row["avm_eligibility"] == "clean":
                row["avm_eligibility"] = "proxy"
        row.pop("title_for_identity")
        row.pop("floor_for_identity")
        row.pop("tower_for_identity")
    geo_hits, geo_cache_fingerprint = _join_geo_cache(rows, geo_cache_path)
    frozen_records = [raw_frozen[key] for key in sorted(raw_frozen)]
    frozen_raw_sha = _digest(
        json.dumps(frozen_records, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )
    version_hash = _digest(
        (
            frozen_raw_sha
            + contents["quality_listing"][1]
            + contents["quality_observation"][1]
            + contents["project_candidates"][1]
            + contents["project_records"][1]
            + (contents["identity_review"][1] if identity_review_path else "")
            + (timestamp_evidence_sha or "")
            + geo_cache_fingerprint
        ).encode("ascii")
    )[:12]
    version_dir = output_dir / f"{VERSION}-{version_hash}"
    if version_dir.exists():
        existing_report = _load(version_dir / "modeling_dataset.json")
        if len(existing_report["records"]) != len(rows):
            raise RuntimeError(f"Frozen output collision: {version_dir}")
        return {
            "output_dir": str(version_dir),
            **json.loads((version_dir / "report.json").read_text(encoding="utf-8")),
        }
    version_dir.mkdir(parents=True)
    timestamp_summary = timestamp_evidence_summary(
        rows, evidence_sha256=timestamp_evidence_sha
    )
    manifest = {
        "schema_version": VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "frozen_version": version_hash,
        "frozen_raw_sha256": frozen_raw_sha,
        "input_paths": {name: str(path) for name, path in inputs.items()},
        "input_sha256": {name: digest for name, (_, digest) in contents.items()},
        "geo_cache_fingerprint": geo_cache_fingerprint,
        "observed_at_provenance_counts": dict(
            Counter(row["observed_at_provenance"] for row in rows)
        ),
        "timestamp_evidence": timestamp_summary,
        "rows": len(rows),
        "unique_listings": len(raw_frozen),
        "network_used": False,
    }
    registry_rows = [
        {
            **entry,
            "listing_ids": sorted(entry["listing_ids"]),
            **{
                field: sorted(entry[field])
                for field in ("aliases", "cities", "districts", "wards")
            },
            "location_conflict": (
                len(entry["cities"]) > 1 or len(entry["districts"]) > 1
            ),
        }
        for entry in registry.values()
    ]
    report = {
        "schema_version": VERSION,
        "rows": len(rows),
        "unique_listings": len(raw_frozen),
        "by_city": {
            city: {
                "rows": sum(row["city"] == city for row in rows),
                "eligibility": dict(
                    Counter(
                        row["avm_eligibility"] for row in rows if row["city"] == city
                    )
                ),
            }
            for city in sorted({str(row["city"]) for row in rows})
        },
        "eligibility": dict(Counter(row["avm_eligibility"] for row in rows)),
        "explicit_project_matches": sum(row["project_id"] is not None for row in rows),
        "source_project_registry_rows": len(registry_rows),
        "project_location_conflicts": sum(
            entry["location_conflict"] for entry in registry_rows
        ),
        "project_records_joined": sum(
            row["project_metadata"] is not None for row in rows
        ),
        "geo_points_eligible": sum(row["geo_point_id"] is not None for row in rows),
        "geo_cache_hits": geo_hits,
        "geo_cache_fingerprint": geo_cache_fingerprint,
        "identity_candidate_edges": len(edges),
        "identity_review_pending": len(pending_ids),
        "identity_review_possible": len(possible_ids),
        "identity_excluded_listing_ids": len(pending_ids | possible_ids),
        "identity_reviewed_edges": sum(
            edge["human_review"] != "PENDING" for edge in edges
        ),
        "temporal_model_validation_ready": False,
        "observed_at_provenance_counts": dict(
            Counter(row["observed_at_provenance"] for row in rows)
        ),
        "timestamp_evidence": timestamp_summary,
        "limitations": [
            "Property clusters are provisional until manual edge review.",
            "Project facts are current source claims and unavailable in "
            "historical backtests.",
            (
                "GEO v4 cache covers all quality-gated points; features use the "
                "current OSM snapshot, not historical geography."
                if geo_hits == sum(row["geo_point_id"] is not None for row in rows)
                else "GEO points are quality gated; some cache joins remain pending."
            ),
            "Rows without crawler acquisition time remain provisional unless "
            "per-listing acquisition evidence matches listing ID, snapshot path, "
            "snapshot SHA256, and an explicit timezone.",
        ],
    }
    for name, value in {
        "frozen_raw.json": {"records": frozen_records},
        "modeling_dataset.json": {"records": rows},
        "clean.json": {
            "records": [row for row in rows if row["avm_eligibility"] == "clean"]
        },
        "proxy.json": {
            "records": [row for row in rows if row["avm_eligibility"] == "proxy"]
        },
        "quarantine.json": {
            "records": [row for row in rows if row["avm_eligibility"] == "quarantine"]
        },
        "project_alias_registry.json": {"records": registry_rows},
        "identity_review_queue.json": {"records": edges},
        "manifest.json": manifest,
        "report.json": report,
    }.items():
        (version_dir / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return {"output_dir": str(version_dir), **report}


def _identity_edges(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("identity_eligibility", row["quality_eligibility"]) != "clean":
            continue
        if not row["project_id"]:
            continue
        if row["area_m2"] is None or row["bedrooms"] is None:
            continue
        key = (row["project_id"], round(float(row["area_m2"]), 1), row["bedrooms"])
        buckets[key].append(row)
    edges: list[dict[str, Any]] = []
    for bucket in buckets.values():
        for index, left in enumerate(bucket):
            for right in bucket[index + 1 :]:
                if left["source_listing_id"] == right["source_listing_id"]:
                    continue
                similarity = _similarity(
                    left.get("title_for_identity"), right.get("title_for_identity")
                )
                same_tower_floor = all(
                    left.get(field) is not None and left.get(field) == right.get(field)
                    for field in ("tower_for_identity", "floor_for_identity")
                )
                if similarity < REVIEW_TITLE_JACCARD:
                    continue
                decision = (
                    "MATCH_CANDIDATE"
                    if same_tower_floor and similarity >= MATCH_TITLE_JACCARD
                    else "POSSIBLE"
                )
                edges.append(
                    {
                        "listing_ids": sorted(
                            (left["source_listing_id"], right["source_listing_id"])
                        ),
                        "project_id": left["project_id"],
                        "area_m2": left["area_m2"],
                        "bedrooms": left["bedrooms"],
                        "title_jaccard": round(similarity, 4),
                        "same_tower_floor": same_tower_floor,
                        "decision": decision,
                        "human_review": "PENDING",
                        "rule_version": VERSION,
                    }
                )
    return sorted(edges, key=lambda edge: (-edge["title_jaccard"], edge["listing_ids"]))


def _join_geo_cache(rows: list[dict[str, Any]], path: Path | None) -> tuple[int, str]:
    """Join only frozen GEO v4 point results; never reuse other schema versions."""

    if path is None or not path.exists():
        return 0, "none"
    point_ids = {row["geo_point_id"] for row in rows if row["geo_point_id"]}
    hits: dict[str, dict[str, Any]] = {}
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        for point_id in point_ids:
            result = connection.execute(
                """SELECT feature_values_json, feature_status_json, osm_snapshot,
                          generated_at FROM geo_point_features
                   WHERE geo_point_id = ? AND geo_schema_version = 'geo-v4'""",
                (point_id,),
            ).fetchall()
            if len(result) == 1:
                values, status, osm_snapshot, generated_at = result[0]
                hits[point_id] = {
                    "feature_values": json.loads(values),
                    "feature_status": json.loads(status),
                    "osm_snapshot": osm_snapshot,
                    "generated_at": generated_at,
                }
    finally:
        connection.close()
    matched = 0
    for row in rows:
        hit = hits.get(row["geo_point_id"])
        if hit is None:
            continue
        row["geo_status"] = "geo_v4_cache_current_map_only"
        row["geo_provenance"] = {
            "osm_snapshot": hit["osm_snapshot"],
            "geo_schema_version": "geo-v4",
            "generated_at": hit["generated_at"],
        }
        row["geo_feature_status"] = hit["feature_status"]
        row.update(
            {field: hit["feature_values"].get(field) for field in FEATURE_FIELDS}
        )
        matched += 1
    fingerprint = _digest(
        json.dumps(hits, sort_keys=True, ensure_ascii=False).encode("utf-8")
    )
    return matched, fingerprint


def _apply_identity_review(
    rows: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> None:
    edge_by_pair = {tuple(edge["listing_ids"]): edge for edge in edges}
    parent = {row["source_listing_id"]: row["source_listing_id"] for row in rows}

    def root(value: str) -> str:
        while parent[value] != value:
            value = parent[value]
        return value

    seen: set[tuple[str, str]] = set()
    for decision in decisions:
        pair = tuple(sorted(str(value) for value in decision["listing_ids"]))
        if len(pair) != 2 or pair in seen or pair not in edge_by_pair:
            raise ValueError(f"Invalid identity review pair: {pair}")
        seen.add(pair)
        verdict = decision.get("verdict")
        if verdict not in {"MATCH", "DISTINCT", "POSSIBLE"}:
            raise ValueError(f"Invalid identity verdict: {verdict}")
        if not decision.get("reason"):
            raise ValueError("Identity review requires a reason")
        edge_by_pair[pair]["human_review"] = verdict
        edge_by_pair[pair]["review_reason"] = decision["reason"]
        if verdict == "MATCH":
            left, right = root(pair[0]), root(pair[1])
            parent[max(left, right)] = min(left, right)

    groups: dict[str, list[str]] = defaultdict(list)
    for listing_id in parent:
        groups[root(listing_id)].append(listing_id)
    cluster_by_listing = {
        listing_id: sorted(group) for group in groups.values() for listing_id in group
    }
    for row in rows:
        group = cluster_by_listing[row["source_listing_id"]]
        if len(group) > 1:
            cluster_hash = _digest("|".join(group).encode("ascii"))[:16]
            row["property_cluster_id"] = f"bds:reviewed:{cluster_hash}"
            row["property_cluster_confidence"] = 0.9
            row["identity_status"] = "reviewed_repost_group"
