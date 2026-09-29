"""Offline validation and conservative lookup for a Hanoi administrative crosswalk.

This module does not parse listing addresses, resolve coordinates, or touch GEO.
The crosswalk is a curated *partial* reference dataset, not a geocoder.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from avm.administrative_names import normalize_admin_name

SCHEMA_VERSION = "hanoi-administrative-crosswalk-v1"
RELATION_TYPES = frozenset({"UNCHANGED", "FULL", "PARTIAL"})
VERIFICATION_STATUSES = frozenset(
    {"OFFICIAL_TEXT_VERIFIED", "COMMUNITY_CANDIDATE", "UNVERIFIED"}
)
MAPPING_STATUSES = frozenset({"UNIQUE", "AMBIGUOUS_SPLIT", "UNRESOLVED"})


@dataclass(frozen=True, slots=True)
class CrosswalkValidation:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _source_ref_error(
    ref: Any, sources: dict[str, Any], label: str, *, official: bool = False
) -> str | None:
    if not isinstance(ref, dict) or not _nonempty(ref.get("source_id")):
        return f"{label}: missing source_ref/source_id"
    source_id = ref["source_id"]
    if source_id not in sources:
        return f"{label}: unknown source {source_id}"
    if not _nonempty(ref.get("locator")):
        return f"{label}: missing source locator"
    source = sources[source_id]
    if official and (not isinstance(source, dict) or source.get("kind") != "OFFICIAL"):
        return f"{label}: official verification requires an official source"
    return None


def validate_crosswalk(payload: dict[str, Any]) -> CrosswalkValidation:
    """Check structure and recorded evidence, not the legal truth of a source.

    Human review against cited clauses is still required before promoting a row.
    """

    if payload.get("schema_version") == "hanoi-administrative-crosswalk-v2-candidate":
        return validate_candidate_crosswalk(payload)

    errors: list[str] = []
    warnings: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    if not _nonempty(payload.get("dataset_version")):
        errors.append("missing dataset_version")
    if payload.get("province_code") != "01":
        errors.append("scope must be Hanoi province code 01")
    if payload.get("coverage_status") != "CURATED_PARTIAL_NOT_PRODUCTION":
        errors.append("coverage_status must disclose partial/non-production scope")
    if not _nonempty(payload.get("effective_from")):
        errors.append("missing effective_from")

    sources = payload.get("sources")
    if not isinstance(sources, dict):
        errors.append("sources must be an object")
        sources = {}
    for source_id, source in sources.items():
        if not isinstance(source, dict) or not all(
            _nonempty(source.get(field))
            for field in ("document_id", "authority", "kind", "url", "accessed_on")
        ):
            errors.append(f"source {source_id}: incomplete provenance")
            continue
        if not source["url"].startswith("https://"):
            errors.append(f"source {source_id}: URL must be HTTPS")
        if not isinstance(source.get("contains_codes"), bool):
            errors.append(f"source {source_id}: contains_codes must be boolean")
        digest = source.get("signed_pdf_sha256")
        if digest is not None and (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or not str(source.get("signed_pdf_url", "")).startswith("https://")
        ):
            errors.append(f"source {source_id}: invalid signed PDF provenance")

    old_units = payload.get("old_units")
    current_units = payload.get("current_units")
    relations = payload.get("relations")
    assertions = payload.get("completeness_assertions", [])
    if not isinstance(old_units, list):
        errors.append("old_units must be a list")
        old_units = []
    if not isinstance(current_units, list):
        errors.append("current_units must be a list")
        current_units = []
    if not isinstance(relations, list):
        errors.append("relations must be a list")
        relations = []
    if not isinstance(assertions, list):
        errors.append("completeness_assertions must be a list")
        assertions = []

    old_by_id: dict[str, dict[str, Any]] = {}
    new_by_id: dict[str, dict[str, Any]] = {}
    old_name_keys: set[tuple[str, str, str]] = set()
    current_name_keys: set[tuple[str, str]] = set()
    codes: set[tuple[str, str]] = set()
    for cohort, units, by_id in (
        ("old", old_units, old_by_id),
        ("current", current_units, new_by_id),
    ):
        for index, unit in enumerate(units):
            label = f"{cohort}_units[{index}]"
            if not isinstance(unit, dict) or not _nonempty(unit.get("id")):
                errors.append(f"{label}: missing id")
                continue
            unit_id = unit["id"]
            if unit_id in by_id:
                errors.append(f"{label}: duplicate unit id {unit_id}")
            by_id[unit_id] = unit
            if unit.get("level") not in {"province", "district", "ward"}:
                errors.append(f"{label}: invalid level")
            if not _nonempty(unit.get("name")):
                errors.append(f"{label}: missing name")
            elif unit.get("name_key") != normalize_admin_name(unit["name"]):
                errors.append(f"{label}: bad normalized name_key")
            ref_error = _source_ref_error(unit.get("source_ref"), sources, label)
            if ref_error:
                errors.append(ref_error)
            ref = unit.get("source_ref")
            source_id = ref.get("source_id") if isinstance(ref, dict) else None
            source = sources.get(source_id)
            if not isinstance(source, dict):
                source = {}
            code = unit.get("code")
            if source.get("contains_codes") and not _nonempty(code):
                errors.append(f"{label}: source has a code but unit code is missing")
            if cohort == "current" and not _nonempty(code):
                errors.append(f"{label}: current unit code is required")
            if cohort == "old" and unit.get("code_status") == "OFFICIAL_VERIFIED":
                if not _nonempty(code) or source.get("kind") != "OFFICIAL":
                    errors.append(f"{label}: verified old code lacks official evidence")
            if cohort == "old" and code is None:
                if unit.get("code_status") != "UNVERIFIED":
                    errors.append(f"{label}: missing old code must be UNVERIFIED")
                warnings.append(f"{label}: old code is not verified")
            if code is not None:
                width = 2 if unit.get("level") == "province" else 5
                if not isinstance(code, str) or not re.fullmatch(
                    rf"\d{{{width}}}", code
                ):
                    errors.append(f"{label}: invalid code format")
                code_key = (cohort, code)
                if code_key in codes:
                    errors.append(f"{label}: duplicate {cohort} code {code}")
                codes.add(code_key)
            if cohort == "old":
                old_name_key = (
                    str(unit.get("level")),
                    str(unit.get("district_name") or ""),
                    str(unit.get("name_key")),
                )
                if old_name_key in old_name_keys:
                    errors.append(f"{label}: duplicate old unit name/context")
                old_name_keys.add(old_name_key)
                if unit.get("mapping_status") not in MAPPING_STATUSES:
                    errors.append(f"{label}: invalid mapping_status")
                candidates = unit.get("candidate_target_ids")
                if not isinstance(candidates, list) or not candidates:
                    errors.append(f"{label}: missing candidate_target_ids")
                elif not all(isinstance(item, str) for item in candidates):
                    errors.append(f"{label}: candidate ids must be strings")
                elif len(candidates) != len(set(candidates)):
                    errors.append(f"{label}: duplicate candidate target")
            else:
                current_name_key = (
                    str(unit.get("level")),
                    str(unit.get("name_key")),
                )
                if current_name_key in current_name_keys:
                    errors.append(f"{label}: duplicate current unit name")
                current_name_keys.add(current_name_key)
                if (
                    unit.get("level") == "ward"
                    and unit.get("parent_province_code") != "01"
                ):
                    errors.append(f"{label}: current ward is outside Hanoi")

    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pair_keys: set[tuple[str, str]] = set()
    for index, relation in enumerate(relations):
        label = f"relations[{index}]"
        if not isinstance(relation, dict):
            errors.append(f"{label}: relation must be an object")
            continue
        old_id = relation.get("old_id")
        new_id = relation.get("new_id")
        if not isinstance(old_id, str) or not isinstance(new_id, str):
            errors.append(f"{label}: old_id/new_id must be strings")
            continue
        if old_id not in old_by_id or new_id not in new_by_id:
            errors.append(f"{label}: old or target unit does not exist")
            continue
        if (old_id, new_id) in pair_keys:
            errors.append(f"{label}: duplicate relation")
        pair_keys.add((old_id, new_id))
        outgoing[old_id].append(relation)
        if old_by_id[old_id].get("level") != new_by_id[new_id].get("level"):
            errors.append(f"{label}: old/current levels contradict each other")
        if relation.get("relation_type") not in RELATION_TYPES:
            errors.append(f"{label}: invalid relation_type")
        if relation.get("verification_status") not in VERIFICATION_STATUSES:
            errors.append(f"{label}: invalid verification_status")
        if relation.get("effective_from") != payload.get("effective_from"):
            errors.append(f"{label}: effective date contradicts dataset")
        ref_error = _source_ref_error(
            relation.get("source_ref"),
            sources,
            label,
            official=relation.get("verification_status") == "OFFICIAL_TEXT_VERIFIED",
        )
        if ref_error:
            errors.append(ref_error)
        if relation.get("relation_type") == "UNCHANGED":
            old, new = old_by_id[old_id], new_by_id[new_id]
            if old.get("code") != new.get("code") or old.get("name_key") != new.get(
                "name_key"
            ):
                errors.append(f"{label}: UNCHANGED relation changes name or code")

    for old_id, old in old_by_id.items():
        edges = outgoing.get(old_id, [])
        actual = {edge["new_id"] for edge in edges}
        declared = old.get("candidate_target_ids")
        if (
            isinstance(declared, list)
            and all(isinstance(item, str) for item in declared)
            and actual != set(declared)
        ):
            errors.append(f"{old_id}: candidate set differs from relation targets")
        if not edges:
            errors.append(f"{old_id}: no relation")
            continue
        types = {edge.get("relation_type") for edge in edges}
        if len(edges) > 1 and types != {"PARTIAL"}:
            errors.append(f"{old_id}: multiple targets require PARTIAL edges only")
        if len(edges) == 1 and "PARTIAL" in types:
            errors.append(f"{old_id}: PARTIAL edge cannot be a unique result")
        if len(edges) > 1 and old.get("mapping_status") != "AMBIGUOUS_SPLIT":
            errors.append(f"{old_id}: split is not marked ambiguous")
        if len(edges) == 1 and old.get("mapping_status") == "AMBIGUOUS_SPLIT":
            errors.append(f"{old_id}: ambiguous split has only one target")
        if edges and old.get("mapping_status") == "UNRESOLVED":
            errors.append(f"{old_id}: unresolved unit has asserted relations")

    asserted_old_ids: set[str] = set()
    for index, assertion in enumerate(assertions):
        label = f"completeness_assertions[{index}]"
        if not isinstance(assertion, dict):
            errors.append(f"{label}: assertion must be an object")
            continue
        old_id = assertion.get("old_id")
        expected = assertion.get("expected_target_ids")
        if (
            not isinstance(old_id, str)
            or old_id not in old_by_id
            or not isinstance(expected, list)
            or not expected
        ):
            errors.append(f"{label}: invalid old unit or expected targets")
            continue
        if old_id in asserted_old_ids:
            errors.append(f"{label}: duplicate completeness assertion")
        asserted_old_ids.add(old_id)
        if not all(isinstance(item, str) for item in expected):
            errors.append(f"{label}: expected target ids must be strings")
            continue
        if len(expected) != len(set(expected)):
            errors.append(f"{label}: duplicate expected target")
        if not set(expected).issubset(new_by_id):
            errors.append(f"{label}: expected target does not exist")
        actual = {edge["new_id"] for edge in outgoing.get(old_id, [])}
        if actual != set(expected):
            errors.append(f"{label}: verified candidate set has lost a target")
        ref_error = _source_ref_error(
            assertion.get("source_ref"),
            sources,
            label,
            official=assertion.get("verification_status") == "OFFICIAL_TEXT_VERIFIED",
        )
        if ref_error:
            errors.append(ref_error)
    for old_id, old in old_by_id.items():
        if old.get("mapping_status") == "AMBIGUOUS_SPLIT" and (
            old_id not in asserted_old_ids
        ):
            errors.append(f"{old_id}: split requires a completeness assertion")
    return CrosswalkValidation(tuple(errors), tuple(warnings))


def summarize_crosswalk(payload: dict[str, Any]) -> dict[str, int]:
    """Disjoint edge counts: split first, merge second, then one-to-one."""

    if payload.get("schema_version") == "hanoi-administrative-crosswalk-v2-candidate":
        return summarize_candidate_crosswalk(payload)

    relations = payload["relations"]
    out_degree = Counter(edge["old_id"] for edge in relations)
    in_degree = Counter(edge["new_id"] for edge in relations)
    shape_counts: Counter[str] = Counter()
    for edge in relations:
        if out_degree[edge["old_id"]] > 1:
            shape_counts["one_to_many"] += 1
        elif in_degree[edge["new_id"]] > 1:
            shape_counts["many_to_one"] += 1
        else:
            shape_counts["one_to_one"] += 1
    return {
        "old_units": len(payload["old_units"]),
        "current_units": len(payload["current_units"]),
        "relations": len(relations),
        "one_to_one_relations": shape_counts["one_to_one"],
        "many_to_one_relations": shape_counts["many_to_one"],
        "one_to_many_relations": shape_counts["one_to_many"],
        "official_text_verified_relations": sum(
            edge["verification_status"] == "OFFICIAL_TEXT_VERIFIED"
            for edge in relations
        ),
        "unverified_relations": sum(
            edge["verification_status"] != "OFFICIAL_TEXT_VERIFIED"
            for edge in relations
        ),
        "ambiguous_old_units": sum(
            unit["mapping_status"] == "AMBIGUOUS_SPLIT" for unit in payload["old_units"]
        ),
        "old_units_without_verified_code": sum(
            unit.get("code_status") != "OFFICIAL_VERIFIED"
            for unit in payload["old_units"]
        ),
    }


def lookup_old_name(payload: dict[str, Any], name: str) -> dict[str, Any]:
    """Return all catalog candidates; never pick one branch of a split."""

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("candidate v0.2 cannot resolve a listing address")

    key = normalize_admin_name(name)
    old_matches = [unit for unit in payload["old_units"] if unit["name_key"] == key]
    if not old_matches:
        return {
            "status": "UNRESOLVED",
            "coverage_status": payload["coverage_status"],
            "old_unit_ids": [],
            "targets": [],
        }
    if len(old_matches) > 1:
        return {
            "status": "AMBIGUOUS_NAME",
            "coverage_status": payload["coverage_status"],
            "old_unit_ids": [unit["id"] for unit in old_matches],
            "targets": [],
        }
    old = old_matches[0]
    current_by_id = {unit["id"]: unit for unit in payload["current_units"]}
    return {
        "status": old["mapping_status"],
        "coverage_status": payload["coverage_status"],
        "old_unit_ids": [old["id"]],
        "targets": [
            current_by_id[target_id] for target_id in old["candidate_target_ids"]
        ],
    }


def validate_candidate_crosswalk(payload: dict[str, Any]) -> CrosswalkValidation:
    """Validate v0.2 candidate structure without promoting community claims."""

    errors: list[str] = []
    warnings: list[str] = []
    if payload.get("province_code") != "01":
        errors.append("candidate scope must be Hanoi code 01")
    if payload.get("coverage_status") != (
        "579_2024_CANDIDATES_526_2025_CANDIDATES_126_CURRENT_"
        "UNVERIFIED_TRANSITIONS_NOT_PRODUCTION"
    ):
        errors.append("candidate coverage_status hides unverified transitions")
    if (
        payload.get("old_vintage"),
        payload.get("intermediate_vintage"),
        payload.get("current_vintage"),
    ) != ("2024-09-01", "2025-01-01", "2025-07-01"):
        errors.append("candidate vintages must remain separate")
    sources = payload.get("sources", {})
    if not isinstance(sources, dict):
        errors.append("candidate sources must be an object")
        sources = {}
    for source_id in (
        "nq1286",
        "nq1656",
        "nso1027",
        "community_conversion",
        "community_reconciliation",
    ):
        source = sources.get(source_id, {})
        if (
            not isinstance(source, dict)
            or not str(source.get("url", "")).startswith("https://")
            or not re.fullmatch(r"[0-9a-f]{64}", str(source.get("sha256", "")))
        ):
            errors.append(f"candidate source {source_id}: missing URL or SHA-256")
    for source_id in ("community_conversion", "community_reconciliation"):
        if sources.get(source_id, {}).get("kind") != "COMMUNITY_MIRROR":
            errors.append(f"{source_id}: cannot be labelled official")

    catalogs: dict[str, dict[str, dict[str, Any]]] = {}
    for key, expected_count in (
        ("old_units", 579),
        ("intermediate_units", 526),
        ("current_units", 126),
    ):
        units = payload.get(key, [])
        if not isinstance(units, list) or len(units) != expected_count:
            errors.append(f"{key}: expected {expected_count} units")
            units = units if isinstance(units, list) else []
        by_id: dict[str, dict[str, Any]] = {}
        codes: set[str] = set()
        names: dict[str, set[str]] = defaultdict(set)
        for unit in units:
            if not isinstance(unit, dict):
                errors.append(f"{key}: invalid unit object")
                continue
            unit_id, code, name = unit.get("id"), unit.get("code"), unit.get("name")
            if not (
                isinstance(unit_id, str)
                and isinstance(code, str)
                and isinstance(name, str)
                and all(_nonempty(value) for value in (unit_id, code, name))
            ):
                errors.append(f"{key}: missing id/code/name")
                continue
            if unit_id in by_id or code in codes:
                errors.append(f"{key}: duplicate id or code {code}")
            by_id[unit_id] = unit
            codes.add(code)
            if not re.fullmatch(r"\d{5}", code):
                errors.append(f"{key}: invalid code {code}")
            if unit.get("name_key") != normalize_admin_name(name):
                errors.append(f"{key}: bad normalized name {code}")
            names[unit.get("name_key", "")].add(code)
            refs = unit.get("source_refs")
            if (
                not isinstance(refs, list)
                or not refs
                or any(_source_ref_error(ref, sources, f"{key}:{code}") for ref in refs)
            ):
                errors.append(f"{key}:{code}: missing or invalid provenance")
            if key == "current_units":
                if unit.get("code_status") != "OFFICIAL_VERIFIED" or not any(
                    ref.get("source_id") == "nso1027" for ref in refs or []
                ):
                    errors.append(f"{key}:{code}: no official current-code evidence")
                if unit.get("parent_province_code") != "01":
                    errors.append(f"{key}:{code}: outside Hanoi")
            elif unit.get("code_status") != "COMMUNITY_MIRROR_UNVERIFIED":
                errors.append(f"{key}:{code}: old code falsely verified")
        collision_count = sum(len(group) - 1 for group in names.values())
        if collision_count:
            warnings.append(
                f"{key}: {collision_count} normalized-name collisions; "
                "code/context required"
            )
        catalogs[key] = by_id

    intermediate = catalogs["intermediate_units"]
    current = catalogs["current_units"]
    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pairs: set[tuple[str, str]] = set()
    relations = payload.get("relations", [])
    if not isinstance(relations, list):
        errors.append("candidate relations must be a list")
        relations = []
    for relation in relations:
        if not isinstance(relation, dict):
            errors.append("candidate relation must be an object")
            continue
        intermediate_id, new_id = (
            relation.get("intermediate_id"),
            relation.get("new_id"),
        )
        if intermediate_id not in intermediate or new_id not in current:
            errors.append(f"candidate orphan relation {intermediate_id} -> {new_id}")
            continue
        pair = (intermediate_id, new_id)
        if pair in pairs:
            errors.append(f"candidate duplicate relation {pair}")
        pairs.add(pair)
        outgoing[intermediate_id].append(relation)
        if relation.get("relation_type") not in {"FULL", "PARTIAL"}:
            errors.append(f"candidate invalid relation_type {pair}")
        if relation.get("verification_status") != "CANDIDATE_NOT_OFFICIALLY_VERIFIED":
            errors.append(f"candidate relation falsely verified {pair}")
        if relation.get("effective_from") != "2025-07-01":
            errors.append(f"candidate effective date mismatch {pair}")
        refs = relation.get("source_refs")
        if (
            not isinstance(refs, list)
            or not refs
            or any(_source_ref_error(ref, sources, f"relation:{pair}") for ref in refs)
        ):
            errors.append(f"candidate relation lacks provenance {pair}")
        elif refs[0]["source_id"] != "community_conversion":
            errors.append(f"candidate relation hides community origin {pair}")
    for intermediate_id, unit in intermediate.items():
        edges = outgoing.get(intermediate_id, [])
        targets = {edge["new_id"] for edge in edges}
        if not edges or set(unit.get("candidate_target_ids", [])) != targets:
            errors.append(f"{intermediate_id}: lost candidate target")
        expected_status = (
            "AMBIGUOUS_SPLIT"
            if len(targets) > 1
            else "AMBIGUOUS_INCOMPLETE"
            if edges and edges[0].get("relation_type") == "PARTIAL"
            else "CANDIDATE_UNIQUE"
        )
        if unit.get("mapping_status") != expected_status:
            errors.append(f"{intermediate_id}: unsafe mapping_status")
        if len(targets) > 1 and any(
            edge.get("relation_type") != "PARTIAL" for edge in edges
        ):
            errors.append(f"{intermediate_id}: split has non-PARTIAL edge")
    if len({relation.get("new_id") for relation in relations}) != len(current):
        errors.append("candidate current catalog has unreferenced targets")
    for unit in catalogs["old_units"].values():
        if unit.get("transition_status") != "UNVERIFIED_2025_01_TRANSITION":
            errors.append(f"{unit['id']}: 2024 transition falsely verified")
        candidates = unit.get("candidate_intermediate_ids", [])
        if not isinstance(candidates, list) or any(
            candidate not in intermediate for candidate in candidates
        ):
            errors.append(f"{unit['id']}: unknown intermediate candidate")
    quarantined = payload.get("quarantined_candidate_edges", [])
    if not isinstance(quarantined, list) or len(quarantined) + len(relations) != 795:
        errors.append("candidate extraction lost source rows")
    return CrosswalkValidation(tuple(errors), tuple(warnings))


def summarize_candidate_crosswalk(payload: dict[str, Any]) -> dict[str, int]:
    """Count candidate edges only; these are not verified code-level mappings."""

    relations = payload["relations"]
    out_degree = Counter(edge["intermediate_id"] for edge in relations)
    in_degree = Counter(edge["new_id"] for edge in relations)
    shapes: Counter[str] = Counter()
    for edge in relations:
        if out_degree[edge["intermediate_id"]] > 1:
            shapes["one_to_many"] += 1
        elif in_degree[edge["new_id"]] > 1:
            shapes["many_to_one"] += 1
        else:
            shapes["one_to_one"] += 1
    return {
        "old_2024_units": len(payload["old_units"]),
        "intermediate_2025_units": len(payload["intermediate_units"]),
        "current_2025_units": len(payload["current_units"]),
        "candidate_relations": len(relations),
        "one_to_one_candidate_relations": shapes["one_to_one"],
        "many_to_one_candidate_relations": shapes["many_to_one"],
        "one_to_many_candidate_relations": shapes["one_to_many"],
        "ambiguous_intermediate_units": sum(
            unit["mapping_status"] in {"AMBIGUOUS_SPLIT", "AMBIGUOUS_INCOMPLETE"}
            for unit in payload["intermediate_units"]
        ),
        "unverified_2024_transitions": len(payload["old_units"]),
        "officially_verified_old_codes": 0,
        "officially_verified_current_codes": len(payload["current_units"]),
        "officially_verified_code_relations": 0,
        "quarantined_source_rows": len(payload["quarantined_candidate_edges"]),
    }
