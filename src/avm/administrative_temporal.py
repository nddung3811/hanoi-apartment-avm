"""Offline, province-neutral administrative reference graph.

This is a reference-data contract, not an address or spatial resolver. In
particular, a single candidate edge is not proof of a unique address match.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any

from avm.administrative_names import normalize_admin_name

SCHEMA_VERSION = "vn-administrative-temporal-graph-v1"
REGISTRY_VERSION = "vn-administrative-source-registry-v1"
LEVELS = frozenset({"province", "district", "ward"})
CODE_STATUSES = frozenset({"OFFICIAL_VERIFIED", "UNVERIFIED_CANDIDATE", "UNKNOWN"})
VERIFICATION_STATUSES = frozenset(
    {"OFFICIAL_VERIFIED", "OFFICIAL_TEXT_VERIFIED", "CANDIDATE", "UNVERIFIED"}
)
RELATION_TYPES = frozenset(
    {
        "UNCHANGED",
        "RENAME",
        "ONE_TO_ONE",
        "MERGE",
        "SPLIT",
        "BOUNDARY_TRANSFER",
        "UNRESOLVED",
    }
)
TRANSFER_TYPES = frozenset({"FULL", "PARTIAL", "UNKNOWN"})


@dataclass(frozen=True, slots=True)
class Validation:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def internal_unit_id(
    *,
    epoch_id: str,
    level: str,
    province_context: str,
    parent_id: str | None,
    name: str,
    official_code: str | None = None,
    source_record_key: str | None = None,
) -> str:
    """Return a deterministic *internal* ID, never an administrative code.

    A source-local row key disambiguates same-name units with missing parents.
    It does not assert that the source's candidate code is official.
    """

    if not official_code and not source_record_key and not parent_id:
        raise ValueError("unverified unit needs parent_id or source_record_key")
    identity = [
        epoch_id,
        level,
        province_context,
        parent_id,
        official_code if official_code else normalize_admin_name(name),
        source_record_key if not official_code else None,
    ]
    digest = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()[:20]
    return f"admin-unit-{digest}"


def validate_source_registry(registry: dict[str, Any]) -> Validation:
    errors: list[str] = []
    if registry.get("schema_version") != REGISTRY_VERSION:
        errors.append("registry: unsupported schema_version")
    if not _nonempty(registry.get("registry_version")):
        errors.append("registry: missing registry_version")
    sources = registry.get("sources")
    if not isinstance(sources, list):
        return Validation(tuple(errors + ["registry: sources must be a list"]), ())
    seen: set[str] = set()
    for index, source in enumerate(sources):
        label = f"sources[{index}]"
        if not isinstance(source, dict):
            errors.append(f"{label}: not an object")
            continue
        source_id = source.get("source_id")
        if not _nonempty(source_id) or source_id in seen:
            errors.append(f"{label}: missing or duplicate source_id")
        if not isinstance(source_id, str):
            continue
        seen.add(source_id)
        for field in (
            "document_id",
            "title",
            "issuing_authority",
            "url",
            "parser_version",
        ):
            if not _nonempty(source.get(field)):
                errors.append(f"{label}: missing {field}")
        if not str(source.get("url", "")).startswith("https://"):
            errors.append(f"{label}: URL must be HTTPS")
        if source.get("kind") not in {"OFFICIAL", "COMMUNITY_MIRROR"}:
            errors.append(f"{label}: invalid kind")
        if source.get("extraction_status") not in {
            "PARSED",
            "REFERENCE_ONLY",
            "PENDING",
            "UNAVAILABLE",
        }:
            errors.append(f"{label}: invalid extraction_status")
        if (
            not isinstance(source.get("geographic_scope"), list)
            or not source["geographic_scope"]
            or not all(
                isinstance(scope, str) and re.fullmatch(r"VN(?:-\d{2})?", scope)
                for scope in source["geographic_scope"]
            )
        ):
            errors.append(f"{label}: invalid geographic_scope")
        if not isinstance(source.get("affected_levels"), list) or not set(
            source["affected_levels"]
        ).issubset(LEVELS):
            errors.append(f"{label}: invalid affected_levels")
        if source.get("effective_date") is not None and not _date(
            source["effective_date"]
        ):
            errors.append(f"{label}: invalid effective_date")
        digest = source.get("sha256")
        raw_path = source.get("local_raw_path")
        if source.get("extraction_status") in {"PARSED", "REFERENCE_ONLY"}:
            if (
                not _nonempty(raw_path)
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
            ):
                errors.append(f"{label}: pinned source needs local path and SHA-256")
        elif raw_path is not None or digest is not None:
            errors.append(f"{label}: unavailable source cannot claim pinned bytes")
    return Validation(tuple(errors), ())


def _refs_valid(
    refs: Any,
    sources: dict[str, dict[str, Any]],
    *,
    official: bool = False,
    province_contexts: set[str] | None = None,
) -> bool:
    return (
        isinstance(refs, list)
        and bool(refs)
        and all(
            isinstance(ref, dict)
            and _nonempty(ref.get("source_id"))
            and _nonempty(ref.get("locator"))
            and ref["source_id"] in sources
            and (
                province_contexts is None
                or "VN" in sources[ref["source_id"]]["geographic_scope"]
                or all(
                    f"VN-{context}" in sources[ref["source_id"]]["geographic_scope"]
                    for context in province_contexts
                )
            )
            for ref in refs
        )
        and (
            not official
            or any(
                sources[ref["source_id"]]["kind"] == "OFFICIAL"
                and sources[ref["source_id"]]["extraction_status"] == "PARSED"
                for ref in refs
            )
        )
    )


def validate_graph(graph: dict[str, Any], registry: dict[str, Any]) -> Validation:
    """Validate structure/evidence consistency, not the truth of legal claims."""

    errors = list(validate_source_registry(registry).errors)
    warnings: list[str] = []
    if graph.get("schema_version") != SCHEMA_VERSION:
        errors.append("graph: unsupported schema_version")
    if not _nonempty(graph.get("dataset_version")):
        errors.append("graph: missing dataset_version")
    if graph.get("source_registry_version") != registry.get("registry_version"):
        errors.append("graph: source_registry_version differs from registry")
    sources = {
        source["source_id"]: source
        for source in registry.get("sources", [])
        if isinstance(source, dict) and _nonempty(source.get("source_id"))
    }
    epochs = graph.get("epochs")
    units = graph.get("units")
    relations = graph.get("relations")
    if (
        not isinstance(epochs, list)
        or not isinstance(units, list)
        or not isinstance(relations, list)
    ):
        return Validation(
            tuple(errors + ["graph: epochs/units/relations must be lists"]), ()
        )
    epoch_by_id: dict[str, dict[str, Any]] = {}
    for epoch in epochs:
        if not isinstance(epoch, dict) or not _nonempty(epoch.get("id")):
            errors.append("epoch: missing id")
            continue
        if epoch["id"] in epoch_by_id:
            errors.append(f"epoch: duplicate {epoch['id']}")
        epoch_by_id[epoch["id"]] = epoch
        if re.fullmatch(r"[A-Za-z0-9_.@-]+", epoch["id"]) is None:
            errors.append(f"epoch {epoch['id']}: unsafe id")
        if not _date(epoch.get("valid_from")):
            errors.append(f"epoch {epoch['id']}: invalid valid_from")
        if epoch.get("valid_to") is not None and not _date(epoch["valid_to"]):
            errors.append(f"epoch {epoch['id']}: invalid valid_to")
        if not _nonempty(epoch.get("geographic_scope")):
            errors.append(f"epoch {epoch['id']}: missing geographic_scope")
    unit_by_id: dict[str, dict[str, Any]] = {}
    official_codes: set[tuple[str, str, str]] = set()
    for unit in units:
        if not isinstance(unit, dict) or not _nonempty(unit.get("id")):
            errors.append("unit: missing id")
            continue
        label = f"unit {unit['id']}"
        if unit["id"] in unit_by_id:
            errors.append(f"{label}: duplicate id")
        unit_by_id[unit["id"]] = unit
        epoch_id = unit.get("epoch_id")
        epoch = epoch_by_id.get(epoch_id if isinstance(epoch_id, str) else "")
        if epoch is None:
            errors.append(f"{label}: unknown epoch")
        elif epoch.get("geographic_scope") not in {
            "VN",
            f"VN-{unit.get('province_context')}",
        }:
            errors.append(f"{label}: province context outside epoch scope")
        province_context = unit.get("province_context")
        if (
            unit.get("level") not in LEVELS
            or not isinstance(province_context, str)
            or re.fullmatch(r"[A-Za-z0-9_-]+", province_context) is None
        ):
            errors.append(f"{label}: invalid level/province context")
        if not _nonempty(unit.get("name")) or unit.get(
            "name_key"
        ) != normalize_admin_name(str(unit.get("name", ""))):
            errors.append(f"{label}: invalid name/name_key")
        if unit.get("valid_from") != (epoch or {}).get("valid_from") or unit.get(
            "valid_to"
        ) != (epoch or {}).get("valid_to"):
            errors.append(f"{label}: unit validity differs from epoch")
        if unit.get("code_status") not in CODE_STATUSES:
            errors.append(f"{label}: invalid code_status")
        code = unit.get("official_code")
        if unit.get("code_status") == "OFFICIAL_VERIFIED":
            if (
                not isinstance(code, str)
                or not code.strip()
                or not _refs_valid(
                    unit.get("source_refs"),
                    sources,
                    official=True,
                    province_contexts={str(unit.get("province_context"))},
                )
            ):
                errors.append(f"{label}: official code lacks official evidence")
            else:
                level = unit.get("level")
                width = {"province": 2, "district": 3, "ward": 5}.get(
                    level if isinstance(level, str) else "", 0
                )
                if re.fullmatch(rf"\d{{{width}}}", code) is None:
                    errors.append(f"{label}: invalid official code format")
                code_key = (str(unit["epoch_id"]), str(unit["level"]), code)
                if code_key in official_codes:
                    errors.append(f"{label}: duplicate official code in epoch/level")
                official_codes.add(code_key)
        elif code is not None:
            errors.append(
                f"{label}: unverified code must be a code_claim, not official_code"
            )
        claim = unit.get("code_claim")
        if unit.get("code_status") == "UNVERIFIED_CANDIDATE" and not _nonempty(claim):
            errors.append(f"{label}: candidate code missing claim")
        if unit.get("code_status") in {"UNKNOWN", "OFFICIAL_VERIFIED"} and (
            claim is not None
        ):
            errors.append(f"{label}: code_claim contradicts code_status")
        if not _refs_valid(
            unit.get("source_refs"),
            sources,
            province_contexts={str(unit.get("province_context"))},
        ):
            errors.append(f"{label}: missing provenance")
        if unit.get("verification_status") not in VERIFICATION_STATUSES:
            errors.append(f"{label}: invalid verification_status")
        if unit.get("parent_id") is not None and not _nonempty(unit.get("parent_id")):
            errors.append(f"{label}: invalid parent_id")
    for unit in units:
        if not isinstance(unit, dict) or not _nonempty(unit.get("id")):
            continue
        parent_id = unit.get("parent_id")
        if parent_id is not None and parent_id not in unit_by_id:
            errors.append(f"unit {unit['id']}: unknown parent_id")
        elif parent_id is not None and (
            unit_by_id[parent_id].get("epoch_id") != unit.get("epoch_id")
            or unit_by_id[parent_id].get("level") == unit.get("level")
        ):
            errors.append(f"unit {unit['id']}: parent epoch/level contradicts unit")
    pairs: set[tuple[str, str, str]] = set()
    relation_ids: set[str] = set()
    outgoing: dict[str, set[str]] = defaultdict(set)
    for relation in relations:
        if not isinstance(relation, dict) or not _nonempty(relation.get("id")):
            errors.append("relation: missing id")
            continue
        label = f"relation {relation['id']}"
        if relation["id"] in relation_ids:
            errors.append(f"{label}: duplicate id")
        relation_ids.add(relation["id"])
        source_id = relation.get("source_unit_id")
        target_id = relation.get("target_unit_id")
        src = unit_by_id.get(source_id if isinstance(source_id, str) else "")
        dst = unit_by_id.get(target_id if isinstance(target_id, str) else "")
        if src is None or dst is None:
            errors.append(f"{label}: orphan endpoint")
            continue
        pair = (src["id"], dst["id"], str(relation.get("effective_date")))
        if pair in pairs:
            errors.append(f"{label}: duplicate pair")
        pairs.add(pair)
        outgoing[src["id"]].add(dst["id"])
        if (
            relation.get("source_epoch_id") != src["epoch_id"]
            or relation.get("target_epoch_id") != dst["epoch_id"]
        ):
            errors.append(f"{label}: endpoint epochs disagree")
        src_epoch = epoch_by_id.get(src["epoch_id"], {})
        dst_epoch = epoch_by_id.get(dst["epoch_id"], {})
        if not (src_epoch.get("valid_from", "9999") < dst_epoch.get("valid_from", "")):
            errors.append(f"{label}: epochs not forward in time")
        if relation.get("effective_date") != dst_epoch.get("valid_from"):
            errors.append(f"{label}: effective_date differs from target epoch")
        if src.get("level") != dst.get("level"):
            errors.append(f"{label}: different levels")
        if (
            relation.get("relation_type") not in RELATION_TYPES
            or relation.get("area_transfer") not in TRANSFER_TYPES
        ):
            errors.append(f"{label}: invalid relation type/area transfer")
        if relation.get("verification_status") not in VERIFICATION_STATUSES:
            errors.append(f"{label}: invalid verification_status")
        if relation.get("origin") != "DIRECT":
            errors.append(f"{label}: input graph can contain direct edges only")
        if not _refs_valid(
            relation.get("source_refs"),
            sources,
            official=relation.get("verification_status")
            in {"OFFICIAL_VERIFIED", "OFFICIAL_TEXT_VERIFIED"},
            province_contexts={
                str(src.get("province_context")),
                str(dst.get("province_context")),
            },
        ):
            errors.append(f"{label}: missing/invalid relation provenance")
        if not _nonempty(relation.get("evidence")):
            errors.append(f"{label}: missing evidence")
    for unit in units:
        if not isinstance(unit, dict) or not _nonempty(unit.get("id")):
            continue
        declared = unit.get("candidate_target_ids")
        if declared is not None and (
            not isinstance(declared, list)
            or len(declared) != len(set(declared))
            or set(declared) != outgoing[unit["id"]]
        ):
            errors.append(f"unit {unit['id']}: lost or contradictory candidate target")
        if (
            len(outgoing[unit["id"]]) > 1
            and unit.get("mapping_status") != "AMBIGUOUS_SPLIT"
        ):
            errors.append(f"unit {unit['id']}: multiple targets not marked ambiguous")
        if unit.get("mapping_status") == "AMBIGUOUS_INCOMPLETE":
            warnings.append(f"unit {unit['id']}: incomplete candidate set")
    return Validation(tuple(errors), tuple(warnings))


def compose_paths(
    graph: dict[str, Any], source_unit_id: str, target_epoch_id: str
) -> dict[str, Any]:
    """Traverse direct edges without collapsing branches or upgrading evidence."""

    units = {unit["id"]: unit for unit in graph["units"]}
    if source_unit_id not in units or target_epoch_id not in {
        epoch["id"] for epoch in graph["epochs"]
    }:
        raise ValueError("unknown source unit or target epoch")
    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    edges_by_id = {edge["id"]: edge for edge in graph["relations"]}
    for edge in graph["relations"]:
        outgoing[edge["source_unit_id"]].append(edge)
    paths: list[dict[str, Any]] = []
    stack: list[tuple[str, list[dict[str, Any]], list[str]]] = [
        (source_unit_id, [], [source_unit_id])
    ]
    while stack:
        current, edges, visited = stack.pop()
        if units[current]["epoch_id"] == target_epoch_id:
            if edges:
                paths.append(
                    {
                        "target_unit_id": current,
                        "edge_ids": [edge["id"] for edge in edges],
                        "source_refs": [
                            ref for edge in edges for ref in edge["source_refs"]
                        ],
                        "verification_status": (
                            "DERIVED_FROM_VERIFIED_EDGES"
                            if len(edges) > 1
                            and all(
                                edge["verification_status"] == "OFFICIAL_VERIFIED"
                                for edge in edges
                            )
                            else "OFFICIAL_VERIFIED"
                            if all(
                                edge["verification_status"] == "OFFICIAL_VERIFIED"
                                for edge in edges
                            )
                            else "CANDIDATE_OR_UNVERIFIED"
                        ),
                        "origin": "COMPOSED" if len(edges) > 1 else "DIRECT",
                    }
                )
            continue
        for edge in outgoing[current]:
            target = edge["target_unit_id"]
            if target not in visited:
                stack.append((target, [*edges, edge], [*visited, target]))
    paths.sort(key=lambda path: (path["target_unit_id"], path["edge_ids"]))
    targets = sorted({path["target_unit_id"] for path in paths})
    source_status = units[source_unit_id].get("mapping_status")
    uncertain_area = any(
        edges_by_id[edge_id]["area_transfer"] in {"PARTIAL", "UNKNOWN"}
        for path in paths
        for edge_id in path["edge_ids"]
    )
    if not paths:
        status = "UNRESOLVED"
    elif len(targets) > 1 or source_status == "AMBIGUOUS_INCOMPLETE" or uncertain_area:
        status = "AMBIGUOUS"
    elif all(path["verification_status"] == "OFFICIAL_VERIFIED" for path in paths):
        status = "VERIFIED_UNIQUE"
    elif all(
        path["verification_status"] == "DERIVED_FROM_VERIFIED_EDGES" for path in paths
    ):
        status = "DERIVED_UNIQUE"
    else:
        status = "CANDIDATE_UNIQUE"
    return {
        "source_unit_id": source_unit_id,
        "target_epoch_id": target_epoch_id,
        "status": status,
        "target_unit_ids": targets,
        "paths": paths,
        "is_address_resolution": False,
    }


def coverage_report(
    graph: dict[str, Any], expectations: list[dict[str, Any]]
) -> dict[str, Any]:
    """Report explicit gaps; an absent scope is never silently counted as full."""

    units = graph["units"]
    relations = graph["relations"]
    out_degree = Counter(edge["source_unit_id"] for edge in relations)
    rows = []
    for expected in expectations:
        matched = [
            unit
            for unit in units
            if unit["province_context"] == expected["province_context"]
            and unit["epoch_id"] == expected["epoch_id"]
            and unit["level"] == expected["level"]
        ]
        outgoing = [out_degree[unit["id"]] for unit in matched]
        relation_expected = expected.get("relation_expected", True)
        parsed_count = len(matched)
        verified_codes = sum(
            unit["code_status"] == "OFFICIAL_VERIFIED" for unit in matched
        )
        rows.append(
            {
                **expected,
                "parsed_units": parsed_count,
                "verified_units": sum(
                    unit["verification_status"]
                    in {"OFFICIAL_VERIFIED", "OFFICIAL_TEXT_VERIFIED"}
                    for unit in matched
                ),
                "verified_codes": verified_codes,
                "unit_coverage_ratio": (
                    parsed_count / expected["expected_units"]
                    if expected.get("expected_units")
                    else None
                ),
                "code_coverage_ratio": verified_codes / parsed_count
                if parsed_count
                else None,
                "units_with_relations": sum(degree > 0 for degree in outgoing),
                "relation_coverage_ratio": (
                    sum(degree > 0 for degree in outgoing) / parsed_count
                    if parsed_count and relation_expected
                    else None
                ),
                "verified_relations": sum(
                    edge["verification_status"] == "OFFICIAL_VERIFIED"
                    for edge in relations
                    if edge["source_unit_id"] in {unit["id"] for unit in matched}
                ),
                "unresolved_units": (
                    sum(degree == 0 for degree in outgoing) if relation_expected else 0
                ),
                "ambiguous_units": sum(
                    degree > 1
                    or unit.get("mapping_status")
                    in {"AMBIGUOUS_SPLIT", "AMBIGUOUS_INCOMPLETE"}
                    for unit, degree in zip(matched, outgoing, strict=True)
                ),
                "coverage_status": (
                    "NO_DATA"
                    if not matched
                    else "INCOMPLETE"
                    if expected.get("expected_units") is None
                    or len(matched) < expected["expected_units"]
                    or (relation_expected and any(degree == 0 for degree in outgoing))
                    else "CATALOG_VERIFIED_NO_OUTGOING_EXPECTED"
                    if not relation_expected and verified_codes == parsed_count
                    else "CATALOG_PRESENT_RELATIONS_NOT_FULLY_VERIFIED"
                ),
            }
        )
    return {"schema_version": "vn-admin-coverage-v1", "rows": rows}
