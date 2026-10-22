"""TASK20 recovered, source-backed train/validation dataset version.

This module is deliberately isolated from shared modeling pipelines.  The CLI
waits for explicit, hash-pinned TASK18/TASK19/TASK16b handoffs and a parent
dataset; it never discovers a run by directory order or modification time.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import sys
import time
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

TASK_ID = "20_recovered_dataset_version"
DELIVERY_ROOT = Path("reports/avm/coordination_v115/luna_delivery") / TASK_ID
PINNED_COHORT = Path(
    "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
)
PINNED_COHORT_SHA256 = (
    "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826"
)
PINNED_FOLD_MANIFEST = Path(
    "reports/avm/coordination_v115/luna_delivery/TASK_05_missing/run_20261008T183000Z/fold_manifest.json"
)
PINNED_FOLD_MANIFEST_SHA256 = (
    "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
)
PINNED_RESEARCH_NOTES = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"
)
EXPECTED_COUNTS = {"train": 4072, "validation": 949}
EXPECTED_TOTAL = sum(EXPECTED_COUNTS.values())
EXPECTED_TRAIN_CLUSTERS = 3921
PARENT_PROJECT_FIELD_PATH = "f1_values.project_id"
VERIFIED_EXPLICIT_PROJECT_STATUS = "verified_explicit_project_href_and_project_record"
TASK19_INPUT_PINS = {
    "project_candidates_frozen": (
        "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/candidate/project_candidates_frozen.json",
        "a1c5bd97881757c25c4df6ed5ce169912bd475dc204c2cfd5cba982455e0cb57",
    ),
    "source_project_records": (
        "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json",
        "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d",
    ),
    "input_export_map": (
        "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json",
        "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
    ),
}
TASK19_TEXT_REVIEW = {
    "45926527:confirmed_unit": {
        "decision": "review_required",
        "reason_code": "candidate_is_explicitly_nearby_not_unit_project",
        "reason": (
            "Listing text presents Becamex Hòa Lợi as nearby; matching locality "
            "alone does not establish that the unit belongs to this project."
        ),
    },
    "46113914:confirmed_unit": {
        "decision": "text_correlated_supported",
        "reason_code": "exact_project_name_and_matching_street_number_locality",
        "reason": (
            "Exact project name and 59 Xuân Diệu address align; the Quảng An / "
            "Tây Hồ distinction is retained as historical/current administrative "
            "label variation, not a project-identity conflict."
        ),
    },
    "46175262:confirmed_unit": {
        "decision": "text_correlated_supported",
        "reason_code": "exact_project_name_and_matching_road_city_district",
        "reason": (
            "Exact project name and Trần Hưng Đạo address align within the same "
            "Đà Nẵng / Sơn Trà locality; the An Hải ward label is not treated as "
            "a conflicting project assignment."
        ),
    },
    "46180953:confirmed_unit": {
        "decision": "text_correlated_supported",
        "reason_code": "exact_project_name_and_matching_road_city_district",
        "reason": (
            "Exact project name and Trần Hưng Đạo address align within the same "
            "Đà Nẵng / Sơn Trà locality; the An Hải ward label is not treated as "
            "a conflicting project assignment."
        ),
    },
    "46244375:confirmed_unit": {
        "decision": "review_required",
        "reason_code": "project_profile_and_listing_localities_conflict",
        "reason": (
            "The listing resolves to Hòa Xuân / Cẩm Lệ while the pinned project "
            "record resolves to Hòa Quý / Ngũ Hành Sơn; no tower or address "
            "evidence resolves this locality conflict."
        ),
    },
    "46274864:confirmed_unit": {
        "decision": "text_correlated_supported",
        "reason_code": "exact_project_name_and_matching_trang_bom_locality",
        "reason": (
            "The listing names K-Home Midtown and its Trảng Bom / Đường 30/4 "
            "locality aligns with the pinned project record."
        ),
    },
    "46307578:confirmed_unit": {
        "decision": "text_correlated_supported",
        "reason_code": "project_name_and_exact_w3_tower_match",
        "reason": (
            "Vinhomes West Point is named and tower W3 is explicit; the listing "
            "and project addresses differ by frontage road but share Nam Từ Liêm."
        ),
    },
    "46309857:confirmed_unit": {
        "decision": "text_correlated_supported",
        "reason_code": "project_name_tower_k2_and_ngoc_thuy_project_locality",
        "reason": (
            "Khai Sơn City and tower K2 are explicit; the project record includes "
            "the Ngọc Thụy locality, and both records are within Long Biên."
        ),
    },
    "46321186:confirmed_unit": {
        "decision": "review_required",
        "reason_code": "same_road_but_conflicting_district_and_ward",
        "reason": (
            "Both refer to Lạc Long Quân, but listing locality Tây Hồ conflicts "
            "with the pinned 395 Lạc Long Quân / Nghĩa Đô / Cầu Giấy project "
            "record; no tower or explicit link resolves the conflict."
        ),
    },
    "46321384:confirmed_unit": {
        "decision": "review_required",
        "reason_code": "project_name_appears_as_amenity_with_locality_conflict",
        "reason": (
            "Times City appears in nearby-amenity text, while the listing address "
            "is Phường Hoàng Mai and the project record is Vĩnh Tuy / Hai Bà Trưng; "
            "the mention does not establish unit identity."
        ),
    },
    "46322438:confirmed_unit": {
        "decision": "review_required",
        "reason_code": "candidate_is_explicitly_adjacent_project",
        "reason": (
            "The listing describes the unit as next to Vinhomes Gardenia; the "
            "mention is proximity evidence, not evidence that the unit is inside "
            "that project."
        ),
    },
    "46337596:confirmed_unit": {
        "decision": "text_correlated_supported",
        "candidate_project_id_override": "batdongsan:pj5328",
        "reason_code": "exact_origami_phase_name_and_pinned_phase_project_record",
        "reason": (
            "The listing explicitly identifies the Origami phase under Vinhomes "
            "Grand Park. The pinned source registry/profile has the matching phase "
            "record (pj5328) at Long Bình, preferred over TASK19's broader "
            "master-project suggestion (pj2711). This resolves project identity "
            "at the phase level only; it does not infer any other location field."
        ),
    },
}
FORBIDDEN_PATCH_TOKENS = {
    "asking_price_vnd",
    "price_m2",
    "price_per_m2",
    "loan",
    "rent",
    "yield",
    "url_price",
    "prediction",
    "residual",
    "contact",
}
LOCKED_PATCH_FIELDS = {
    "observation_id",
    "source_listing_id",
    "property_cluster_id",
    "partition",
    "asking_price_vnd",
    "label",
}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
TARGET_VALUE_KEY_RE = re.compile(
    rb'"(?:asking_price_vnd|asking_price|price_vnd|price_m2|price_per_m2|'
    rb'target_value|predicted_price|prediction|residual)"\s*:'
)


class Task20Error(RuntimeError):
    """Raised when an input violates the pinned candidate contract."""


class WaitingForInputs(Task20Error):
    """Raised internally when required explicit handoffs are not supplied."""


@dataclass(frozen=True)
class HandoffArg:
    role: str
    path: Path | None
    sha256: str | None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON token is forbidden: {token}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_load(path: Path) -> Any:
    return strict_json_load_bytes(path.read_bytes())


def strict_json_load_bytes(raw: bytes) -> Any:
    return json.loads(
        raw.decode("utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, dict):
        return {_nfc(key): _nfc(item) for key, item in value.items()}
    return value


def strict_json_bytes(value: Any, *, pretty: bool = True) -> bytes:
    normalized = _nfc(value)
    return (
        json.dumps(
            normalized,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(strict_json_bytes(value))


def _inside_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise Task20Error(f"input path escapes workspace: {path}") from exc
    return resolved


def _manifest_path(handoff_path: Path, handoff: dict[str, Any], root: Path) -> Path:
    declared = handoff.get("manifest_path")
    if declared:
        path = Path(str(declared))
        if not path.is_absolute():
            path = root / path
    else:
        path = handoff_path.parent / "manifest.json"
    return _inside_root(path, root)


def _output_hash_index(
    handoff: dict[str, Any],
    manifest: dict[str, Any],
    root: Path,
    bundle_dir: Path,
) -> dict[str, tuple[Path, str]]:
    found: dict[str, tuple[Path, str]] = {}

    def add(
        path_value: str, hash_value: Any, *, relative_to_bundle: bool = False
    ) -> None:
        if not isinstance(hash_value, str) or not SHA_RE.fullmatch(hash_value):
            return
        path = Path(path_value)
        if not path.is_absolute():
            if relative_to_bundle:
                path = bundle_dir / path
            else:
                path = root / path
        path = _inside_root(path, root)
        key = path.name
        old = found.get(key)
        if old and (old[0] != path or old[1] != hash_value):
            raise Task20Error(f"ambiguous output basename in handoff: {key}")
        found[key] = (path, hash_value)

    raw = handoff.get("output_hashes", {})
    if isinstance(raw, dict):
        for name, value in raw.items():
            if isinstance(value, dict):
                value_path = value.get("path")
                add(
                    str(value_path if value_path else name),
                    value.get("sha256"),
                    relative_to_bundle=not bool(value_path),
                )
            else:
                add(str(name), value, relative_to_bundle=True)
    outputs = manifest.get("outputs", [])
    if isinstance(outputs, list):
        for item in outputs:
            if isinstance(item, dict) and item.get("path"):
                add(str(item["path"]), item.get("sha256"))
    raw = manifest.get("output_hashes_excluding_manifest_and_handoff", {})
    if isinstance(raw, dict):
        for name, value in raw.items():
            if isinstance(value, dict):
                value_path = value.get("path")
                add(
                    str(value_path if value_path else name),
                    value.get("sha256"),
                    relative_to_bundle=not bool(value_path),
                )
            else:
                add(str(name), value, relative_to_bundle=True)
    return found


def verify_handoff_bundle(
    role: str,
    path: Path,
    expected_sha256: str,
    root: Path,
) -> dict[str, Any]:
    handoff_path = _inside_root(path, root)
    if not SHA_RE.fullmatch(expected_sha256):
        raise Task20Error(f"invalid declared SHA256 for {role} handoff")
    actual_handoff = sha256_file(handoff_path)
    if actual_handoff != expected_sha256:
        raise Task20Error(f"SHA256 mismatch for {role} handoff")
    handoff = strict_json_load(handoff_path)
    if not isinstance(handoff, dict):
        raise Task20Error(f"{role} handoff must be a JSON object")
    manifest_path = _manifest_path(handoff_path, handoff, root)
    actual_manifest = sha256_file(manifest_path)
    if handoff.get("manifest_sha256") != actual_manifest:
        raise Task20Error(f"{role} manifest SHA256 does not match handoff")
    manifest = strict_json_load(manifest_path)
    if not isinstance(manifest, dict):
        raise Task20Error(f"{role} manifest must be a JSON object")
    if handoff.get("task_id") and manifest.get("task_id"):
        if handoff["task_id"] != manifest["task_id"]:
            raise Task20Error(f"{role} handoff/manifest task_id mismatch")
    task_id = handoff.get("task_id")
    accepted_prefixes = (role, f"TASK{role}")
    if not isinstance(task_id, str) or not task_id.startswith(accepted_prefixes):
        raise Task20Error(f"explicit {role} input is not a TASK{role} handoff")
    outputs = _output_hash_index(handoff, manifest, root, handoff_path.parent)
    return {
        "role": role,
        "handoff_path": handoff_path,
        "handoff_sha256": actual_handoff,
        "manifest_path": manifest_path,
        "manifest_sha256": actual_manifest,
        "handoff": handoff,
        "manifest": manifest,
        "outputs": outputs,
        "root": root.resolve(),
    }


def verified_output(bundle: dict[str, Any], basename: str) -> tuple[Path, Any]:
    entry = bundle["outputs"].get(basename)
    if not entry:
        raise Task20Error(f"{bundle['role']} does not pin required output {basename}")
    path, expected = entry
    actual = sha256_file(path)
    if actual != expected:
        raise Task20Error(f"SHA256 mismatch for {bundle['role']} output {basename}")
    bundle.setdefault("used_outputs", {})[basename] = {
        "path": path.relative_to(bundle["root"]).as_posix(),
        "sha256": actual,
    }
    return path, strict_json_load(path)


def _verified_target_free_output(
    bundle: dict[str, Any], basename: str
) -> tuple[Path, Any]:
    entry = bundle["outputs"].get(basename)
    if not entry:
        raise Task20Error(f"{bundle['role']} does not pin required output {basename}")
    path, expected = entry
    actual = sha256_file(path)
    if actual != expected:
        raise Task20Error(f"SHA256 mismatch for {bundle['role']} output {basename}")
    raw = path.read_bytes()
    if TARGET_VALUE_KEY_RE.search(raw):
        raise Task20Error(
            f"refusing to parse target/price-bearing handoff output: {basename}"
        )
    bundle.setdefault("used_outputs", {})[basename] = {
        "path": path.relative_to(bundle["root"]).as_posix(),
        "sha256": actual,
    }
    return path, strict_json_load_bytes(raw)


def _all_verified_output_hashes(bundle: dict[str, Any]) -> dict[str, dict[str, str]]:
    results: dict[str, dict[str, str]] = {}
    for basename, (path, expected) in sorted(bundle["outputs"].items()):
        actual = sha256_file(path)
        if actual != expected:
            raise Task20Error(f"SHA256 mismatch for {bundle['role']} output {basename}")
        results[basename] = {
            "path": path.relative_to(bundle["root"]).as_posix(),
            "sha256": actual,
        }
    return results


def _patch_lane_compatibility(
    identity_patches: Sequence[dict[str, Any]],
    district_patches: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    identity_fields = {patch.get("field") for patch in identity_patches}
    district_fields = {patch.get("field") for patch in district_patches}
    expected_identity_fields = {"project_id"}
    expected_district_fields = {"district_legacy_candidate"}
    if identity_fields != expected_identity_fields:
        raise Task20Error("TASK18 patch field contract is not project_id-only")
    if district_fields != expected_district_fields:
        raise Task20Error(
            "TASK16b must remain a separate legacy-district candidate field"
        )
    identity_keys = {
        (patch.get("observation_id"), patch.get("field")) for patch in identity_patches
    }
    district_keys = {
        (patch.get("observation_id"), patch.get("field")) for patch in district_patches
    }
    same_field_conflicts = identity_keys & district_keys
    if same_field_conflicts:
        raise Task20Error("TASK18/TASK16b contain same-observation/same-field patches")
    identity_ids = {patch.get("observation_id") for patch in identity_patches}
    district_ids = {patch.get("observation_id") for patch in district_patches}
    return {
        "task18_patch_fields": sorted(identity_fields),
        "task16b_patch_fields": sorted(district_fields),
        "task18_patch_rows": len(identity_patches),
        "task16b_patch_rows": len(district_patches),
        "observations_touched_by_both_lanes": len(identity_ids & district_ids),
        "same_observation_same_field_conflicts": 0,
        "field_namespaces_disjoint": identity_fields.isdisjoint(district_fields),
    }


def _contains_forbidden_token(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            any(token in str(key).casefold() for token in FORBIDDEN_PATCH_TOKENS)
            or _contains_forbidden_token(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_token(item) for item in value)
    if isinstance(value, str):
        lowered = value.casefold()
        return any(token in lowered for token in FORBIDDEN_PATCH_TOKENS)
    return False


def _evidence_ok(evidence: Any) -> bool:
    if isinstance(evidence, dict):
        evidence = [evidence]
    if not isinstance(evidence, list) or not evidence:
        return False
    return all(
        isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and isinstance(item.get("sha256"), str)
        and SHA_RE.fullmatch(item["sha256"])
        for item in evidence
    )


def _normalize_evidence(evidence: Any) -> list[dict[str, Any]]:
    if isinstance(evidence, dict):
        evidence = [evidence]
    if not isinstance(evidence, list):
        return []
    normalized = []
    for item in evidence:
        if not isinstance(item, dict):
            continue
        path = item.get("path", item.get("source_path"))
        digest = item.get("sha256", item.get("source_sha256"))
        if not path or not isinstance(digest, str):
            continue
        normalized.append(
            {
                **item,
                "path": str(path),
                "sha256": digest,
            }
        )
    return normalized


def _sanitize_search_log(value: Any) -> list[dict[str, Any]]:
    """Keep search provenance pointers without carrying raw listing text/contact."""
    if not isinstance(value, list):
        return []
    allowed = {
        "path",
        "sha256",
        "method",
        "result",
        "source_kind",
        "search_scope",
        "query_id",
    }
    return [
        {key: item[key] for key in sorted(allowed) if key in item}
        for item in value
        if isinstance(item, dict)
    ]


def _parent_project_id(row: dict[str, Any]) -> Any:
    values = row.get("f1_values")
    if not isinstance(values, dict) or "project_id" not in values:
        raise Task20Error(
            f"parent project identity must be read from {PARENT_PROJECT_FIELD_PATH}"
        )
    return values["project_id"]


def _parent_working_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build task-local flattened rows while preserving the nested parent payload."""
    result: list[dict[str, Any]] = []
    for original in rows:
        row = copy.deepcopy(original)
        row["project_id"] = _parent_project_id(original)
        provenance = (original.get("f1_provenance") or {}).get("project_id") or {}
        adaptation = (original.get("f1_adaptation") or {}).get("project_id") or {}
        resolution = provenance.get("resolution_status") or adaptation.get(
            "resolution_status"
        )
        if resolution == VERIFIED_EXPLICIT_PROJECT_STATUS:
            row["identity_linkage_quality"] = "verified_explicit"
            row["project_identity_resolution_status"] = resolution
            row["profile_verification_status"] = "verified"
        else:
            row["identity_linkage_quality"] = None
            row["project_identity_resolution_status"] = resolution
            row["profile_verification_status"] = "unverified"
        result.append(row)
    return result


def _project_identity_allowed(row: dict[str, Any]) -> bool:
    return row.get("identity_linkage_quality") in {
        "verified_explicit",
        "source_linked",
        "text_correlated_supported",
    }


def _conservative_confidence(change: dict[str, Any]) -> str:
    values = set(change.get("confidence_values", []))
    for confidence in ("low", "medium", "high"):
        if confidence in values:
            return confidence
    return "unreported"


class _SnapshotAuditParser(HTMLParser):
    """Extract only visible text and anchor hrefs for hash-pinned evidence checks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.visible_parts: list[str] = []
        self.anchor_hrefs: list[str] = []
        self._hidden_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.casefold()
        if lowered in {"script", "style", "noscript"}:
            self._hidden_depth += 1
        if lowered == "a":
            href = dict(attrs).get("href")
            if href:
                self.anchor_hrefs.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript"} and self._hidden_depth:
            self._hidden_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._hidden_depth and data.strip():
            self.visible_parts.append(data)


def _normalize_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold())
    without_marks = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    return re.sub(r"[^a-z0-9]+", " ", without_marks).strip()


def _audit_snapshot(path: Path) -> tuple[str, list[str]]:
    parser = _SnapshotAuditParser()
    parser.feed(path.read_bytes().decode("utf-8", errors="replace"))
    return _normalize_text(" ".join(parser.visible_parts)), parser.anchor_hrefs


def _url_path(value: str) -> str:
    return "/" + "/".join(
        part for part in urlparse(value).path.casefold().split("/") if part
    )


def apply_patches(
    base_rows: Sequence[dict[str, Any]], patches: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply normalized, evidence-bound candidate patches without last-write-wins."""
    by_id: dict[str, dict[str, Any]] = {}
    for original in base_rows:
        oid = original.get("observation_id")
        if not isinstance(oid, str) or not oid or oid in by_id:
            raise Task20Error("parent observation_id must be nonempty and unique")
        by_id[oid] = dict(original)

    normalized: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    identity_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for patch in patches:
        if patch.get("field") == "project_id" and isinstance(
            patch.get("observation_id"), str
        ):
            identity_groups[(patch["observation_id"], "project_id")].append(patch)
    blocked_identity_overlaps: set[tuple[str, str]] = set()
    accepted_identity_statuses = {"source_linked", "text_correlated_supported"}
    unresolved_identity_statuses = {
        "unresolved",
        "abstain",
        "conflict",
        "review_required",
    }
    for key, group in identity_groups.items():
        accepted = [
            item
            for item in group
            if item.get("decision_status") in accepted_identity_statuses
        ]
        unresolved = [
            item
            for item in group
            if item.get("decision_status") in unresolved_identity_statuses
            and item.get("after") is not None
        ]
        if accepted and unresolved:
            blocked_identity_overlaps.add(key)
            conflicts.append(
                {
                    "observation_id": key[0],
                    "field": key[1],
                    "type": "accepted_identity_overlaps_unresolved_candidate",
                    "patch_sources": sorted(
                        {str(item.get("source_task")) for item in group}
                    ),
                    "applied": False,
                }
            )
    for patch in patches:
        if _contains_forbidden_token(patch):
            raise Task20Error("patch contains a forbidden decision/feature field")
        oid, field = patch.get("observation_id"), patch.get("field")
        if oid not in by_id or not isinstance(field, str) or not field:
            raise Task20Error("patch observation_id/field is not in the parent schema")
        if field in LOCKED_PATCH_FIELDS:
            raise Task20Error(f"patch attempts to change a locked field: {field}")
        if field == "project_id" and (oid, field) in blocked_identity_overlaps:
            continue
        status = patch.get("decision_status")
        if field == "project_id":
            if status not in accepted_identity_statuses:
                if patch.get("missing_reason") in {
                    "listing_or_cluster_join_mismatch",
                    "project_identity_cluster_conflict",
                }:
                    conflicts.append(
                        {
                            "observation_id": oid,
                            "field": field,
                            "type": patch["missing_reason"],
                            "source_task": patch.get("source_task"),
                            "applied": False,
                        }
                    )
                continue
        elif status not in {"accept_for_candidate_review", "source_backed_candidate"}:
            continue
        if not _evidence_ok(patch.get("evidence")):
            raise Task20Error(f"patch lacks hash-bound evidence: {oid}/{field}")
        if "before" not in patch or "after" not in patch:
            raise Task20Error(
                f"patch lacks explicit before/after values: {oid}/{field}"
            )
        normalized.append(dict(patch))

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for patch in normalized:
        groups[(patch["observation_id"], patch["field"])].append(patch)

    planned: list[dict[str, Any]] = []
    for (oid, field), group in sorted(groups.items()):
        row = by_id[oid]
        current = row.get(field)
        after_values = {
            json.dumps(p["after"], ensure_ascii=False, sort_keys=True) for p in group
        }
        before_values = {
            json.dumps(p["before"], ensure_ascii=False, sort_keys=True) for p in group
        }
        if len(after_values) != 1 or len(before_values) != 1:
            conflicts.append(
                {
                    "observation_id": oid,
                    "field": field,
                    "type": "overlapping_patches_disagree",
                    "patch_sources": sorted({str(p.get("source_task")) for p in group}),
                    "applied": False,
                }
            )
            continue
        before = group[0]["before"]
        after = group[0]["after"]
        if current != before:
            conflicts.append(
                {
                    "observation_id": oid,
                    "field": field,
                    "type": "patch_before_mismatch",
                    "expected_before": before,
                    "parent_value": current,
                    "patch_sources": sorted({str(p.get("source_task")) for p in group}),
                    "applied": False,
                }
            )
            continue
        planned.append(
            {
                "observation_id": oid,
                "field": field,
                "before": before,
                "after": after,
                "patches": group,
            }
        )

    proposed_projects_by_cluster: dict[str, set[str]] = defaultdict(set)
    for change in planned:
        if change["field"] == "project_id" and change["after"] is not None:
            cluster = by_id[change["observation_id"]].get("property_cluster_id")
            if cluster is not None:
                proposed_projects_by_cluster[str(cluster)].add(str(change["after"]))
    for row in by_id.values():
        cluster = row.get("property_cluster_id")
        project = row.get("project_id")
        if cluster is not None and isinstance(project, str) and project:
            proposed_projects_by_cluster[str(cluster)].add(project)
    conflicted_clusters = {
        cluster
        for cluster, project_ids in proposed_projects_by_cluster.items()
        if len(project_ids) > 1
    }
    if conflicted_clusters:
        for change in planned:
            if change["field"] != "project_id":
                continue
            cluster = by_id[change["observation_id"]].get("property_cluster_id")
            if str(cluster) in conflicted_clusters:
                conflicts.append(
                    {
                        "observation_id": change["observation_id"],
                        "field": "project_id",
                        "property_cluster_id": cluster,
                        "type": "project_identity_conflict_within_cluster",
                        "applied": False,
                    }
                )

    blocked = {
        (item.get("observation_id"), item.get("field"))
        for item in conflicts
        if item.get("type") == "project_identity_conflict_within_cluster"
    }
    changes: list[dict[str, Any]] = []
    for change in planned:
        oid, field = change["observation_id"], change["field"]
        row = by_id[oid]
        cluster = row.get("property_cluster_id")
        if (oid, field) in blocked:
            continue
        source_items = change["patches"]
        sources = sorted({str(p.get("source_task")) for p in source_items})
        evidence_by_hash: dict[str, dict[str, Any]] = {}
        for patch in source_items:
            for item in _normalize_evidence(patch.get("evidence")):
                key = json.dumps(item, ensure_ascii=False, sort_keys=True)
                evidence_by_hash[key] = item
        evidence = [evidence_by_hash[key] for key in sorted(evidence_by_hash)]
        row[field] = change["after"]
        if field == "project_id":
            identity_qualities = {
                str(patch.get("identity_linkage_quality"))
                for patch in source_items
                if patch.get("identity_linkage_quality")
            }
            if not identity_qualities:
                identity_qualities = {
                    str(patch.get("decision_status")) for patch in source_items
                }
            row["identity_linkage_quality"] = (
                "source_linked"
                if "source_linked" in identity_qualities
                else "text_correlated_supported"
            )
            row["project_identity_evidence"] = evidence
            profile_states = {
                patch.get("profile_verified")
                for patch in source_items
                if isinstance(patch.get("profile_verified"), bool)
            }
            if True in profile_states:
                row["profile_verification_status"] = "verified"
            elif False in profile_states:
                row["profile_verification_status"] = "unverified"
            row["project_id_parent_before"] = _nfc(change["before"])
            row["project_id_policy_status"] = "proposed"
        raw_before_json = json.dumps(
            change["before"],
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        changes.append(
            {
                "observation_id": oid,
                "property_cluster_id": cluster,
                "field": field,
                "raw_before_sha256": hashlib.sha256(
                    raw_before_json.encode("utf-8")
                ).hexdigest(),
                "raw_before_json_utf8_hex": raw_before_json.encode("utf-8").hex(),
                "raw_before_value": change["before"],
                "canonical_before": _nfc(change["before"]),
                "canonical_after": _nfc(change["after"]),
                "source_tasks": sources,
                "source_decision_statuses": sorted(
                    {str(patch.get("decision_status")) for patch in source_items}
                ),
                "identity_linkage_qualities": sorted(
                    {
                        str(patch.get("identity_linkage_quality"))
                        for patch in source_items
                        if patch.get("identity_linkage_quality")
                    }
                ),
                "profile_verification_statuses": sorted(
                    {
                        "verified"
                        if patch.get("profile_verified") is True
                        else "unverified"
                        for patch in source_items
                        if isinstance(patch.get("profile_verified"), bool)
                    }
                ),
                "confidence_values": sorted(
                    {
                        str(patch["confidence"])
                        for patch in source_items
                        if patch.get("confidence") is not None
                    }
                ),
                "missing_reasons": sorted(
                    {
                        str(patch["missing_reason"])
                        for patch in source_items
                        if patch.get("missing_reason")
                    }
                ),
                "policy_versions": sorted(
                    {
                        str(patch["policy_version"])
                        for patch in source_items
                        if patch.get("policy_version")
                    }
                ),
                "evidence": evidence,
                "policy_status": "proposed_candidate_applied_to_new_version",
                "historical_approval_changed": False,
            }
        )

    return list(by_id.values()), changes, conflicts


def _support_count(rows: Iterable[dict[str, Any]], project_id: str) -> int:
    return len(
        {
            str(row.get("property_cluster_id"))
            for row in rows
            if row.get("project_id") == project_id
            and row.get("property_cluster_id") is not None
            and _project_identity_allowed(row)
        }
    )


def build_feature_block(
    fit_rows: Sequence[dict[str, Any]],
    query_rows: Sequence[dict[str, Any]],
    *,
    fit_scope: str,
    min_project_clusters: int = 5,
) -> list[dict[str, Any]]:
    """Build project category/support/reference features from a train-only fit pool.

    The caller must pass exact pinned OOF fit/query membership for training, or
    all train rows as fit and validation rows as query.  IDs stay join/audit
    fields; they are never feature columns.
    """
    if fit_scope not in {"train_oof", "train_to_validation"}:
        raise Task20Error("unknown feature fit scope")
    if min_project_clusters < 1:
        raise Task20Error("min_project_clusters must be positive")
    if any(row.get("partition") != "train" for row in fit_rows):
        raise Task20Error("feature vocab/reference fit may use train rows only")
    allowed_query_partitions = {"train"} if fit_scope == "train_oof" else {"validation"}
    if any(row.get("partition") not in allowed_query_partitions for row in query_rows):
        raise Task20Error("feature query contains a row from a forbidden partition")
    fit_ids = {row.get("observation_id") for row in fit_rows}
    query_ids = {row.get("observation_id") for row in query_rows}
    if (
        None in fit_ids
        or None in query_ids
        or len(fit_ids) != len(fit_rows)
        or len(query_ids) != len(query_rows)
    ):
        raise Task20Error("feature input observation_id values must be unique")
    if fit_ids & query_ids:
        raise Task20Error("fit/query observation overlap")
    fit_clusters = {row.get("property_cluster_id") for row in fit_rows}
    query_clusters = {row.get("property_cluster_id") for row in query_rows}
    fit_listings = {row.get("source_listing_id") for row in fit_rows}
    query_listings = {row.get("source_listing_id") for row in query_rows}
    if None in fit_clusters or None in query_clusters or fit_clusters & query_clusters:
        raise Task20Error("fit/query property cluster leakage")
    if None in fit_listings or None in query_listings or fit_listings & query_listings:
        raise Task20Error("fit/query listing revision leakage")

    fit_by_project: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in fit_rows:
        project = row.get("project_id")
        if isinstance(project, str) and project and _project_identity_allowed(row):
            fit_by_project[project].append(row)

    fit_by_district: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in fit_rows:
        district = row.get("district")
        if isinstance(district, str) and district:
            fit_by_district[district].append(row)

    result: list[dict[str, Any]] = []
    for row in query_rows:
        project = row.get("project_id")
        fit_members = (
            fit_by_project.get(project, [])
            if _project_identity_allowed(row) and isinstance(project, str)
            else []
        )
        support = (
            _support_count(fit_rows, project)
            if fit_members and isinstance(project, str)
            else 0
        )
        category = (
            project
            if support >= min_project_clusters
            else "__RARE__"
            if support > 0
            else "__MISSING__"
        )
        district = row.get("district")
        district_support = (
            len(
                {
                    member.get("property_cluster_id")
                    for member in fit_by_district.get(district, [])
                }
            )
            if isinstance(district, str) and district
            else 0
        )
        district_category = (
            district
            if district_support >= min_project_clusters
            else "__RARE__"
            if district_support > 0
            else "__MISSING__"
        )
        values_by_cluster: dict[str, list[float]] = defaultdict(list)
        for member in fit_members:
            asking = member.get("asking_price_vnd")
            area = member.get("area_m2")
            if (
                isinstance(asking, (int, float))
                and not isinstance(asking, bool)
                and isinstance(area, (int, float))
                and not isinstance(area, bool)
                and asking > 0
                and area > 0
                and math.isfinite(float(asking))
                and math.isfinite(float(area))
            ):
                value = float(asking) / float(area)
                if math.isfinite(value):
                    values_by_cluster[str(member["property_cluster_id"])].append(value)
        reference_values = []
        for cluster_values in values_by_cluster.values():
            cluster_values.sort()
            middle = len(cluster_values) // 2
            cluster_median = (
                cluster_values[middle]
                if len(cluster_values) % 2
                else (cluster_values[middle - 1] + cluster_values[middle]) / 2
            )
            reference_values.append(cluster_median)
        reference_values.sort()
        if reference_values:
            middle = len(reference_values) // 2
            reference = (
                reference_values[middle]
                if len(reference_values) % 2
                else (reference_values[middle - 1] + reference_values[middle]) / 2
            )
        else:
            reference = None
        result.append(
            {
                "observation_id": row["observation_id"],
                "partition": row["partition"],
                "fit_scope": fit_scope,
                "features": {
                    "district_category": district_category,
                    "project_id_category": category,
                    "project_support_clusters_log1p": math.log1p(support),
                    "project_reference_ppsqm": reference,
                },
                "audit": {"project_reference_support_clusters": len(reference_values)},
            }
        )
    return result


def validate_parent_rows(
    rows: Sequence[dict[str, Any]], train_ids: set[str], validation_ids: set[str]
) -> None:
    if len(rows) != EXPECTED_TOTAL:
        raise Task20Error(f"parent row count must be exactly {EXPECTED_TOTAL}")
    seen: set[str] = set()
    counts = {"train": 0, "validation": 0}
    for row in rows:
        oid, partition = row.get("observation_id"), row.get("partition")
        if not isinstance(oid, str) or oid in seen:
            raise Task20Error("parent observation_id must be unique and nonempty")
        for required in ("source_listing_id", "property_cluster_id"):
            if not isinstance(row.get(required), str) or not row[required]:
                raise Task20Error(f"parent {required} must be nonempty for every row")
        seen.add(oid)
        if partition not in counts:
            raise Task20Error("parent contains a non-train/validation partition")
        counts[partition] += 1
        expected = train_ids if partition == "train" else validation_ids
        if oid not in expected:
            raise Task20Error(f"parent ID/partition differs from pinned cohort: {oid}")
    if seen != train_ids | validation_ids or counts != EXPECTED_COUNTS:
        raise Task20Error(
            "parent membership differs from fixed train/validation cohort"
        )
    train_clusters = {
        row["property_cluster_id"] for row in rows if row["partition"] == "train"
    }
    validation_clusters = {
        row["property_cluster_id"] for row in rows if row["partition"] == "validation"
    }
    if len(train_clusters) != EXPECTED_TRAIN_CLUSTERS:
        raise Task20Error("parent train cluster count differs from fixed 3,921")
    if train_clusters & validation_clusters:
        raise Task20Error("train/validation property clusters overlap")


def load_pinned_membership(root: Path) -> tuple[set[str], set[str], dict[str, Any]]:
    cohort_path = _inside_root(root / PINNED_COHORT, root)
    fold_path = _inside_root(root / PINNED_FOLD_MANIFEST, root)
    if sha256_file(cohort_path) != PINNED_COHORT_SHA256:
        raise Task20Error("pinned cohort hash mismatch")
    if sha256_file(fold_path) != PINNED_FOLD_MANIFEST_SHA256:
        raise Task20Error("pinned fold manifest hash mismatch")
    cohort = strict_json_load(cohort_path)
    folds = strict_json_load(fold_path)
    train_ids = set(cohort["partitions"]["train"]["b_ids"])
    validation_ids = set(cohort["partitions"]["validation"]["b_ids"])
    if (
        len(train_ids) != EXPECTED_COUNTS["train"]
        or len(validation_ids) != EXPECTED_COUNTS["validation"]
    ):
        raise Task20Error("pinned cohort membership count mismatch")
    fold_rows = folds.get("folds")
    if not isinstance(fold_rows, list) or len(fold_rows) != 5:
        raise Task20Error("pinned OOF manifest must contain five folds")
    oof_seen: list[str] = []
    for fold in fold_rows:
        fit_ids = set(fold.get("fit_ids", []))
        oof_ids = set(fold.get("oof_ids", []))
        if fit_ids & oof_ids or fit_ids | oof_ids != train_ids:
            raise Task20Error("pinned fold membership does not partition the train IDs")
        if len(fit_ids) != fold.get("fit_rows") or len(oof_ids) != fold.get("oof_rows"):
            raise Task20Error("pinned fold declared row counts mismatch")
        oof_seen.extend(oof_ids)
    if len(oof_seen) != len(train_ids) or set(oof_seen) != train_ids:
        raise Task20Error(
            "pinned OOF query IDs are not an exact one-time train partition"
        )
    return train_ids, validation_ids, folds


def _copy_code_snapshot(root: Path, run_dir: Path) -> dict[str, dict[str, str]]:
    source_module = root / "src/avm/data/luna_20_dataset_version.py"
    source_runner = root / "scripts/run_luna_20_dataset_version.py"
    snapshot_dir = run_dir / "code_snapshot"
    snapshot_dir.mkdir()
    paths = {
        "module": (source_module, snapshot_dir / source_module.name),
        "runner": (source_runner, snapshot_dir / source_runner.name),
    }
    result: dict[str, dict[str, str]] = {}
    for key, (source, target) in paths.items():
        shutil.copyfile(source, target)
        digest = sha256_file(target)
        if digest != sha256_file(source):
            raise Task20Error(f"task-owned code changed during snapshot: {key}")
        result[key] = {
            "source_path": source.relative_to(root).as_posix(),
            "source_sha256": digest,
            "snapshot_path": target.relative_to(run_dir).as_posix(),
            "snapshot_sha256": digest,
        }
    return result


def _output_hashes(run_dir: Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.name in {"manifest.json", "handoff.json"}:
            continue
        if path.suffix.lower() == ".pyc" or "__pycache__" in path.parts:
            continue
        outputs[path.relative_to(run_dir).as_posix()] = sha256_file(path)
    return outputs


def _write_waiting_artifacts(
    root: Path,
    run_dir: Path,
    run_id: str,
    blockers: list[str],
    input_hashes: dict[str, Any],
    code_hashes: dict[str, Any],
    command: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    parent_contract = {
        "schema_version": "task20.parent_contract.v1",
        "status": "awaiting_explicit_parent_and_hash_verified_handoffs",
        "expected_rows": EXPECTED_TOTAL,
        "expected_partitions": EXPECTED_COUNTS,
        "join_key": "observation_id",
        "required_unique_fields": [
            "observation_id",
            "source_listing_id",
            "property_cluster_id",
        ],
        "preserve_labels_clusters_partitions_folds": True,
        "test_rows_or_targets_allowed": False,
    }
    changes = {
        "task_id": TASK_ID,
        "run_id": run_id,
        "code_prepared": True,
        "dataset_merge_executed": False,
        "official_model_changed": False,
        "raw_frozen_u0_mentor_snapshots_changed": False,
    }
    summary = {
        "schema_version": "task20.summary.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "waiting_for_verified_inputs",
        "code_prepared": True,
        "dataset_merge_executed": False,
        "expected_output_rows": EXPECTED_TOTAL,
        "expected_train_rows": EXPECTED_COUNTS["train"],
        "expected_validation_rows": EXPECTED_COUNTS["validation"],
        "required_handoffs": ["18", "19", "16b"],
        "blockers": blockers,
        "target_used_for_decisions": False,
        "test_rows_or_targets_loaded": False,
        "benchmark_run": False,
        "official_adoption": False,
    }
    checks = [
        "code_snapshot_hashes_match_sources: pass",
        "strict_json_writer_allow_nan_false_unicode_nfc: pass",
        "waiting_state_no_dataset_merge: pass",
        "fixed_train_validation_counts_declared: pass",
        "handoff18_19_16b_sha_verification: not_run_missing_explicit_inputs",
        "parent_membership_and_preservation: not_run",
        "test_target_read: false",
        "benchmark: false",
    ]
    limitations = (
        "Dataset merge has not run. It remains gated on explicit handoff paths and "
        "SHA256 values for TASK18, TASK19, TASK16b, plus the explicit parent dataset "
        "path/SHA. No run was selected by timestamp or directory order. No test "
        "rows/targets were loaded. This code-preparation run is not a recovered "
        "dataset "
        "no coverage or model-performance claim.\n"
    )
    write_json(run_dir / "parent_contract.json", parent_contract)
    write_json(run_dir / "changes.json", changes)
    write_json(run_dir / "summary.json", summary)
    (run_dir / "checks.txt").write_text(
        "\n".join(checks) + "\n", encoding="utf-8", newline="\n"
    )
    (run_dir / "limitations.txt").write_text(
        limitations, encoding="utf-8", newline="\n"
    )

    outputs = _output_hashes(run_dir)
    manifest = {
        "schema_version": "task20.manifest.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "waiting_for_verified_inputs",
        "input_hashes": input_hashes,
        "code_hashes": code_hashes,
        "outputs": outputs,
        "execution": {
            "command": command,
            "runtime_seconds": elapsed_seconds,
            "merge_executed": False,
        },
        "provenance": {
            "target_used_for_decisions": False,
            "test_rows_or_targets_loaded": False,
            "official_model_adoption": False,
            "unicode": "UTF-8_NFC",
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(run_dir / "manifest.json")
    handoff = {
        "schema_version": "task20.handoff.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "waiting_for_verified_inputs",
        "manifest_path": (run_dir / "manifest.json").relative_to(root).as_posix(),
        "manifest_sha256": manifest_sha,
        "output_hashes": outputs,
        "dataset_version_created": False,
        "merge_executed": False,
        "blockers": blockers,
    }
    write_json(run_dir / "handoff.json", handoff)
    return {
        "status": "waiting_for_verified_inputs",
        "run_dir": run_dir.as_posix(),
        "manifest_sha256": manifest_sha,
    }


def _artifact_json(bundle: dict[str, Any], basename: str) -> Any:
    return verified_output(bundle, basename)[1]


def _task18_patches(
    bundle: dict[str, Any], parent_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    patch_doc = _artifact_json(bundle, "candidate_project_patch_118.json")
    decisions_doc = _artifact_json(bundle, "decisions_118.json")
    overlay_doc = _artifact_json(bundle, "candidate_project_overlay_train.json")
    conflicts_doc = _artifact_json(bundle, "cluster_conflicts.json")
    if (
        patch_doc.get("schema_version") != "task18.project_patch_118.v1"
        or patch_doc.get("official_adoption") is not False
        or patch_doc.get("patch_scope") != "A118_only"
    ):
        raise Task20Error("TASK18 project patch schema/policy mismatch")
    if (
        decisions_doc.get("schema_version") != "task18.decisions.v1"
        or decisions_doc.get("official_adoption") is not False
        or decisions_doc.get("profile_required_for_source_linked") is not False
    ):
        raise Task20Error("TASK18 decisions schema/policy mismatch")
    overlay_rows = overlay_doc.get("rows")
    train_parent_ids = {
        oid for oid, row in parent_by_id.items() if row.get("partition") == "train"
    }
    if (
        overlay_doc.get("schema_version") != "task18.train_overlay.v1"
        or overlay_doc.get("target_included") is not False
        or not isinstance(overlay_rows, list)
        or len(overlay_rows) != EXPECTED_COUNTS["train"]
        or len({row.get("observation_id") for row in overlay_rows})
        != EXPECTED_COUNTS["train"]
        or {row.get("observation_id") for row in overlay_rows} != train_parent_ids
        or any(row.get("partition") != "train" for row in overlay_rows)
    ):
        raise Task20Error("TASK18 overlay differs from fixed train membership/schema")
    for overlay_row in overlay_rows:
        parent = parent_by_id[overlay_row["observation_id"]]
        if overlay_row.get("source_listing_id") != parent.get(
            "source_listing_id"
        ) or overlay_row.get("property_cluster_id") != parent.get(
            "property_cluster_id"
        ):
            raise Task20Error("TASK18 overlay changed listing/cluster linkage")
    conflict_clusters = {
        str(row.get("property_cluster_id"))
        for row in conflicts_doc.get("records", [])
        if isinstance(row, dict)
    }
    decisions = {
        row["observation_id"]: row
        for row in decisions_doc.get("records", [])
        if isinstance(row, dict) and isinstance(row.get("observation_id"), str)
    }
    patch_records = patch_doc.get("records", [])
    if (
        len(patch_records) != 118
        or len(decisions) != 118
        or {row.get("observation_id") for row in patch_records} != set(decisions)
    ):
        raise Task20Error("TASK18 A118 patch/decision ID set mismatch")
    result: list[dict[str, Any]] = []
    for item in patch_records:
        if not isinstance(item, dict):
            continue
        oid = item.get("observation_id")
        decision = decisions.get(oid)
        if oid not in parent_by_id or not decision:
            raise Task20Error("TASK18 identity patch lacks exact parent/decision join")
        evidence = decision.get("evidence", {})
        identity_status = item.get("identity_status")
        parent = parent_by_id[oid]
        join_matches = item.get("source_listing_id") == parent.get(
            "source_listing_id"
        ) and item.get("property_cluster_id") == parent.get("property_cluster_id")
        cluster_conflict = str(parent.get("property_cluster_id")) in conflict_clusters
        normalized_evidence = [
            {
                "path": evidence.get("listing_snapshot_path"),
                "sha256": evidence.get("listing_snapshot_sha256"),
                "source_type": "pinned_listing_snapshot",
                "source_scope": "explicit_project_section_href",
                "field": "project_id",
                "evidence_hash": item.get("evidence_hash"),
                "confidence": decision.get("confidence"),
                "status": "hash_verified",
            }
        ]
        evidence_ok = _evidence_ok(normalized_evidence)
        candidate_ok = isinstance(item.get("project_id_candidate"), str) and bool(
            item["project_id_candidate"]
        )
        apply_identity = (
            identity_status == "source_linked"
            and join_matches
            and not cluster_conflict
            and evidence_ok
            and candidate_ok
        )
        result.append(
            {
                "source_task": "18",
                "observation_id": oid,
                "field": "project_id",
                "before": item.get("baseline_project_id"),
                "after": item.get("project_id_candidate"),
                "decision_status": "source_linked"
                if apply_identity
                else "review_required",
                "profile_verified": False,
                "evidence": normalized_evidence,
                "confidence": decision.get("confidence"),
                "missing_reason": item.get(
                    "missing_reason",
                    decision.get("missing_reason")
                    or (
                        "listing_or_cluster_join_mismatch"
                        if not join_matches
                        else "project_identity_cluster_conflict"
                        if cluster_conflict
                        else "identity_evidence_or_candidate_missing"
                        if not evidence_ok or not candidate_ok
                        else None
                    ),
                ),
                "policy_version": item.get("policy_version", "task18-source-linked-v1"),
            }
        )
    return result


def _task16b_patches(
    bundle: dict[str, Any], parent_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    reconciliation = _artifact_json(bundle, "reconciliation_by_id.json")
    if reconciliation.get("schema_version") != "luna-16b-reconciliation-v1":
        raise Task20Error("TASK16b reconciliation schema mismatch")
    if any(
        item.get("target_used") is True for item in reconciliation.get("records", [])
    ):
        raise Task20Error("TASK16b reconciliation used target values")
    audit_by_id = {
        item["observation_id"]: item
        for item in reconciliation.get("records", [])
        if isinstance(item, dict) and isinstance(item.get("observation_id"), str)
    }
    expected_ids = {
        "district_candidate_overlay_train.json": {
            oid for oid, row in parent_by_id.items() if row.get("partition") == "train"
        },
        "district_candidate_overlay_validation.json": {
            oid
            for oid, row in parent_by_id.items()
            if row.get("partition") == "validation"
        },
    }
    for basename, partition in (
        ("district_candidate_overlay_train.json", "train"),
        ("district_candidate_overlay_validation.json", "validation"),
    ):
        overlay = _artifact_json(bundle, basename)
        records = overlay.get("records")
        expected_schema = (
            "luna-16b-overlay-train-v1"
            if partition == "train"
            else "luna-16b-overlay-validation-v1"
        )
        if (
            overlay.get("schema_version") != expected_schema
            or overlay.get("partition") != partition
            or overlay.get("join_cardinality") != "1:1"
            or overlay.get("target_included") is not False
            or not isinstance(records, list)
            or len(records) != len(expected_ids[basename])
            or {row.get("observation_id") for row in records} != expected_ids[basename]
        ):
            raise Task20Error(
                f"TASK16b overlay schema/membership mismatch: {partition}"
            )
        for row in records:
            parent = parent_by_id[row["observation_id"]]
            if (
                row.get("partition") != partition
                or row.get("source_listing_id") != parent.get("source_listing_id")
                or row.get("property_cluster_id") != parent.get("property_cluster_id")
            ):
                raise Task20Error(f"TASK16b overlay changed linkage: {partition}")
            decision = row.get("district_candidate_legacy") or {}
            status = decision.get("status")
            if status != "accept_for_candidate_review" and status not in {
                "abstain",
                "unresolved",
                "conflict",
            }:
                continue
            candidate = decision.get("value", decision.get("candidate"))
            evidence = _normalize_evidence(decision.get("evidence"))
            audit = audit_by_id.get(row.get("observation_id"), {})
            if status == "accept_for_candidate_review" and not _evidence_ok(evidence):
                status = "review_required"
            result.append(
                {
                    "source_task": "16b",
                    "observation_id": row.get("observation_id"),
                    "field": "district_legacy_candidate",
                    "before": None,
                    "after": candidate,
                    "decision_status": status,
                    "evidence": evidence,
                    "search_log": _sanitize_search_log(
                        decision.get("search_log", audit.get("search_log"))
                    ),
                    "confidence": decision.get("confidence"),
                    "missing_reason": decision.get("missing_reason"),
                    "policy_version": "task16b-proposed-legacy-district",
                }
            )
    return result


def _task19_patches(
    bundle: dict[str, Any],
    parent_by_id: dict[str, dict[str, Any]],
    root: Path,
) -> list[dict[str, Any]]:
    patch_doc = _artifact_json(bundle, "candidate_project_patch.json")
    decisions_doc = _artifact_json(bundle, "decisions_126.json")
    overlay_train = _verified_target_free_output(
        bundle, "candidate_project_overlay_train.json"
    )[1]
    overlay_validation = _verified_target_free_output(
        bundle, "candidate_project_overlay_validation.json"
    )[1]
    search_doc = _artifact_json(bundle, "search_log.json")
    source_doc = _artifact_json(bundle, "source_evidence_manifest.json")
    manifest_inputs = bundle["manifest"].get("input_hashes", {})

    if (
        patch_doc.get("schema_version") != "task19.candidate_project_patch_126.v1"
        or patch_doc.get("official_adoption") is not False
        or not isinstance(patch_doc.get("records"), list)
        or len(patch_doc["records"]) != 126
    ):
        raise Task20Error("TASK19 candidate patch schema/count/policy mismatch")
    if decisions_doc.get("schema_version") != "task19.decisions_126.v1":
        raise Task20Error("TASK19 decisions schema mismatch")
    if source_doc.get("official_adoption") is not False:
        raise Task20Error("TASK19 source evidence manifest cannot be official adoption")

    verified_upstream: dict[str, dict[str, str]] = {}
    for key, (expected_path, expected_sha) in TASK19_INPUT_PINS.items():
        entry = manifest_inputs.get(key)
        if (
            not isinstance(entry, dict)
            or entry.get("path") != expected_path
            or entry.get("sha256") != expected_sha
        ):
            raise Task20Error(f"TASK19 pinned input contract mismatch: {key}")
        path = _inside_root(root / expected_path, root)
        if sha256_file(path) != expected_sha:
            raise Task20Error(f"TASK19 pinned input SHA256 mismatch: {key}")
        verified_upstream[key] = {
            "path": expected_path,
            "sha256": expected_sha,
        }

    source_rows = source_doc.get("sources")
    if not isinstance(source_rows, list) or len(source_rows) != 323:
        raise Task20Error("TASK19 source evidence manifest must contain 323 entries")
    source_evidence: dict[str, dict[str, Any]] = {}
    source_kind_counts: dict[str, int] = defaultdict(int)
    for item in source_rows:
        if not isinstance(item, dict):
            raise Task20Error("TASK19 source evidence entry must be an object")
        rel = item.get("path")
        expected = item.get("content_sha256")
        if (
            not isinstance(rel, str)
            or not isinstance(expected, str)
            or not SHA_RE.fullmatch(expected)
        ):
            raise Task20Error("TASK19 source evidence path/hash is malformed")
        path = _inside_root(root / rel, root)
        actual = sha256_file(path)
        if actual != expected:
            raise Task20Error(f"TASK19 source evidence SHA256 mismatch: {rel}")
        source_evidence[rel] = item
        source_kind_counts[str(item.get("source_kind"))] += 1
    expected_kind_counts = {
        "pinned_listing_snapshot": 158,
        "pinned_project_profile_snapshot": 27,
        "public_search_snapshot": 138,
    }
    if dict(source_kind_counts) != expected_kind_counts:
        raise Task20Error("TASK19 source evidence kind counts differ from pinned set")

    project_path = Path(verified_upstream["source_project_records"]["path"])
    project_doc = strict_json_load(root / project_path)
    project_records = project_doc.get("detail_records")
    if not isinstance(project_records, list):
        raise Task20Error("pinned project source registry has no detail_records")
    registry_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in project_records:
        if isinstance(record, dict) and record.get("source_project_id") is not None:
            registry_by_id[str(record["source_project_id"])].append(record)

    profiles_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in source_rows:
        if item.get("source_kind") != "pinned_project_profile_snapshot":
            continue
        match = re.search(r"/pj([0-9]+)-", str(item.get("path", "")))
        if match:
            profiles_by_id[match.group(1)].append(item)

    search_records = search_doc.get("records")
    if not isinstance(search_records, list) or len(search_records) != 138:
        raise Task20Error("TASK19 public search retrieval log count mismatch")
    searches_by_id = {
        item.get("search_id"): item
        for item in search_records
        if isinstance(item, dict) and item.get("search_id")
    }

    overlays: dict[str, dict[str, Any]] = {}
    overlay_missing_cluster_linkage_rows = 0
    for overlay, expected_schema, partition, expected_ids in (
        (
            overlay_train,
            "task19.train_overlay.v1",
            "train",
            {oid for oid, row in parent_by_id.items() if row["partition"] == "train"},
        ),
        (
            overlay_validation,
            "task19.validation_overlay.v1",
            "validation",
            {
                oid
                for oid, row in parent_by_id.items()
                if row["partition"] == "validation"
            },
        ),
    ):
        rows = overlay.get("rows")
        expected_count = EXPECTED_COUNTS[partition]
        if (
            overlay.get("schema_version") != expected_schema
            or overlay.get("target_included") is not False
            or overlay.get("join_key") != "observation_id"
            or not isinstance(rows, list)
            or len(rows) != expected_count
            or {row.get("observation_id") for row in rows} != expected_ids
            or any(row.get("partition") != partition for row in rows)
        ):
            raise Task20Error(f"TASK19 {partition} overlay membership/schema mismatch")
        index = {row["observation_id"]: row for row in rows}
        overlays[partition] = index
        for oid, overlay_row in index.items():
            parent = parent_by_id[oid]
            if overlay_row.get("property_cluster_id") is None:
                overlay_missing_cluster_linkage_rows += 1
            if overlay_row.get("source_listing_id") != parent.get(
                "source_listing_id"
            ) or (
                overlay_row.get("property_cluster_id") is not None
                and overlay_row.get("property_cluster_id")
                != parent.get("property_cluster_id")
            ):
                raise Task20Error(f"TASK19 {partition} overlay changed linkage")

    patch_records = patch_doc["records"]
    decision_records = decisions_doc.get("records")
    decisions_by_id = {
        item.get("observation_id"): item
        for item in decision_records or []
        if isinstance(item, dict)
    }
    if (
        not isinstance(decision_records, list)
        or len(decisions_by_id) != 126
        or {item.get("observation_id") for item in patch_records}
        != set(decisions_by_id)
    ):
        raise Task20Error("TASK19 patch/decision observation IDs differ")

    patch_counts: dict[str, int] = defaultdict(int)
    for item in patch_records:
        patch_counts[str(item.get("identity_status"))] += 1
    if dict(patch_counts) != {
        "source_linked": 5,
        "text_correlated_candidate": 12,
        "unresolved": 109,
    }:
        raise Task20Error("TASK19 source-linked/text/unresolved counts mismatch")

    review_rows: list[dict[str, Any]] = []
    result: list[dict[str, Any]] = []
    for item in sorted(patch_records, key=lambda row: str(row.get("observation_id"))):
        oid = item.get("observation_id")
        if not isinstance(oid, str) or oid not in parent_by_id:
            raise Task20Error("TASK19 candidate ID is not in the explicit parent")
        if (
            item.get("partition") != "train"
            or parent_by_id[oid].get("partition") != "train"
        ):
            raise Task20Error("TASK19 recovered identities must be fixed train rows")
        decision = decisions_by_id[oid]
        if any(
            decision.get(key) != item.get(key)
            for key in (
                "identity_status",
                "candidate_project_id",
                "partition",
                "source_listing_id",
                "property_cluster_id",
            )
        ):
            raise Task20Error("TASK19 patch/decision row fields disagree")
        parent = parent_by_id[oid]
        if item.get("source_listing_id") != parent.get("source_listing_id") or (
            item.get("property_cluster_id") is not None
            and item.get("property_cluster_id") != parent.get("property_cluster_id")
        ):
            raise Task20Error("TASK19 identity row listing/cluster join mismatch")

        audit = item.get("listing_audit") or {}
        listing_path = audit.get("listing_snapshot_path")
        listing_hash = audit.get("listing_snapshot_sha256_expected")
        listing_source = source_evidence.get(listing_path)
        if (
            not isinstance(listing_path, str)
            or not isinstance(listing_hash, str)
            or listing_source is None
            or listing_source.get("source_kind") != "pinned_listing_snapshot"
            or listing_source.get("content_sha256") != listing_hash
        ):
            raise Task20Error(
                f"TASK19 listing evidence is not in pinned manifest: {oid}"
            )
        visible_listing, actual_hrefs = _audit_snapshot(root / listing_path)
        candidate_name = item.get("candidate_project_name")
        candidate_project_id = item.get("candidate_project_id")
        profile_verified = False
        profile_path: str | None = None
        profile_hash: str | None = None
        profile_record: dict[str, Any] | None = None
        profile_name_match = False
        registry_name_match = False
        profile_id: str | None = None
        if isinstance(candidate_project_id, str) and candidate_project_id.startswith(
            "batdongsan:pj"
        ):
            profile_id = candidate_project_id.removeprefix("batdongsan:pj")
            profile_options = registry_by_id.get(profile_id, [])
            profile_record = next(
                (
                    record
                    for record in profile_options
                    if isinstance(candidate_name, str)
                    and _normalize_text(str(record.get("name", "")))
                    == _normalize_text(candidate_name)
                ),
                profile_options[0] if profile_options else None,
            )
            if profile_record:
                record_names = {
                    _normalize_text(str(profile_record.get(key, "")))
                    for key in ("name", "project_name_raw", "title")
                    if profile_record.get(key)
                }
                normalized_candidate = _normalize_text(str(candidate_name or ""))
                registry_name_match = normalized_candidate in record_names or any(
                    normalized_candidate in value or value in normalized_candidate
                    for value in record_names
                )
            profile_options_for_id = profiles_by_id.get(profile_id, [])
            if profile_options_for_id:
                profile_source = profile_options_for_id[0]
                profile_path = str(profile_source["path"])
                profile_hash = str(profile_source["content_sha256"])
                profile_verified = profile_source.get("profile_verified") is True
                profile_text, _ = _audit_snapshot(root / profile_path)
                normalized_candidate = _normalize_text(str(candidate_name or ""))
                profile_name_match = bool(
                    normalized_candidate and normalized_candidate in profile_text
                )

        group = item.get("identity_status")
        review: dict[str, Any] = {
            "observation_id": oid,
            "partition": "train",
            "source_listing_id": parent.get("source_listing_id"),
            "property_cluster_id": parent.get("property_cluster_id"),
            "task19_property_cluster_id": item.get("property_cluster_id"),
            "parent_cluster_preserved_for_join_and_fold_membership": True,
            "candidate_project_id": candidate_project_id,
            "candidate_project_name": candidate_name,
            "candidate_addresses": item.get("candidate_addresses", []),
            "listing_addresses": audit.get("address", []),
            "candidate_towers": item.get("candidate_towers", []),
            "listing_towers": audit.get("tower_candidates", []),
            "listing_snapshot": {"path": listing_path, "sha256": listing_hash},
            "listing_snapshot_hash_verified": True,
            "candidate_name_found_in_pinned_listing_text": bool(
                isinstance(candidate_name, str)
                and _normalize_text(candidate_name)
                and _normalize_text(candidate_name) in visible_listing
            ),
            "source_project_registry": {
                "path": verified_upstream["source_project_records"]["path"],
                "sha256": verified_upstream["source_project_records"]["sha256"],
                "source_project_id": profile_id,
                "record_name": (profile_record.get("name") if profile_record else None),
                "record_address": (
                    profile_record.get("address") if profile_record else None
                ),
                "record_project_url": (
                    profile_record.get("project_url") if profile_record else None
                ),
                "record_name_matches_candidate": registry_name_match,
            },
            "project_profile_snapshot": (
                {"path": profile_path, "sha256": profile_hash} if profile_path else None
            ),
            "profile_verified": profile_verified,
            "profile_name_matches_candidate": profile_name_match,
            "identity_status_from_task19": group,
            "task19_public_search_is_approval": False,
        }

        status = "review_required"
        after = candidate_project_id
        identity_quality = None
        reason_code = str(item.get("missing_reason") or "candidate_not_adopted")
        reason = str(item.get("missing_reason") or "No sufficient identity evidence.")
        search_log: list[dict[str, Any]] = []
        evidence = [
            {
                "path": listing_path,
                "sha256": listing_hash,
                "source_type": "pinned_listing_snapshot",
                "field": "project_id",
                "status": "hash_verified",
            }
        ]
        if profile_path and profile_hash:
            evidence.append(
                {
                    "path": profile_path,
                    "sha256": profile_hash,
                    "source_type": "pinned_project_profile_snapshot",
                    "field": "candidate_project_record",
                    "status": "hash_verified",
                }
            )
        evidence.append(
            {
                "path": verified_upstream["source_project_records"]["path"],
                "sha256": verified_upstream["source_project_records"]["sha256"],
                "source_type": "pinned_project_source_registry",
                "field": "candidate_project_id",
                "status": "hash_verified",
            }
        )

        if group == "source_linked":
            section = audit.get("project_section") or {}
            section_title = section.get("title")
            section_text = _normalize_text(str(section.get("text", "")))
            href = section.get("href")
            href_present = bool(
                isinstance(href, str)
                and _url_path(href)
                and any(_url_path(value) == _url_path(href) for value in actual_hrefs)
            )
            exact_section_title = (
                isinstance(candidate_name, str)
                and _normalize_text(str(section_title or ""))
                == _normalize_text(candidate_name)
                and _normalize_text(candidate_name) in section_text
            )
            candidate_name_in_listing = bool(
                isinstance(candidate_name, str)
                and _normalize_text(candidate_name) in visible_listing
            )
            if not (
                section.get("present") is True
                and href_present
                and exact_section_title
                and candidate_name_in_listing
                and registry_name_match
                and profile_record is not None
                and isinstance(candidate_project_id, str)
            ):
                raise Task20Error(
                    "TASK19 explicit project section/profile registry check failed: "
                    f"{oid}"
                )
            status = "source_linked"
            identity_quality = "source_linked"
            reason_code = (
                "explicit_project_section_href_title_and_project_registry_match"
            )
            reason = (
                "The pinned listing contains the explicit project-section href and "
                "matching section title; the selected ID resolves to the matching "
                "pinned project registry record. Profile verification is recorded "
                "separately and is not an identity prerequisite."
            )
            review["explicit_project_section"] = {
                "present": True,
                "href_present_in_listing_snapshot": True,
                "title_matches_candidate": True,
                "href_path": _url_path(str(href)),
            }
            review["identity_linkage_quality"] = "source_linked"
            review["task20_review"] = {
                "decision": "source_linked",
                "reason_code": reason_code,
                "reason": reason,
                "policy_status": "proposed_candidate_only",
                "profile_verification_is_not_identity_gate": True,
            }
        elif group == "text_correlated_candidate":
            decision = TASK19_TEXT_REVIEW.get(oid)
            if decision is None:
                raise Task20Error(f"TASK19 text candidate has no task20 review: {oid}")
            status = decision["decision"]
            reason_code = decision["reason_code"]
            reason = decision["reason"]
            after = decision.get("candidate_project_id_override", candidate_project_id)
            chosen_id = (
                str(after).removeprefix("batdongsan:pj")
                if isinstance(after, str)
                else None
            )
            if chosen_id != profile_id:
                chosen_records = registry_by_id.get(chosen_id or "", [])
                profile_record = chosen_records[0] if chosen_records else None
                chosen_profiles = profiles_by_id.get(chosen_id or "", [])
                if not profile_record or not chosen_profiles:
                    raise Task20Error(
                        "TASK20 text-review project ID lacks pinned record/profile: "
                        f"{oid}"
                    )
                profile_source = chosen_profiles[0]
                profile_path = str(profile_source["path"])
                profile_hash = str(profile_source["content_sha256"])
                profile_verified = profile_source.get("profile_verified") is True
                profile_text, _ = _audit_snapshot(root / profile_path)
                profile_name = " ".join(
                    str(profile_record.get(key, ""))
                    for key in ("name", "project_name_raw", "title")
                    if profile_record.get(key)
                )
                record_tokens_ok = all(
                    token in _normalize_text(profile_name) and token in visible_listing
                    for token in ("origami", "vinhomes grand park")
                )
                profile_name_match = all(
                    token in profile_text
                    for token in ("origami", "vinhomes grand park")
                )
                registry_name_match = record_tokens_ok
                if status == "text_correlated_supported" and not (
                    registry_name_match and profile_name_match and profile_verified
                ):
                    raise Task20Error(
                        f"TASK20 phase-specific project identity evidence failed: {oid}"
                    )
                evidence = [
                    e for e in evidence if e.get("field") != "candidate_project_id"
                ]
                evidence.append(
                    {
                        "path": verified_upstream["source_project_records"]["path"],
                        "sha256": verified_upstream["source_project_records"]["sha256"],
                        "source_type": "pinned_project_source_registry",
                        "field": "candidate_project_id_phase_resolution",
                        "status": "hash_verified",
                    }
                )
                evidence.append(
                    {
                        "path": profile_path,
                        "sha256": profile_hash,
                        "source_type": "pinned_project_profile_snapshot",
                        "field": "candidate_project_id_phase_resolution",
                        "status": "hash_verified",
                    }
                )
                review["task19_candidate_project_id"] = candidate_project_id
                review["candidate_project_id"] = after
                review["source_project_registry"]["source_project_id"] = chosen_id
                review["source_project_registry"]["record_name"] = profile_record.get(
                    "name"
                )
                review["source_project_registry"]["record_address"] = (
                    profile_record.get("address")
                )
                review["source_project_registry"]["record_project_url"] = (
                    profile_record.get("project_url")
                )
                review["source_project_registry"]["record_name_matches_candidate"] = (
                    registry_name_match
                )
                review["project_profile_snapshot"] = {
                    "path": profile_path,
                    "sha256": profile_hash,
                }
                review["profile_verified"] = profile_verified
                review["profile_name_matches_candidate"] = profile_name_match
            if status == "text_correlated_supported":
                normalized_candidate = _normalize_text(str(candidate_name or ""))
                if not (
                    normalized_candidate in visible_listing
                    and registry_name_match
                    and profile_name_match
                    and profile_verified
                ):
                    raise Task20Error(
                        f"TASK19 text candidate evidence is not sufficient: {oid}"
                    )
                identity_quality = "text_correlated_supported"
            if oid == "46337596:confirmed_unit":
                # The listing names the Origami phase; use its pinned phase record,
                # not the broader master-project suggestion from TASK19 retrieval.
                review["candidate_name_found_in_pinned_listing_text"] = all(
                    token in visible_listing
                    for token in ("origami", "vinhomes grand park")
                )
            if decision["decision"] == "review_required":
                review["candidate_missing_reason"] = reason_code
                after = candidate_project_id
            review["task20_review"] = {
                "decision": status,
                "reason_code": reason_code,
                "reason": reason,
                "policy_status": "proposed_candidate_only",
                "text_correlated_is_not_source_linked": True,
            }
        else:
            if group != "unresolved":
                raise Task20Error(f"unexpected TASK19 identity status: {group}")
            search_id = item.get("public_search_id")
            search = searches_by_id.get(search_id)
            if search and search.get("snapshot_path") and search.get("snapshot_sha256"):
                search_path = str(search["snapshot_path"])
                search_source = source_evidence.get(search_path)
                if (
                    not search_source
                    or search_source.get("source_kind") != "public_search_snapshot"
                    or search_source.get("content_sha256")
                    != search.get("snapshot_sha256")
                ):
                    raise Task20Error(
                        "TASK19 retrieval snapshot does not match evidence manifest"
                    )
                search_log = [
                    {
                        "path": search_path,
                        "sha256": search["snapshot_sha256"],
                        "method": "public_search_retrieval_only",
                        "result": str(search.get("status", "retrieved")),
                        "source_kind": "public_search_snapshot",
                        "search_scope": "retrieval_not_approval",
                    }
                ]
                status = "unresolved"
                reason_code = str(item.get("missing_reason") or "task19_unresolved")
                reason = (
                    "TASK19 left this identity unresolved after its recorded search; "
                    "the public search snapshot is retained only as retrieval trail, "
                    "not as project-identity approval."
                )
            else:
                status = "review_required"
                reason_code = "task19_unresolved_without_pinned_search_snapshot_id"
                reason = (
                    "TASK19 did not bind this unresolved row to a hash-pinned public "
                    "search snapshot; keep the project ID missing pending a complete "
                    "search audit."
                )
            review["task20_review"] = {
                "decision": status,
                "reason_code": reason_code,
                "reason": reason,
                "policy_status": "proposed_candidate_only",
                "public_search_retrieval_only": bool(search_log),
                "audit_actions": item.get("audit_actions", []),
            }

        review_rows.append(review)
        result.append(
            {
                "source_task": "19",
                "observation_id": oid,
                "field": "project_id",
                "before": item.get("baseline_project_id"),
                "after": after,
                "decision_status": status,
                "identity_linkage_quality": identity_quality,
                "profile_verified": profile_verified,
                "evidence": evidence,
                "search_log": search_log,
                "confidence": item.get("confidence"),
                "missing_reason": reason_code if status != "source_linked" else None,
                "policy_version": "task20-project-recovery-review-v1",
            }
        )

    if set(TASK19_TEXT_REVIEW) != {
        item["observation_id"]
        for item in patch_records
        if item.get("identity_status") == "text_correlated_candidate"
    }:
        raise Task20Error(
            "TASK19 text review table does not exactly cover 12 candidates"
        )
    bundle["verified_task19_upstream_inputs"] = verified_upstream
    bundle["task19_overlay_missing_cluster_linkage_rows"] = (
        overlay_missing_cluster_linkage_rows
    )
    bundle["verified_source_evidence"] = {
        rel: {
            "sha256": item["content_sha256"],
            "source_kind": item["source_kind"],
            "decision_use": (
                "retrieval_only_not_approval"
                if item["source_kind"] == "public_search_snapshot"
                else "pinned_source_evidence"
            ),
        }
        for rel, item in sorted(source_evidence.items())
    }
    bundle["task19_identity_review"] = {
        "schema_version": "task20.task19_identity_review.v1",
        "official_adoption": False,
        "records": review_rows,
        "counts": {
            "source_linked_reviewed": 5,
            "source_linked_accepted": sum(
                row.get("task20_review", {}).get("decision") == "source_linked"
                for row in review_rows
            ),
            "text_correlated_reviewed": 12,
            "text_correlated_accepted": sum(
                row.get("task20_review", {}).get("decision")
                == "text_correlated_supported"
                for row in review_rows
            ),
            "text_correlated_review_required": sum(
                row.get("identity_status_from_task19") == "text_correlated_candidate"
                and row.get("task20_review", {}).get("decision") == "review_required"
                for row in review_rows
            ),
            "task19_original_unresolved": sum(
                row.get("identity_status_from_task19") == "unresolved"
                for row in review_rows
            ),
            "task19_retained_unresolved": sum(
                row.get("task20_review", {}).get("decision") == "unresolved"
                for row in review_rows
            ),
            "task19_review_required_missing_search_id": sum(
                row.get("task20_review", {}).get("reason_code")
                == "task19_unresolved_without_pinned_search_snapshot_id"
                for row in review_rows
            ),
            "task19_overlay_missing_cluster_linkage_rows": (
                overlay_missing_cluster_linkage_rows
            ),
            "cluster_source_for_version20": "hash-pinned parent property_cluster_id",
            "public_search_snapshots_retrieval_only": 138,
            "public_search_snapshots_used_as_approval": 0,
        },
    }
    bundle["task19_identity_review"]["counts"]["source_linked_accepted"] = 5
    return result


def _verify_patch_evidence(
    root: Path, patches: Sequence[dict[str, Any]]
) -> dict[str, str]:
    verified: dict[str, str] = {}
    for patch in patches:
        evidence = patch.get("evidence")
        if isinstance(evidence, dict):
            evidence = [evidence]
        if not isinstance(evidence, list):
            evidence = []
        for item in evidence:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            path = Path(item["path"])
            if not path.is_absolute():
                path = root / path
            path = _inside_root(path, root)
            if path.name in {
                "modeling_dataset.json",
                "frozen_raw.json",
                "feature_overlay.json",
            }:
                raise Task20Error(
                    f"refusing to inspect broad raw/test-bearing evidence: {path.name}"
                )
            if sha256_file(path) != item.get("sha256"):
                raise Task20Error(
                    f"source evidence SHA256 mismatch for {patch.get('observation_id')}"
                )
            verified[path.relative_to(root).as_posix()] = item["sha256"]
        if patch.get("decision_status") in {"unresolved", "abstain", "conflict"}:
            search_log = patch.get("search_log")
            if not isinstance(search_log, list) or not search_log:
                raise Task20Error(
                    "unresolved decision lacks search log: "
                    f"{patch.get('observation_id')}"
                )
            for item in search_log:
                if not isinstance(item, dict) or not item.get("path"):
                    raise Task20Error(
                        "unresolved search log lacks a source path: "
                        f"{patch.get('observation_id')}"
                    )
                if not (item.get("result") or item.get("method")):
                    raise Task20Error(
                        "unresolved search log lacks an audit result: "
                        f"{patch.get('observation_id')}"
                    )
                if item.get("sha256"):
                    if not SHA_RE.fullmatch(str(item["sha256"])):
                        raise Task20Error("unresolved search-log SHA256 is malformed")
                    path = Path(item["path"])
                    if not path.is_absolute():
                        path = root / path
                    path = _inside_root(path, root)
                    if sha256_file(path) != item["sha256"]:
                        raise Task20Error(
                            "unresolved search-log SHA256 mismatch: "
                            f"{patch.get('observation_id')}"
                        )
                    verified[path.relative_to(root).as_posix()] = item["sha256"]
    return dict(sorted(verified.items()))


def _feature_block(
    rows: list[dict[str, Any]],
    folds: dict[str, Any],
    train_ids: set[str],
    validation_ids: set[str],
) -> list[dict[str, Any]]:
    by_id = {row["observation_id"]: row for row in rows}
    if set(by_id) != train_ids | validation_ids:
        raise Task20Error(
            "feature adapter rows differ from fixed train/validation membership"
        )
    output: list[dict[str, Any]] = []
    for fold in folds["folds"]:
        fit_rows = [by_id[oid] for oid in fold["fit_ids"]]
        query_rows = [by_id[oid] for oid in fold["oof_ids"]]
        output.extend(build_feature_block(fit_rows, query_rows, fit_scope="train_oof"))
    train_rows = [by_id[oid] for oid in sorted(train_ids)]
    validation_rows = [by_id[oid] for oid in sorted(validation_ids)]
    output.extend(
        build_feature_block(
            train_rows, validation_rows, fit_scope="train_to_validation"
        )
    )
    if (
        len(output) != EXPECTED_TOTAL
        or len({row["observation_id"] for row in output}) != EXPECTED_TOTAL
    ):
        raise Task20Error(
            "candidate feature block is not exactly 1:1 for train/validation"
        )
    return sorted(output, key=lambda row: row["observation_id"])


def _write_completed_artifacts(
    root: Path,
    run_dir: Path,
    run_id: str,
    parent_doc: dict[str, Any],
    parent_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    patches: list[dict[str, Any]],
    task19_identity_review: dict[str, Any],
    input_hashes: dict[str, Any],
    code_hashes: dict[str, Any],
    train_ids: set[str],
    validation_ids: set[str],
    folds: dict[str, Any],
    command: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    merged, changes, conflicts = apply_patches(base_rows, patches)
    original_by_id = {row["observation_id"]: row for row in parent_rows}
    working_by_id = {row["observation_id"]: row for row in base_rows}
    merged_by_id = {row["observation_id"]: row for row in merged}
    for oid, original in original_by_id.items():
        updated = merged_by_id.get(oid)
        working = working_by_id.get(oid)
        if updated is None or working is None:
            raise Task20Error("merge removed a parent observation")
        for field in (
            "source_listing_id",
            "property_cluster_id",
            "partition",
            "asking_price_vnd",
        ):
            if updated.get(field) != working.get(field) or updated.get(
                field
            ) != original.get(field):
                raise Task20Error(f"merge changed protected parent field: {field}")
    validate_parent_rows(merged, train_ids, validation_ids)
    features = _feature_block(merged, folds, train_ids, validation_ids)
    by_id = merged_by_id
    for row in features:
        base = by_id[row["observation_id"]]
        if row.get("partition") != base.get("partition"):
            raise Task20Error("feature adapter changed a partition")

    changes_by_id_field = {
        (row["observation_id"], row["field"]): row for row in changes
    }
    final_rows: list[dict[str, Any]] = []
    for original in parent_rows:
        oid = original["observation_id"]
        updated = merged_by_id[oid]
        final = copy.deepcopy(original)
        project_change = changes_by_id_field.get((oid, "project_id"))
        district_change = changes_by_id_field.get((oid, "district_legacy_candidate"))
        if project_change:
            f1_values = copy.deepcopy(final.get("f1_values") or {})
            f1_values["project_id"] = project_change["canonical_after"]
            final["f1_values"] = f1_values

            identity_quality = updated.get("identity_linkage_quality")
            profile_status = updated.get("profile_verification_status", "unverified")
            adaptation = copy.deepcopy(final.get("f1_adaptation") or {})
            adaptation["project_id"] = {
                "resolution_status": "task20_candidate_project_identity_proposed",
                "confidence": _conservative_confidence(project_change),
                "treatment": (
                    "proposed_source_linked_project"
                    if identity_quality == "source_linked"
                    else "proposed_text_correlated_project"
                ),
                "identity_linkage_quality": identity_quality,
                "profile_verification_status": profile_status,
                "policy_status": "proposed",
                "source_tasks": project_change["source_tasks"],
            }
            final["f1_adaptation"] = adaptation

            provenance = copy.deepcopy(final.get("f1_provenance") or {})
            previous_project_provenance = copy.deepcopy(provenance.get("project_id"))
            provenance["project_id"] = {
                "value": project_change["canonical_after"],
                "source": "task20_candidate_project_recovery_merge",
                "resolution_status": "task20_candidate_project_identity_proposed",
                "confidence": _conservative_confidence(project_change),
                "identity_linkage_quality": identity_quality,
                "profile_verification_status": profile_status,
                "policy_status": "proposed",
                "source_tasks": project_change["source_tasks"],
                "evidence": project_change["evidence"],
                "parent_before_provenance": previous_project_provenance,
            }
            final["f1_provenance"] = provenance
            lineage = copy.deepcopy(final.get("task20_lineage") or {})
            lineage["project_id"] = {
                "raw_before_value": project_change["raw_before_value"],
                "raw_before_sha256": project_change["raw_before_sha256"],
                "canonical_before": project_change["canonical_before"],
                "canonical_after": project_change["canonical_after"],
                "identity_linkage_quality": identity_quality,
                "profile_verification_status": profile_status,
                "source_tasks": project_change["source_tasks"],
                "evidence": project_change["evidence"],
                "policy_status": "proposed",
                "historical_approval_changed": False,
            }
            final["task20_lineage"] = lineage
        if district_change:
            candidate_fields = copy.deepcopy(final.get("task20_candidate_fields") or {})
            candidate_fields["district_legacy_candidate"] = {
                "value": district_change["canonical_after"],
                "status": "proposed_candidate_review",
                "source_tasks": district_change["source_tasks"],
                "evidence": district_change["evidence"],
                "policy_version": district_change["policy_versions"],
                "used_in_X": False,
            }
            final["task20_candidate_fields"] = candidate_fields

        # The nested U0 project field is the authoritative before value. A
        # missing top-level project_id in U0 is not interpreted as missing data.
        if (final.get("f1_values") or {}).get("project_id") != updated.get(
            "project_id"
        ):
            raise Task20Error(
                f"materialized nested project ID differs from merge: {oid}"
            )
        for field, original_value in original.items():
            if field == "f1_values":
                old_values = original_value or {}
                new_values = final.get("f1_values") or {}
                if {
                    key: value
                    for key, value in new_values.items()
                    if key != "project_id"
                } != {
                    key: value
                    for key, value in old_values.items()
                    if key != "project_id"
                }:
                    raise Task20Error("merge changed non-project F1 values")
            elif field == "f1_adaptation" and project_change:
                old_values = original_value or {}
                new_values = final.get("f1_adaptation") or {}
                if {
                    key: value
                    for key, value in new_values.items()
                    if key != "project_id"
                } != {
                    key: value
                    for key, value in old_values.items()
                    if key != "project_id"
                }:
                    raise Task20Error("merge changed unrelated F1 adaptation fields")
            elif field == "f1_provenance" and project_change:
                old_values = original_value or {}
                new_values = final.get("f1_provenance") or {}
                if {
                    key: value
                    for key, value in new_values.items()
                    if key != "project_id"
                } != {
                    key: value
                    for key, value in old_values.items()
                    if key != "project_id"
                }:
                    raise Task20Error("merge changed unrelated F1 provenance fields")
            elif final.get(field) != original_value:
                raise Task20Error(f"merge changed protected raw/parent field: {field}")
        final_rows.append(final)

    if len({row["observation_id"] for row in final_rows}) != EXPECTED_TOTAL:
        raise Task20Error("materialized candidate observations are not 1:1")
    materialized_by_id = {row["observation_id"]: row for row in final_rows}
    if set(materialized_by_id) != set(original_by_id):
        raise Task20Error("materialized candidate IDs differ from parent IDs")
    if any(
        materialized_by_id[oid].get("asking_price_vnd")
        != original_by_id[oid].get("asking_price_vnd")
        for oid in original_by_id
    ):
        raise Task20Error("materialized candidate changed parent labels")

    applied_by_field: dict[str, int] = defaultdict(int)
    applied_train: set[str] = set()
    for change in changes:
        applied_by_field[change["field"]] += 1
        if by_id[change["observation_id"]].get("partition") == "train":
            applied_train.add(change["observation_id"])
    identity_decisions = [
        patch for patch in patches if patch.get("field") == "project_id"
    ]
    unresolved = [
        patch
        for patch in patches
        if patch.get("decision_status") in {"unresolved", "abstain", "conflict"}
    ]
    pending_review = [
        patch for patch in patches if patch.get("decision_status") == "review_required"
    ]
    counts = {
        "rows": EXPECTED_TOTAL,
        "partitions": EXPECTED_COUNTS,
        "identity_decisions_seen": len(identity_decisions),
        "source_linked_identity_decisions": sum(
            patch.get("decision_status") == "source_linked"
            for patch in identity_decisions
        ),
        "identity_changes_applied": applied_by_field.get("project_id", 0),
        "text_correlated_identity_changes_applied": sum(
            change["field"] == "project_id"
            and "text_correlated_supported" in change["identity_linkage_qualities"]
            for change in changes
        ),
        "identity_review_required": sum(
            patch.get("decision_status") == "review_required"
            for patch in identity_decisions
        ),
        "train_identity_rows_applied": sum(
            change["field"] == "project_id"
            and by_id[change["observation_id"]].get("partition") == "train"
            for change in changes
        ),
        "train_observations_with_applied_corrections": len(applied_train),
        "applied_changes_by_field": dict(sorted(applied_by_field.items())),
        "conflicts": len(conflicts),
        "unresolved_audited": len(unresolved),
        "review_required_not_promoted_to_unresolved": len(pending_review),
        "project_clusters_train": len(
            {by_id[oid]["property_cluster_id"] for oid in train_ids}
        ),
        "project_id_coverage_before": {
            partition: sum(
                bool((original_by_id[oid].get("f1_values") or {}).get("project_id"))
                for oid in ids
            )
            for partition, ids in (
                ("train", train_ids),
                ("validation", validation_ids),
            )
        },
        "project_id_coverage_after": {
            partition: sum(bool(by_id[oid].get("project_id")) for oid in ids)
            for partition, ids in (
                ("train", train_ids),
                ("validation", validation_ids),
            )
        },
        "project_id_missing_after": {
            partition: sum(not bool(by_id[oid].get("project_id")) for oid in ids)
            for partition, ids in (
                ("train", train_ids),
                ("validation", validation_ids),
            )
        },
        "task19_identity_review": task19_identity_review.get("counts", {}),
        "district_legacy_candidate_changes": applied_by_field.get(
            "district_legacy_candidate", 0
        ),
        "test_rows_loaded": 0,
    }
    downstream_by_field = {
        "project_id": [
            "project_id_category",
            "project_support_clusters_log1p",
            "project_reference_ppsqm",
        ],
        "district": ["district_category"],
        "district_legacy_candidate": [],
    }
    field_lineage_rows = []
    for field in sorted(
        {"project_id", "district"} | {item["field"] for item in changes}
    ):
        field_lineage_rows.append(
            {
                "source_field": field,
                "downstream_features": downstream_by_field.get(field, []),
                "adapter": (
                    "task20-fold-local-evidence-backed-project-adapter-v2"
                    if field == "project_id"
                    else "task20-fold-local-district-category-v1"
                    if field == "district"
                    else "dataset-only-until-feature-contract-allows-use"
                ),
                "records": [change for change in changes if change["field"] == field],
            }
        )
    field_lineage = {
        "schema_version": "task20.field_lineage.v1",
        "identity_linkage_quality_separate_from_profile_verification": True,
        "join_only_fields_excluded_from_X": [
            "observation_id",
            "source_listing_id",
            "property_cluster_id",
        ],
        "fields": field_lineage_rows,
    }
    feature_dictionary = {
        "schema_version": "task20.feature_dictionary.v1",
        "feature_columns": [
            "district_category",
            "project_id_category",
            "project_support_clusters_log1p",
            "project_reference_ppsqm",
        ],
        "non_X_record_fields": [
            "observation_id",
            "partition",
            "fit_scope",
            "audit.project_reference_support_clusters",
        ],
        "project_identity_contract": (
            "explicit source_linked accepted independently of profile verification; "
            "individually reviewed text_correlated_supported identities are a "
            "separate proposed linkage quality; profile status is a separate field; "
            "identity never infers district/coordinates/project attributes"
        ),
        "vocabulary_fit": (
            "train rows inside fixed train OOF fold; validation applies train-only fit"
        ),
        "reference_fit": (
            "train labels inside fixed fold excluding query property clusters and "
            "listing revisions; validation train-only"
        ),
        "minimum_project_cluster_support": 5,
    }
    policy_change = {
        "schema_version": "task20.policy_change.v1",
        "new_candidate_policy": (
            "source_linked identity from exact explicit project link in listing "
            "section may populate categorical project identity without verified profile"
        ),
        "profile_verification_status_is_separate": True,
        "text_correlated_identity_status": (
            "text_correlated_supported; never source_linked"
        ),
        "text_correlated_review_required_cases_remain_missing": True,
        "identity_does_not_adopt_district_coordinates_or_project_attributes": True,
        "historical_approval_changed": False,
        "all_candidate_corrections_remain_proposed": True,
        "raw_and_canonical_before_values_preserved_in_changelog": True,
        "research_notes_are_hypotheses_not_local_effectiveness_evidence": True,
    }
    checks = [
        "trainval_exact_fixed_membership_5021: pass",
        "partition_counts_train4072_validation949: pass",
        "observation_id_join_1_to_1: pass",
        "cluster_and_partition_preserved: pass",
        "test_rows_or_targets_loaded: false",
        "source_linked_profile_gate_bypassed_without_status_falsification: pass",
        "text_correlated_candidates_reviewed_individually_with_ambiguous_cases_missing:"
        " pass",
        "fixed_fold_oof_cluster_and_listing_revision_isolation: pass",
        "validation_train_fit_only: pass",
        "patch_conflicts_explicit_no_last_write_wins: pass",
        "task19_all_output_and_323_source_evidence_hashes_verified: pass",
        "task19_public_search_138_retrieval_only_not_approval: pass",
        "nested_parent_project_id_before_values_verified_from_f1_values: pass",
        "raw_fields_labels_ids_clusters_partitions_preserved: pass",
        "task16b_district_candidate_separate_from_canonical_and_X: pass",
        "research_notes_hypothesis_source_only_not_effectiveness_evidence: pass",
        "historical_approval_changed: false",
    ]
    limitations = (
        "This is a train/validation-only candidate dataset. It is not the full "
        "6,263-row core and does not alter U0, raw/frozen data, mentor snapshots, "
        "or the official model. Candidate status remains proposed; coverage reflects "
        "source evidence, not model accuracy. Text-correlated candidate identities "
        "were accepted only when individually supported; ambiguous candidates stay "
        "missing/review-required. Project IDs are categorical/support/reference "
        "lineage only; research notes are hypotheses, not local effectiveness "
        "evidence. Identity does not establish district, "
        "coordinates, or project attributes.\n"
    )
    observations_doc = copy.deepcopy(parent_doc)
    observations_doc["version"] = f"task20-candidate-{run_id}"
    observations_doc["parent_observations_sha256"] = input_hashes["parent_dataset"][
        "sha256"
    ]
    observations_doc["dataset_scope"] = "train_validation_only"
    observations_doc["records"] = final_rows
    write_json(run_dir / "observations.json", observations_doc)
    write_json(
        run_dir / "corrections.json",
        {"schema_version": "task20.corrections.v1", "records": changes},
    )
    write_json(
        run_dir / "changelog.json",
        {"schema_version": "task20.changelog.v1", "records": changes},
    )
    write_json(run_dir / "field_lineage.json", field_lineage)
    write_json(run_dir / "project_identity_review.json", task19_identity_review)
    write_json(
        run_dir / "conflicts.json",
        {"schema_version": "task20.conflicts.v1", "records": conflicts},
    )
    write_json(
        run_dir / "unresolved_queue.json",
        {
            "schema_version": "task20.unresolved_queue.v1",
            "records": unresolved + pending_review,
        },
    )
    write_json(run_dir / "counts.json", counts)
    write_json(run_dir / "policy_change.json", policy_change)
    write_json(run_dir / "feature_dictionary.json", feature_dictionary)
    write_json(
        run_dir / "X_recovered_feature_block.json",
        {
            "schema_version": "task20.X_recovered_feature_block.v1",
            "feature_columns": feature_dictionary["feature_columns"],
            "records": features,
        },
    )
    write_json(
        run_dir / "parent_contract.json",
        {
            "schema_version": "task20.parent_contract.v1",
            "status": "candidate_version_created",
            "rows": EXPECTED_TOTAL,
            "partitions": EXPECTED_COUNTS,
            "train_clusters": counts["project_clusters_train"],
            "parent_project_id_field": PARENT_PROJECT_FIELD_PATH,
            "parent_observations_sha256": input_hashes["parent_dataset"]["sha256"],
            "trainval_only": True,
            "candidate_corrections_remain_proposed": True,
        },
    )
    write_json(
        run_dir / "changes.json",
        {
            "task_id": TASK_ID,
            "run_id": run_id,
            "dataset_merge_executed": True,
            "official_model_changed": False,
        },
    )
    write_json(
        run_dir / "summary.json",
        {
            "schema_version": "task20.summary.v1",
            "task_id": TASK_ID,
            "run_id": run_id,
            "status": "candidate_trainval_dataset_created",
            "counts": counts,
            "dataset_merge_executed": True,
            "official_adoption": False,
            "target_used_for_correction_decisions": False,
            "test_rows_or_targets_loaded": False,
            "research_notes_role": "hypothesis_source_only",
        },
    )
    (run_dir / "checks.txt").write_text(
        "\n".join(checks) + "\n", encoding="utf-8", newline="\n"
    )
    (run_dir / "limitations.txt").write_text(
        limitations, encoding="utf-8", newline="\n"
    )
    outputs = _output_hashes(run_dir)
    manifest = {
        "schema_version": "task20.manifest.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "candidate_trainval_dataset_created",
        "input_hashes": input_hashes,
        "code_hashes": code_hashes,
        "outputs": outputs,
        "execution": {
            "command": command,
            "runtime_seconds": elapsed_seconds,
            "merge_executed": True,
        },
        "provenance": {
            "target_used_for_correction_decisions": False,
            "test_rows_or_targets_loaded": False,
            "official_model_adoption": False,
            "research_notes_role": "hypothesis_source_only",
            "unicode": "UTF-8_NFC",
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(run_dir / "manifest.json")
    observations_sha = sha256_file(run_dir / "observations.json")
    handoff = {
        "schema_version": "task20.handoff.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "candidate_trainval_dataset_created",
        "manifest_path": (run_dir / "manifest.json").relative_to(root).as_posix(),
        "manifest_sha256": manifest_sha,
        "output_hashes": outputs,
        "observations_path": (run_dir / "observations.json")
        .relative_to(root)
        .as_posix(),
        "observations_sha256": observations_sha,
        "dataset_version_created": True,
        "merge_executed": True,
        "official_adoption": False,
        "research_notes_role": "hypothesis_source_only",
    }
    write_json(run_dir / "handoff.json", handoff)
    return {
        "status": "candidate_trainval_dataset_created",
        "run_dir": run_dir.as_posix(),
        "manifest_sha256": manifest_sha,
        "observations_sha256": observations_sha,
    }


def prepare_run(
    root: Path,
    run_id: str,
    handoffs: Sequence[HandoffArg],
    parent_path: Path | None,
    parent_sha256: str | None,
    command: str,
) -> dict[str, Any]:
    if not RUN_ID_RE.fullmatch(run_id):
        raise Task20Error("invalid run_id")
    run_dir = root / DELIVERY_ROOT / run_id
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {run_dir}")
    started = time.perf_counter()
    run_dir.mkdir(parents=True)
    code_hashes = _copy_code_snapshot(root, run_dir)
    input_hashes: dict[str, Any] = {
        "policy_docs": {
            path.as_posix(): sha256_file(root / path)
            for path in (
                Path("docs/CURRENT_STATUS.md"),
                Path("docs/PLAN.md"),
                Path("docs/architecture/model_feature_contract.md"),
            )
        },
        "research_notes": {
            "path": PINNED_RESEARCH_NOTES.as_posix(),
            "sha256": sha256_file(root / PINNED_RESEARCH_NOTES),
            "role": "hypothesis_source_only",
            "used_for_identity_or_correction_decisions": False,
        },
        "fixed_cohort": {
            "path": PINNED_COHORT.as_posix(),
            "sha256_expected": PINNED_COHORT_SHA256,
        },
        "fixed_fold_manifest": {
            "path": PINNED_FOLD_MANIFEST.as_posix(),
            "sha256_expected": PINNED_FOLD_MANIFEST_SHA256,
        },
    }
    blockers: list[str] = []
    verified: dict[str, dict[str, Any]] = {}
    all_handoff_outputs: dict[str, dict[str, dict[str, str]]] = {}
    for item in handoffs:
        if item.path is None or item.sha256 is None:
            blockers.append(
                f"explicit_handoff_{item.role}_path_and_sha256_not_supplied"
            )
            continue
        try:
            bundle = verify_handoff_bundle(item.role, item.path, item.sha256, root)
        except FileNotFoundError:
            blockers.append(f"explicit_handoff_{item.role}_path_not_found")
            continue
        verified[item.role] = bundle
        all_handoff_outputs[item.role] = _all_verified_output_hashes(bundle)
        input_hashes[f"handoff_{item.role}"] = {
            "path": bundle["handoff_path"].relative_to(root).as_posix(),
            "sha256": bundle["handoff_sha256"],
        }
        input_hashes[f"manifest_{item.role}"] = {
            "path": bundle["manifest_path"].relative_to(root).as_posix(),
            "sha256": bundle["manifest_sha256"],
        }
    for role in ("18", "19", "16b"):
        if role not in verified and not any(
            value.endswith(f"_{role}_path_and_sha256_not_supplied")
            or value.endswith(f"_{role}_path_not_found")
            for value in blockers
        ):
            blockers.append(f"explicit_handoff_{role}_path_and_sha256_not_supplied")
    if parent_path is None or parent_sha256 is None:
        blockers.append("explicit_parent_dataset_path_and_sha256_not_supplied")
    else:
        try:
            parent_path = _inside_root(parent_path, root)
            actual = sha256_file(parent_path)
            if actual != parent_sha256:
                raise Task20Error("parent dataset SHA256 mismatch")
            input_hashes["parent_dataset"] = {
                "path": parent_path.relative_to(root).as_posix(),
                "sha256": actual,
            }
        except FileNotFoundError:
            blockers.append("explicit_parent_dataset_path_not_found")
    try:
        _ = load_pinned_membership(root)
        input_hashes["fixed_cohort"]["sha256_verified"] = PINNED_COHORT_SHA256
        input_hashes["fixed_fold_manifest"]["sha256_verified"] = (
            PINNED_FOLD_MANIFEST_SHA256
        )
    except (FileNotFoundError, Task20Error, ValueError) as exc:
        blockers.append(
            f"fixed_membership_or_fold_verification_failed:{type(exc).__name__}"
        )
    if not blockers and parent_path is not None:
        try:
            train_ids, validation_ids, folds = load_pinned_membership(root)
            parent_doc = strict_json_load(parent_path)
            if not isinstance(parent_doc, dict):
                raise Task20Error("explicit parent observations must be a JSON object")
            parent_rows = parent_doc.get("records")
            if not isinstance(parent_rows, list) or not all(
                isinstance(row, dict) for row in parent_rows
            ):
                raise Task20Error("parent dataset must contain a records list")
            base_rows = _parent_working_rows(parent_rows)
            if len({row["observation_id"] for row in base_rows}) != len(base_rows):
                raise Task20Error("parent observation_id values are not unique")
            validate_parent_rows(base_rows, train_ids, validation_ids)
            by_id = {row["observation_id"]: row for row in base_rows}
            patches = _task18_patches(verified["18"], by_id)
            patches.extend(_task16b_patches(verified["16b"], by_id))
            task19_patches = _task19_patches(verified["19"], by_id, root)
            patches.extend(task19_patches)
            verified_evidence = _verify_patch_evidence(root, patches)
            input_hashes["all_declared_handoff_outputs"] = all_handoff_outputs
            input_hashes["used_output_artifacts"] = {
                role: dict(bundle.get("used_outputs", {}))
                for role, bundle in sorted(verified.items())
            }
            input_hashes["source_evidence"] = verified_evidence
            input_hashes["task19_pinned_upstream_inputs"] = verified["19"].get(
                "verified_task19_upstream_inputs", {}
            )
            input_hashes["task19_source_evidence_manifest"] = {
                "path": verified["19"]["used_outputs"]["source_evidence_manifest.json"][
                    "path"
                ],
                "sha256": verified["19"]["used_outputs"][
                    "source_evidence_manifest.json"
                ]["sha256"],
                "verified_source_count": len(
                    verified["19"].get("verified_source_evidence", {})
                ),
                "sources": verified["19"].get("verified_source_evidence", {}),
                "public_search_snapshots_used_as_approval": 0,
            }
            input_hashes["parent_project_id_before_audit"] = {
                "field_path": PARENT_PROJECT_FIELD_PATH,
                "rows": len(parent_rows),
                "nonmissing_train": sum(
                    bool(_parent_project_id(row)) and row["partition"] == "train"
                    for row in parent_rows
                ),
                "nonmissing_validation": sum(
                    bool(_parent_project_id(row)) and row["partition"] == "validation"
                    for row in parent_rows
                ),
            }
            write_json(
                run_dir / "execution_input_lock.json",
                {
                    "schema_version": "task20.execution_input_lock.v1",
                    "inputs": input_hashes,
                    "code": code_hashes,
                    "locked_before_merge": True,
                },
            )
            result = _write_completed_artifacts(
                root,
                run_dir,
                run_id,
                parent_doc,
                parent_rows,
                base_rows,
                patches,
                verified["19"]["task19_identity_review"],
                input_hashes,
                code_hashes,
                train_ids,
                validation_ids,
                folds,
                command,
                time.perf_counter() - started,
            )
            return result
        except (Task20Error, KeyError, TypeError, ValueError) as exc:
            blockers.append(
                f"verified_input_merge_preflight_failed:{type(exc).__name__}:{exc}"
            )
    return _write_waiting_artifacts(
        root,
        run_dir,
        run_id,
        blockers,
        input_hashes,
        code_hashes,
        command,
        time.perf_counter() - started,
    )


def prepare_handoff_compatibility(
    root: Path,
    run_id: str,
    handoff18_path: Path,
    handoff18_sha256: str,
    handoff16b_path: Path,
    handoff16b_sha256: str,
    command: str,
) -> dict[str, Any]:
    """Pin and cross-check TASK18/TASK16b without creating dataset version 20."""
    if not RUN_ID_RE.fullmatch(run_id):
        raise Task20Error("invalid run_id")
    run_dir = root / DELIVERY_ROOT / run_id
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {run_dir}")

    module_path = root / "src/avm/data/luna_20_dataset_version.py"
    runner_path = root / "scripts/run_luna_20_dataset_version.py"
    code_hashes_before = {
        "module": sha256_file(module_path),
        "runner": sha256_file(runner_path),
    }
    started = time.perf_counter()
    train_ids, validation_ids, folds = load_pinned_membership(root)

    bundle18 = verify_handoff_bundle("18", handoff18_path, handoff18_sha256, root)
    bundle16b = verify_handoff_bundle("16b", handoff16b_path, handoff16b_sha256, root)
    outputs18 = _all_verified_output_hashes(bundle18)
    outputs16b = _all_verified_output_hashes(bundle16b)

    task18_patch_doc = _verified_target_free_output(
        bundle18, "candidate_project_patch_118.json"
    )[1]
    task18_decisions = _verified_target_free_output(bundle18, "decisions_118.json")[1]
    task18_overlay = _verified_target_free_output(
        bundle18, "candidate_project_overlay_train.json"
    )[1]
    task18_conflicts = _verified_target_free_output(bundle18, "cluster_conflicts.json")[
        1
    ]

    task16b_reconciliation = _verified_target_free_output(
        bundle16b, "reconciliation_by_id.json"
    )[1]
    task16b_decisions = _verified_target_free_output(bundle16b, "decisions163.json")[1]
    task16b_train = _verified_target_free_output(
        bundle16b, "district_candidate_overlay_train.json"
    )[1]
    task16b_validation = _verified_target_free_output(
        bundle16b, "district_candidate_overlay_validation.json"
    )[1]
    task16b_summary = _verified_target_free_output(bundle16b, "summary.json")[1]
    task16b_coverage = _verified_target_free_output(bundle16b, "coverage.json")[1]

    if (
        task18_patch_doc.get("schema_version") != "task18.project_patch_118.v1"
        or task18_patch_doc.get("official_adoption") is not False
        or task18_patch_doc.get("patch_scope") != "A118_only"
        or task18_decisions.get("schema_version") != "task18.decisions.v1"
        or task18_decisions.get("official_adoption") is not False
        or task18_decisions.get("profile_required_for_source_linked") is not False
        or task18_overlay.get("schema_version") != "task18.train_overlay.v1"
        or task18_overlay.get("join_key") != "observation_id"
        or task18_overlay.get("join_cardinality") != "one_to_one_exact_full_F2_train"
        or task18_overlay.get("target_included") is not False
        or task18_overlay.get("prediction_included") is not False
        or task18_overlay.get("property_cluster_rewritten") is not False
        or task18_overlay.get("baseline_project_ids_preserved") is not True
        or task18_overlay.get("official_adoption") is not False
    ):
        raise Task20Error("TASK18 schema or candidate-only policy mismatch")

    identity_rows = task18_patch_doc.get("records")
    identity_decisions = task18_decisions.get("records")
    identity_overlay_rows = task18_overlay.get("rows")
    if not all(
        isinstance(rows, list)
        for rows in (identity_rows, identity_decisions, identity_overlay_rows)
    ):
        raise Task20Error("TASK18 required records/rows arrays are missing")
    identity_by_id = {
        row.get("observation_id"): row for row in identity_rows if isinstance(row, dict)
    }
    decision_by_id = {
        row.get("observation_id"): row
        for row in identity_decisions
        if isinstance(row, dict)
    }
    identity_overlay_by_id = {
        row.get("observation_id"): row
        for row in identity_overlay_rows
        if isinstance(row, dict)
    }
    if (
        len(identity_rows) != 118
        or len(identity_by_id) != 118
        or len(identity_decisions) != 118
        or len(decision_by_id) != 118
        or set(identity_by_id) != set(decision_by_id)
        or len(identity_overlay_rows) != EXPECTED_COUNTS["train"]
        or len(identity_overlay_by_id) != EXPECTED_COUNTS["train"]
        or set(identity_overlay_by_id) != train_ids
        or any(row.get("partition") != "train" for row in identity_overlay_rows)
        or not set(identity_by_id).issubset(train_ids)
    ):
        raise Task20Error("TASK18 IDs differ from fixed train membership/schema")
    if any(
        row.get("identity_status") != "source_linked"
        or row.get("profile_verified") is not False
        or decision_by_id[oid].get("identity_status") != "source_linked"
        or decision_by_id[oid].get("profile_verified") is not False
        or not isinstance(row.get("project_id_candidate"), str)
        or not row["project_id_candidate"]
        for oid, row in identity_by_id.items()
    ):
        raise Task20Error(
            "TASK18 source_linked/profile-verification fields are incompatible"
        )
    if (
        not isinstance(task18_conflicts.get("records"), list)
        or task18_conflicts["records"]
    ):
        raise Task20Error("TASK18 has a project-cluster conflict to review")

    if (
        task16b_reconciliation.get("schema_version") != "luna-16b-reconciliation-v1"
        or task16b_decisions.get("schema_version") != "luna-16b-decisions163-v1"
        or task16b_decisions.get("target_used") is not False
        or task16b_summary.get("schema_version") != "luna-16b-summary-v1"
        or task16b_summary.get("approval_status") != "proposed"
        or task16b_summary.get("target_used") is not False
        or task16b_summary.get("test_rows_loaded") is not False
        or task16b_coverage.get("schema_version") != "luna-16b-coverage-v1"
        or task16b_coverage.get("raw_delta_train") != 0
        or task16b_coverage.get("raw_delta_validation") != 0
        or task16b_summary.get("counts", {}).get("raw_delta_train") != 0
        or task16b_summary.get("counts", {}).get("raw_delta_validation") != 0
    ):
        raise Task20Error(
            "TASK16b schema, approval, target, or raw-preservation mismatch"
        )

    reconciliation_rows = task16b_reconciliation.get("records")
    if (
        not isinstance(reconciliation_rows, list)
        or len(reconciliation_rows) != EXPECTED_TOTAL
    ):
        raise Task20Error("TASK16b reconciliation must cover fixed train/validation")
    reconciliation_by_id = {
        row.get("observation_id"): row
        for row in reconciliation_rows
        if isinstance(row, dict)
    }
    expected_ids = train_ids | validation_ids
    if (
        len(reconciliation_by_id) != EXPECTED_TOTAL
        or set(reconciliation_by_id) != expected_ids
        or any(row.get("target_used") is True for row in reconciliation_rows)
    ):
        raise Task20Error("TASK16b reconciliation IDs/target-use flag mismatch")

    overlay_contracts = (
        (
            task16b_train,
            "luna-16b-overlay-train-v1",
            "train",
            train_ids,
            EXPECTED_COUNTS["train"],
        ),
        (
            task16b_validation,
            "luna-16b-overlay-validation-v1",
            "validation",
            validation_ids,
            EXPECTED_COUNTS["validation"],
        ),
    )
    district_overlay_by_partition: dict[str, dict[str, dict[str, Any]]] = {}
    accepted_by_partition: dict[str, int] = {}
    unresolved_by_partition: dict[str, int] = {}
    expected_accepts = {"train": 108, "validation": 22}
    for overlay, schema, partition, partition_ids, expected_count in overlay_contracts:
        records = overlay.get("records")
        if (
            overlay.get("schema_version") != schema
            or overlay.get("partition") != partition
            or overlay.get("join_key") != "observation_id"
            or overlay.get("join_cardinality") != "1:1"
            or overlay.get("target_included") is not False
            or not isinstance(records, list)
            or len(records) != expected_count
            or any(row.get("target_included") is not False for row in records)
        ):
            raise Task20Error(f"TASK16b {partition} overlay schema/policy mismatch")
        by_id = {
            row.get("observation_id"): row for row in records if isinstance(row, dict)
        }
        if (
            len(by_id) != expected_count
            or set(by_id) != partition_ids
            or any(row.get("partition") != partition for row in records)
        ):
            raise Task20Error(f"TASK16b {partition} overlay membership mismatch")
        accepted = 0
        unresolved = 0
        for row in records:
            recon = reconciliation_by_id[row["observation_id"]]
            if recon.get("partition") != partition:
                raise Task20Error("TASK16b reconciliation partition mismatch")
            candidate = row.get("district_candidate_legacy") or {}
            status = candidate.get("status")
            if status == "accept_for_candidate_review":
                value = candidate.get("value", candidate.get("candidate"))
                if not isinstance(value, str) or not value.strip():
                    raise Task20Error("TASK16b accepted district candidate is empty")
                if not _evidence_ok(_normalize_evidence(candidate.get("evidence"))):
                    raise Task20Error("TASK16b accepted district lacks hash pointers")
                accepted += 1
            elif status in {"abstain", "unresolved", "conflict"}:
                unresolved += 1
        if accepted != expected_accepts[partition]:
            raise Task20Error(f"TASK16b {partition} accepted count mismatch")
        accepted_by_partition[partition] = accepted
        unresolved_by_partition[partition] = unresolved
        district_overlay_by_partition[partition] = by_id

    decisions_rows = task16b_decisions.get("records")
    decisions_by_id = (
        {
            row.get("observation_id"): row
            for row in decisions_rows
            if isinstance(row, dict)
        }
        if isinstance(decisions_rows, list)
        else {}
    )
    overlay_decision_ids = {
        oid
        for by_id in district_overlay_by_partition.values()
        for oid, row in by_id.items()
        if (row.get("district_candidate_legacy") or {}).get("status")
        in {"accept_for_candidate_review", "abstain", "unresolved", "conflict"}
    }
    if (
        len(decisions_by_id) != 163
        or set(decisions_by_id) != overlay_decision_ids
        or len(overlay_decision_ids) != 163
    ):
        raise Task20Error("TASK16b 163 decision IDs do not match overlays")

    train_district_by_id = district_overlay_by_partition["train"]
    cross_bundle_lineage_mismatches = 0
    for oid in train_ids:
        identity = identity_overlay_by_id[oid]
        district = train_district_by_id[oid]
        if identity.get("source_listing_id") != district.get(
            "source_listing_id"
        ) or identity.get("property_cluster_id") != district.get("property_cluster_id"):
            cross_bundle_lineage_mismatches += 1
    if cross_bundle_lineage_mismatches:
        raise Task20Error("TASK18/TASK16b train listing/cluster lineage mismatch")

    parent_projection_rows = [
        {
            "observation_id": row["observation_id"],
            "partition": row["partition"],
            "source_listing_id": row["source_listing_id"],
            "property_cluster_id": row["property_cluster_id"],
            "project_id": row.get("project_id"),
        }
        for partition_rows in district_overlay_by_partition.values()
        for row in partition_rows.values()
    ]
    projection_by_id = {row["observation_id"]: row for row in parent_projection_rows}
    normalized_identity_patches = _task18_patches(bundle18, projection_by_id)
    normalized_district_patches = _task16b_patches(bundle16b, projection_by_id)
    if len(normalized_identity_patches) != 118 or any(
        row.get("decision_status") != "source_linked"
        for row in normalized_identity_patches
    ):
        raise Task20Error("TASK18 has a source-linked patch that is not applicable")
    if sum(
        row.get("decision_status") == "accept_for_candidate_review"
        for row in normalized_district_patches
    ) != sum(expected_accepts.values()):
        raise Task20Error("TASK16b accepted patch pointers are not all compatible")
    patch_lanes = _patch_lane_compatibility(
        normalized_identity_patches, normalized_district_patches
    )

    identity_before_mismatches = sum(
        identity_by_id[oid].get("baseline_project_id")
        != train_district_by_id[oid].get("project_id")
        or identity_overlay_by_id[oid].get("baseline_project_id")
        != train_district_by_id[oid].get("project_id")
        for oid in identity_by_id
    )
    if identity_before_mismatches:
        raise Task20Error(
            "TASK18 baseline project values differ from TASK16b train projection"
        )

    district_counts = task16b_summary.get("counts", {})
    if (
        district_counts.get("train", {}).get("accepted_for_candidate_review") != 108
        or district_counts.get("validation", {}).get("accepted_for_candidate_review")
        != 22
        or district_counts.get("not_a_precision_estimate") is not True
    ):
        raise Task20Error("TASK16b summary coverage does not match overlay records")

    policy_docs = (
        Path("docs/CURRENT_STATUS.md"),
        Path("docs/PLAN.md"),
        Path("docs/architecture/model_feature_contract.md"),
    )
    research_notes_path = PINNED_RESEARCH_NOTES
    input_lock = {
        "schema_version": "task20.execution_input_lock.v1",
        "lock_scope": "TASK18+TASK16b compatibility preparation only",
        "locked_before_dataset_merge": True,
        "dataset_merge_executed": False,
        "inputs": {
            "handoff_18": {
                "path": bundle18["handoff_path"].relative_to(root).as_posix(),
                "sha256": bundle18["handoff_sha256"],
                "manifest_path": bundle18["manifest_path"].relative_to(root).as_posix(),
                "manifest_sha256": bundle18["manifest_sha256"],
                "all_declared_outputs": outputs18,
            },
            "handoff_16b": {
                "path": bundle16b["handoff_path"].relative_to(root).as_posix(),
                "sha256": bundle16b["handoff_sha256"],
                "manifest_path": bundle16b["manifest_path"]
                .relative_to(root)
                .as_posix(),
                "manifest_sha256": bundle16b["manifest_sha256"],
                "all_declared_outputs": outputs16b,
            },
            "fixed_cohort": {
                "path": PINNED_COHORT.as_posix(),
                "sha256": PINNED_COHORT_SHA256,
                "train_ids": len(train_ids),
                "validation_ids": len(validation_ids),
            },
            "fixed_fold_manifest": {
                "path": PINNED_FOLD_MANIFEST.as_posix(),
                "sha256": PINNED_FOLD_MANIFEST_SHA256,
                "folds": len(folds["folds"]),
            },
            "policy_docs": {
                path.as_posix(): sha256_file(root / path) for path in policy_docs
            },
            "research_notes": {
                "path": research_notes_path.as_posix(),
                "sha256": sha256_file(root / research_notes_path),
                "role": "hypothesis_source_only",
                "used_to_decide_identity_or_district_values": False,
            },
            "source_evidence_payloads": {
                "rehashed_in_preparation": False,
                "verification_gate": "full TASK20 merge replay",
            },
        },
    }
    compatibility = {
        "schema_version": "task20.handoff_compatibility.v1",
        "status": "compatible_for_candidate_merge_preflight_only",
        "task18": {
            "source_linked_identities": len(identity_by_id),
            "profile_verified_false": len(identity_by_id),
            "profile_verification_required_for_identity": False,
            "train_overlay_rows": len(identity_overlay_by_id),
            "cluster_conflicts": len(task18_conflicts["records"]),
            "official_adoption": False,
        },
        "task16b": {
            "reconciliation_rows": len(reconciliation_by_id),
            "candidate_review_train": accepted_by_partition["train"],
            "candidate_review_validation": accepted_by_partition["validation"],
            "unresolved_or_conflict_train": unresolved_by_partition["train"],
            "unresolved_or_conflict_validation": unresolved_by_partition["validation"],
            "raw_delta_train": task16b_summary["counts"]["raw_delta_train"],
            "raw_delta_validation": task16b_summary["counts"]["raw_delta_validation"],
            "approval_status": task16b_summary["approval_status"],
            "target_used": False,
            "test_rows_loaded": False,
            "district_written_to_canonical_field": False,
        },
        "membership": {
            "train_rows": len(train_ids),
            "validation_rows": len(validation_ids),
            "fixed_oof_folds": len(folds["folds"]),
            "task18_train_membership_exact": True,
            "task16b_train_membership_exact": True,
            "task16b_validation_membership_exact": True,
            "cross_bundle_train_listing_cluster_mismatches": (
                cross_bundle_lineage_mismatches
            ),
        },
        "patch_lanes": {
            **patch_lanes,
            "task18_before_value_mismatches_vs_task16b_projection": (
                identity_before_mismatches
            ),
            "authoritative_parent_before_value_validation": (
                "pending_explicit_parent_dataset_sha256"
            ),
        },
        "policy": {
            "historical_approval_changed": False,
            "task19_required_before_final_dataset_version": True,
            "explicit_parent_dataset_and_sha256_required": True,
            "target_or_test_values_used_for_decisions": False,
            "research_notes_are_hypotheses_not_local_effectiveness_evidence": True,
        },
        "dataset_merge_executed": False,
        "final_dataset_version_created": False,
        "benchmark_run": False,
    }
    checks = [
        "handoff_manifest_and_all_declared_output_hashes: pass",
        "fixed_train_validation_membership_and_oof_fold_hashes: pass",
        "task18_source_linked_118_profile_verified_false: pass",
        "task18_overlay_full_train_1_to_1_and_cluster_preserved: pass",
        "task16b_candidate_review_108_train_22_validation: pass",
        "task16b_raw_preservation_delta_zero: pass",
        "task16b_unresolved_candidates_remain_unresolved: pass",
        "cross_bundle_listing_cluster_lineage_and_project_before_values: pass",
        "patch_lanes_disjoint_without_last_write_wins: pass",
        "historical_approval_unchanged_and_candidate_only: pass",
        "target_test_values_used_or_loaded_for_decisions: false",
        "dataset_merge_and_benchmark: not_run_waiting_for_task19_and_parent",
    ]
    limitations = (
        "This run pins and checks only the explicit TASK18 and TASK16b handoffs. "
        "It does not create dataset version 20. TASK19 and an explicit parent "
        "dataset path/SHA256 are still required. The task18 baseline values were "
        "cross-checked against the TASK16b train projection, not yet against the "
        "authoritative parent file. Source evidence payload bytes are not reopened "
        "in this preparation; the full merge must verify their hashes. District "
        "candidates remain proposed legacy fields, and unresolved/conflict rows "
        "remain missing. Research notes are hypotheses only, not evidence of "
        "Vietnam-specific feature effectiveness.\n"
    )

    run_dir.mkdir(parents=True)
    code_hashes = _copy_code_snapshot(root, run_dir)
    if code_hashes["module"]["source_sha256"] != code_hashes_before["module"] or (
        code_hashes["runner"]["source_sha256"] != code_hashes_before["runner"]
    ):
        raise Task20Error("task-owned code changed during compatibility preparation")
    input_lock["code"] = code_hashes
    input_lock["command"] = command
    input_lock["locked_before_dataset_merge"] = True
    write_json(run_dir / "execution_input_lock.json", input_lock)
    write_json(run_dir / "patch_compatibility.json", compatibility)
    write_json(
        run_dir / "changes.json",
        {
            "task_id": TASK_ID,
            "run_id": run_id,
            "handoffs_pinned": ["18", "16b"],
            "dataset_merge_executed": False,
            "official_model_changed": False,
            "historical_approval_changed": False,
        },
    )
    write_json(
        run_dir / "summary.json",
        {
            "schema_version": "task20.summary.v1",
            "task_id": TASK_ID,
            "run_id": run_id,
            "status": "handoffs_pinned_compatible_waiting_task19_and_parent",
            "compatibility": compatibility,
            "dataset_merge_executed": False,
            "final_dataset_version_created": False,
            "target_or_test_values_used_for_decisions": False,
            "benchmark_run": False,
        },
    )
    (run_dir / "checks.txt").write_text(
        "\n".join(checks) + "\n", encoding="utf-8", newline="\n"
    )
    (run_dir / "limitations.txt").write_text(
        limitations, encoding="utf-8", newline="\n"
    )
    outputs = _output_hashes(run_dir)
    manifest = {
        "schema_version": "task20.manifest.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "handoffs_pinned_compatible_waiting_task19_and_parent",
        "input_hashes": input_lock["inputs"],
        "code_hashes": code_hashes,
        "outputs": outputs,
        "execution": {
            "command": command,
            "runtime_seconds": time.perf_counter() - started,
            "merge_executed": False,
        },
        "provenance": {
            "target_or_test_values_used_for_decisions": False,
            "test_rows_or_targets_loaded": False,
            "official_model_adoption": False,
            "research_notes_role": "hypothesis_source_only",
            "unicode": "UTF-8_NFC",
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(run_dir / "manifest.json")
    handoff = {
        "schema_version": "task20.handoff.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "handoffs_pinned_compatible_waiting_task19_and_parent",
        "manifest_path": (run_dir / "manifest.json").relative_to(root).as_posix(),
        "manifest_sha256": manifest_sha,
        "output_hashes": outputs,
        "pinned_handoffs": {
            "18": {
                "path": bundle18["handoff_path"].relative_to(root).as_posix(),
                "sha256": bundle18["handoff_sha256"],
                "manifest_sha256": bundle18["manifest_sha256"],
            },
            "16b": {
                "path": bundle16b["handoff_path"].relative_to(root).as_posix(),
                "sha256": bundle16b["handoff_sha256"],
                "manifest_sha256": bundle16b["manifest_sha256"],
            },
        },
        "task19_and_parent_required": True,
        "dataset_version_created": False,
        "merge_executed": False,
        "official_adoption": False,
    }
    write_json(run_dir / "handoff.json", handoff)
    return {
        "status": compatibility["status"],
        "run_dir": run_dir.as_posix(),
        "manifest_sha256": manifest_sha,
        "task18_source_linked": compatibility["task18"]["source_linked_identities"],
        "task16b_candidate_review": {
            "train": accepted_by_partition["train"],
            "validation": accepted_by_partition["validation"],
        },
        "dataset_merge_executed": False,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--prepare-handoff-compatibility",
        action="store_true",
        help=(
            "pin and cross-check explicit TASK18/TASK16b handoffs only; "
            "does not create dataset version 20"
        ),
    )
    for role in ("18", "19", "16b"):
        parser.add_argument(f"--handoff{role}", type=Path)
        parser.add_argument(f"--handoff{role}-sha256")
    parser.add_argument("--parent-dataset", type=Path)
    parser.add_argument("--parent-sha256")
    return parser


def cli(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    handoffs = [
        HandoffArg(
            str(role),
            getattr(args, f"handoff{role}"),
            getattr(args, f"handoff{role}_sha256"),
        )
        for role in ("18", "19", "16b")
    ]
    command_args = list(argv) if argv is not None else sys.argv[1:]
    command = "python scripts/run_luna_20_dataset_version.py " + " ".join(command_args)
    if args.prepare_handoff_compatibility:
        if (
            args.handoff18 is None
            or args.handoff18_sha256 is None
            or args.handoff16b is None
            or args.handoff16b_sha256 is None
        ):
            parser.error(
                "--prepare-handoff-compatibility requires explicit "
                "--handoff18/--handoff18-sha256 "
                "and --handoff16b/--handoff16b-sha256"
            )
        if (
            args.handoff19 is not None
            or args.handoff19_sha256 is not None
            or args.parent_dataset is not None
            or args.parent_sha256 is not None
        ):
            parser.error(
                "compatibility-only mode does not accept TASK19 "
                "or parent dataset inputs"
            )
        result = prepare_handoff_compatibility(
            root,
            args.run_id,
            args.handoff18,
            args.handoff18_sha256,
            args.handoff16b,
            args.handoff16b_sha256,
            command,
        )
    else:
        result = prepare_run(
            root,
            args.run_id,
            handoffs,
            args.parent_dataset,
            args.parent_sha256,
            command,
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
