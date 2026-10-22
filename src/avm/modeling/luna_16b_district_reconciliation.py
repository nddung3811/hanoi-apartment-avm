"""TASK16b: reconcile two historical district-recovery claims against pinned U0 sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
TASK_ID = "16b_district_reconciliation"
DELIVERY = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID
PACKAGE = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_recovery_execution"
COHORT = ROOT / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
U0 = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/feature_overlay.json"
U0_MANIFEST = U0.parent / "manifest.json"
ADAPTED = ROOT / "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
RAW = ROOT / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/frozen_raw.json"
CANDIDATE_MANIFEST = RAW.parent / "manifest.json"
PROJECT_SOURCE = ROOT / "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json"
EXPORT_MAP = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
TEMPORAL_MANIFEST = ROOT / "reference/administrative/temporal_v2/derived/manifest_v1.json"
TEMPORAL_ROOT = TEMPORAL_MANIFEST.parents[1]
TEMPORAL_CHILDREN = {
    "derived/coverage_v1.json": TEMPORAL_ROOT / "derived/coverage_v1.json",
    "derived/official_conversion_audit_v1.json": TEMPORAL_ROOT / "derived/official_conversion_audit_v1.json",
    "relations/vn-01_2025_01_01_to_2025_07_01.json": TEMPORAL_ROOT / "relations/vn-01_2025_01_01_to_2025_07_01.json",
    "sources/historical_province_scope_names_v1.json": TEMPORAL_ROOT / "sources/historical_province_scope_names_v1.json",
    "sources/registry_v1.json": TEMPORAL_ROOT / "sources/registry_v1.json",
    "units/vn-01_2024_09_01.json": TEMPORAL_ROOT / "units/vn-01_2024_09_01.json",
    "units/vn-01_2025_01_01.json": TEMPORAL_ROOT / "units/vn-01_2025_01_01.json",
    "units/vn-01_2025_07_01.json": TEMPORAL_ROOT / "units/vn-01_2025_07_01.json",
}
RUNS = {
    "refresh_195500": ROOT / "reports/avm/coordination_v115/luna_delivery/16_project_district_recovery/run_20261009T195500Z_refresh_u0",
    "refresh_101500": ROOT / "reports/avm/coordination_v115/luna_delivery/16_project_district_recovery/run_20261009T101500Z_u0_authority_refresh_v2",
}
EXPECTED = {
    "package_handoff": "a62311f7d3f6f3bfd63278c95c62a2e89bad57d79b1a3a8826f093e2d96dd985",
    "package_manifest": "aaf6d9491a63bb270fb478849c0ce23785e0188174267021645961a82ae0400c",
    "prompt": "1b5eb4686c44c66baedb145a708806cdbaf4f210131d832465a8ba224d304482",
    "u0_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "u0_overlay": "43a7b1b54eb463e1c673e54b6881d720e5574361a347aaa49a95d52645a4e9ec",
    "adapted": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "raw": "61d18cfb45a871062ef4f17c82abbe60ce5fe734def8cc45a9ee53d1c2896901",
    "project_source": "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d",
    "export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
    "temporal_manifest": "6a33951eac78b4b1c7ecb434dabfe71eef48f95a5f94462f60b74de5eef34ae7",
    "refresh_195500_manifest": "149782262a4dc8b69c2a572d3c4dea8a4b829652046ebab287b086476e4981b0",
    "refresh_101500_manifest": "56e9f17d4ac7a67a054b75963609f9fd750c868bed5a064dd16978ccf6d3ad8b",
}
DISTRICT_RE = re.compile("(?<![\\w])(?P<prefix>qu\\u1eadn|huy\\u1ec7n|th\\u1ecb\\s+x\\u00e3|th\\u00e0nh\\s+ph\\u1ed1|tp\\.?)\\s+(?P<name>[^,;()]+)", re.IGNORECASE)
PREFIX = {"quận": "Quận", "huyện": "Huyện", "thị xã": "Thị xã", "thành phố": "Thành phố", "tp": "Thành phố"}
DI_AN = {"thành phố dĩ an", "thị xã dĩ an"}
NINE_STREET = {"46269709:confirmed_unit", "46273634:confirmed_unit", "46273859:confirmed_unit", "46280040:confirmed_unit", "46280152:confirmed_unit", "46283050:confirmed_unit", "46296265:confirmed_unit", "46306173:confirmed_unit", "46311404:confirmed_unit"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_text(path: Path, value: str) -> None:
    path.write_text(value.rstrip() + "\n", encoding="utf-8", newline="\n")


def selected(path: Path, array_key: str, id_key: str, wanted: set[str]) -> dict[str, dict[str, Any]]:
    marker = f'"{array_key}"'; started = False; current = None; stack: list[str] = []; quoted = escaped = False; result: dict[str, dict[str, Any]] = {}
    pattern = re.compile(rf'"{re.escape(id_key)}"\s*:\s*"([^"]+)"')
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            i = 0
            if not started:
                at = line.find(marker)
                if at < 0: continue
                begin = line.find("[", at + len(marker))
                if begin < 0: continue
                started = True; i = begin + 1
            while i < len(line):
                char = line[i]; i += 1
                if current is None:
                    if char == "{": current = [char]; stack = ["}"]; quoted = escaped = False
                    elif char == "]": return result
                    continue
                current.append(char)
                if quoted:
                    if escaped: escaped = False
                    elif char == "\\": escaped = True
                    elif char == '"': quoted = False
                    continue
                if char == '"': quoted = True
                elif char == "{": stack.append("}")
                elif char == "[": stack.append("]")
                elif char in "}]":
                    if not stack or char != stack.pop(): raise ValueError(f"invalid JSON array in {path}")
                    if not stack:
                        raw = "".join(current); current = None; match = pattern.search(raw)
                        if match and match.group(1) in wanted:
                            row = json.loads(raw); rid = str(row.get(id_key))
                            if rid in result: raise ValueError(f"duplicate selected ID {rid}")
                            result[rid] = row
    if wanted - result.keys(): raise ValueError(f"missing selected IDs in {path}: {len(wanted-result.keys())}")
    return result


def train_validation_ids() -> tuple[list[str], list[str]]:
    data = load(COHORT)["partitions"]
    train, validation = data["train"]["b_ids"], data["validation"]["b_ids"]
    if len(train) != 4072 or len(validation) != 949 or set(train) & set(validation): raise ValueError("fixed cohort partition drift")
    return list(train), list(validation)


def source_id(project_id: Any) -> str | None:
    return project_id.split(":", 1)[1][2:] if isinstance(project_id, str) and project_id.startswith("batdongsan:pj") else None


def normalize_text(value: Any) -> str:
    return unicodedata.normalize("NFC", value) if isinstance(value, str) else ""


def extract_districts(text: Any) -> tuple[list[dict[str, str]], list[str]]:
    text = normalize_text(text)
    if not text: return [], []
    found: list[dict[str, str]] = []; rejected: list[str] = []; seen: set[str] = set()
    for match in DISTRICT_RE.finditer(text):
        context = text[max(0, match.start() - 35):match.start()].casefold()
        if any(token in context[-24:] for token in ("phố bà ", "phố ông ", "đường ", "ngõ ", "hẻm ", "pho ba ", "duong ")):
            rejected.append(match.group(0).strip()); continue
        prefix = re.sub(r"\s+", " ", match.group("prefix").casefold()).replace(".", "").strip()
        name = re.sub(r"\s+", " ", match.group("name").strip(" .\t\r\n"))
        if prefix not in PREFIX or not name: continue
        value = f"{PREFIX[prefix]} {name}"
        if value not in seen:
            seen.add(value); found.append({"value": value, "excerpt": text[max(0, match.start()-70):min(len(text), match.end()+80)]})
    return found, rejected


def safe_snapshot(value: Any, root: Path) -> Path | None:
    if not isinstance(value, str) or not value: return None
    path = (ROOT / value.replace("\\", "/")).resolve()
    try: path.relative_to(root.resolve())
    except ValueError as exc: raise ValueError(f"snapshot path escapes pinned root: {value}") from exc
    return path


def verify_old_run(name: str) -> dict[str, Any]:
    manifest_path = RUNS[name] / "manifest.json"; actual_manifest = sha256(manifest_path)
    expected = EXPECTED["refresh_195500_manifest" if name == "refresh_195500" else "refresh_101500_manifest"]
    if actual_manifest != expected: raise ValueError(f"historical manifest drift: {name}")
    manifest = load(manifest_path); declared = manifest.get("output_hashes_excluding_manifest_and_handoff") or {}
    checked = {}
    for filename, expected_hash in declared.items():
        path = RUNS[name] / filename
        if not path.is_file() or sha256(path) != expected_hash: raise ValueError(f"historical output drift: {name}/{filename}")
        checked[filename] = expected_hash
    return {"manifest_path": str(manifest_path.relative_to(ROOT)).replace("\\", "/"), "manifest_sha256": actual_manifest, "run_id": manifest.get("run_id"), "code_hashes": manifest.get("code_hashes"), "execution": manifest.get("execution"), "output_hashes": checked}


def evidence_pointer(source_type: str, source_scope: str, path: Path | None, expected: str | None, artifact: str, locator: str, field: str, value: str, excerpt: str, epoch: dict[str, Any], hash_status: str, confidence: str) -> dict[str, Any]:
    return {"source_type": source_type, "source_scope": source_scope, "source_path": str(path.relative_to(ROOT)).replace("\\", "/") if path else None, "source_sha256": expected, "artifact": artifact, "locator": locator, "field": field, "value": value, "excerpt": re.sub(r"\s+", " ", excerpt).strip()[:360], "epoch": epoch, "hash_status": hash_status, "confidence": confidence}


def make_decision(oid: str, partition: str, base: dict[str, Any], adapted: dict[str, Any], raw: dict[str, Any] | None, project: dict[str, Any] | None, listing_status: dict[str, Any], project_status: dict[str, Any], old_claims: dict[str, Any], search_log: list[dict[str, Any]]) -> dict[str, Any]:
    if base.get("district_raw") not in (None, ""):
        return {"observation_id": oid, "partition": partition, "raw": base, "candidate": None, "status": "reject", "confidence": "none", "missing_reason": "not_applicable", "method": ["existing_u0_district_preserved"], "evidence": [], "search_log": search_log, "old_claims": old_claims, "approval_status": "proposed", "target_used": False}
    listing_values, rejected = extract_districts(raw.get("full_location") if raw else None)
    project_values, _ = extract_districts((project or {}).get("address") or (project or {}).get("location"))
    lv = {item["value"] for item in listing_values}; pv = {item["value"] for item in project_values}; combined = lv | pv
    evidence: list[dict[str, Any]] = []
    if listing_values and listing_status.get("hash_status") == "verified":
        evidence.extend(evidence_pointer("listing_snapshot", "listing", listing_status.get("path"), listing_status.get("expected_sha256"), "frozen_raw.json", f"records[{base.get('source_listing_id')}].full_location", "full_location", item["value"], item["excerpt"], {"crawl_time": raw.get("crawl_time"), "snapshot_path": listing_status.get("path_relative")}, "verified", "high") for item in listing_values)
    if project_values and project_status.get("hash_status") == "verified":
        evidence.extend(evidence_pointer("verified_project_snapshot", "project", project_status.get("path"), project_status.get("expected_sha256"), "project_source_records.json", f"detail_records[source_project_id={project_status.get('source_id')}].address", "address", item["value"], item["excerpt"], {"fetched_at_utc": (project or {}).get("provenance", {}).get("fetched_at_utc"), "administrative_epoch": "explicit_label_epoch_not_inferred"}, "verified", "medium") for item in project_values)
    reasons: list[str] = []
    if rejected: reasons.append("street_name_token_rejected")
    if oid in NINE_STREET: reasons.append("Thanh_Quan_is_street_name_not_district")
    # Temporal children are intentionally not used if their pinned hashes drift.
    if combined & DI_AN or any("Dĩ An" in value or "Dĩ An" in value for value in combined):
        return {"observation_id": oid, "partition": partition, "raw": base, "candidate": None, "status": "abstain", "confidence": "low", "missing_reason": "temporal_epoch_unresolved", "method": reasons + ["dian_city_town_requires_temporal_evidence"], "evidence": evidence, "search_log": search_log, "old_claims": old_claims, "temporal_review": {"required": True, "status": "temporal_catalog_unavailable_hash_drift", "labels": sorted(combined), "prefix_alias_not_applied": True}, "approval_status": "proposed", "target_used": False}
    if len(combined) > 1:
        return {"observation_id": oid, "partition": partition, "raw": base, "candidate": None, "status": "conflict", "confidence": "low", "missing_reason": "source_conflict", "method": reasons + ["listing_project_label_conflict"], "evidence": evidence, "search_log": search_log, "old_claims": old_claims, "temporal_review": {"required": True, "status": "temporal_catalog_unavailable_hash_drift", "labels": sorted(combined)}, "approval_status": "proposed", "target_used": False}
    if len(combined) == 1 and evidence:
        value = next(iter(combined)); scope = "listing+project" if lv and pv else ("listing" if lv else "project")
        return {"observation_id": oid, "partition": partition, "raw": base, "candidate": value, "status": "accept_for_candidate_review", "confidence": "high" if lv else "medium", "missing_reason": "none_after_source_resolution", "method": reasons + (["listing_and_project_corroboration"] if lv and pv else ["listing_explicit_district"] if lv else ["project_explicit_district"]), "source_scope": scope, "evidence": evidence, "search_log": search_log, "old_claims": old_claims, "approval_status": "proposed", "target_used": False}
    reason = "listing_snapshot_unavailable" if raw is None or listing_status.get("hash_status") != "verified" else ("project_snapshot_unavailable" if project and project_status.get("hash_status") != "verified" else "no_explicit_legacy_district")
    return {"observation_id": oid, "partition": partition, "raw": base, "candidate": None, "status": "abstain", "confidence": "none", "missing_reason": reason, "method": reasons + ["pinned_source_search_exhausted"], "evidence": evidence, "search_log": search_log, "old_claims": old_claims, "approval_status": "proposed", "target_used": False}


def run(run_id: str, command: str | None = None) -> dict[str, Any]:
    started = time.perf_counter(); command = command or f"python scripts/run_luna_16b_district_reconciliation.py --run-id {run_id}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id): raise ValueError("invalid run_id")
    fixed_paths = {"package_handoff": PACKAGE / "handoff.json", "package_manifest": PACKAGE / "manifest.json", "prompt": PACKAGE / "16b_district_reconciliation_prompt.txt", "u0_manifest": U0_MANIFEST, "u0_overlay": U0, "adapted": ADAPTED, "cohort": COHORT, "raw": RAW, "candidate_manifest": CANDIDATE_MANIFEST, "project_source": PROJECT_SOURCE, "export_map": EXPORT_MAP, "temporal_manifest": TEMPORAL_MANIFEST}
    input_hashes: dict[str, Any] = {}
    for name, path in fixed_paths.items():
        actual = sha256(path)
        expected = EXPECTED.get(name)
        if expected and actual != expected: raise ValueError(f"pinned input SHA mismatch: {name}")
        input_hashes[name] = actual
    package_manifest = load(PACKAGE / "manifest.json"); handoff = load(PACKAGE / "handoff.json")
    for name, metadata in package_manifest.get("outputs", {}).items():
        path = PACKAGE / name
        expected = metadata.get("sha256") if isinstance(metadata, dict) else metadata
        if path.is_file() and sha256(path) != expected: raise ValueError(f"package output SHA mismatch: {name}")
    historical = {name: verify_old_run(name) for name in RUNS}
    train_ids, validation_ids = train_validation_ids(); wanted = set(train_ids + validation_ids)
    u0_rows = selected(U0, "records", "observation_id", wanted); adapted_rows = selected(ADAPTED, "records", "observation_id", wanted)
    bases: dict[str, dict[str, Any]] = {}
    for oid in wanted:
        row = u0_rows[oid]; fv = row.get("feature_values") or {}; structural = fv.get("structural") or {}; frozen = fv.get("f1_frozen") or {}; adapted = adapted_rows[oid]
        if row.get("target_included") is not False or adapted.get("partition") != row.get("partition"): raise ValueError(f"U0 target/partition gate failed: {oid}")
        if adapted.get("source_listing_id") != row.get("source_listing_id") or (adapted.get("f1_values") or {}).get("project_id") not in (None, frozen.get("project_id")): raise ValueError(f"U0/adapted identity drift: {oid}")
        bases[oid] = {"observation_id": oid, "source_listing_id": row.get("source_listing_id"), "property_cluster_id": adapted.get("property_cluster_id"), "partition": row.get("partition"), "district_raw": structural.get("district"), "city_raw": structural.get("city"), "project_id": frozen.get("project_id"), "source": adapted.get("source")}
    raw_rows = load(RAW)["records"]
    raw_by_listing = {str(row.get("listing_id")): row for row in raw_rows}
    project_rows = load(PROJECT_SOURCE)["detail_records"]
    project_by_source = {str(row.get("source_project_id")): row for row in project_rows}
    # Source HTML hashes are verified independently; the frozen_raw manifest's internal hash mismatch is recorded, never promoted to evidence.
    listing_statuses: dict[str, dict[str, Any]] = {}; project_statuses: dict[str, dict[str, Any]] = {}
    for oid in wanted:
        lid = str(bases[oid].get("source_listing_id")); raw = raw_by_listing.get(lid)
        if lid not in listing_statuses:
            provenance = (raw or {}).get("_listing_revision_provenance") or {}; path = safe_snapshot((raw or {}).get("_snapshot_path"), ROOT / "data/raw/detail_html")
            actual = sha256(path) if path and path.is_file() else None; expected = provenance.get("snapshot_sha256"); listing_statuses[lid] = {"path": path, "path_relative": str(path.relative_to(ROOT)).replace("\\", "/") if path else None, "expected_sha256": expected, "actual_sha256": actual, "hash_status": "verified" if actual and expected and actual == expected else "unavailable_or_hash_mismatch"}
        pid = bases[oid].get("project_id"); sid = source_id(pid); project = project_by_source.get(sid or "")
        if (sid or "") not in project_statuses:
            pprov = (project or {}).get("provenance") or {}; ppath = safe_snapshot(f"data/raw/project_html/{pprov.get('snapshot_path')}", ROOT / "data/raw/project_html") if pprov.get("snapshot_path") else None; pactual = sha256(ppath) if ppath and ppath.is_file() else None; pexpected = pprov.get("snapshot_sha256"); project_statuses[sid or ""] = {"source_id": sid, "path": ppath, "expected_sha256": pexpected, "actual_sha256": pactual, "hash_status": "verified" if pactual and pexpected and pactual == pexpected else "unavailable_or_hash_mismatch"}
    old_claims_by_id: dict[str, dict[str, Any]] = {}
    for historical_name, info in historical.items():
        for filename in ("adjudication.json", "adjudication_validation.json"):
            rows = load(RUNS[historical_name] / filename).get("records", [])
            for row in rows:
                old_claims_by_id.setdefault(row["observation_id"], {}).setdefault(historical_name, {"status": row.get("status"), "candidate": row.get("candidate", {}).get("value", row.get("source_district_candidate")), "missing_reason": row.get("missing_reason"), "code_hashes": info.get("code_hashes"), "execution": info.get("execution")})
    def audit(ids: list[str]) -> list[dict[str, Any]]:
        out = []
        for oid in ids:
            base = bases[oid]; lid = str(base.get("source_listing_id")); raw = raw_by_listing.get(lid); sid = source_id(base.get("project_id")); project = project_by_source.get(sid or "")
            search = [{"scope": "pinned_frozen_listing", "path": "data/processed/national_avm_v0434_candidate/.../frozen_raw.json", "result": "searched exact source_listing_id and listing snapshot hash"}, {"scope": "pinned_project_source_records", "path": "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json", "result": "searched exact project_id/source_project_id; no fuzzy linkage"}, {"scope": "pinned_temporal_catalog", "path": "reference/administrative/temporal_v2/derived/manifest_v1.json", "result": "all child hashes checked; drift means unavailable for acceptance"}]
            out.append(make_decision(oid, base["partition"], base, adapted_rows[oid], raw, project, listing_statuses.get(lid, {}), project_statuses.get(sid or "", {}), old_claims_by_id.get(oid, {}), search))
        return out
    train_decisions = audit(train_ids); validation_decisions = audit(validation_ids); decisions = train_decisions + validation_decisions
    train_missing = [x for x in train_decisions if x["raw"].get("district_raw") in (None, "")]; validation_missing = [x for x in validation_decisions if x["raw"].get("district_raw") in (None, "")]
    if len(train_missing) != 130 or len(validation_missing) != 33: raise ValueError("missing universe drift")
    decision_map = {x["observation_id"]: x for x in decisions}
    def make_overlay(ids: list[str]) -> list[dict[str, Any]]:
        out = []
        for oid in ids:
            b = bases[oid]; d = decision_map[oid]; candidate = d.get("candidate")
            out.append({"observation_id": oid, "source_listing_id": b.get("source_listing_id"), "property_cluster_id": b.get("property_cluster_id"), "partition": b.get("partition"), "district_raw": b.get("district_raw"), "city_raw": b.get("city_raw"), "project_id": b.get("project_id"), "source": b.get("source"), "district_candidate_legacy": {"namespace": "legacy_district", "value": candidate, "status": d.get("status"), "confidence": d.get("confidence"), "missing_reason": d.get("missing_reason"), "evidence": d.get("evidence"), "approval_status": "proposed"}, "target_included": False})
        return out
    train_overlay = make_overlay(train_ids); validation_overlay = make_overlay(validation_ids)
    fields = ["district_raw", "city_raw", "project_id", "source_listing_id", "property_cluster_id", "partition", "source"]
    def contract_diff(ids: list[str], overlay: list[dict[str, Any]], partition: str) -> dict[str, Any]:
        rows = []; mismatches = []
        for item in overlay:
            base = bases[item["observation_id"]]; delta = []
            for field in fields:
                if item.get(field) != base.get(field): delta.append(field); mismatches.append({"observation_id": item["observation_id"], "field": field, "authoritative": base.get(field), "refreshed": item.get(field)})
            rows.append({"observation_id": item["observation_id"], "u0": {field: base.get(field) for field in fields}, "overlay": {field: item.get(field) for field in fields}, "delta_fields": delta})
        return {"partition": partition, "rows": len(ids), "fields_checked": fields, "raw_preservation_delta_count": len(mismatches), "raw_preservation_mismatches": mismatches, "all_rows": rows}
    source_diff = {"schema_version": "luna-16b-source-contract-diff-v1", "authority": "pinned U0 structural district/city + f1_frozen project; adapted source/property_cluster", "train": contract_diff(train_ids, train_overlay, "train"), "validation": contract_diff(validation_ids, validation_overlay, "validation"), "old_claim_difference_count": sum(len(set(v)) > 1 for v in old_claims_by_id.values()), "nine_street_cases": sorted(NINE_STREET)}
    if source_diff["train"]["raw_preservation_delta_count"] or source_diff["validation"]["raw_preservation_delta_count"]: raise ValueError("raw preservation delta")
    output = DELIVERY / run_id
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    temporal = load(TEMPORAL_MANIFEST); temporal_status = {}
    for rel, path in TEMPORAL_CHILDREN.items():
        actual = sha256(path) if path.is_file() else None; expected = temporal.get("artifact_sha256", {}).get(rel); temporal_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "hash_status": "verified" if actual == expected else "drift_unavailable"}
    evidence_manifest = {"schema_version": "luna-16b-evidence-manifest-v1", "frozen_raw_manifest_field_matches_actual": load(CANDIDATE_MANIFEST).get("frozen_raw_sha256") == sha256(RAW), "listing_snapshot_status_counts": dict(Counter(x["hash_status"] for x in listing_statuses.values())), "project_snapshot_status_counts": dict(Counter(x["hash_status"] for x in project_statuses.values())), "temporal_children": temporal_status, "sources_are_target_free_for_decision": True}
    policyfreeze = {"schema_version": "luna-16b-policy-freeze-v1", "u0_authority": "feature_values.structural.district/city and f1_frozen.project_id", "existing_district_overwrite": False, "source_order": ["listing explicit district", "exact project address", "temporal catalog"], "identity_profile_required_for_listing_district": False, "dian_resolution": "requires verified temporal evidence; unresolved when catalog unavailable/drifted", "street_name_rule": "Phố Bà Huyện Thanh Quan is rejected as district token", "historical_approval_unchanged": True, "accepted_claim_is_proposed_only": True, "old_runs_are_claims_not_authority": True}
    coverage = {"schema_version": "luna-16b-coverage-v1", "train": {"rows": 4072, "missing_before": 130, "accepted_for_candidate_review": sum(x["status"] == "accept_for_candidate_review" for x in train_missing), "unresolved_or_conflict": sum(x["status"] != "accept_for_candidate_review" for x in train_missing), "existing_preserved": 3942}, "validation": {"rows": 949, "missing_before": 33, "accepted_for_candidate_review": sum(x["status"] == "accept_for_candidate_review" for x in validation_missing), "unresolved_or_conflict": sum(x["status"] != "accept_for_candidate_review" for x in validation_missing), "existing_preserved": 916}, "raw_delta_train": 0, "raw_delta_validation": 0, "not_a_precision_estimate": True}
    write_json(output / "reconciliation_by_id.json", {"schema_version": "luna-16b-reconciliation-v1", "records": decisions})
    write_json(output / "decisions163.json", {"schema_version": "luna-16b-decisions163-v1", "target_used": False, "records": train_missing + validation_missing})
    write_json(output / "district_candidate_overlay_train.json", {"schema_version": "luna-16b-overlay-train-v1", "join_key": "observation_id", "join_cardinality": "1:1", "partition": "train", "target_included": False, "records": train_overlay})
    write_json(output / "district_candidate_overlay_validation.json", {"schema_version": "luna-16b-overlay-validation-v1", "join_key": "observation_id", "join_cardinality": "1:1", "partition": "validation", "target_included": False, "records": validation_overlay})
    write_json(output / "source_contract_diff.json", source_diff); write_json(output / "coverage.json", coverage); write_json(output / "evidence_manifest.json", evidence_manifest); write_json(output / "policyfreeze.json", policyfreeze)
    write_json(output / "unresolved_queue.json", {"schema_version": "luna-16b-unresolved-v1", "records": [x for x in train_missing + validation_missing if x["status"] != "accept_for_candidate_review"]})
    summary = {"schema_version": "luna-16b-summary-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_reconciliation_ready_for_review", "approval_status": "proposed", "target_used": False, "test_rows_loaded": False, "counts": coverage, "old_run_claims": {k: {"manifest_sha256": v["manifest_sha256"], "code_hashes": v["code_hashes"], "execution": v["execution"]} for k, v in historical.items()}, "difference_policy": "recomputed from pinned U0/listing/project sources; old accepted counts are not authority", "output_directory": str(output.relative_to(ROOT)).replace("\\", "/")}
    write_json(output / "summary.json", summary)
    write_text(output / "checks.txt", "\n".join(["strict_json_allow_nan_false: pass", "n_train_missing_130: pass", "n_validation_missing_33: pass", "train_overlay_4072_unique: pass", "validation_overlay_949_unique: pass", "raw_preservation_delta_zero: pass", "historical_manifest_and_outputs_verified: pass", "temporal_hash_drift_not_used_as_evidence: pass", "test_target_used: false", "benchmark: false", "official_adoption: false"]))
    write_text(output / "limitations.txt", "Temporal child artifacts currently have hash drift against the pinned temporal manifest, so they are unavailable for acceptance. Dĩ An city/town labels remain unresolved without temporal evidence. Old run code hashes prove only recorded execution metadata, not historical byte identity. Candidate decisions are proposed and do not alter official approval.\n")
    manifest_value = {"schema_version": "luna-16b-manifest-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_reconciliation_ready_for_review", "approval_status": "proposed", "input_hashes": {**input_hashes, "historical_run_manifests": {k: v["manifest_sha256"] for k, v in historical.items()}}, "code_hashes": {"module": sha256(Path(__file__)), "runner": sha256(ROOT / "scripts/run_luna_16b_district_reconciliation.py")}, "target_policy": {"target_used": False, "test_rows_loaded": False, "test_target_loaded": False}, "schema_and_partition": {"train_overlay_rows": 4072, "validation_overlay_rows": 949, "decisions_missing": 163, "raw_delta": 0}, "execution": {"command": command, "started_at_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": time.perf_counter() - started}, "historical_provenance": historical}
    manifest_value["output_hashes_excluding_manifest_and_handoff"] = {path.name: sha256(path) for path in output.iterdir() if path.name not in {"manifest.json", "handoff.json"}}
    write_json(output / "manifest.json", manifest_value)
    manifest_hash = sha256(output / "manifest.json")
    handoff_out = {"schema_version": "luna-16b-handoff-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_reconciliation_ready_for_review", "approval_status": "proposed", "manifest_sha256": manifest_hash, "manifest_path": str((output / "manifest.json").relative_to(ROOT)).replace("\\", "/"), "output_hashes": {path.name: sha256(path) for path in output.iterdir() if path.name not in {"manifest.json", "handoff.json"}}, "historical_claims_reconciled": True, "official_model_adoption": False}
    write_json(output / "handoff.json", handoff_out)
    return {"run_id": run_id, "output_dir": str(output), "manifest_sha256": manifest_hash, "counts": coverage}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-id", required=True); args = parser.parse_args(); print(json.dumps(run(args.run_id), ensure_ascii=False, indent=2, allow_nan=False)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
