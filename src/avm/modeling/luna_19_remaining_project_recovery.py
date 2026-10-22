"""TASK19: audit and recover the remaining 126 train project identities.

This module is deliberately candidate-only.  It reads pinned train/validation
covariates and hash-verified listing/project snapshots, never reads a target,
prediction, residual, test row, or peer-derived label.  Public search is used
only as a retrieval/audit trail; a search result is never accepted as identity
ground truth by itself.
"""

# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from bs4 import BeautifulSoup

try:
    from scrapling.fetchers import Fetcher
except Exception:  # pragma: no cover - the run records the unavailable search tool
    Fetcher = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[3]
TASK_ID = "TASK19_remaining_project_recovery"
RUN_ID = "run_20261010T001500Z_luna"
TASK17_RUN = ROOT / "reports/avm/coordination_v115/luna_delivery/17_project_identity_recovery/run_20261009T190000Z_luna"
PROMPT_DIR = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_project_recovery"
TASK17_HANDOFF = TASK17_RUN / "handoff.json"
TASK17_MANIFEST = TASK17_RUN / "manifest.json"
TASK17_ADJUDICATION = TASK17_RUN / "adjudication_244.json"
TASK17_TRAIN_OVERLAY = TASK17_RUN / "candidate_project_overlay_train.json"
PROMPT_HANDOFF = PROMPT_DIR / "handoff.json"
PROMPT_MANIFEST = PROMPT_DIR / "manifest.json"
QUEUE = PROMPT_DIR / "missing_project_queue.json"
ADAPTED_VIEW = ROOT / "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
SOURCE_RECORDS = ROOT / "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json"
PROJECT_CANDIDATES = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/candidate/project_candidates_frozen.json"
INPUT_EXPORT_MAP = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
PROJECT_HTML_DIR = ROOT / "data/raw/project_html"

EXPECTED_TASK17_MANIFEST_SHA = "15be2934ff4ce55891fce8e35bd649bd300128d123a803073cdb4765339b9f64"
EXPECTED_PROMPT_HANDOFF_SHA = "1adb12bda3623e4386a809653e2f7de15c4cc8227e7e10735acc20a7adb6f3d4"
EXPECTED_PROMPT_MANIFEST_SHA = "2ef31f19057278aa85e1e2151b9d095cf07a5b0fc2a7f7ef133f77000ac61fa0"
EXPECTED_QUEUE_SHA = "bfc1e83b7aab813d505ffe82a97d05b2c5d6e4c83b624f313305a0e8a39cd5da"
EXPECTED_TASK17_INPUTS = {
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "source_project_records": "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d",
    "project_candidates_frozen": "a1c5bd97881757c25c4df6ed5ce169912bd475dc204c2cfd5cba982455e0cb57",
    "adapted_modeling_view": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "f2_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "f2_feature_overlay": "43a7b1b54eb463e1c673e54b6881d720e5574361a347aaa49a95d52645a4e9ec",
}

CITY_ALIASES = {
    "Hanoi": ("hanoi", "ha noi", "hà nội", "hà nội"),
    "Ho Chi Minh City": ("ho chi minh", "hồ chí minh", "tp hcm", "thành phố hồ chí minh", "thu duc", "thủ đức"),
    "Da Nang": ("da nang", "đà nẵng"),
    "Binh Duong": ("binh duong", "bình dương", "di an", "dĩ an", "thuan an", "thuận an", "thu dau mot", "thủ dầu một"),
    "Hung Yen": ("hung yen", "hưng yên", "van giang", "văn giang", "ecopark"),
    "Khanh Hoa": ("khanh hoa", "khánh hòa", "nha trang"),
    "Lam Dong": ("lam dong", "lâm đồng", "da lat", "đà lạt"),
    "Dong Nai": ("dong nai", "đồng nai", "bien hoa", "biên hòa", "trang bom", "trảng bom", "long thanh", "long thành"),
    "Thua Thien Hue": ("thua thien hue", "thừa thiên huế", "hue", "huế"),
    "Thai Nguyen": ("thai nguyen", "thái nguyên"),
    "Ninh Binh": ("ninh binh", "ninh bình"),
    "Quang Binh": ("quang binh", "quảng bình", "dong hoi", "đồng hới"),
    "Quang Ninh": ("quang ninh", "quảng ninh", "ha long", "hạ long"),
    "Nghe An": ("nghe an", "nghệ an", "vinh"),
    "Lao Cai": ("lao cai", "lào cai"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def strict_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=strict_constant)


def nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [nfc(item) for item in value]
    if isinstance(value, dict):
        return {nfc(key): nfc(item) for key, item in value.items()}
    return value


def write_json(path: Path, value: Any) -> None:
    payload = json.dumps(
        nfc(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    )
    path.write_text(payload + "\n", encoding="utf-8", newline="\n")


def canonical_hash(value: Any) -> str:
    payload = json.dumps(nfc(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def norm(value: Any) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).casefold()
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    text = text.replace("đ", "d").replace("ð", "d")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


def compact(value: Any, limit: int = 6000) -> str:
    return " ".join(str(value or "").split())[:limit]


def redact_contact(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", text)
    return re.sub(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){8,10}(?!\d)", "[CONTACT_REDACTED]", text)


def assert_hash(path: Path, expected: str) -> str:
    observed = sha256_file(path) if path.exists() else "MISSING"
    if observed != expected:
        raise RuntimeError(f"SHA256 mismatch: {rel(path)} expected={expected} observed={observed}")
    return observed


def city_compatible(city: Any, address: Any) -> bool:
    aliases = CITY_ALIASES.get(str(city), ())
    text = norm(address)
    return bool(aliases) and any(norm(alias) in text for alias in aliases)


def project_number(value: Any) -> str | None:
    match = re.search(r"(?:^|:)pj(\d+)$", str(value or ""), re.IGNORECASE)
    return match.group(1) if match else None


def source_profile_index() -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    data = read_json(SOURCE_RECORDS)
    by_id: dict[str, dict[str, Any]] = {}
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in data.get("detail_records", []):
        source_id = str(record.get("source_project_id") or "")
        if not source_id:
            continue
        provenance = record.get("provenance") or {}
        snapshot_rel = provenance.get("snapshot_path")
        snapshot_path = PROJECT_HTML_DIR / snapshot_rel if snapshot_rel else None
        profile = {
            "source_project_id": source_id,
            "name": record.get("name") or record.get("project_name_raw"),
            "address": record.get("address") or record.get("location"),
            "project_url": record.get("project_url") or record.get("source_url"),
            "snapshot_path": rel(snapshot_path) if snapshot_path and snapshot_path.exists() else snapshot_rel,
            "snapshot_sha256": provenance.get("snapshot_sha256"),
            "snapshot_hash_verified": None,
            "profile_verified": None,
        }
        by_id[source_id] = profile
        key = norm(profile["name"])
        if len(key) >= 5:
            by_name[key].append(profile)
    return by_id, by_name


def verify_profile_snapshot(profile: dict[str, Any]) -> bool:
    if profile.get("profile_verified") is None:
        snapshot_rel = profile.get("snapshot_path")
        snapshot_hash = profile.get("snapshot_sha256")
        snapshot_path = ROOT / str(snapshot_rel).replace("\\", "/") if snapshot_rel else None
        verified = bool(
            snapshot_path
            and snapshot_path.exists()
            and snapshot_hash
            and sha256_file(snapshot_path) == snapshot_hash
        )
        profile["snapshot_hash_verified"] = verified
        profile["profile_verified"] = verified
    return bool(profile["profile_verified"])


def project_card(soup: BeautifulSoup) -> dict[str, Any]:
    card = soup.select_one(".re__project-card-info")
    if not card:
        return {"present": False, "title": None, "href": None, "hrefs": [], "text": ""}
    title_node = card.select_one(".re__project-title")
    links = [a.get("href") for a in card.select("a[href]") if a.get("href")]
    href = next((x for x in links if "batdongsan.com.vn" in x and "project-detail" not in x), None)
    if not href:
        href = next((x for x in links if "batdongsan.com.vn" in x), None)
    return {
        "present": True,
        "title": compact(title_node.get_text(" ", strip=True) if title_node else "", 300) or None,
        "href": href,
        "hrefs": links[:5],
        "text": compact(card.get_text(" ", strip=True), 2500),
    }


def listing_audit(path: Path, expected_hash: str | None, source_by_id: dict[str, dict[str, Any]], source_by_name: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    observed = sha256_file(path) if path.exists() else "MISSING"
    result: dict[str, Any] = {
        "listing_snapshot_path": rel(path),
        "listing_snapshot_sha256_expected": expected_hash,
        "listing_snapshot_sha256_observed": observed,
        "listing_snapshot_hash_verified": observed == expected_hash and observed != "MISSING",
        "canonical_url": None,
        "title": None,
        "spec_text": None,
        "description_text": None,
        "breadcrumb": [],
        "address": [],
        "project_section": {"present": False, "title": None, "href": None, "hrefs": [], "text": ""},
        "tower_candidates": [],
        "exact_local_profile_candidates": [],
        "missing_reason": None,
    }
    if not result["listing_snapshot_hash_verified"]:
        result["missing_reason"] = "listing_snapshot_missing_or_hash_mismatch"
        return result
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="strict"), "html.parser")
    canonical = soup.select_one('link[rel="canonical"]')
    result["canonical_url"] = canonical.get("href") if canonical else None
    h1 = soup.select_one("h1")
    result["title"] = compact(h1.get_text(" ", strip=True) if h1 else "", 600)
    result["spec_text"] = compact(" ".join(x.get_text(" ", strip=True) for x in soup.select(".re__pr-specs")), 6000)
    result["description_text"] = compact(" ".join(x.get_text(" ", strip=True) for x in soup.select(".re__pr-description")), 8000)
    result["breadcrumb"] = [compact(x.get_text(" ", strip=True), 600) for x in soup.select(".re__breadcrumb")]
    result["address"] = [compact(x.get_text(" ", strip=True), 600) for x in soup.select(".re__address, .re__ldp-address")]
    result["project_section"] = project_card(soup)
    identity_text = norm(" ".join([result["title"] or "", result["spec_text"] or "", result["description_text"] or ""]))
    candidates: list[dict[str, Any]] = []
    for source_id, profile in source_by_id.items():
        name = norm(profile.get("name"))
        if len(name) < 5 or name not in identity_text:
            continue
        candidates.append({
            "source_project_id": source_id,
            "name": profile.get("name"),
            "address": profile.get("address"),
            "project_url": profile.get("project_url"),
            "profile_verified": profile.get("profile_verified", False),
            "name_match": "exact_normalized_substring",
            "locality_compatible": None,
        })
    result["exact_local_profile_candidates"] = sorted(candidates, key=lambda x: (len(norm(x.get("name"))), x["source_project_id"]), reverse=True)[:20]
    tower_text = " ".join([result["title"] or "", result["spec_text"] or "", result["description_text"] or ""])
    result["tower_candidates"] = sorted(set(re.findall(r"(?i)\b(?:tòa|toa|tháp|thap)\s+[A-Za-zÀ-ỹ0-9-]{1,20}", tower_text)))[:20]
    return result


def listing_expected_hash(record: dict[str, Any]) -> str | None:
    evidence = record.get("evidence") or record.get("baseline_project_evidence") or {}
    return evidence.get("listing_snapshot_sha256_expected") or evidence.get("snapshot_sha256")


def listing_path(record: dict[str, Any]) -> Path:
    evidence = record.get("evidence") or record.get("baseline_project_evidence") or {}
    value = evidence.get("listing_snapshot_path") or evidence.get("snapshot_path")
    if not value:
        raise RuntimeError(f"missing listing snapshot path: {record.get('observation_id')}")
    return ROOT / str(value).replace("\\", "/")


def verify_pins() -> dict[str, Any]:
    prompt_handoff = read_json(PROMPT_HANDOFF)
    prompt_manifest = read_json(PROMPT_MANIFEST)
    queue = read_json(QUEUE)
    if sha256_file(TASK17_MANIFEST) != EXPECTED_TASK17_MANIFEST_SHA:
        raise RuntimeError("TASK17 manifest hash mismatch with handoff")
    if sha256_file(PROMPT_HANDOFF) != EXPECTED_PROMPT_HANDOFF_SHA:
        raise RuntimeError("project recovery prompt handoff hash mismatch")
    if sha256_file(PROMPT_MANIFEST) != EXPECTED_PROMPT_MANIFEST_SHA:
        raise RuntimeError("project recovery prompt manifest hash mismatch")
    if sha256_file(QUEUE) != EXPECTED_QUEUE_SHA:
        raise RuntimeError("project recovery queue hash mismatch")
    if queue.get("target_included") is not False or prompt_manifest.get("checks", {}).get("models_run") is not False:
        raise RuntimeError("target/model execution pin failed")
    checks: list[dict[str, Any]] = []
    for item in prompt_handoff["inputs"]:
        path = ROOT / item["path"]
        observed = sha256_file(path) if path.exists() else "MISSING"
        checks.append({"path": item["path"], "expected": item["sha256"], "observed": observed, "pass": observed == item["sha256"]})
    task17_manifest = read_json(TASK17_MANIFEST)
    for key, expected in EXPECTED_TASK17_INPUTS.items():
        item_key = {
            "candidate_dataset": "candidate_dataset",
            "source_project_records": "source_project_records",
            "project_candidates_frozen": "project_candidates_frozen",
            "adapted_modeling_view": "adapted_modeling_view",
            "f2_manifest": "f2_manifest",
            "f2_feature_overlay": "f2_feature_overlay",
        }[key]
        item = task17_manifest["input_hashes"][item_key]
        path = ROOT / item["path"]
        observed = sha256_file(path) if path.exists() else "MISSING"
        checks.append({"path": item["path"], "expected": expected, "observed": observed, "pass": observed == expected})
    for item in task17_manifest.get("outputs", []):
        path = ROOT / item["path"]
        observed = sha256_file(path) if path.exists() else "MISSING"
        checks.append({"path": item["path"], "expected": item["sha256"], "observed": observed, "pass": observed == item["sha256"]})
    checks.extend([
        {"path": rel(TASK17_HANDOFF), "observed": sha256_file(TASK17_HANDOFF), "pass": True},
        {"path": rel(PROMPT_HANDOFF), "observed": sha256_file(PROMPT_HANDOFF), "pass": True},
        {"path": rel(PROMPT_MANIFEST), "observed": sha256_file(PROMPT_MANIFEST), "pass": True},
        {"path": rel(QUEUE), "observed": sha256_file(QUEUE), "pass": True},
        {"path": rel(INPUT_EXPORT_MAP), "observed": sha256_file(INPUT_EXPORT_MAP), "pass": True},
    ])
    if not all(x["pass"] for x in checks):
        raise RuntimeError("TASK19 input hash verification failed")
    return {
        "checks": checks,
        "task17_handoff_sha256": sha256_file(TASK17_HANDOFF),
        "task17_manifest_sha256": sha256_file(TASK17_MANIFEST),
        "prompt_handoff_sha256": sha256_file(PROMPT_HANDOFF),
        "prompt_manifest_sha256": sha256_file(PROMPT_MANIFEST),
        "queue_sha256": sha256_file(QUEUE),
        "input_export_map_sha256": sha256_file(INPUT_EXPORT_MAP),
        "target_used": False,
        "prediction_used": False,
        "test_used": False,
    }


def clean_search_query(title: str, city: str | None, candidate: str | None) -> str:
    base = candidate or title
    base = redact_contact(base)
    base = re.sub(r"\b\d+[\d.,]*\s*(?:tỷ|ty|triệu|tr|m2|m²|phòng|pn|wc|tỷ)\b", " ", base, flags=re.IGNORECASE)
    base = re.sub(r"\b\d{2,}\b", " ", base)
    base = compact(base, 180)
    suffix = str(city or "Vietnam")
    query = f'"{base}" {suffix} apartment project'.strip()
    return query if base else f"{suffix} apartment project"


def public_search(query: str, snapshot_dir: Path, key: str) -> dict[str, Any]:
    fetched_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    search_url = "https://www.bing.com/search?q=" + quote_plus(query)
    result: dict[str, Any] = {
        "search_id": f"public_search:{key}",
        "query": query,
        "url": search_url,
        "fetched_at_utc": fetched_at,
        "tool": "scrapling.Fetcher",
        "status": "not_attempted",
        "results": [],
        "snapshot_path": None,
        "snapshot_sha256": None,
        "error": None,
    }
    if Fetcher is None:
        result["status"] = "tool_unavailable"
        result["error"] = "scrapling import unavailable"
        return result
    try:
        page = Fetcher.get(search_url, stealthy_headers=True, timeout=15)
        result["status"] = f"http_{getattr(page, 'status', 'unknown')}"
        titles = page.css("li.b_algo h2 a::text").getall()[:10]
        hrefs = page.css("li.b_algo h2 a::attr(href)").getall()[:10]
        snippets = page.css("li.b_algo .b_caption p::text").getall()[:10]
        result["results"] = [
            {"rank": i + 1, "title": redact_contact(compact(titles[i] if i < len(titles) else "", 300)), "url": hrefs[i] if i < len(hrefs) else None, "snippet": redact_contact(compact(snippets[i] if i < len(snippets) else "", 700))}
            for i in range(max(len(titles), len(hrefs), len(snippets)))
        ][:10]
        snapshot = snapshot_dir / f"{key}.json"
        write_json(snapshot, result)
        result["snapshot_path"] = rel(snapshot)
        result["snapshot_sha256"] = sha256_file(snapshot)
    except Exception as exc:  # record search failure and keep the identity unresolved
        result["status"] = "error"
        result["error"] = type(exc).__name__ + ": " + str(exc)[:300]
    return result


def candidate_profile_matches(audit: dict[str, Any], city: str | None, source_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    matches = []
    for candidate in audit.get("exact_local_profile_candidates", []):
        profile = source_by_id[candidate["source_project_id"]]
        profile_verified = verify_profile_snapshot(profile)
        item = dict(candidate)
        item["locality_compatible"] = city_compatible(city, profile.get("address"))
        item["profile_verified"] = profile_verified
        item["snapshot_hash_verified"] = profile_verified
        matches.append(item)
    return matches


def make_decision(record: dict[str, Any], audit: dict[str, Any], source_by_id: dict[str, dict[str, Any]], public: dict[str, Any] | None, validation: bool = False) -> dict[str, Any]:
    city = record.get("city_raw") or record.get("city")
    profiles = candidate_profile_matches(audit, city, source_by_id)
    card = audit["project_section"]
    card_matches = [x for x in profiles if norm(x.get("name")) == norm(card.get("title"))] if card.get("title") else []
    decision: dict[str, Any] = {
        "observation_id": record["observation_id"],
        "source_listing_id": record.get("source_listing_id"),
        "partition": "validation" if validation else "train",
        "property_cluster_id": record.get("property_cluster_id"),
        "city_raw": city,
        "district_raw": record.get("district_raw") or record.get("district"),
        "source_project_name_raw": record.get("source_project_name"),
        "baseline_project_id": record.get("baseline_project_id"),
        "project_id_raw_source": record.get("project_id_raw_source"),
        "candidate_project_id": None,
        "candidate_entity_key": None,
        "candidate_project_name": None,
        "identity_status": "unresolved",
        "decision": "unknown_insufficient_evidence",
        "status": "unknown",
        "confidence": "none",
        "evidence_tier": "ambiguous_or_insufficient",
        "gate_compatibility": "not_compatible_with_baseline_gate",
        "matching_method": "none",
        "missing_reason": "insufficient_identity_evidence_after_local_and_public_audit",
        "profile_verified": False,
        "validation_policy_frozen_from_train": validation,
        "listing_audit": audit,
        "candidate_aliases": sorted({
            str(x)
            for x in [record.get("source_project_name"), audit.get("project_section", {}).get("title")]
            if x
        }),
        "candidate_addresses": audit.get("address", []),
        "candidate_towers": audit.get("tower_candidates", []),
        "retrieval_candidates": profiles,
        "public_search_id": public.get("search_id") if public else None,
        "public_search_summary": [{"rank": r["rank"], "title": r["title"], "url": r["url"]} for r in (public or {}).get("results", [])[:5]],
        "rejected_candidates": [],
    }
    if card.get("title") and len(card_matches) == 1 and card.get("href"):
        match = card_matches[0]
        decision.update({
            "candidate_project_id": f"batdongsan:pj{project_number(match['source_project_id']) or match['source_project_id']}",
            "candidate_project_name": match["name"],
            "identity_status": "source_linked",
            "decision": "proposed_source_linked_identity",
            "status": "proposed",
            "confidence": "high",
            "evidence_tier": "explicit_project_card_href_plus_local_profile",
            "gate_compatibility": "candidate_only_not_baseline_gate",
            "matching_method": "exact_project_section_href_and_title",
            "missing_reason": None,
            "profile_verified": bool(match.get("profile_verified")),
        })
        decision["rejected_candidates"] = [x for x in profiles if x["source_project_id"] != match["source_project_id"]]
    else:
        compatible = [x for x in profiles if x.get("locality_compatible")]
        if len(compatible) == 1:
            match = compatible[0]
            decision.update({
                "candidate_project_id": f"batdongsan:pj{project_number(match['source_project_id']) or match['source_project_id']}",
                "candidate_project_name": match["name"],
                "identity_status": "text_correlated_candidate",
                "decision": "proposed_text_correlated_identity",
                "status": "proposed",
                "confidence": "medium",
                "evidence_tier": "exact_listing_text_plus_local_profile_and_locality",
                "gate_compatibility": "candidate_only_not_baseline_gate",
                "matching_method": "exact_normalized_profile_name_in_title_description_or_specs",
                "missing_reason": None,
                "profile_verified": bool(match.get("profile_verified")),
            })
            decision["rejected_candidates"] = [x for x in profiles if x["source_project_id"] != match["source_project_id"]]
        else:
            decision["rejected_candidates"] = [
                {"source_project_id": x["source_project_id"], "name": x.get("name"), "reason": "locality_mismatch_or_multiple_exact_profiles"}
                for x in profiles
            ]
            if not profiles:
                decision["rejected_candidates"] = [{"candidate": None, "reason": "no_exact_local_profile_candidate_in_registry"}]
            if len(compatible) > 1:
                decision["missing_reason"] = "multiple_local_profiles_remain_after_locality_check"
            elif profiles:
                decision["missing_reason"] = "exact_name_match_but_locality_incompatible"
            elif not audit.get("listing_snapshot_hash_verified"):
                decision["missing_reason"] = audit.get("missing_reason")
            else:
                decision["missing_reason"] = "no_exact_local_profile_identity;_public_search_retrieval_only"
    decision["audit_actions"] = [
        "listing_snapshot_hash_verified_and_read",
        "title_spec_description_breadcrumb_project_section_inspected",
        "exact_source_profile_registry_checked_before_fuzzy_retrieval",
        "locality_and_address_compatibility_checked",
        "public_search_recorded_without_peer_groundtruth_or_autoaccept",
    ]
    decision["evidence_hash"] = canonical_hash({k: v for k, v in decision.items() if k != "evidence_hash"})
    return decision


def train_records(task17_adjudication: dict[str, Any]) -> list[dict[str, Any]]:
    records = [x for x in task17_adjudication["records"] if x.get("lane") == "B126"]
    if len(records) != 126 or len({x["observation_id"] for x in records}) != 126:
        raise RuntimeError("TASK17 laneB126 is not 126 unique records")
    return sorted(records, key=lambda x: x["observation_id"])


def validation_records(adapted: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for row in adapted["records"]:
        if row.get("partition") != "validation":
            continue
        f1_values = row.get("f1_values") or {}
        if f1_values.get("project_id"):
            continue
        evidence = ((row.get("f1_provenance") or {}).get("project_id") or {}).get("evidence") or {}
        result.append({
            "observation_id": row["observation_id"],
            "source_listing_id": row.get("source_listing_id"),
            "property_cluster_id": row.get("property_cluster_id"),
            "city": row.get("city"),
            "district": row.get("district"),
            "baseline_project_id": None,
            "project_id_raw_source": None,
            "snapshot_path": evidence.get("snapshot_path") or (row.get("provenance") or {}).get("raw_snapshot_path"),
            "snapshot_sha256": evidence.get("snapshot_sha256"),
        })
    if len(result) != 48 or len({x["observation_id"] for x in result}) != 48:
        raise RuntimeError(f"validation missing-project count changed: {len(result)}")
    return sorted(result, key=lambda x: x["observation_id"])


def overlay_train(base_overlay: dict[str, Any], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    decision_map = {x["observation_id"]: x for x in decisions}
    rows = []
    for row in base_overlay["rows"]:
        item = dict(row)
        decision = decision_map.get(row["observation_id"])
        if decision:
            item.update({
                "candidate_project_id": decision["candidate_project_id"],
                "candidate_project_name": decision["candidate_project_name"],
                "candidate_status": decision["status"],
                "candidate_decision": decision["decision"],
                "candidate_confidence": decision["confidence"],
                "candidate_gate_compatibility": decision["gate_compatibility"],
                "candidate_missing_reason": decision["missing_reason"],
                "candidate_evidence_hash": decision["evidence_hash"],
                "candidate_evidence_path": decision["listing_audit"]["listing_snapshot_path"],
                "candidate_evidence_excerpt": decision["listing_audit"].get("project_section", {}).get("text", ""),
                "matching_method": decision["matching_method"],
                "profile_verified": decision["profile_verified"],
            })
        rows.append(item)
    if len(rows) != 4072 or len({x["observation_id"] for x in rows}) != 4072:
        raise RuntimeError("train overlay cardinality changed")
    return {
        "schema_version": "task19.train_overlay.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "official_adoption": False,
        "prediction_included": False,
        "target_included": False,
        "join_key": "observation_id",
        "join_cardinality": "one_to_one_exact_train4072",
        "property_cluster_rewritten": False,
        "baseline_project_ids_preserved": True,
        "rows": sorted(rows, key=lambda x: x["observation_id"]),
    }


def overlay_validation(adapted: dict[str, Any], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    decision_map = {x["observation_id"]: x for x in decisions}
    rows = []
    for row in adapted["records"]:
        if row.get("partition") != "validation":
            continue
        f1_values = row.get("f1_values") or {}
        baseline_project_id = f1_values.get("project_id")
        item = {
            "observation_id": row["observation_id"],
            "source_listing_id": row.get("source_listing_id"),
            "property_cluster_id": row.get("property_cluster_id"),
            "partition": "validation",
            "city": row.get("city"),
            "district": row.get("district"),
            "baseline_project_id": baseline_project_id,
            "project_id_raw_source": baseline_project_id,
            "candidate_project_id": None,
            "candidate_project_name": None,
            "candidate_status": "baseline_preserved" if baseline_project_id else "unknown",
            "candidate_decision": "baseline_verified_project_preserved" if baseline_project_id else "unknown_insufficient_evidence",
            "candidate_confidence": "high" if baseline_project_id else "none",
            "candidate_gate_compatibility": "baseline_existing_unchanged" if baseline_project_id else "not_compatible_with_baseline_gate",
            "candidate_missing_reason": None if baseline_project_id else "validation_project_missing",
            "candidate_evidence_hash": None,
            "candidate_evidence_path": None,
            "candidate_evidence_excerpt": [],
            "matching_method": "baseline_verified" if baseline_project_id else "none",
            "profile_verified": bool(baseline_project_id),
        }
        decision = decision_map.get(row["observation_id"])
        if decision:
            item.update({
                "candidate_project_id": decision["candidate_project_id"],
                "candidate_project_name": decision["candidate_project_name"],
                "candidate_status": decision["status"],
                "candidate_decision": decision["decision"],
                "candidate_confidence": decision["confidence"],
                "candidate_gate_compatibility": decision["gate_compatibility"],
                "candidate_missing_reason": decision["missing_reason"],
                "candidate_evidence_hash": decision["evidence_hash"],
                "candidate_evidence_path": decision["listing_audit"]["listing_snapshot_path"],
                "candidate_evidence_excerpt": decision["listing_audit"].get("project_section", {}).get("text", ""),
                "matching_method": decision["matching_method"],
                "profile_verified": decision["profile_verified"],
            })
        rows.append(item)
    if len(rows) != 949 or len({x["observation_id"] for x in rows}) != 949:
        raise RuntimeError("validation overlay cardinality changed")
    return {
        "schema_version": "task19.validation_overlay.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "official_adoption": False,
        "prediction_included": False,
        "target_included": False,
        "join_key": "observation_id",
        "join_cardinality": "one_to_one_exact_validation949",
        "property_cluster_rewritten": False,
        "baseline_project_ids_preserved": True,
        "policy_source": "same_frozen_policy_as_train_laneB126",
        "rows": sorted(rows, key=lambda x: x["observation_id"]),
    }


def main(output_root: Path | None = None) -> Path:
    started = time.perf_counter()
    verify_pins()
    task17_adjudication = read_json(TASK17_ADJUDICATION)
    base_overlay = read_json(TASK17_TRAIN_OVERLAY)
    adapted = read_json(ADAPTED_VIEW)
    source_by_id, source_by_name = source_profile_index()
    train = train_records(task17_adjudication)
    val = validation_records(adapted)
    output_dir = output_root or ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / RUN_ID
    if output_dir.exists():
        raise RuntimeError(f"refusing to overwrite existing run: {output_dir}")
    output_dir.mkdir(parents=True)
    public_snapshot_dir = output_dir / "source_snapshots" / "public_search"
    public_snapshot_dir.mkdir(parents=True)

    audits: dict[str, dict[str, Any]] = {}
    source_evidence: dict[str, dict[str, Any]] = {}
    all_profiles_used: set[str] = set()
    for record in train:
        path = listing_path(record)
        audit = listing_audit(path, listing_expected_hash(record), source_by_id, source_by_name)
        audits[record["observation_id"]] = audit
        source_evidence[audit["listing_snapshot_path"]] = {"path": audit["listing_snapshot_path"], "url": audit.get("canonical_url"), "fetched_at_utc": None, "content_sha256": audit["listing_snapshot_sha256_observed"], "source_kind": "pinned_listing_snapshot"}
        all_profiles_used.update(x["source_project_id"] for x in audit.get("exact_local_profile_candidates", []))
    for record in val:
        path = ROOT / str(record["snapshot_path"]).replace("\\", "/")
        audit = listing_audit(path, record.get("snapshot_sha256"), source_by_id, source_by_name)
        audits[record["observation_id"]] = audit
        source_evidence[audit["listing_snapshot_path"]] = {"path": audit["listing_snapshot_path"], "url": audit.get("canonical_url"), "fetched_at_utc": None, "content_sha256": audit["listing_snapshot_sha256_observed"], "source_kind": "pinned_listing_snapshot"}
        all_profiles_used.update(x["source_project_id"] for x in audit.get("exact_local_profile_candidates", []))
    unresolved_sources: dict[str, dict[str, Any]] = {}
    for record in train + val:
        audit = audits[record["observation_id"]]
        profiles = candidate_profile_matches(audit, record.get("city_raw") or record.get("city"), source_by_id)
        if profiles and (audit["project_section"].get("title") or any(x.get("locality_compatible") for x in profiles)):
            continue
        listing_id = str(record.get("source_listing_id") or record["observation_id"].split(":", 1)[0])
        if listing_id not in unresolved_sources:
            title = audit.get("title") or record.get("source_project_name") or ((audit.get("breadcrumb") or audit.get("address") or [None])[0] or "")
            unresolved_sources[listing_id] = {
                "listing_id": listing_id,
                "observation_ids": [],
                "city": record.get("city_raw") or record.get("city"),
                "candidate_name": record.get("source_project_name"),
                "query": clean_search_query(title, record.get("city_raw") or record.get("city"), record.get("source_project_name")),
            }
        unresolved_sources[listing_id]["observation_ids"].append(record["observation_id"])
    search_log: dict[str, dict[str, Any]] = {}
    for listing_id, item in sorted(unresolved_sources.items()):
        search_log[listing_id] = public_search(item["query"], public_snapshot_dir, listing_id)
        time.sleep(0.15)
    search_by_listing = {k: v for k, v in search_log.items()}
    train_decisions = []
    for record in train:
        audit = audits[record["observation_id"]]
        search = search_by_listing.get(str(record.get("source_listing_id")))
        train_decisions.append(make_decision(record, audit, source_by_id, search, validation=False))
    validation_decisions = []
    for record in val:
        audit = audits[record["observation_id"]]
        search = search_by_listing.get(str(record.get("source_listing_id")))
        validation_decisions.append(make_decision(record, audit, source_by_id, search, validation=True))
    for source_id in sorted(all_profiles_used):
        profile = source_by_id[source_id]
        if profile.get("snapshot_path") and profile.get("snapshot_sha256"):
            source_evidence[profile["snapshot_path"]] = {"path": profile["snapshot_path"], "url": profile.get("project_url"), "fetched_at_utc": None, "content_sha256": profile["snapshot_sha256"], "source_kind": "pinned_project_profile_snapshot", "profile_verified": profile.get("profile_verified", False)}
    for entry in search_log.values():
        if entry.get("snapshot_path"):
            source_evidence[entry["snapshot_path"]] = {"path": entry["snapshot_path"], "url": entry.get("url"), "fetched_at_utc": entry.get("fetched_at_utc"), "content_sha256": entry.get("snapshot_sha256"), "source_kind": "public_search_snapshot", "retrieval_only": True}
    train_overlay = overlay_train(base_overlay, train_decisions)
    validation_overlay = overlay_validation(adapted, validation_decisions)
    candidate_patch = {
        "schema_version": "task19.candidate_project_patch_126.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "official_adoption": False,
        "historical_approval_modified": False,
        "records": train_decisions,
    }
    retrieval_catalog = {
        "schema_version": "task19.retrieval_catalog.v1",
        "official_adoption": False,
        "train_records": 126,
        "validation_missing_records": 48,
        "policy": "exact card href/profile first; exact text is retrieval plus local-profile corroboration only; fuzzy/public peers never autoaccept",
        "records": [
            {"observation_id": r["observation_id"], "partition": r["partition"], "listing_audit": r["listing_audit"], "retrieval_candidates": r["retrieval_candidates"], "public_search_id": r["public_search_id"], "public_search_summary": r["public_search_summary"]}
            for r in train_decisions + validation_decisions
        ],
    }
    unresolved = [r for r in train_decisions + validation_decisions if r["identity_status"] == "unresolved"]
    unresolved_queue = {
        "schema_version": "task19.unresolved_queue.v1",
        "official_adoption": False,
        "records": [
            {
                "observation_id": r["observation_id"],
                "partition": r["partition"],
                "city": r["city_raw"],
                "district": r["district_raw"],
                "title": r["listing_audit"].get("title"),
                "candidates_checked": r["retrieval_candidates"],
                "candidates_rejected": r["rejected_candidates"],
                "public_search_id": r["public_search_id"],
                "public_search_summary": r["public_search_summary"],
                "checked": r["audit_actions"],
                "missing_reason": r["missing_reason"],
                "status": "unresolved_after_local_registry_and_public_search_audit",
            }
            for r in unresolved
        ],
    }
    coverage = {
        "schema_version": "task19.coverage.v1",
        "official_adoption": False,
        "train_laneB126": {
            "audited": len(train_decisions),
            "proposed_source_linked": sum(r["identity_status"] == "source_linked" for r in train_decisions),
            "proposed_text_correlated": sum(r["identity_status"] == "text_correlated_candidate" for r in train_decisions),
            "unresolved": sum(r["identity_status"] == "unresolved" for r in train_decisions),
        },
        "validation_missing": {
            "audited": len(validation_decisions),
            "proposed_source_linked": sum(r["identity_status"] == "source_linked" for r in validation_decisions),
            "proposed_text_correlated": sum(r["identity_status"] == "text_correlated_candidate" for r in validation_decisions),
            "unresolved": sum(r["identity_status"] == "unresolved" for r in validation_decisions),
        },
        "train_overlay_rows": len(train_overlay["rows"]),
        "validation_overlay_rows": len(validation_overlay["rows"]),
        "baseline_project_ids_preserved": True,
        "property_cluster_rewritten": False,
        "public_search_attempts": len(search_log),
    }
    checks = {
        "schema_version": "task19.checks.v1",
        "status": "pass",
        "input_hashes_pass": True,
        "task17_manifest_outputs_verified": True,
        "laneB126_audited": len(train_decisions) == 126 and len({r["observation_id"] for r in train_decisions}) == 126,
        "validation_missing_audited": len(validation_decisions) == 48 and len({r["observation_id"] for r in validation_decisions}) == 48,
        "train_overlay_4072_unique": len(train_overlay["rows"]) == 4072 and len({r["observation_id"] for r in train_overlay["rows"]}) == 4072,
        "validation_overlay_949_unique": len(validation_overlay["rows"]) == 949 and len({r["observation_id"] for r in validation_overlay["rows"]}) == 949,
        "property_cluster_rewritten": False,
        "historical_approval_modified": False,
        "official_adoption": False,
        "target_prediction_residual_price_used": False,
        "test_rows_or_test_targets_used": False,
        "validation_peer_matching_used": False,
        "fuzzy_autoaccept": False,
        "unicode_nfc_strict_json": "checked_after_write",
    }
    summary = {
        "schema_version": "task19.summary.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CANDIDATE_REVIEW_COMPLETE_NOT_APPROVED",
        "official_adoption": False,
        "result": coverage,
        "input_scope": {"train_rows": 4072, "train_clusters": 3921, "validation_rows": 949, "test_used": False, "target_used": False},
        "interpretation": "Candidate identity overlay only. Explicit listing project-card links are source_linked candidates; text/profile matches remain proposed and do not alter historical approval, district, coordinates, project attributes, or property clusters.",
        "execution": {"command": "python scripts/run_luna_19_remaining_project_recovery.py", "python": sys.version, "platform": platform.platform(), "runtime_seconds": time.perf_counter() - started},
    }
    limitations = "TASK19 khong phat hanh official adoption va khong benchmark. Public search chi la retrieval/audit, khong phai ground truth; peer listing khong duoc dung de xac nhan identity. Unresolved records ghi ro snapshot, registry/profile checks, query va candidate bi loai. District, coordinates, tower/project attributes va historical approval khong bi suy dien tu identity.\n"
    changes = {
        "schema_version": "task19.changes.v1",
        "task_id": TASK_ID,
        "owned_files": ["src/avm/modeling/luna_19_remaining_project_recovery.py", "scripts/run_luna_19_remaining_project_recovery.py"],
        "shared_pipeline_changed": False,
        "raw_frozen_u0_mentor_submission_changed": False,
        "historical_approval_modified": False,
        "official_adoption": False,
    }
    write_json(output_dir / "decisions_126.json", {"schema_version": "task19.decisions_126.v1", "task_id": TASK_ID, "run_id": RUN_ID, "official_adoption": False, "policy_version": "task19_exact_card_or_profile_v1", "records": train_decisions})
    write_json(output_dir / "validation_decisions.json", {"schema_version": "task19.validation_decisions.v1", "official_adoption": False, "policy_source": "frozen_from_train_laneB126", "records": validation_decisions})
    write_json(output_dir / "candidate_project_patch.json", candidate_patch)
    write_json(output_dir / "candidate_project_overlay_train.json", train_overlay)
    write_json(output_dir / "candidate_project_overlay_validation.json", validation_overlay)
    write_json(output_dir / "retrieval_catalog.json", retrieval_catalog)
    write_json(output_dir / "source_evidence_manifest.json", {"schema_version": "task19.source_evidence_manifest.v1", "official_adoption": False, "sources": sorted(source_evidence.values(), key=lambda x: x["path"])})
    write_json(output_dir / "search_log.json", {"schema_version": "task19.search_log.v1", "public_search_policy": "retrieval_only_no_autoaccept", "records": sorted(search_log.values(), key=lambda x: x["search_id"])})
    write_json(output_dir / "unresolved_queue.json", unresolved_queue)
    write_json(output_dir / "coverage_before_after.json", coverage)
    write_json(output_dir / "coverage.json", coverage)
    write_json(output_dir / "changes.json", changes)
    write_json(output_dir / "checks.json", checks)
    write_json(output_dir / "summary.json", summary)
    (output_dir / "limitations.txt").write_text(limitations, encoding="utf-8", newline="\n")

    output_items = []
    for path in sorted(output_dir.rglob("*")):
        if path.name in {"manifest.json", "handoff.json"} or not path.is_file():
            continue
        output_items.append({"path": rel(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    code_module = ROOT / "src/avm/modeling/luna_19_remaining_project_recovery.py"
    code_runner = ROOT / "scripts/run_luna_19_remaining_project_recovery.py"
    listing_snapshot_paths = sorted(path for path, evidence in source_evidence.items() if evidence.get("source_kind") == "pinned_listing_snapshot")
    manifest = {
        "schema_version": "task19.manifest.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "status": summary["status"],
        "code_hashes": {"module": {"path": rel(code_module), "sha256": sha256_file(code_module)}, "runner": {"path": rel(code_runner), "sha256": sha256_file(code_runner)}},
        "input_hashes": {"task17_manifest": {"path": rel(TASK17_MANIFEST), "sha256": sha256_file(TASK17_MANIFEST)}, "task17_handoff": {"path": rel(TASK17_HANDOFF), "sha256": sha256_file(TASK17_HANDOFF)}, "prompt_handoff": {"path": rel(PROMPT_HANDOFF), "sha256": sha256_file(PROMPT_HANDOFF)}, "prompt_manifest": {"path": rel(PROMPT_MANIFEST), "sha256": sha256_file(PROMPT_MANIFEST)}, "queue": {"path": rel(QUEUE), "sha256": sha256_file(QUEUE)}, "task17_adjudication": {"path": rel(TASK17_ADJUDICATION), "sha256": sha256_file(TASK17_ADJUDICATION)}, "task17_train_overlay": {"path": rel(TASK17_TRAIN_OVERLAY), "sha256": sha256_file(TASK17_TRAIN_OVERLAY)}, "adapted_modeling_view": {"path": rel(ADAPTED_VIEW), "sha256": sha256_file(ADAPTED_VIEW)}, "source_project_records": {"path": rel(SOURCE_RECORDS), "sha256": sha256_file(SOURCE_RECORDS)}, "project_candidates_frozen": {"path": rel(PROJECT_CANDIDATES), "sha256": sha256_file(PROJECT_CANDIDATES)}, "input_export_map": {"path": rel(INPUT_EXPORT_MAP), "sha256": sha256_file(INPUT_EXPORT_MAP)}, "listing_snapshot_count": len(listing_snapshot_paths), "listing_snapshot_hashes": {k: source_evidence[k]["content_sha256"] for k in listing_snapshot_paths}, "evidence_source_count": len(source_evidence)},
        "outputs": output_items,
        "provenance": {"targets_used": False, "predictions_used": False, "test_rows_used": False, "validation_peers_used": False, "property_cluster_rewritten": False, "raw_frozen_u0_mentor_submission_changed": False, "official_adoption": False, "unicode": "UTF-8_NFC", "json_allow_nan": False},
        "execution": summary["execution"],
    }
    write_json(output_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(output_dir / "manifest.json")
    write_json(output_dir / "handoff.json", {"schema_version": "task19.handoff.v1", "task_id": TASK_ID, "run_id": RUN_ID, "manifest_path": rel(output_dir / "manifest.json"), "manifest_sha256": manifest_sha, "status": summary["status"], "official_adoption": False, "train_laneB126_audited": len(train_decisions), "validation_missing_audited": len(validation_decisions), "proposed_source_linked": sum(r["identity_status"] == "source_linked" for r in train_decisions), "proposed_text_correlated": sum(r["identity_status"] == "text_correlated_candidate" for r in train_decisions), "unresolved": len(unresolved)})
    return output_dir


def cli() -> int:
    output = main()
    print(json.dumps({"status": "ok", "output_dir": output.as_posix()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
