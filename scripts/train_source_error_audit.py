"""Prepare and finalize a train-only source error audit packet.

This task-owned script reads the pinned candidate/core cohort, takes a bounded
sample, hashes the original HTML snapshots, and emits redacted review evidence.
It never writes to source data, frozen data, the cohort, or model artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup


ROOT = Path.cwd()
TASK_ID = "09_train_source_error_audit"
RUN_ID = "run_20261008T100003Z"
OUT_ROOT = Path(
    "reports/avm/coordination_v115/luna_delivery/09_train_source_error_audit"
)
RUN_ROOT = OUT_ROOT / RUN_ID

CANDIDATE_DIR = Path(
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895"
)
COHORT_DIR = Path(
    "reports/avm/coordination_v115/agent4/"
    "run_20261006_leader_core_policy_v4"
)
QUEUE_DIR = Path(
    "reports/avm/coordination_v115/luna_delivery/TASK_04c_oof_eda/"
    "run_20261008T233000Z"
)
F2_HANDOFF = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/"
    "wave2_review/f2_upgrade/handoff.json"
)
CONSUMER_HANDOFF = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/"
    "wave2_review/consumer_handoff_after_05b/handoff.json"
)
RESEARCH_NOTES = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/"
    "research_notes.json"
)
P0_COMPLETE = Path(
    "reports/avm/coordination_v115/p0_readiness/run_20261007T083000Z/"
    "pinned_inputs_complete.json"
)
EXPORT_MAP = Path(
    "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/"
    "input_export_map.json"
)
BASELINE_DIR = Path(
    "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z"
)
ADAPTED_VIEW = Path(
    "reports/avm/coordination_v115/feature_f1_integration/"
    "run_20261008T120231Z/adapted_modeling_view.json"
)
F2_AFTER_06C_HANDOFF = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/"
    "wave2_review/f2_upgrade/after_06c/handoff.json"
)
FULL_F2_RUN = Path(
    "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/"
    "run_20261008T235959Z_retry5"
)
FULL_F2_OOF = FULL_F2_RUN / "train_oof_predictions.json"

EXPECTED = {
    "candidate_dataset": (
        CANDIDATE_DIR / "modeling_dataset.json",
        "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    ),
    "candidate_manifest": (
        CANDIDATE_DIR / "manifest.json",
        "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    ),
    "core_modeling_view": (
        COHORT_DIR / "modeling_view.json",
        "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    ),
    "core_cohort": (
        COHORT_DIR / "snapshot_cohort.json",
        "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    ),
    "f2_handoff": (
        F2_HANDOFF,
        "a2df637987f093b5bd86a9ebdf6245d10a53ddc95276bf69c9fdbfb30231dae7",
    ),
    "consumer_handoff": (
        CONSUMER_HANDOFF,
        "0ab16d89867df69855825c93d3826f3c58f0e2c208f3222e5c073ac21429faf3",
    ),
    "research_notes": (
        RESEARCH_NOTES,
        "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19",
    ),
    "04c_manifest": (
        QUEUE_DIR / "manifest.json",
        "de5b9031a92076cfd16e1bf229cb86c7da39ad594850069100dc2482aaf1bf19",
    ),
    "04c_queue": (
        QUEUE_DIR / "train_error_review_queue.json",
        "8e005af4a4913f46962e70081ba9443af7268f35fa420a77bcdf40cce7ce44d1",
    ),
    "full_f2_after_06c_handoff": (
        F2_AFTER_06C_HANDOFF,
        "78f6ef72e40c9a12e9b2e28a2de946799c5ef091c0f0a718eba39322b06ad8c9",
    ),
    "full_f2_manifest": (
        FULL_F2_RUN / "manifest.json",
        "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    ),
    "full_f2_train_oof_predictions": (
        FULL_F2_OOF,
        "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    ),
    "p0_pinned_inputs": (
        P0_COMPLETE,
        "8afb89aa47e0c4d52eb93b8bf6220f03d2aa84e05bee08a141d37ad576cb2854",
    ),
    "p0_export_map": (
        EXPORT_MAP,
        "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
    ),
}

EXPECTED_BASELINE = {
    "selection_lock.json": "ea068eb5c11177ecb6e3749728f1c4398157439db9e992ddc8b9ca7811e95bc6",
    "final_run_manifest.json": "57e1adcee8c4c1e06e1097bf86aec0daab0e9b5b8be8f05f36d216ff9364e58a",
    "validation_leaderboard.json": "623cdd42e0cc53b5452978386067d0cfb95978b0785f5cade349cd31f42527e7",
}

TARGET_KEYS = {"asking_price_vnd"}
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?84|0)(?:[\s().-]?\d){8,10}(?!\d)"
)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
CONTACT_RE = re.compile(
    r"(?i)(?:liên\s*hệ|l\.?h\.?|zalo|hotline|sđt|điện\s*thoại)"
    r"\s*[:\-]?\s*[^.;\n]{0,100}"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path, *, train_ids: set[str] | None = None) -> Any:
    """Drop target fields from non-train observations while decoding candidate files."""

    def keep_train_targets(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        observation_id = result.get("observation_id")
        if train_ids is not None and observation_id is not None:
            if observation_id not in train_ids:
                for key in TARGET_KEYS:
                    result.pop(key, None)
        # The extracted unit's source evidence is retained separately as redacted
        # text; its embedded unit price is not needed for tuple auditing.
        if "price_vnd" in result and "source_row" in result:
            result.pop("price_vnd", None)
        return result

    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=keep_train_targets)


def dump_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def pin_check(name: str, path: Path, expected: str) -> dict[str, Any]:
    if not path.is_file():
        return {
            "name": name,
            "path": path.as_posix(),
            "expected_sha256": expected,
            "actual_sha256": None,
            "status": "missing",
        }
    try:
        actual = sha256_file(path)
    except PermissionError:
        return {
            "name": name,
            "path": path.as_posix(),
            "expected_sha256": expected,
            "actual_sha256": None,
            "status": "permission_denied",
        }
    return {
        "name": name,
        "path": path.as_posix(),
        "expected_sha256": expected,
        "actual_sha256": actual,
        "status": "match" if actual == expected else "mismatch",
    }


def verify_pins() -> dict[str, Any]:
    checks = [pin_check(name, path, expected) for name, (path, expected) in EXPECTED.items()]
    if any(check["status"] != "match" for check in checks):
        raise RuntimeError(f"Pinned input hash check failed: {checks}")

    f2 = load_json(F2_HANDOFF)
    consumer = load_json(CONSUMER_HANDOFF)
    queue_manifest = load_json(QUEUE_DIR / "manifest.json")
    full_f2_handoff = load_json(F2_AFTER_06C_HANDOFF)
    if full_f2_handoff.get("run") != FULL_F2_RUN.as_posix():
        raise RuntimeError("Pinned after-06c handoff points to a different full F2 run")
    if full_f2_handoff.get("manifest_sha256") != EXPECTED["full_f2_manifest"][1]:
        raise RuntimeError("Full F2 manifest pin differs from after-06c handoff")
    if full_f2_handoff.get("verification", {}).get("hash_failures") != []:
        raise RuntimeError("Full F2 handoff records hash failures")
    if full_f2_handoff.get("verification", {}).get("strict_json_errors") != []:
        raise RuntimeError("Full F2 handoff records strict JSON errors")
    if full_f2_handoff.get("verification", {}).get("manifest_sha256") != EXPECTED[
        "full_f2_manifest"
    ][1]:
        raise RuntimeError("Full F2 handoff verification manifest hash mismatch")
    full_f2_oof_refs = {
        ref["path"]: ref["sha256"] for ref in full_f2_handoff.get("files", [])
    }
    if full_f2_oof_refs.get(FULL_F2_OOF.as_posix()) != EXPECTED[
        "full_f2_train_oof_predictions"
    ][1]:
        raise RuntimeError("Full F2 OOF hash differs from after-06c handoff")
    full_f2_file_checks = [
        {
            "path": FULL_F2_RUN.joinpath("manifest.json").as_posix(),
            "expected_sha256": EXPECTED["full_f2_manifest"][1],
            "actual_sha256": sha256_file(FULL_F2_RUN / "manifest.json"),
            "status": "match",
        }
    ]
    for ref in full_f2_handoff.get("files", []):
        path = Path(ref["path"])
        actual = sha256_file(path) if path.is_file() else None
        full_f2_file_checks.append(
            {
                "path": path.as_posix(),
                "expected_sha256": ref["sha256"],
                "actual_sha256": actual,
                "status": "match" if actual == ref["sha256"] else "mismatch",
            }
        )
    if any(row["status"] != "match" for row in full_f2_file_checks):
        raise RuntimeError(f"Full F2 handoff pin check failed: {full_f2_file_checks}")
    expected_u0 = full_f2_handoff.get("oof_counts", {}).get("U0", {})
    anchor_u0 = next(
        (
            row
            for row in full_f2_handoff.get("leaderboard", [])
            if row.get("variant") == "U0" and row.get("role") == "anchor"
        ),
        None,
    )
    full_f2_p90_ape = (
        float(anchor_u0["oof_p90_APE_pct"]) if anchor_u0 else None
    )
    if (
        expected_u0.get("rows") != 4072
        or expected_u0.get("unique_ids") != 4072
        or expected_u0.get("partitions") != ["train"]
        or full_f2_p90_ape is None
        or full_f2_p90_ape <= 0
    ):
        raise RuntimeError("Full F2 U0 OOF coverage or train p90 is invalid")
    if f2["new_runs"]["eda"] != QUEUE_DIR.as_posix():
        raise RuntimeError("04c queue run does not match F2 handoff pointer")
    if f2["validation"]["eda"]["manifest_sha256"] != EXPECTED["04c_manifest"][1]:
        raise RuntimeError("04c manifest hash does not match F2 handoff")
    if queue_manifest["inputs"]["candidate"]["sha256"] != EXPECTED["candidate_dataset"][1]:
        raise RuntimeError("04c candidate input hash mismatch")
    if queue_manifest["inputs"]["cohort"]["sha256"] != EXPECTED["core_cohort"][1]:
        raise RuntimeError("04c cohort input hash mismatch")
    if queue_manifest["outputs"]["train_error_review_queue.json"] != EXPECTED["04c_queue"][1]:
        raise RuntimeError("04c queue output hash mismatch")
    if queue_manifest["code"]["sha256"] != sha256_file(ROOT / queue_manifest["code"]["path"]):
        raise RuntimeError("04c code hash mismatch")
    if queue_manifest["target_policy"]["train_only_target_eda"] is not True:
        raise RuntimeError("Consumer handoff target policy mismatch")
    if "not_official_model_adoption" not in consumer["status"]:
        raise RuntimeError("Consumer handoff unexpectedly adopts a model")

    consumer_file_checks: list[dict[str, Any]] = []
    for pin_name, pin in consumer["pins"].items():
        if not isinstance(pin, dict) or not pin.get("run"):
            continue
        manifest_path = Path(pin["run"]) / "manifest.json"
        actual_manifest = sha256_file(manifest_path)
        consumer_file_checks.append(
            {
                "name": f"{pin_name}_manifest",
                "path": manifest_path.as_posix(),
                "expected_sha256": pin.get("manifest_sha256"),
                "actual_sha256": actual_manifest,
                "status": (
                    "match"
                    if actual_manifest == pin.get("manifest_sha256")
                    else "mismatch"
                ),
            }
        )
        for ref in pin.get("files", []):
            path = Path(ref["path"])
            actual = sha256_file(path) if path.is_file() else None
            consumer_file_checks.append(
                {
                    "name": f"{pin_name}_file",
                    "path": path.as_posix(),
                    "expected_sha256": ref["sha256"],
                    "actual_sha256": actual,
                    "status": "match" if actual == ref["sha256"] else "mismatch",
                }
            )
    if any(check["status"] != "match" for check in consumer_file_checks):
        raise RuntimeError(f"Consumer handoff pin check failed: {consumer_file_checks}")

    baseline_checks = []
    for filename, expected in EXPECTED_BASELINE.items():
        path = BASELINE_DIR / filename
        actual = sha256_file(path)
        baseline_checks.append(
            {
                "path": path.as_posix(),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "status": "match" if actual == expected else "mismatch",
            }
        )
    if any(check["status"] != "match" for check in baseline_checks):
        raise RuntimeError(f"F2 baseline lock check failed: {baseline_checks}")

    export_map = load_json(EXPORT_MAP)
    export_checks = []
    for original_path, ref in export_map["exports"].items():
        export_path = Path(ref["export_path"])
        actual = sha256_file(export_path) if export_path.is_file() else None
        export_checks.append(
            {
                "original_path": original_path,
                "export_path": export_path.as_posix(),
                "expected_sha256": ref["sha256"],
                "actual_sha256": actual,
                "status": "match" if actual == ref["sha256"] else "mismatch",
            }
        )
    if any(check["status"] != "match" for check in export_checks):
        raise RuntimeError(f"P0 input export hash check failed: {export_checks}")

    baseline_context = {}
    for filename in [
        "geo_overlay.json",
        "geo_overlay_manifest.json",
        "protocol_registry.json",
    ]:
        path = BASELINE_DIR / filename
        baseline_context[filename] = {
            "path": path.as_posix(),
            "sha256": sha256_file(path),
        }
    adapted_view = {
        "path": ADAPTED_VIEW.as_posix(),
        "status": "present" if ADAPTED_VIEW.is_file() else "missing_at_pinned_path",
        "sha256": sha256_file(ADAPTED_VIEW) if ADAPTED_VIEW.is_file() else None,
        "used": False,
    }
    return {
        "pinned_files": checks,
        "full_f2_oof": {
            "handoff_path": F2_AFTER_06C_HANDOFF.as_posix(),
            "handoff_sha256": EXPECTED["full_f2_after_06c_handoff"][1],
            "run": FULL_F2_RUN.as_posix(),
            "manifest_sha256": EXPECTED["full_f2_manifest"][1],
            "train_oof_path": FULL_F2_OOF.as_posix(),
            "train_oof_sha256": EXPECTED["full_f2_train_oof_predictions"][1],
            "variant_used_for_ranking": "U0",
            "partition_scope": "train",
            "row_count": expected_u0.get("rows"),
            "unique_id_count": expected_u0.get("unique_ids"),
            "train_oof_p90_ape_threshold_pct": full_f2_p90_ape,
            "file_checks": full_f2_file_checks,
        },
        "consumer_handoff_files": consumer_file_checks,
        "f2_baseline_files": baseline_checks,
        "f2_baseline_context_only": baseline_context,
        "adapted_view_context_only": adapted_view,
        "p0_input_export_map": {
            "path": EXPORT_MAP.as_posix(),
            "sha256": EXPECTED["p0_export_map"][1],
            "verified_export_count": len(export_checks),
            "export_checks": export_checks,
            "pinned_inputs_complete_path": P0_COMPLETE.as_posix(),
            "pinned_inputs_complete_sha256": EXPECTED["p0_pinned_inputs"][1],
        },
        "research_notes_use": {
            "path": RESEARCH_NOTES.as_posix(),
            "sha256": EXPECTED["research_notes"][1],
            "use": "research hypotheses only; not source evidence and not an adoption decision",
        },
        "queue_model_status": {
            "queue_run": QUEUE_DIR.as_posix(),
            "queue_sha256": EXPECTED["04c_queue"][1],
            "queue_source": load_json(QUEUE_DIR / "train_error_review_queue.json")[
                "source"
            ],
            "is_full_f2_oof": False,
            "full_f2_oof_available": True,
            "full_f2_oof_run": FULL_F2_RUN.as_posix(),
            "full_f2_oof_sha256": EXPECTED["full_f2_train_oof_predictions"][1],
            "tail_ranking_basis": "pinned full F2 U0 train OOF within the 04c candidate pool",
        },
    }


def redact(text: str) -> str:
    text = PHONE_RE.sub("[PHONE_REDACTED]", text)
    text = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    text = CONTACT_RE.sub("[CONTACT_REDACTED]", text)
    return re.sub(r"\s+", " ", text).strip()


def text_of(node: Any, limit: int = 400) -> str | None:
    if node is None:
        return None
    value = redact(node.get_text(" ", strip=True))
    if not value:
        return None
    return value[:limit]


def extract_snapshot(path: Path, snapshot_sha256: str) -> dict[str, Any]:
    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    root = soup.select_one("#product-detail-web") or soup

    title_node = root.select_one("h1, .re__pr-title")
    details: dict[str, str] = {}
    for selector in [
        ".re__pr-short-info-item",
        ".re__pr-specs-content-item",
    ]:
        for item in root.select(selector):
            label_node = item.select_one(
                ".title, .re__pr-specs-content-item-title"
            )
            if label_node is None:
                continue
            label = label_node.get_text(" ", strip=True)
            full = item.get_text(" ", strip=True)
            value = full.replace(label, "", 1).strip()
            if label and value:
                details[label] = redact(value)[:180]
    description_node = root.select_one(
        ".re__pr-description .re__detail-content, "
        ".re__pr-description .re__pr-description-detail, "
        ".re__pr-description"
    )
    description_full = (
        redact(description_node.get_text(" ", strip=True))
        if description_node is not None
        else None
    )
    description = description_full[:700] if description_full else None
    description_short = description_full[:380] if description_full else None
    title = text_of(title_node, 240)
    page_text = redact(root.get_text(" ", strip=True))
    return {
        "evidence_status": "snapshot_hash_verified",
        "snapshot_path": path.as_posix(),
        "snapshot_sha256": snapshot_sha256,
        "primary_title": title,
        "primary_specs": details,
        "description_excerpt_redacted": description_short,
        "description_excerpt_full_redacted": description,
        "project_terms_in_primary_page": [],
        "html_length_bytes": len(raw),
        "snapshot_sha256_rechecked": sha256_file(path) == snapshot_sha256,
        "_primary_page_text": page_text,
        "_description_text": description_full,
    }


def relevant_evidence_spans(
    description: str | None, unit_tuple_evidence: str | None
) -> tuple[list[str], bool | None]:
    if not description:
        return [], None if not unit_tuple_evidence else False
    normalized_description = re.sub(r"\s+", " ", description).casefold()
    spans: list[str] = []
    tuple_found: bool | None = None
    if unit_tuple_evidence:
        normalized_tuple = re.sub(r"\s+", " ", unit_tuple_evidence).casefold()
        tuple_found = normalized_tuple[:100] in normalized_description
        if tuple_found:
            start = normalized_description.find(normalized_tuple[:100])
            spans.append(
                redact(description[max(0, start - 90) : start + 240])[:360]
            )
    signal = re.compile(
        r"\d+(?:[.,]\d+)?\s*(?:tỷ|tỉ|triệu|tr)"
        r"(?:\s*/\s*m[²2])?"
        r"|\d+(?:[.,]\d+)?\s*m[²2]"
        r"|\d+\s*(?:PN\+?|WC|VS|phòng\s+ngủ|phòng\s+tắm)"
        r"|giá\s+từ|khoảng\s+giá|đặt\s+cọc|booking|vốn\s+ban\s+đầu"
        r"|trả\s+trước|thanh\s+toán|trả\s+góp|hỗ\s+trợ\s+vay"
        r"|giá\s+(?:bán|niêm\s+yết|tổng|thanh\s+toán|dự\s+kiến)",
        re.I,
    )
    for match in signal.finditer(description):
        start = max(0, match.start() - 100)
        end = min(len(description), match.end() + 140)
        span = redact(description[start:end])[:360]
        if span and span not in spans:
            spans.append(span)
        if len(spans) >= 8:
            break
    return spans, tuple_found


def safe_unit_tuple(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {
        key: val
        for key, val in value.items()
        if key not in {"price_vnd", "asking_price_vnd"}
    }


def product_key(row: dict[str, Any]) -> str:
    semantic = row.get("semantic_review_label")
    if semantic in {"inventory_catalog", "multi_unit", "single_unit"}:
        return semantic
    return row.get("observation_type") or "unknown_product"


def hamilton_allocation(counts: dict[Any, int], quota: int) -> dict[Any, int]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    exact = {key: quota * n / total for key, n in counts.items()}
    allocation = {key: min(counts[key], math.floor(exact[key])) for key in counts}
    remaining = quota - sum(allocation.values())
    ranked = sorted(
        counts,
        key=lambda key: (-(exact[key] - math.floor(exact[key])), str(key)),
    )
    while remaining:
        progressed = False
        for key in ranked:
            if allocation[key] < counts[key]:
                allocation[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return allocation


def tuple_issue_flags(candidate: dict[str, Any], core: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    unit = candidate.get("unit_tuple")
    if isinstance(unit, dict):
        flags.append("unit_tuple_extracted_unit_review")
        if unit.get("area_m2") is not None and candidate.get("area_m2") is not None:
            if abs(float(unit["area_m2"]) - float(candidate["area_m2"])) > 1e-6:
                flags.append("unit_tuple_area_disagreement")
    if candidate.get("bedrooms") is None or candidate.get("bathrooms") is None:
        flags.append("bedroom_or_bathroom_missing")
    area = candidate.get("area_m2")
    if area is not None and (float(area) < 20 or float(area) > 250):
        flags.append("area_extreme_review_trigger")
    for key in ["area_m2", "bedrooms", "bathrooms"]:
        candidate_value = candidate.get(key)
        core_value = core.get(key)
        if candidate_value != core_value:
            flags.append(f"candidate_core_{key}_mismatch")
    return flags


def stratified_draw(
    groups: dict[Any, list[str]],
    quota: int,
    rng: random.Random,
    *,
    excluded_clusters: set[str],
    row_by_id: dict[str, dict[str, Any]],
) -> tuple[list[tuple[str, Any, int]], list[dict[str, Any]]]:
    counts = {key: len(ids) for key, ids in groups.items() if ids}
    allocation = hamilton_allocation(counts, quota)
    shuffled: dict[Any, list[str]] = {}
    for key, ids in groups.items():
        values = sorted(ids)
        rng.shuffle(values)
        shuffled[key] = values

    accepted: list[tuple[str, Any, int]] = []
    overlap_log: list[dict[str, Any]] = []
    for key in sorted(allocation, key=str):
        want = allocation[key]
        if want <= 0:
            continue
        got = 0
        draw_index = 0
        for observation_id in shuffled[key]:
            draw_index += 1
            row = row_by_id[observation_id]
            cluster = row.get("property_cluster_id") or f"missing:{observation_id}"
            if cluster in excluded_clusters:
                overlap_log.append(
                    {
                        "observation_id": observation_id,
                        "property_cluster_id": cluster,
                        "stratum": str(key),
                        "reason": "cluster_already_selected_in_prior_quota",
                        "replacement_draw_index": draw_index,
                    }
                )
                continue
            excluded_clusters.add(cluster)
            accepted.append((observation_id, key, draw_index))
            got += 1
            if got == want:
                break
        if got < want:
            raise RuntimeError(
                f"Could not fill quota for stratum {key}: {got} of {want}"
            )
    if len(accepted) < quota:
        raise RuntimeError(f"Stratified sample yielded {len(accepted)} of {quota}")
    return accepted, overlap_log


def prepare_packet(run_root: Path) -> None:
    if run_root.exists():
        raise FileExistsError(f"Output run already exists: {run_root}")
    pins = verify_pins()

    cohort = load_json(COHORT_DIR / "snapshot_cohort.json")
    train_ids = set(cohort["partitions"]["train"]["b_ids"])
    validation_ids = set(cohort["partitions"]["validation"]["b_ids"])
    test_ids = set(cohort["partitions"]["test"]["b_ids"])
    if len(train_ids) != 4072 or len(validation_ids) != 949 or len(test_ids) != 1242:
        raise RuntimeError("Pinned B split counts do not match the assigned scope")

    core_view = load_json(COHORT_DIR / "modeling_view.json", train_ids=train_ids)
    core_by_id = {
        row["observation_id"]: row
        for row in core_view["records"]
        if row["observation_id"] in train_ids
    }
    dataset = load_json(
        CANDIDATE_DIR / "modeling_dataset.json", train_ids=train_ids
    )
    candidate_by_id = {
        row["observation_id"]: row
        for row in dataset["records"]
        if row["observation_id"] in train_ids
    }
    if set(core_by_id) != train_ids or set(candidate_by_id) != train_ids:
        raise RuntimeError("Train B observation IDs do not join 1:1")

    queue_obj = load_json(QUEUE_DIR / "train_error_review_queue.json")
    queue_records = queue_obj["records"]
    if len(queue_records) != 150:
        raise RuntimeError("04c screening queue must contain exactly 150 rows")
    full_f2_oof = load_json(FULL_F2_OOF)
    if full_f2_oof.get("partition_scope") != ["train"] or full_f2_oof.get(
        "target_included"
    ) is not True:
        raise RuntimeError("Pinned full F2 OOF file is not train-only with targets")
    u0_rows = [
        row for row in full_f2_oof["records"] if row.get("variant") == "U0"
    ]
    full_f2_by_id = {row["observation_id"]: row for row in u0_rows}
    if len(u0_rows) != 4072 or len(full_f2_by_id) != 4072:
        raise RuntimeError("Pinned full F2 U0 OOF is not one row per train observation")
    if set(full_f2_by_id) != train_ids:
        raise RuntimeError("Pinned full F2 U0 OOF IDs do not equal train B IDs")
    for observation_id, row in full_f2_by_id.items():
        if row.get("partition") != "train":
            raise RuntimeError("Full F2 U0 OOF contains a non-train record")
        if row.get("asking_price_vnd") != candidate_by_id[observation_id].get(
            "asking_price_vnd"
        ):
            raise RuntimeError(f"Full F2 OOF target differs for {observation_id}")
    queue_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in queue_records:
        if row.get("partition") != "train OOF":
            raise RuntimeError("Queue contains a non-train row")
        observation_id = row["observation_id"]
        if observation_id not in train_ids:
            raise RuntimeError(f"Queue ID is outside train B: {observation_id}")
        candidate = candidate_by_id[observation_id]
        if candidate.get("asking_price_vnd") != row.get("target_vnd"):
            raise RuntimeError(f"Queue target differs from candidate for {observation_id}")
        queue_by_id[observation_id].append(row)

    cluster_for = {
        observation_id: (
            candidate_by_id[observation_id].get("property_cluster_id")
            or core_by_id[observation_id].get("property_cluster_id")
            or f"missing:{observation_id}"
        )
        for observation_id in train_ids
    }
    for observation_id, row in full_f2_by_id.items():
        if row.get("property_cluster_id") != cluster_for[observation_id]:
            raise RuntimeError(f"Full F2 OOF cluster differs for {observation_id}")

    screening_ranked = []
    for observation_id, rows in queue_by_id.items():
        screening_ranked.append(
            {
                "observation_id": observation_id,
                "property_cluster_id": cluster_for[observation_id],
                "screening_max_ape_pct": max(float(row["ape_pct"]) for row in rows),
                "first_queue_rank": min(queue_records.index(row) + 1 for row in rows),
                "queue_models": sorted({row["model_id"] for row in rows}),
            }
        )
    screening_ranked.sort(
        key=lambda row: (
            -row["screening_max_ape_pct"],
            row["first_queue_rank"],
            row["observation_id"],
        )
    )
    screening_rank_by_id = {
        row["observation_id"]: rank
        for rank, row in enumerate(screening_ranked, start=1)
    }
    ranked_queue = []
    for row in screening_ranked:
        f2_row = full_f2_by_id[row["observation_id"]]
        target_vnd = float(f2_row["asking_price_vnd"])
        prediction_vnd = float(f2_row["prediction_vnd"])
        ranked_queue.append(
            {
                **row,
                "full_f2_ape_pct": abs(prediction_vnd - target_vnd)
                / target_vnd
                * 100,
                "full_f2_prediction_vnd": prediction_vnd,
                "full_f2_target_vnd": target_vnd,
                "full_f2_variant": "U0",
                "full_f2_fold": f2_row["fold"],
                "full_f2_oof_row": f2_row,
            }
        )
    ranked_queue.sort(
        key=lambda row: (
            -row["full_f2_ape_pct"],
            -abs(row["full_f2_prediction_vnd"] - row["full_f2_target_vnd"]),
            row["first_queue_rank"],
            row["observation_id"],
        )
    )
    selected_ids: set[str] = set()
    selected_clusters: set[str] = set()
    tail_selected: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked_queue, start=1):
        if row["property_cluster_id"] in selected_clusters:
            continue
        row = dict(row)
        row["full_f2_queue_rank"] = rank
        row["unique_queue_rank"] = screening_rank_by_id[row["observation_id"]]
        tail_selected.append(row)
        selected_ids.add(row["observation_id"])
        selected_clusters.add(row["property_cluster_id"])
        if len(tail_selected) == 50:
            break
    if len(tail_selected) != 50:
        raise RuntimeError("Queue does not contain 50 unique train clusters")

    remaining_ids = train_ids - selected_ids
    product_strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for observation_id in sorted(remaining_ids):
        row = candidate_by_id[observation_id]
        key = (row.get("city") or "UNKNOWN", product_key(row))
        product_strata[key].append(observation_id)
    rng = random.Random(42)
    controls, control_overlaps = stratified_draw(
        product_strata,
        30,
        rng,
        excluded_clusters=selected_clusters,
        row_by_id=candidate_by_id,
    )
    selected_ids.update(row[0] for row in controls)

    remaining_after_controls = train_ids - selected_ids
    geo_proxy_groups: dict[str, list[str]] = defaultdict(list)
    geo_other_groups: dict[str, list[str]] = defaultdict(list)
    tuple_groups: dict[str, list[str]] = defaultdict(list)
    tuple_flags_by_id: dict[str, list[str]] = {}
    for observation_id in sorted(remaining_after_controls):
        row = candidate_by_id[observation_id]
        status = row.get("coordinate_resolution_status")
        geo_source = row.get("geo_coordinate_source")
        if status == "project_map_proxy" or geo_source == "project_html_map_proxy":
            geo_proxy_groups["project_map_proxy"].append(observation_id)
        elif status != "listing_valid" or row.get("coordinate_quality") != "valid":
            geo_other_groups["geo_missing_or_quarantined"].append(observation_id)
        flags = tuple_issue_flags(row, core_by_id[observation_id])
        tuple_flags_by_id[observation_id] = flags
        if isinstance(row.get("unit_tuple"), dict):
            tuple_groups["unit_tuple_extracted"].append(observation_id)
        if "bedroom_or_bathroom_missing" in flags:
            tuple_groups["bedroom_or_bathroom_missing"].append(observation_id)
        if "area_extreme_review_trigger" in flags:
            tuple_groups["area_extreme_review_trigger"].append(observation_id)
        if any(flag.startswith("candidate_core_") for flag in flags):
            tuple_groups["candidate_core_tuple_disagreement"].append(observation_id)

    geo_selected, geo_overlaps = stratified_draw(
        {
            **dict(geo_proxy_groups),
            **dict(geo_other_groups),
        },
        10,
        rng,
        excluded_clusters=selected_clusters,
        row_by_id=candidate_by_id,
    )
    # Report selection reasons separately from the proportional geographic draw.
    geo_pool_groups = {
        "project_map_proxy": geo_proxy_groups.get("project_map_proxy", []),
        "geo_missing_or_quarantined": geo_other_groups.get(
            "geo_missing_or_quarantined", []
        ),
    }
    geo_category_alloc = hamilton_allocation(
        {key: len(value) for key, value in geo_pool_groups.items()}, 10
    )
    if not geo_selected:
        raise RuntimeError("No geo suspicious cases selected")
    selected_ids.update(row[0] for row in geo_selected)

    tuple_category_plan = [
        ("unit_tuple_extracted", 5),
        ("bedroom_or_bathroom_missing", 3),
        ("area_extreme_review_trigger", 2),
    ]
    tuple_selected: list[tuple[str, str, int]] = []
    tuple_overlaps: list[dict[str, Any]] = []
    tuple_selected_ids: set[str] = set()
    tuple_draw_number = 0
    for category, want in tuple_category_plan:
        pool = sorted(set(tuple_groups.get(category, [])))
        rng.shuffle(pool)
        got = 0
        for observation_id in pool:
            tuple_draw_number += 1
            cluster = cluster_for[observation_id]
            if cluster in selected_clusters or observation_id in tuple_selected_ids:
                tuple_overlaps.append(
                    {
                        "observation_id": observation_id,
                        "property_cluster_id": cluster,
                        "category": category,
                        "reason": "cluster_already_selected_in_prior_quota",
                    }
                )
                continue
            selected_clusters.add(cluster)
            tuple_selected_ids.add(observation_id)
            tuple_selected.append((observation_id, category, tuple_draw_number))
            got += 1
            if got == want:
                break
        if got < want:
            raise RuntimeError(f"Could not fill tuple quota {category}: {got}/{want}")
    if len(tuple_selected) < 10:
        raise RuntimeError("Could not select 10 tuple review cases")
    selected_ids.update(row[0] for row in tuple_selected)

    selections: list[dict[str, Any]] = []
    for rank, row in enumerate(tail_selected, start=1):
        selections.append(
            {
                "observation_id": row["observation_id"],
                "selection_role": "tail_queue_full_f2_oof_reprioritized",
                "selection_reason": (
                    "Top unique observation among the 57-observation 04c screening "
                    "pool by pinned full F2 U0 train OOF APE; pool origin remains "
                    "the supplied 05b queue and this is not a full-train ranking."
                ),
                "selection_origin": "04c_05b_screening_queue_candidate_pool",
                "selection_basis": "pinned_06c_full_f2_U0_train_OOF",
                "selection_rank": rank,
                "selection_score": row["full_f2_ape_pct"],
                "selection_screening_max_ape_pct": row["screening_max_ape_pct"],
                "queue_rank": row["unique_queue_rank"],
                "full_f2_queue_rank": row["full_f2_queue_rank"],
                "queue_model_ids": row["queue_models"],
                "queue_rows": queue_by_id[row["observation_id"]],
                "full_f2_oof_row": row["full_f2_oof_row"],
            }
        )
    for draw_rank, (observation_id, stratum, stratum_draw_rank) in enumerate(
        controls, start=1
    ):
        selections.append(
            {
                "observation_id": observation_id,
                "selection_role": "control_train_random_city_product",
                "selection_reason": (
                    "Seed-42 proportional random control within city x product strata; "
                    "drawn from train B without residual ranking."
                ),
                "selection_origin": "seed42_train_random_city_product",
                "selection_rank": draw_rank,
                "selection_stratum": list(stratum),
                "stratum_draw_rank": stratum_draw_rank,
                "queue_rows": [],
            }
        )
    for draw_rank, (observation_id, stratum, stratum_draw_rank) in enumerate(
        geo_selected, start=1
    ):
        selections.append(
            {
                "observation_id": observation_id,
                "selection_role": "suspect_geo_missing_or_project_proxy",
                "selection_reason": (
                    "Train B row selected for GEO source/status review; GEO issue is a "
                    "trigger only and does not change the source target."
                ),
                "selection_origin": "train_geo_missing_or_project_proxy",
                "selection_rank": draw_rank,
                "selection_stratum": stratum,
                "stratum_draw_rank": stratum_draw_rank,
                "queue_rows": [],
            }
        )
    for draw_rank, (observation_id, category, stratum_draw_rank) in enumerate(
        tuple_selected, start=1
    ):
        selections.append(
            {
                "observation_id": observation_id,
                "selection_role": "suspect_area_bedroom_unit_tuple",
                "selection_reason": (
                    "Train B row selected for source/model tuple comparison; "
                    "suspicion is a review trigger, not evidence of an error."
                ),
                "selection_origin": "train_area_bedroom_unit_tuple_suspicion",
                "selection_rank": draw_rank,
                "selection_stratum": category,
                "stratum_draw_rank": stratum_draw_rank,
                "tuple_issue_flags": tuple_flags_by_id.get(observation_id, []),
                "queue_rows": [],
            }
        )
    if len(selections) != 100:
        raise RuntimeError(f"Selection produced {len(selections)} rows, expected 100")
    if len({row["observation_id"] for row in selections}) != 100:
        raise RuntimeError("Selection has duplicate observation IDs")
    selected_clusters_final = [
        cluster_for[row["observation_id"]] for row in selections
    ]
    if len(set(selected_clusters_final)) != 100:
        raise RuntimeError("Selection has duplicate property clusters")

    packet_cases: list[dict[str, Any]] = []
    for case_number, selection in enumerate(selections, start=1):
        observation_id = selection["observation_id"]
        candidate = candidate_by_id[observation_id]
        core = core_by_id[observation_id]
        provenance = candidate.get("provenance") or {}
        html_path_text = provenance.get("raw_snapshot_path")
        queue_html_paths = sorted(
            {row.get("evidence_html_path") for row in selection["queue_rows"] if row.get("evidence_html_path")}
        )
        if html_path_text is None and queue_html_paths:
            html_path_text = queue_html_paths[0]
        missing_reason = None
        source_evidence: dict[str, Any]
        if html_path_text is None:
            missing_reason = "candidate_and_queue_have_no_snapshot_path"
            source_evidence = {
                "evidence_status": "missing",
                "missing_reason": missing_reason,
                "snapshot_path": None,
                "snapshot_sha256": None,
            }
        else:
            html_path = Path(html_path_text)
            try:
                if not html_path.is_file():
                    missing_reason = "snapshot_path_not_found"
                    source_evidence = {
                        "evidence_status": "missing",
                        "missing_reason": missing_reason,
                        "snapshot_path": html_path.as_posix(),
                        "snapshot_sha256": None,
                    }
                else:
                    snapshot_hash = sha256_file(html_path)
                    source_evidence = extract_snapshot(html_path, snapshot_hash)
            except PermissionError:
                missing_reason = (
                    "snapshot_permission_denied; no ACL change attempted; no mapped "
                    "byte-identical export was specified for this HTML path"
                )
                source_evidence = {
                    "evidence_status": "missing",
                    "missing_reason": missing_reason,
                    "snapshot_path": html_path.as_posix(),
                    "snapshot_sha256": None,
                }
            except OSError as error:
                missing_reason = f"snapshot_read_error:{type(error).__name__}"
                source_evidence = {
                    "evidence_status": "missing",
                    "missing_reason": missing_reason,
                    "snapshot_path": html_path.as_posix(),
                    "snapshot_sha256": None,
                }
        source_text = source_evidence.pop("_primary_page_text", None)
        description_source_text = source_evidence.pop("_description_text", None)
        unit_tuple = safe_unit_tuple(candidate.get("unit_tuple"))
        tuple_evidence = None
        if isinstance(unit_tuple, dict):
            tuple_evidence = redact(str(unit_tuple.get("evidence") or ""))[:420] or None
        evidence_spans, tuple_evidence_in_snapshot = relevant_evidence_spans(
            description_source_text, tuple_evidence
        )

        queue_context = []
        for queue_row in sorted(
            selection["queue_rows"],
            key=lambda row: (-float(row["ape_pct"]), row["model_id"]),
        ):
            queue_context.append(
                {
                    "queue_id": queue_row.get("queue_id"),
                    "model_id": queue_row.get("model_id"),
                    "partition": queue_row.get("partition"),
                    "target_vnd": queue_row.get("target_vnd"),
                    "prediction_vnd": queue_row.get("prediction_vnd"),
                    "ape_pct": queue_row.get("ape_pct"),
                    "queue_source": queue_obj.get("source"),
                    "is_full_f2_oof": False,
                }
            )

        full_f2_row = selection.get("full_f2_oof_row")
        full_f2_context = None
        if full_f2_row is not None:
            full_f2_context = {
                "run_path": FULL_F2_RUN.as_posix(),
                "handoff_path": F2_AFTER_06C_HANDOFF.as_posix(),
                "handoff_sha256": EXPECTED["full_f2_after_06c_handoff"][1],
                "manifest_sha256": EXPECTED["full_f2_manifest"][1],
                "train_oof_sha256": EXPECTED["full_f2_train_oof_predictions"][1],
                "variant": "U0",
                "fold": full_f2_row["fold"],
                "partition": full_f2_row["partition"],
                "observation_id": full_f2_row["observation_id"],
                "property_cluster_id": full_f2_row["property_cluster_id"],
                "target_vnd": full_f2_row["asking_price_vnd"],
                "prediction_vnd": full_f2_row["prediction_vnd"],
                "ape_pct": abs(
                    float(full_f2_row["prediction_vnd"])
                    - float(full_f2_row["asking_price_vnd"])
                )
                / float(full_f2_row["asking_price_vnd"])
                * 100,
                "train_oof_p90_ape_threshold_pct": pins["full_f2_oof"][
                    "train_oof_p90_ape_threshold_pct"
                ],
            }

        packet_cases.append(
            {
                "case_number": case_number,
                "observation_id": observation_id,
                "property_cluster_id": candidate.get("property_cluster_id"),
                "listing_id": candidate.get("source_listing_id"),
                "partition": "train",
                "cohort_arm": "B",
                "selection_role": selection["selection_role"],
                "selection_reason": selection["selection_reason"],
                "selection_rank": selection["selection_rank"],
                "selection_origin": selection.get("selection_origin"),
                "selection_basis": selection.get("selection_basis"),
                "selection_stratum": selection.get("selection_stratum"),
                "selection_score": selection.get("selection_score"),
                "selection_screening_max_ape_pct": selection.get(
                    "selection_screening_max_ape_pct"
                ),
                "queue_rank": selection.get("queue_rank"),
                "full_f2_queue_rank": selection.get("full_f2_queue_rank"),
                "queue_model_ids": selection.get("queue_model_ids", []),
                "tuple_issue_flags": selection.get("tuple_issue_flags", []),
                "model_contract": {
                    "target": "asking_price_vnd",
                    "target_semantics": "asking price from listing; not transaction price",
                    "modeling_view_sha256": EXPECTED["core_modeling_view"][1],
                    "cohort_sha256": EXPECTED["core_cohort"][1],
                    "queue_screening_model": "05b canonical same-contract queue",
                    "queue_is_full_f2_oof": False,
                    "full_f2_oof_status": (
                        "pinned_train_oof_used_for_reprioritization"
                        if full_f2_context
                        else "not_used_for_selection"
                    ),
                    "full_f2_oof_run": FULL_F2_RUN.as_posix(),
                    "full_f2_oof_manifest_sha256": EXPECTED["full_f2_manifest"][1],
                    "full_f2_oof_predictions_sha256": EXPECTED[
                        "full_f2_train_oof_predictions"
                    ][1],
                    "full_f2_oof_variant": "U0",
                    "cluster_id_role": "audit and split only; never an input feature",
                    "target_used_as_feature": False,
                },
                "source": {
                    "path": source_evidence.get("snapshot_path"),
                    "sha256": source_evidence.get("snapshot_sha256"),
                    "evidence_status": source_evidence.get("evidence_status"),
                    "missing_reason": source_evidence.get("missing_reason"),
                    "primary_title_redacted": source_evidence.get("primary_title"),
                    "primary_specs_redacted": source_evidence.get("primary_specs", {}),
                    "description_excerpt_redacted": source_evidence.get(
                        "description_excerpt_redacted"
                    ),
                    "description_excerpt_full_redacted": source_evidence.get(
                        "description_excerpt_full_redacted"
                    ),
                    "description_evidence_spans_redacted": evidence_spans,
                    "candidate_unit_tuple_excerpt_redacted": tuple_evidence,
                    "candidate_unit_tuple_excerpt_found_in_snapshot": tuple_evidence_in_snapshot,
                    "queue_snapshot_paths": queue_html_paths,
                },
                "source_value_vs_modeled_tuple": {
                    "source_snapshot_specs": source_evidence.get("primary_specs", {}),
                    "modeled_candidate": {
                        "asking_price_vnd": candidate.get("asking_price_vnd"),
                        "area_m2": candidate.get("area_m2"),
                        "bedrooms": candidate.get("bedrooms"),
                        "bathrooms": candidate.get("bathrooms"),
                        "observation_type": candidate.get("observation_type"),
                        "listing_floor": candidate.get("listing_floor"),
                        "listing_building_tower": candidate.get(
                            "listing_building_tower"
                        ),
                        "project_id": candidate.get("project_id"),
                        "project_name_raw": candidate.get("project_name_raw"),
                        "project_name_key": candidate.get("project_name_key"),
                        "unit_tuple_without_price": unit_tuple,
                    },
                    "core_modeling_view_tuple": {
                        "asking_price_vnd": core.get("asking_price_vnd"),
                        "area_m2": core.get("area_m2"),
                        "bedrooms": core.get("bedrooms"),
                        "bathrooms": core.get("bathrooms"),
                        "city": core.get("city"),
                        "district": core.get("district"),
                        "observation_type": core.get("observation_type"),
                    },
                },
                "queue_context_train_only": queue_context,
                "full_f2_oof_context_train_only": full_f2_context,
                "review": {
                    "verdict": None,
                    "price_kind": None,
                    "source_value_supported": None,
                    "tuple_consistency": {
                        "area": None,
                        "bedrooms": None,
                        "bathrooms": None,
                        "unit_identity": None,
                        "project": None,
                        "floor": None,
                    },
                    "correction_proposal": None,
                    "confidence": None,
                    "reason": None,
                    "issue_codes": [],
                    "source_supported_large_queue_residual": None,
                    "reviewed": False,
                },
            }
        )

    run_root.mkdir(parents=True, exist_ok=False)
    dump_json(run_root / "selection.json", {
        "schema_version": "luna-09-selection-v1",
        "run_id": run_root.name,
        "target_policy": {
            "train_only_target_used": True,
            "validation_target_used": False,
            "test_target_used": False,
            "test_split_ids_read_only_for_exclusion_check": True,
        },
        "quota_requested": {
            "tail_queue_screening": 50,
            "control_train_random_city_product_seed42": 30,
            "suspect_geo_or_tuple": 20,
            "total_max": 100,
        },
        "quota_actual": {
            "tail_queue_full_f2_oof_reprioritized": len(tail_selected),
            "control_train_random_city_product_seed42": len(controls),
            "suspect_geo_missing_or_project_proxy": len(geo_selected),
            "suspect_area_bedroom_unit_tuple": len(tuple_selected),
            "total": len(selections),
        },
        "geo_category_allocation": geo_category_alloc,
        "tuple_category_allocation": {
            category: want for category, want in tuple_category_plan
        },
        "deduplication": {
            "unique_observation_ids": len({row["observation_id"] for row in selections}),
            "unique_property_clusters": len(set(selected_clusters_final)),
            "control_overlap_replacements": len(control_overlaps),
            "geo_overlap_replacements": len(geo_overlaps),
            "tuple_overlap_replacements": len(tuple_overlaps),
            "control_overlap_replacement_log": control_overlaps,
            "geo_overlap_replacement_log": geo_overlaps,
            "tuple_overlap_replacement_log": tuple_overlaps,
        },
        "queue_unique_counts": {
            "queue_rows": len(queue_records),
            "unique_observation_ids": len(queue_by_id),
            "unique_property_clusters": len(
                {cluster_for[observation_id] for observation_id in queue_by_id}
            ),
            "candidate_pool_origin": "04c queue sourced from 05b same-contract predictions",
            "screening_pool_sha256": EXPECTED["04c_queue"][1],
            "screening_original_rank_rule": (
                "maximum queue APE across supplied 05b models, then first queue "
                "appearance and observation_id; unique cluster"
            ),
            "tail_selection_rank_rule": (
                "U0 full F2 train OOF APE descending among queue candidate IDs; "
                "absolute error descending, original 05b rank, observation_id; "
                "unique property_cluster_id"
            ),
            "full_f2_oof_run": FULL_F2_RUN.as_posix(),
            "full_f2_oof_handoff_sha256": EXPECTED[
                "full_f2_after_06c_handoff"
            ][1],
            "full_f2_oof_manifest_sha256": EXPECTED["full_f2_manifest"][1],
            "full_f2_oof_predictions_sha256": EXPECTED[
                "full_f2_train_oof_predictions"
            ][1],
            "full_f2_oof_variant": "U0",
        },
        "pins": pins,
        "selected_ids": [
            {
                "case_number": row["case_number"],
                "observation_id": row["observation_id"],
                "property_cluster_id": row["property_cluster_id"],
                "selection_role": row["selection_role"],
                "selection_reason": row["selection_reason"],
                "selection_origin": row.get("selection_origin"),
                "selection_basis": row.get("selection_basis"),
                "selection_rank": row["selection_rank"],
                "selection_stratum": row["selection_stratum"],
                "selection_score": row.get("selection_score"),
                "selection_screening_max_ape_pct": row.get(
                    "selection_screening_max_ape_pct"
                ),
            }
            for row in packet_cases
        ],
    })
    dump_json(run_root / "review_decisions.json", {
        "schema_version": "luna-09-review-decisions-v1",
        "instruction": (
            "Fill verdict, price_kind, source_value_supported, tuple_consistency, "
            "correction_proposal, confidence, reason, issue_codes, and "
            "source_supported_large_queue_residual for every case. Do not infer a "
            "correction from a prediction or from an outlier value."
        ),
        "decisions": [
            {
                "case_number": row["case_number"],
                "observation_id": row["observation_id"],
                "verdict": None,
                "price_kind": None,
                "source_value_supported": None,
                "tuple_consistency": {
                    "area": None,
                    "bedrooms": None,
                    "bathrooms": None,
                    "unit_identity": None,
                    "project": None,
                    "floor": None,
                },
                "correction_proposal": None,
                "confidence": None,
                "reason": None,
                "issue_codes": [],
                "source_supported_large_queue_residual": None,
            }
            for row in packet_cases
        ],
    })
    dump_json(run_root / "review_cases.json", {
        "schema_version": "luna-09-review-cases-v1",
        "run_id": run_root.name,
        "cases": packet_cases,
    })
    print(f"Prepared {len(packet_cases)} cases at {run_root}")
    print(
        "Quota actual: "
        f"tail={len(tail_selected)}, controls={len(controls)}, "
        f"geo={len(geo_selected)}, tuple={len(tuple_selected)}"
    )
    print(
        "Unique clusters: "
        f"{len(set(selected_clusters_final))}; "
        f"queue unique observations={len(queue_by_id)}"
    )


def enrich_packet(run_root: Path) -> None:
    """Add bounded redacted source spans to the already selected 1:1 sample."""
    verify_pins()
    packet = load_json(run_root / "review_cases.json")
    cases = packet["cases"]
    for case in cases:
        source = case["source"]
        if source.get("evidence_status") != "snapshot_hash_verified":
            source["description_evidence_spans_redacted"] = []
            continue
        path = Path(source["path"])
        if sha256_file(path) != source["sha256"]:
            raise RuntimeError(f"Snapshot hash changed during review: {path}")
        snapshot = extract_snapshot(path, source["sha256"])
        description = snapshot.pop("_description_text", None)
        snapshot.pop("_primary_page_text", None)
        tuple_evidence = source.get("candidate_unit_tuple_excerpt_redacted")
        spans, tuple_found = relevant_evidence_spans(description, tuple_evidence)
        source["primary_title_redacted"] = snapshot["primary_title"]
        source["primary_specs_redacted"] = snapshot["primary_specs"]
        source["description_excerpt_redacted"] = snapshot[
            "description_excerpt_redacted"
        ]
        source["description_excerpt_full_redacted"] = snapshot[
            "description_excerpt_full_redacted"
        ]
        source["description_evidence_spans_redacted"] = spans
        source["candidate_unit_tuple_excerpt_found_in_snapshot"] = tuple_found
        source["snapshot_sha256_rechecked"] = snapshot[
            "snapshot_sha256_rechecked"
        ]
    dump_json(run_root / "review_cases.json", packet)
    print(f"Enriched {len(cases)} source packets at {run_root}")


def finalize_packet(run_root: Path) -> None:
    if not run_root.is_dir():
        raise FileNotFoundError(run_root)
    pins = verify_pins()
    cases_doc = load_json(run_root / "review_cases.json")
    decisions_doc = load_json(run_root / "review_decisions.json")
    cases = cases_doc["cases"]
    decisions = decisions_doc["decisions"]
    if len(cases) > 100 or len(cases) != 100:
        raise RuntimeError(f"Expected 100 reviewed cases, got {len(cases)}")
    if len(decisions) != len(cases):
        raise RuntimeError("Review decision count does not match case count")
    decision_by_id = {row["observation_id"]: row for row in decisions}
    if len(decision_by_id) != len(decisions):
        raise RuntimeError("Duplicate review decision IDs")
    valid_verdicts = {
        "supported",
        "source_conflict",
        "parser_or_tuple_error",
        "insufficient_evidence",
    }
    tail_roles = {
        "tail_queue_screening",
        "tail_queue_full_f2_oof_reprioritized",
    }
    for case in cases:
        decision = decision_by_id.get(case["observation_id"])
        if decision is None or decision.get("case_number") != case["case_number"]:
            raise RuntimeError(f"Missing/misbound decision for {case['observation_id']}")
        if decision.get("verdict") not in valid_verdicts:
            raise RuntimeError(f"Invalid or missing verdict for {case['observation_id']}")
        if not isinstance(decision.get("source_value_supported"), bool):
            raise RuntimeError(
                f"Missing source-value support decision for {case['observation_id']}"
            )
        if not decision.get("price_kind"):
            raise RuntimeError(f"Missing price kind for {case['observation_id']}")
        if not decision.get("confidence") or not decision.get("reason"):
            raise RuntimeError(f"Missing confidence/reason for {case['observation_id']}")
        if not isinstance(decision.get("tuple_consistency"), dict):
            raise RuntimeError(f"Missing tuple consistency for {case['observation_id']}")
        if case["partition"] != "train" or case["model_contract"]["target_used_as_feature"]:
            raise RuntimeError(f"Invalid train/model contract for {case['observation_id']}")
        if case["source"]["evidence_status"] == "snapshot_hash_verified":
            path = Path(case["source"]["path"])
            if sha256_file(path) != case["source"]["sha256"]:
                raise RuntimeError(f"Snapshot hash changed: {path}")
        elif not case["source"].get("missing_reason"):
            raise RuntimeError(
                f"Missing snapshot evidence reason for {case['observation_id']}"
            )
        if case["selection_role"] in tail_roles:
            if not case["queue_context_train_only"]:
                raise RuntimeError("Tail case lacks train screening model context")
            if any(row.get("partition") != "train OOF" for row in case["queue_context_train_only"]):
                raise RuntimeError("Tail case has non-train queue context")
        if case["selection_role"] == "tail_queue_full_f2_oof_reprioritized":
            context = case.get("full_f2_oof_context_train_only") or {}
            if (
                context.get("partition") != "train"
                or context.get("variant") != "U0"
                or context.get("observation_id") != case["observation_id"]
                or context.get("property_cluster_id") != case["property_cluster_id"]
                or context.get("target_vnd")
                != case["source_value_vs_modeled_tuple"]["modeled_candidate"][
                    "asking_price_vnd"
                ]
                or context.get("train_oof_sha256")
                != EXPECTED["full_f2_train_oof_predictions"][1]
            ):
                raise RuntimeError(
                    f"Full F2 OOF context is missing or mismatched for {case['observation_id']}"
                )
        if decision.get("source_supported_large_queue_residual") is True:
            if case["selection_role"] not in tail_roles:
                raise RuntimeError("Large-residual flag is only valid for tail-queue cases")
            if not decision["source_value_supported"]:
                raise RuntimeError("Large-residual flag requires a source-supported target")
            if case["selection_role"] == "tail_queue_full_f2_oof_reprioritized":
                context = case.get("full_f2_oof_context_train_only") or {}
                threshold = pins["full_f2_oof"]["train_oof_p90_ape_threshold_pct"]
                if float(context.get("ape_pct", 0)) < threshold:
                    raise RuntimeError(
                        "Full F2 large-residual flag is below the pinned train OOF p90"
                    )

    observation_ids = [case["observation_id"] for case in cases]
    cluster_ids = [case["property_cluster_id"] for case in cases]
    if len(set(observation_ids)) != len(cases) or len(set(cluster_ids)) != len(cases):
        raise RuntimeError("Final review cases are not observation/cluster unique")

    reviewed_cases = []
    for case in cases:
        merged = dict(case)
        review = dict(decision_by_id[case["observation_id"]])
        review.pop("case_number", None)
        review["reviewed"] = True
        merged["source"] = dict(case["source"])
        merged["source"].pop("description_excerpt_full_redacted", None)
        if review.get("correction_proposal") is not None:
            review["correction_proposal"] = {
                **review["correction_proposal"],
                "status": "proposed",
                "applied": False,
            }
        merged["review"] = review
        reviewed_cases.append(merged)

    roles = Counter(case["selection_role"] for case in reviewed_cases)
    verdicts = Counter(case["review"]["verdict"] for case in reviewed_cases)
    missing_evidence = [
        case["observation_id"]
        for case in reviewed_cases
        if case["source"]["evidence_status"] != "snapshot_hash_verified"
    ]
    snapshot_hash_mismatches = [
        case["observation_id"]
        for case in reviewed_cases
        if case["source"]["evidence_status"] == "snapshot_hash_verified"
        and not case["source"].get("snapshot_sha256_rechecked")
    ]
    correction_cases = [
        {
            "observation_id": case["observation_id"],
            "property_cluster_id": case["property_cluster_id"],
            "partition": "train",
            "selection_reason": case["selection_reason"],
            "source_path": case["source"]["path"],
            "source_sha256": case["source"]["sha256"],
            "evidence_span": {
                "title": case["source"]["primary_title_redacted"],
                "specs": case["source"]["primary_specs_redacted"],
                "description": case["source"]["description_excerpt_redacted"],
                "description_evidence_spans": case["source"][
                    "description_evidence_spans_redacted"
                ],
            },
            **case["review"]["correction_proposal"],
            "status": "proposed",
            "applied": False,
        }
        for case in reviewed_cases
        if case["review"].get("correction_proposal") is not None
    ]
    supported_tail = [
        case["observation_id"]
        for case in reviewed_cases
        if case["selection_role"] in tail_roles
        and case["review"].get("source_value_supported") is True
        and case["review"].get("source_supported_large_queue_residual") is True
    ]
    supported_f2_tail = [
        case["observation_id"]
        for case in reviewed_cases
        if case["selection_role"] == "tail_queue_full_f2_oof_reprioritized"
        and case["review"].get("source_value_supported") is True
        and case["review"].get("source_supported_large_queue_residual") is True
    ]
    supported_screening_tail = [
        case["observation_id"]
        for case in reviewed_cases
        if case["selection_role"] == "tail_queue_screening"
        and case["review"].get("source_value_supported") is True
        and case["review"].get("source_supported_large_queue_residual") is True
    ]
    error_cases = [
        case["observation_id"]
        for case in reviewed_cases
        if case["review"]["verdict"] == "parser_or_tuple_error"
    ]
    source_conflict_cases = [
        case["observation_id"]
        for case in reviewed_cases
        if case["review"]["verdict"] == "source_conflict"
    ]
    issue_groups: dict[str, list[str]] = defaultdict(list)
    for case in reviewed_cases:
        for issue_code in case["review"].get("issue_codes", []):
            issue_groups[issue_code].append(case["observation_id"])

    audit_overlay = {
        "schema_version": "luna-train-source-audit-overlay-v1",
        "overlay_version": "09_train_source_error_audit_v1",
        "target": "asking_price_vnd",
        "target_semantics": "asking price, not transaction price",
        "join_key": "observation_id",
        "cardinality": "one_to_one",
        "partition_scope": "train_only",
        "records": [
            {
                "observation_id": case["observation_id"],
                "property_cluster_id": case["property_cluster_id"],
                "partition": "train",
                "selection_reason": case["selection_reason"],
                "model_contract": case["model_contract"],
                "source_path": case["source"]["path"],
                "source_sha256": case["source"]["sha256"],
                "evidence_status": case["source"]["evidence_status"],
                "missing_reason": case["source"]["missing_reason"],
                "source_evidence_span": {
                    "title": case["source"]["primary_title_redacted"],
                    "specs": case["source"]["primary_specs_redacted"],
                    "description": case["source"]["description_excerpt_redacted"],
                    "description_evidence_spans": case["source"][
                        "description_evidence_spans_redacted"
                    ],
                    "candidate_unit_tuple_excerpt": case["source"][
                        "candidate_unit_tuple_excerpt_redacted"
                    ],
                },
                "source_value_vs_modeled_tuple": case[
                    "source_value_vs_modeled_tuple"
                ],
                "verdict": case["review"]["verdict"],
                "price_kind": case["review"]["price_kind"],
                "source_value_supported": case["review"]["source_value_supported"],
                "correction_proposal": case["review"]["correction_proposal"],
                "confidence": case["review"]["confidence"],
                "reason": case["review"]["reason"],
                "issue_codes": case["review"]["issue_codes"],
                "screening_residual_status": (
                    (
                        "source_supported_full_f2_oof_tail_residual"
                        if case["selection_role"]
                        == "tail_queue_full_f2_oof_reprioritized"
                        else "source_supported_large_queue_residual_screening_only"
                    )
                    if case["review"].get("source_supported_large_queue_residual")
                    else "not_established"
                ),
                "full_f2_oof_context_train_only": case.get(
                    "full_f2_oof_context_train_only"
                ),
                "corrected_target_applied": False,
            }
            for case in reviewed_cases
        ],
    }
    source_issue_registry = {
        "schema_version": "luna-source-issue-registry-v1",
        "status": "proposed_for_04d_06c_review",
        "known_issue_history_modified": False,
        "gate03c_history_modified": False,
        "issues": [
            {
                "issue_code": issue_code,
                "status": "proposed",
                "observation_ids": sorted(set(ids)),
                "count": len(set(ids)),
                "verdicts": dict(
                    Counter(
                        case["review"]["verdict"]
                        for case in reviewed_cases
                        if issue_code in case["review"].get("issue_codes", [])
                    )
                ),
            }
            for issue_code, ids in sorted(issue_groups.items())
        ],
    }
    coverage = {
        "schema_version": "luna-09-coverage-v1",
        "target_policy": {
            "target": "asking_price_vnd",
            "train_only": True,
            "validation_target_used": False,
            "test_target_used": False,
            "test_ids_used_only_for_partition_exclusion_check": True,
        },
        "sample": {
            "reviewed_observation_count": len(reviewed_cases),
            "unique_property_clusters": len(set(cluster_ids)),
            "selection_role_counts": dict(roles),
            "verdict_counts": dict(verdicts),
            "snapshot_hash_verified_count": len(reviewed_cases) - len(missing_evidence),
            "snapshot_missing_count": len(missing_evidence),
            "snapshot_missing_ids": missing_evidence,
            "snapshot_hash_mismatch_count": len(snapshot_hash_mismatches),
        },
        "queue_screening": {
            "queue_run": QUEUE_DIR.as_posix(),
            "queue_hash": EXPECTED["04c_queue"][1],
            "queue_rows": 150,
            "queue_unique_observations": 57,
            "queue_unique_clusters": 56,
            "screening_model_source": "05b canonical same-contract predictions",
            "is_full_f2_oof": False,
            "selected_tail_count": sum(roles.get(role, 0) for role in tail_roles),
            "candidate_pool_origin": "04c 05b queue; 57 unique observation IDs",
            "tail_selection_basis": {
                "full_f2_oof_used": roles.get(
                    "tail_queue_full_f2_oof_reprioritized", 0
                )
                > 0,
                "run": FULL_F2_RUN.as_posix()
                if roles.get("tail_queue_full_f2_oof_reprioritized", 0)
                else None,
                "handoff_sha256": EXPECTED["full_f2_after_06c_handoff"][1]
                if roles.get("tail_queue_full_f2_oof_reprioritized", 0)
                else None,
                "manifest_sha256": EXPECTED["full_f2_manifest"][1]
                if roles.get("tail_queue_full_f2_oof_reprioritized", 0)
                else None,
                "train_oof_sha256": EXPECTED["full_f2_train_oof_predictions"][1]
                if roles.get("tail_queue_full_f2_oof_reprioritized", 0)
                else None,
                "variant": "U0"
                if roles.get("tail_queue_full_f2_oof_reprioritized", 0)
                else None,
                "large_residual_threshold_oof_p90_pct": pins["full_f2_oof"][
                    "train_oof_p90_ape_threshold_pct"
                ]
                if roles.get("tail_queue_full_f2_oof_reprioritized", 0)
                else None,
                "rank_rule": "U0 train OOF APE descending among the 57 pinned 04c queue IDs, one per property cluster",
            },
        },
        "quota_overlap_and_replacement": load_json(run_root / "selection.json")[
            "deduplication"
        ],
        "source_errors_with_evidence": {
            "parser_or_tuple_error_count": len(error_cases),
            "observation_ids": error_cases,
            "correction_proposal_count": len(correction_cases),
        },
        "source_supported_large_queue_residual_screening_only": {
            "count": len(supported_screening_tail),
            "observation_ids": supported_screening_tail,
            "not_a_full_f2_error_count": True,
        },
        "source_supported_full_f2_oof_tail_residual": {
            "count": len(supported_f2_tail),
            "observation_ids": supported_f2_tail,
            "selection_pool_is_queue_constrained": True,
            "variant": "U0",
            "run": FULL_F2_RUN.as_posix() if supported_f2_tail else None,
            "train_oof_sha256": EXPECTED["full_f2_train_oof_predictions"][1]
            if supported_f2_tail
            else None,
        },
        "source_conflict_count": len(source_conflict_cases),
        "source_conflict_ids": source_conflict_cases,
        "population_error_rate_inference_allowed": False,
    }
    tuple_checks = []
    for case in reviewed_cases:
        current = case["source_value_vs_modeled_tuple"]
        candidate = current["modeled_candidate"]
        core = current["core_modeling_view_tuple"]
        tuple_checks.append(
            {
                "observation_id": case["observation_id"],
                "candidate_core_area_equal": candidate.get("area_m2") == core.get("area_m2"),
                "candidate_core_bedrooms_equal": candidate.get("bedrooms") == core.get("bedrooms"),
                "candidate_core_bathrooms_equal": candidate.get("bathrooms") == core.get("bathrooms"),
                "candidate_core_target_equal": candidate.get("asking_price_vnd") == core.get("asking_price_vnd"),
            }
        )
    tuple_mismatch_ids = sorted(
        row["observation_id"]
        for row in tuple_checks
        if not all(
            row[key]
            for key in [
                "candidate_core_area_equal",
                "candidate_core_bedrooms_equal",
                "candidate_core_bathrooms_equal",
                "candidate_core_target_equal",
            ]
        )
    )
    checks = {
        "schema_version": "luna-09-checks-v1",
        "status": "passed" if not missing_evidence and not tuple_mismatch_ids else "review_required",
        "input_hash_pins": pins["pinned_files"],
        "full_f2_oof_pin_checks": pins["full_f2_oof"],
        "handoff_path_hash_checks": pins["consumer_handoff_files"],
        "f2_baseline_hash_checks": pins["f2_baseline_files"],
        "p0_export_map": {
            "path": pins["p0_input_export_map"]["path"],
            "sha256": pins["p0_input_export_map"]["sha256"],
            "verified_export_count": pins["p0_input_export_map"]["verified_export_count"],
            "all_exports_match": True,
        },
        "sample_counts": {
            "total": len(reviewed_cases),
            "tail": sum(roles.get(role, 0) for role in tail_roles),
            "controls": roles.get("control_train_random_city_product", 0),
            "geo_suspects": roles.get("suspect_geo_missing_or_project_proxy", 0),
            "tuple_suspects": roles.get("suspect_area_bedroom_unit_tuple", 0),
            "unique_observation_ids": len(set(observation_ids)),
            "unique_property_clusters": len(set(cluster_ids)),
        },
        "split_train_only": all(case["partition"] == "train" for case in reviewed_cases),
        "no_validation_or_test_target_used": True,
        "snapshot_hash_mismatches": snapshot_hash_mismatches,
        "snapshot_missing_ids": missing_evidence,
        "tuple_consistency": {
            "compared_fields": [
                "area_m2",
                "bedrooms",
                "bathrooms",
                "asking_price_vnd",
            ],
            "candidate_core_mismatch_ids": tuple_mismatch_ids,
            "row_checks": tuple_checks,
        },
        "overlay_one_to_one": len(audit_overlay["records"]) == len(set(observation_ids)),
        "corrected_target_applied_count": 0,
        "known_issues_and_gate03c_unchanged": True,
        "research_notes_treated_as_hypothesis_source_only": True,
        "limitation": (
            "Full F2 residuals use pinned 06c U0 train OOF, but the selected tail is "
            "limited to IDs in the 57-observation 04c screening pool. Source-supported "
            "tail counts do not estimate a population error rate."
        ),
    }

    # Retain a fully annotated JSON and a concise, redacted CSV for 04d/06c.
    dump_json(
        run_root / "review_cases.json",
        {
            "schema_version": "luna-09-review-cases-v1",
            "run_id": run_root.name,
            "cases": reviewed_cases,
        },
    )
    dump_json(run_root / "audit_overlay.json", audit_overlay)
    dump_json(run_root / "source_issue_registry.json", source_issue_registry)
    dump_json(run_root / "proposed_corrections.json", {
        "schema_version": "luna-09-proposed-corrections-v1",
        "status": "proposed_not_applied",
        "count": len(correction_cases),
        "records": correction_cases,
    })
    dump_json(run_root / "coverage.json", coverage)

    csv_columns = [
        "case_number",
        "observation_id",
        "property_cluster_id",
        "partition",
        "selection_role",
        "selection_reason",
        "source_path",
        "source_sha256",
        "evidence_status",
        "source_title_redacted",
        "source_specs_redacted_json",
        "source_description_excerpt_redacted",
        "source_evidence_spans_redacted_json",
        "candidate_unit_tuple_excerpt_redacted",
        "asking_price_vnd",
        "area_m2",
        "bedrooms",
        "bathrooms",
        "listing_floor",
        "listing_building_tower",
        "project_id",
        "project_name_raw",
        "queue_model_ids_json",
        "queue_context_json",
        "verdict",
        "price_kind",
        "source_value_supported",
        "tuple_consistency_json",
        "confidence",
        "reason",
        "issue_codes_json",
        "correction_proposal_json",
    ]
    with (run_root / "review_cases.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_columns)
        writer.writeheader()
        for case in reviewed_cases:
            candidate = case["source_value_vs_modeled_tuple"]["modeled_candidate"]
            review = case["review"]
            writer.writerow(
                {
                    "case_number": case["case_number"],
                    "observation_id": case["observation_id"],
                    "property_cluster_id": case["property_cluster_id"],
                    "partition": case["partition"],
                    "selection_role": case["selection_role"],
                    "selection_reason": case["selection_reason"],
                    "source_path": case["source"]["path"],
                    "source_sha256": case["source"]["sha256"],
                    "evidence_status": case["source"]["evidence_status"],
                    "source_title_redacted": case["source"]["primary_title_redacted"],
                    "source_specs_redacted_json": json.dumps(
                        case["source"]["primary_specs_redacted"],
                        ensure_ascii=False,
                    ),
                    "source_description_excerpt_redacted": case["source"][
                        "description_excerpt_redacted"
                    ],
                    "source_evidence_spans_redacted_json": json.dumps(
                        case["source"]["description_evidence_spans_redacted"],
                        ensure_ascii=False,
                    ),
                    "candidate_unit_tuple_excerpt_redacted": case["source"][
                        "candidate_unit_tuple_excerpt_redacted"
                    ],
                    "asking_price_vnd": candidate["asking_price_vnd"],
                    "area_m2": candidate["area_m2"],
                    "bedrooms": candidate["bedrooms"],
                    "bathrooms": candidate["bathrooms"],
                    "listing_floor": candidate["listing_floor"],
                    "listing_building_tower": candidate[
                        "listing_building_tower"
                    ],
                    "project_id": candidate["project_id"],
                    "project_name_raw": candidate["project_name_raw"],
                    "queue_model_ids_json": json.dumps(
                        case["queue_model_ids"], ensure_ascii=False
                    ),
                    "queue_context_json": json.dumps(
                        case["queue_context_train_only"], ensure_ascii=False
                    ),
                    "verdict": review["verdict"],
                    "price_kind": review["price_kind"],
                    "source_value_supported": review["source_value_supported"],
                    "tuple_consistency_json": json.dumps(
                        review["tuple_consistency"], ensure_ascii=False
                    ),
                    "confidence": review["confidence"],
                    "reason": review["reason"],
                    "issue_codes_json": json.dumps(
                        review["issue_codes"], ensure_ascii=False
                    ),
                    "correction_proposal_json": json.dumps(
                        review["correction_proposal"], ensure_ascii=False
                    ),
                }
            )

    changes = [
        "Added task-owned source audit selection, evidence packet and train-only overlay.",
        "Rescored the 04c 05b screening pool using pinned full F2 U0 train OOF, then reviewed 50 queue-tail cases, 30 random seed-42 city/product controls, and 20 geo/tuple suspects.",
        "No raw, frozen, candidate, core, cohort, known-issue, gate03c, or baseline artifact was changed.",
        "No target correction was applied; explicit corrections remain proposed for 06c/07 review.",
    ]
    (run_root / "changes.txt").write_text("\n".join(changes) + "\n", encoding="utf-8")
    (run_root / "limitations.txt").write_text(
        "\n".join(
            [
                "The candidate pool is 04c 20261008T233000Z, sourced from 05b same-contract predictions. The 50 tail cases are reprioritized by pinned 06c U0 full F2 train OOF, among only 57 unique queue observations; they are not the worst cases across all 4,072 train observations.",
                f"Pinned full F2 run: {FULL_F2_RUN.as_posix()}; after-06c handoff SHA-256 {EXPECTED['full_f2_after_06c_handoff'][1]}, manifest SHA-256 {EXPECTED['full_f2_manifest'][1]}, train OOF SHA-256 {EXPECTED['full_f2_train_oof_predictions'][1]}.",
                "Residual-selected cases have selection bias. Sample counts are not population error rates.",
                "A source-supported target with a large U0 full F2 OOF residual is a train out-of-fold model miss on that case only; it does not establish a population error rate or imply the source target should be changed.",
                "Asking price is not a transaction price. Source conflict, range, starting price, deposit, advance payment, loan, rent, and price-per-square-meter contexts require explicit interpretation.",
                "Proposed corrections are not approved, not applied to raw/frozen/core data, and do not change baseline reproduction.",
                "Research notes are a source of hypotheses and do not guarantee gains in Vietnam.",
                f"Adapted view path {pins['adapted_view_context_only']['path']} status: {pins['adapted_view_context_only']['status']}; it was not consumed.",
                "Consumer handoff records a stale __pycache__ mismatch for the older 04c run; this audit uses the separately pinned 233000Z manifest and queue, whose hashes were verified.",
                "Protected quality files were not read. The pinned input export map and all 16 exported copies were hash-verified; no permission or ACL was changed.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dump_json(run_root / "checks.json", checks)

    summary = {
        "schema_version": "luna-09-summary-v1",
        "task_id": TASK_ID,
        "run_id": run_root.name,
        "status": checks["status"],
        "sample_count": len(reviewed_cases),
        "unique_observation_count": len(set(observation_ids)),
        "unique_cluster_count": len(set(cluster_ids)),
        "quota_actual": dict(roles),
        "verdict_counts": dict(verdicts),
        "snapshot_hash_verified_count": len(reviewed_cases) - len(missing_evidence),
        "snapshot_missing_count": len(missing_evidence),
        "source_errors_sufficient_evidence": len(error_cases),
        "source_supported_large_queue_residual_screening_only": len(
            supported_screening_tail
        ),
        "source_conflict_count": len(source_conflict_cases),
        "proposed_correction_count": len(correction_cases),
        "candidate_dataset_sha256": EXPECTED["candidate_dataset"][1],
        "core_modeling_view_sha256": EXPECTED["core_modeling_view"][1],
        "cohort_sha256": EXPECTED["core_cohort"][1],
        "queue_sha256": EXPECTED["04c_queue"][1],
        "full_f2_oof_available": True,
        "full_f2_oof_run": FULL_F2_RUN.as_posix(),
        "full_f2_oof_handoff_sha256": EXPECTED[
            "full_f2_after_06c_handoff"
        ][1],
        "full_f2_oof_manifest_sha256": EXPECTED["full_f2_manifest"][1],
        "full_f2_oof_predictions_sha256": EXPECTED[
            "full_f2_train_oof_predictions"
        ][1],
        "full_f2_oof_variant": "U0",
        "source_supported_full_f2_oof_tail_residual_count": len(supported_f2_tail),
        "source_supported_05b_screening_tail_residual_count": len(
            supported_screening_tail
        ),
        "test_target_used": False,
        "official_model_changed": False,
    }
    dump_json(run_root / "summary.json", summary)

    output_files = sorted(
        path
        for path in run_root.iterdir()
        if path.is_file() and path.name != "manifest.json"
    )
    manifest = {
        "schema_version": "luna-09-train-source-error-audit-manifest-v1",
        "task_id": TASK_ID,
        "run_id": run_root.name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": checks["status"],
        "code": {
            "path": Path(__file__).as_posix(),
            "sha256": sha256_file(Path(__file__)),
        },
        "inputs": pins,
        "output_sha256": {
            path.name: sha256_file(path) for path in output_files
        },
        "output_count": len(output_files),
        "target_policy": {
            "target": "asking_price_vnd",
            "train_only": True,
            "validation_target_used": False,
            "test_target_used": False,
            "target_imputed": False,
            "target_correction_applied": False,
        },
        "official_model_changed": False,
    }
    dump_json(run_root / "manifest.json", manifest)
    # Verify final manifest hashes against the exact files written in this run.
    failures = {
        name: expected
        for name, expected in manifest["output_sha256"].items()
        if sha256_file(run_root / name) != expected
    }
    if failures:
        raise RuntimeError(f"Output hash recheck failed: {failures}")
    print(f"Finalized {len(reviewed_cases)} cases at {run_root}")
    print(f"Verdicts: {dict(verdicts)}")
    print(
        f"Source errors with evidence={len(error_cases)}; "
        f"source-supported full F2 U0 residuals >= train OOF p90="
        f"{len(supported_f2_tail)}; 05b screening-only residuals="
        f"{len(supported_screening_tail)}"
    )
    print(f"Manifest SHA-256: {sha256_file(run_root / 'manifest.json')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "enrich", "finalize"])
    parser.add_argument("--run-id", default=RUN_ID)
    args = parser.parse_args()
    run_root = OUT_ROOT / args.run_id
    if args.mode == "prepare":
        prepare_packet(run_root)
    elif args.mode == "enrich":
        enrich_packet(run_root)
    else:
        finalize_packet(run_root)


if __name__ == "__main__":
    main()
