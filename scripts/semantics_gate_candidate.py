"""Create a review-only, field-level gate for the repaired semantics overlay.

This is an independent evidence review layer.  It does not re-label the raw
candidate, train a model, read target values, or approve production features.
The gate keeps a 1:1 observation overlay and records whether each semantic
field is allowlisted for candidate review or remains on hold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Evidence strings and fixed hashes are intentionally long and readable.
# ruff: noqa: E501

ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ("train", "validation", "test")
SEMANTIC_FIELDS = (
    "lake_view",
    "river_view",
    "park_view",
    "blocked_view",
    "parking_slot_count",
    "parking_ownership_claim",
    "corner_unit",
    "area_net",
    "area_gross",
    "area_basis",
    "bedroom_plus_space",
    "floor_claim",
)
EXPECTED = {
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "core_modeling_view": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    "snapshot_cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "base_overlay": "2288abb19b79ec7410fd38e2b176ac4086d10e9533e4714bc12e0e99120bd3f4",
    "base_manifest": "404c995e9f22937264f46b065958f44d5dc866a090cc1faa5d44812863529ec7",
}

UNIT_RE = re.compile(
    r"(?i)(?<!\w)(?:căn(?:\s+hộ)?|can(?:\s+ho)?|ban\s+công|ban\s+cong|"
    r"cửa\s+sổ|cua\s+so|logia|phòng\s+khách|phong\s+khach|"
    r"phòng\s+ngủ|phong\s+ngu|mặt\s+thoáng|mat\s+thoang)(?!\w)"
)
RELATION_RE = re.compile(
    r"(?i)(?<!\w)(?:view|nhìn|nhin|hướng|huong|ngắm|ngam|trông|"
    r"đón|don|ban\s+công|ban\s+cong|cửa\s+sổ|cua\s+so|logia)(?!\w)"
)
NEGATION_RE = re.compile(r"(?i)(?<!\w)(?:không|khong|ko|chưa|chua|chẳng|chang)(?!\w)")
CLAUSE_RE = re.compile(r"(?<=[.!?;\n])\s+|[•|]+")
EXCLUSION_RE = re.compile(
    r"(?i)(?:địa\s+chỉ|dia\s+chi|tọa\s+lạc|toa\s+lac|phường|phuong|"
    r"quận|quan|đường|duong|thành\s+phố|thanh\s+pho|tỉnh|tinh|"
    r"sổ\s+(?:đỏ|đo|hồng|hong)|pháp\s+lý|phap\s+ly|sở\s+hữu|so\s+huu|"
    r"tiện\s+ích|tien\s+ich|hồ\s+bơi|ho\s+boi|bể\s+bơi|be\s+boi|"
    r"cảnh\s+quan|canh\s+quan|khuôn\s+viên|khuon\s+vien|"
    r"gần\s+|gan\s+|tới\s+|toi\s+|footer|hotline|website)"
)
OBJECTS = {
    "lake_view": (r"(?<!\w)hồ(?!\w)", r"(?<!\w)ho(?!\w)"),
    "river_view": (r"(?<!\w)sông(?!\w)", r"(?<!\w)song(?!\w)"),
    "park_view": (
        r"(?<!\w)công\s+viên(?!\w)",
        r"(?<!\w)cong\s+vien(?!\w)",
        r"(?<!\w)park(?!\w)",
    ),
}
AREA_RE = re.compile(r"(?i)\d+(?:[.,]\d+)?\s*m\s*(?:2|²)")
AREA_LABEL_RE = re.compile(
    r"(?i)(?:thông\s+thủy|thong\s+thuy|tim\s+tường|tim\s+tuong|net|gross|carpet)"
)
PARKING_RE = re.compile(r"(?i)(?:chỗ\s+đỗ|cho\s+do|đậu\s+xe|dau\s+xe|parking|slot)")
PLUS_RE = re.compile(r"(?i)(?<!\w)\d{1,2}\s*(?:pn|phòng\s+ngủ|phong\s+ngu)\s*\+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def norm_path(path: Path | str) -> str:
    return Path(path).as_posix()


def redact(text: str) -> str:
    text = re.sub(r"(?i)(?:https?://|www\.)\S+", "[URL_REDACTED]", text)
    text = re.sub(r"(?i)(?:\+?84|0)(?:[ .-]?\d){8,12}", "[CONTACT_REDACTED]", text)
    text = re.sub(
        r"(?i)(?:\d[\d.,]*\s*(?:tỷ|ty|triệu|trieu|tr|vnd|đ|dong|usd)|"
        r"(?:giá|gia|vay|vốn|von|đặt cọc|dat coc|thuê|thue|rent|yield)[^.;,]{0,90}(?:\d[\d.,]*|%)?)",
        "[MONETARY_TOKEN_REDACTED]",
        text,
    )
    return " ".join(text.split())[:420]


def fold(text: str) -> str:
    import unicodedata

    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", plain.replace("đ", "d")).strip()


def clauses(text: str) -> list[str]:
    return [part.strip() for part in CLAUSE_RE.split(text) if part.strip()]


def title_description(raw: dict[str, Any]) -> str:
    return "\n".join(
        str(raw.get(key) or "").strip()
        for key in ("title", "description")
        if str(raw.get(key) or "").strip()
    )


def relation_object(clause: str, field: str) -> bool:
    if field not in OBJECTS or EXCLUSION_RE.search(clause):
        return False
    for relation in RELATION_RE.finditer(clause):
        for pattern in OBJECTS[field]:
            for obj in re.finditer(pattern, clause, re.IGNORECASE):
                # Require the explicit relation to precede the object.  This
                # rejects project names such as "Sky Park view".
                if (
                    relation.start() <= obj.start()
                    and obj.start() - relation.end() <= 72
                ):
                    return True
    return False


def explicit_negative(clause: str, field: str) -> bool:
    for relation in RELATION_RE.finditer(clause):
        for pattern in OBJECTS.get(field, ()):
            for obj in re.finditer(pattern, clause, re.IGNORECASE):
                if (
                    relation.start() <= obj.start()
                    and obj.start() - relation.end() <= 72
                ):
                    return bool(
                        NEGATION_RE.search(
                            clause[max(0, relation.start() - 35) : relation.start()]
                        )
                    )
    return False


def source_support(
    field: str, text: str, base_status: str
) -> tuple[bool, bool, list[str], str]:
    """Return (positive support, explicit negative support, clauses, reason)."""
    matched: list[str] = []
    for clause in clauses(text):
        supported = False
        negative = False
        if field in OBJECTS:
            supported = bool(UNIT_RE.search(clause)) and relation_object(clause, field)
            negative = supported and explicit_negative(clause, field)
        elif field == "blocked_view":
            supported = bool(UNIT_RE.search(clause)) and bool(
                re.search(
                    r"(?i)(bị\s+chắn|bi\s+chan|che\s+chắn|che\s+chan|view\s+thoáng|view\s+thoang)",
                    clause,
                )
            )
            negative = supported and bool(
                re.search(
                    r"(?i)(không\s+bị\s+chắn|khong\s+bi\s+chan|view\s+thoáng|view\s+thoang)",
                    clause,
                )
            )
        elif field in {"area_net", "area_gross", "area_basis"}:
            supported = bool(
                UNIT_RE.search(clause)
                and AREA_RE.search(clause)
                and AREA_LABEL_RE.search(clause)
            )
            negative = False
        elif field == "bedroom_plus_space":
            supported = bool(UNIT_RE.search(clause) and PLUS_RE.search(clause))
            negative = False
        elif field == "parking_slot_count":
            supported = bool(
                UNIT_RE.search(clause)
                and PARKING_RE.search(clause)
                and re.search(r"(?<!\w)\d{1,2}(?!\w)", clause)
            )
            negative = supported and bool(
                re.search(
                    r"(?i)(không|khong|ko)\s+(?:có|co)?\s*(?:chỗ|cho)?\s*(?:đỗ|do|đậu|dau|parking)",
                    clause,
                )
            )
        elif field == "parking_ownership_claim":
            supported = bool(
                UNIT_RE.search(clause)
                and PARKING_RE.search(clause)
                and re.search(
                    r"(?i)(sở\s+hữu|so\s+huu|bao\s+gồm|bao\s+gom|thuê|thue|lâu\s+dài)",
                    clause,
                )
            )
            negative = supported and bool(
                re.search(r"(?i)(thuê|thue|không\s+bao|khong\s+bao)", clause)
            )
        elif field == "corner_unit":
            supported = bool(
                UNIT_RE.search(clause)
                and re.search(r"(?i)(căn\s+góc|can\s+goc|corner\s+unit)", clause)
            )
            negative = supported and bool(
                re.search(r"(?i)(không\s+phải|khong\s+phai)", clause)
            )
        elif field == "floor_claim":
            supported = bool(
                re.search(
                    r"(?i)(?:^\d{1,2}$|tầng|tang|floor|cao|thấp|thap|trung)",
                    clause,
                )
            ) and not bool(
                re.search(
                    r"(?i)(tiện\s+ích|tien\s+ich|thương\s+mại|thuong\s+mai|quy\s+mô\s+dự\s+án|quy\s+mo\s+du\s+an)",
                    clause,
                )
            )
            negative = False
        if supported or negative:
            matched.append(clause)
    if base_status == "present":
        return bool(matched), False, matched[:3], "source_positive_support"
    if base_status == "explicit_absent":
        return (
            False,
            any(explicit_negative(c, field) for c in matched),
            matched[:3],
            "source_negative_support",
        )
    return (
        bool(matched),
        any(explicit_negative(c, field) for c in matched),
        matched[:3],
        "source_candidate_or_abstain",
    )


def evidence_support(
    field: str, evidence_span: str, base_status: str
) -> tuple[bool, bool]:
    positive, negative, _clauses, _reason = source_support(
        field, evidence_span, base_status
    )
    return positive, negative


def wilson(success: int, total: int) -> dict[str, float | None]:
    if total == 0:
        return {"estimate": None, "lower_95": None, "upper_95": None}
    p = success / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) * z / denominator
    return {
        "estimate": p,
        "lower_95": max(0.0, center - margin),
        "upper_95": min(1.0, center + margin),
    }


def partitions_from_cohort(payload: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for partition in PARTITIONS:
        block = payload.get("partitions", {}).get(partition, {})
        for observation_id in block.get("b_ids", []):
            oid = str(observation_id)
            if oid in result:
                raise ValueError(f"cohort overlap: {oid}")
            result[oid] = partition
    if len(result) != int(payload.get("eligible_rows", -1)):
        raise ValueError("cohort eligible_rows mismatch")
    return result


def verify_review_runs(review_path: Path) -> dict[str, Any]:
    review = read_json(review_path)
    result: dict[str, Any] = {}
    for name, relative in review["runs"].items():
        directory = ROOT / relative
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path)
        failures: list[dict[str, str]] = []
        outputs = manifest.get("outputs", {})
        pairs = (
            outputs.items()
            if isinstance(outputs, dict)
            else ((x["path"], x["sha256"]) for x in outputs)
        )
        for key, expected in pairs:
            normalized = str(key).replace("\\", "/")
            path = (
                ROOT / normalized
                if normalized.startswith("reports/")
                else directory / normalized
            )
            if not path.exists():
                failures.append({"file": normalized, "error": "missing"})
            elif sha256_file(path) != expected:
                failures.append({"file": normalized, "error": "sha256_mismatch"})
        result[name] = {
            "path": relative,
            "manifest_sha256": sha256_file(manifest_path),
            "outputs_n": len(manifest.get("outputs", {})),
            "hash_failures": failures,
        }
    return result


def classify_example(
    *,
    field: str,
    item: dict[str, Any],
    source_positive: bool,
    source_negative: bool,
    evidence_positive: bool,
    evidence_negative: bool,
    base_rule_pass: bool | None,
) -> tuple[str, str]:
    status = item["status"]
    if status == "unknown":
        if source_positive or source_negative:
            return (
                "extraction_abstain_candidate",
                "source_contains_candidate_but_base_is_unknown",
            )
        return "abstain_no_claim", "no_explicit_unit_evidence"
    source_ok = source_positive if status == "present" else source_negative
    evidence_ok = evidence_positive if status == "present" else evidence_negative
    if not source_ok:
        return (
            "extraction_error",
            "base_claim_not_supported_by_unit_scoped_source_clause",
        )
    if not evidence_ok:
        return (
            "evidence_truncated",
            "source_clause_supports_claim_but_overlay_span_is_insufficient",
        )
    if base_rule_pass is False:
        return (
            "reviewer_rule_error",
            "independent_evidence_supports_claim_but_prior_rule_disagreed",
        )
    return "agree", "independent_evidence_and_prior_rule_agree"


def choose_examples(
    samples: list[dict[str, Any]],
    *,
    seed: int,
    per_field: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in samples:
        key = "|".join(
            (
                str(row.get("city") or "UNKNOWN"),
                str(row.get("product") or "UNKNOWN"),
                row["claim_status"],
            )
        )
        grouped[row["feature"]][key].append(row)
    chosen: list[dict[str, Any]] = []
    for _feature, strata in sorted(grouped.items()):
        rows: list[dict[str, Any]] = []
        for values in strata.values():
            values = list(values)
            rng.shuffle(values)
            if values:
                rows.append(values[0])
        remaining = [
            row for values in strata.values() for row in values if row not in rows
        ]
        rng.shuffle(remaining)
        rows.extend(remaining[: max(0, per_field - len(rows))])
        chosen.extend(rows[:per_field])
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dataset", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--frozen-raw", type=Path, required=True)
    parser.add_argument("--core-modeling-view", type=Path, required=True)
    parser.add_argument("--snapshot-cohort", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--research-notes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--sample-per-field", type=int, default=120)
    args = parser.parse_args()
    paths = {
        key: value if value.is_absolute() else ROOT / value
        for key, value in vars(args).items()
        if isinstance(value, Path)
    }
    paths["output_dir"].mkdir(parents=True, exist_ok=False)

    input_hashes: dict[str, Any] = {}
    for key in (
        "candidate_dataset",
        "candidate_manifest",
        "core_modeling_view",
        "snapshot_cohort",
        "base_overlay",
        "base_manifest",
    ):
        actual = sha256_file(paths[key])
        expected = EXPECTED[key]
        if actual != expected:
            raise ValueError(f"{key} SHA-256 mismatch: {actual} != {expected}")
        input_hashes[key] = {"path": norm_path(paths[key]), "sha256": actual}
    input_hashes["review"] = {
        "path": norm_path(paths["review"]),
        "sha256": sha256_file(paths["review"]),
    }
    input_hashes["research_notes"] = {
        "path": norm_path(paths["research_notes"]),
        "sha256": sha256_file(paths["research_notes"]),
    }

    review_validation = verify_review_runs(paths["review"])
    if any(item["hash_failures"] for item in review_validation.values()):
        raise ValueError(
            f"Pinned wave2 review output hash validation failed: {review_validation}"
        )
    candidate = read_json(paths["candidate_dataset"])["records"]
    raw_records = read_json(paths["frozen_raw"])["records"]
    raw_by_listing = {str(row["listing_id"]): row for row in raw_records}
    cohort = read_json(paths["snapshot_cohort"])
    partitions = partitions_from_cohort(cohort)
    core = read_json(paths["core_modeling_view"])["records"]
    core_ids = {str(row["observation_id"]) for row in core}
    if not set(partitions).issubset(core_ids):
        raise ValueError("cohort IDs are not a subset of core modeling view")
    base = read_json(paths["base_overlay"])
    base_records = {str(row["observation_id"]): row for row in base["records"]}
    candidate_by_id = {str(row["observation_id"]): row for row in candidate}
    if set(base_records) != set(candidate_by_id) or len(base_records) != 11495:
        raise ValueError(
            "base overlay is not exactly one-to-one with candidate observations"
        )

    base_audit = read_json(paths["base_overlay"].parent / "extraction_audit.json")
    audit_samples = [
        row
        for row in base_audit["semantic_adjudication"]["samples"]
        if row.get("partition") == "train" and row.get("feature") in SEMANTIC_FIELDS
    ]
    by_audit_key = {
        (row["observation_id"], row["feature"]): row for row in audit_samples
    }
    selected = choose_examples(
        audit_samples, seed=args.seed, per_field=args.sample_per_field
    )
    selected_keys = {(row["observation_id"], row["feature"]) for row in selected}
    # Always include every prior rule-fail, even when the stratified draw did
    # not select it.  This prevents a gate from choosing only easy cases.
    for row in audit_samples:
        if row.get("semantic_pass") is False:
            selected_keys.add((row["observation_id"], row["feature"]))
    selected = [by_audit_key[key] for key in sorted(selected_keys)]

    reviewed: list[dict[str, Any]] = []
    source_hash_checks: Counter[str] = Counter()
    for sample in selected:
        observation_id = str(sample["observation_id"])
        base_row = base_records[observation_id]
        item = base_row["features"][sample["feature"]]
        source_listing_id = str(base_row["source_listing_id"])
        raw = raw_by_listing.get(source_listing_id, {})
        source_text = (
            str(raw.get("floor") or item["evidence"].get("evidence_span") or "")
            if sample["feature"] == "floor_claim"
            else title_description(raw)
        )
        source_positive, source_negative, source_clauses, source_reason = (
            source_support(sample["feature"], source_text, item["status"])
        )
        evidence_span = str(item["evidence"].get("evidence_span") or "")
        evidence_positive, evidence_negative = evidence_support(
            sample["feature"], evidence_span, item["status"]
        )
        category, category_reason = classify_example(
            field=sample["feature"],
            item=item,
            source_positive=source_positive,
            source_negative=source_negative,
            evidence_positive=evidence_positive,
            evidence_negative=evidence_negative,
            base_rule_pass=sample.get("semantic_pass")
            if sample.get("semantic_adjudication") != "abstain"
            else None,
        )
        provenance = raw.get("_listing_revision_provenance") or {}
        snapshot_path_value = provenance.get("snapshot_path") or raw.get(
            "_snapshot_path"
        )
        snapshot_path = (
            ROOT / str(snapshot_path_value).replace("\\", "/")
            if snapshot_path_value
            else None
        )
        expected_snapshot = str(provenance.get("snapshot_sha256") or "")
        actual_snapshot = (
            sha256_file(snapshot_path)
            if snapshot_path and snapshot_path.exists()
            else None
        )
        snapshot_verified = bool(
            actual_snapshot and actual_snapshot == expected_snapshot
        )
        source_hash_checks["verified" if snapshot_verified else "not_verified"] += 1
        reviewed.append(
            {
                "observation_id": observation_id,
                "source_listing_id": source_listing_id,
                "property_cluster_id": base_row["property_cluster_id"],
                "partition": "train",
                "city": sample.get("city"),
                "product": sample.get("product"),
                "feature": sample["feature"],
                "review_stratum": sample["claim_status"],
                "base_status": item["status"],
                "base_value": item["value"],
                "base_rule_adjudication": sample.get("semantic_adjudication"),
                "base_rule_pass": sample.get("semantic_pass"),
                "evidence_span": evidence_span,
                "evidence_sha256": item["evidence"]["evidence_sha256"],
                "evidence_source_type": item["evidence"].get("source_type"),
                "source_clauses": [redact(clause) for clause in source_clauses],
                "source_support": source_positive
                if item["status"] == "present"
                else source_negative,
                "evidence_span_support": evidence_positive
                if item["status"] == "present"
                else evidence_negative,
                "source_reason": source_reason,
                "disagreement_category": category,
                "disagreement_reason": category_reason,
                "snapshot_path": norm_path(snapshot_path) if snapshot_path else None,
                "snapshot_sha256": expected_snapshot,
                "snapshot_hash_verified": snapshot_verified,
            }
        )

    # Supplemental positive examples are selected independently from the prior
    # 120-row audit so net/gross and 1PN+ cannot be certified by abstentions.
    supplemental: list[dict[str, Any]] = []
    for field in ("area_net", "area_gross", "bedroom_plus_space"):
        candidates = [
            row
            for row in candidate
            if partitions.get(str(row["observation_id"])) == "train"
            and base_records[str(row["observation_id"])]["features"][field]["status"]
            == "present"
            and base_records[str(row["observation_id"])]["features"][field][
                "evidence"
            ].get("evidence_span")
        ]
        rng = random.Random(args.seed + len(field))
        rng.shuffle(candidates)
        for record in candidates[:20]:
            oid = str(record["observation_id"])
            if any(
                x["observation_id"] == oid and x["feature"] == field for x in reviewed
            ):
                continue
            base_row = base_records[oid]
            item = base_row["features"][field]
            raw = raw_by_listing.get(str(base_row["source_listing_id"]), {})
            source_text = (
                str(raw.get("floor") or item["evidence"].get("evidence_span") or "")
                if field == "floor_claim"
                else title_description(raw)
            )
            sp, sn, source_clauses, source_reason = source_support(
                field, source_text, item["status"]
            )
            ep, en = evidence_support(
                field, str(item["evidence"].get("evidence_span") or ""), item["status"]
            )
            provenance = raw.get("_listing_revision_provenance") or {}
            snapshot_value = provenance.get("snapshot_path") or raw.get(
                "_snapshot_path"
            )
            snapshot_path = (
                ROOT / str(snapshot_value).replace("\\", "/")
                if snapshot_value
                else None
            )
            expected_snapshot = str(provenance.get("snapshot_sha256") or "")
            actual_snapshot = (
                sha256_file(snapshot_path)
                if snapshot_path is not None and snapshot_path.exists()
                else None
            )
            supplemental_snapshot_verified = bool(
                actual_snapshot and actual_snapshot == expected_snapshot
            )
            source_hash_checks[
                "verified" if supplemental_snapshot_verified else "not_verified"
            ] += 1
            supplemental.append(
                {
                    "observation_id": oid,
                    "source_listing_id": str(base_row["source_listing_id"]),
                    "property_cluster_id": base_row["property_cluster_id"],
                    "partition": "train",
                    "city": record.get("city"),
                    "product": record.get("observation_type"),
                    "feature": field,
                    "review_stratum": "positive_supplemental",
                    "base_status": item["status"],
                    "base_value": item["value"],
                    "base_rule_adjudication": "not_in_base_audit",
                    "base_rule_pass": None,
                    "evidence_span": item["evidence"].get("evidence_span"),
                    "evidence_sha256": item["evidence"]["evidence_sha256"],
                    "evidence_source_type": item["evidence"].get("source_type"),
                    "source_clauses": [redact(clause) for clause in source_clauses],
                    "source_support": sp,
                    "evidence_span_support": ep,
                    "source_reason": source_reason,
                    "disagreement_category": "positive_supplemental_supported"
                    if sp
                    else "positive_supplemental_unresolved",
                    "disagreement_reason": "positive_evidence_added_outside_prior_audit",
                    "snapshot_path": norm_path(snapshot_path)
                    if snapshot_path
                    else None,
                    "snapshot_sha256": expected_snapshot,
                    "snapshot_hash_verified": supplemental_snapshot_verified,
                }
            )
    reviewed.extend(supplemental)

    field_stats: dict[str, Any] = {}
    for field in SEMANTIC_FIELDS:
        rows = [
            row
            for row in reviewed
            if row["feature"] == field
            and row["review_stratum"] != "positive_supplemental"
        ]
        claims = [
            row for row in rows if row["review_stratum"] in {"positive", "negative"}
        ]
        supported = sum(bool(row["source_support"]) for row in claims)
        base_disagreements = sum(row["base_rule_pass"] is False for row in claims)
        train_rows = [oid for oid in base_records if partitions.get(oid) == "train"]
        coverage = [base_records[oid]["features"][field] for oid in train_rows]
        status_counts = Counter(item["status"] for item in coverage)
        train_clusters = len(
            {base_records[oid]["property_cluster_id"] for oid in train_rows}
        )
        ci = wilson(supported, len(claims))
        field_stats[field] = {
            "review_sample_n": len(rows),
            "review_observation_n": len({row["observation_id"] for row in rows}),
            "review_property_cluster_n": len(
                {row["property_cluster_id"] for row in rows}
            ),
            "positive_n": sum(row["review_stratum"] == "positive" for row in rows),
            "negative_n": sum(row["review_stratum"] == "negative" for row in rows),
            "abstain_n": sum(row["review_stratum"] == "abstain" for row in rows),
            "claim_n": len(claims),
            "source_supported_claim_n": supported,
            "source_unsupported_claim_n": len(claims) - supported,
            "source_support_ci_95": ci,
            "prior_rule_disagreement_n": base_disagreements,
            "train_coverage": {
                "observation_n": len(train_rows),
                "property_cluster_n": train_clusters,
                "status_counts": dict(sorted(status_counts.items())),
            },
            "supplemental_positive_n": len(
                [x for x in supplemental if x["feature"] == field]
            ),
        }

    gate_criteria = {
        "allowlist_label": "allowlist_candidate_review_only",
        "hold_label": "hold",
        "allow_if": {
            "review_claim_n_min": 30,
            "review_source_unsupported_claim_n_max": 0,
            "source_support_ci_lower_95_min": 0.90,
            "prior_rule_disagreement_n_max": 0,
            "model_integration": "not_integrated",
        },
        "decision_order": "criteria were fixed before evaluating field statistics; insufficient positive/negative evidence remains hold",
    }
    field_gate: dict[str, Any] = {}
    for field in SEMANTIC_FIELDS:
        stats = field_stats[field]
        lower = stats["source_support_ci_95"]["lower_95"]
        allow = bool(
            stats["claim_n"] >= gate_criteria["allow_if"]["review_claim_n_min"]
            and stats["source_unsupported_claim_n"]
            <= gate_criteria["allow_if"]["review_source_unsupported_claim_n_max"]
            and lower is not None
            and lower >= gate_criteria["allow_if"]["source_support_ci_lower_95_min"]
            and stats["prior_rule_disagreement_n"]
            <= gate_criteria["allow_if"]["prior_rule_disagreement_n_max"]
        )
        field_gate[field] = {
            "gate_status": "allowlist_candidate_review_only" if allow else "hold",
            "approval_status": "proposed" if allow else "not_approved",
            "model_integration": "not_integrated",
            "reason": "meets precommitted evidence gate"
            if allow
            else "insufficient or disputed independent evidence; retain unknown/hold",
            "evidence": [
                "reviewed_examples.json",
                "gate_audit.json",
                "field_gate.json",
            ],
            "stats": stats,
        }

    gate_records: list[dict[str, Any]] = []
    for oid in sorted(base_records):
        base_row = base_records[oid]
        gate_records.append(
            {
                "observation_id": oid,
                "source_listing_id": base_row["source_listing_id"],
                "property_cluster_id": base_row["property_cluster_id"],
                "features": base_row["features"],
                "field_gates": {
                    field: {
                        "gate_status": field_gate[field]["gate_status"],
                        "approval_status": field_gate[field]["approval_status"],
                        "model_integration": "not_integrated",
                    }
                    for field in SEMANTIC_FIELDS
                },
                "provenance": {
                    "base_overlay_sha256": EXPECTED["base_overlay"],
                    "gate_code_sha256": sha256_file(Path(__file__)),
                    "gate_status": "candidate_review_only",
                },
            }
        )
    overlay_payload = {
        "schema_version": "avm-unit-semantics-field-gate-overlay-v1",
        "target_included": False,
        "monetary_features_included": False,
        "url_features_included": False,
        "candidate_adoption_status": "proposed_for_review_only",
        "base_overlay_path": norm_path(paths["base_overlay"]),
        "base_overlay_sha256": EXPECTED["base_overlay"],
        "field_gate_path": "field_gate.json",
        "records": gate_records,
    }
    overlay_path = paths["output_dir"] / "semantics_gate_overlay.json"
    write_json(overlay_path, overlay_payload)

    value_changes = []
    for oid in sorted(base_records):
        old_features = base_records[oid]["features"]
        new_features = next(
            row["features"] for row in gate_records if row["observation_id"] == oid
        )
        if old_features != new_features:
            value_changes.append(oid)
    diff_payload = {
        "schema_version": "avm-unit-semantics-field-gate-diff-v1",
        "base_overlay_sha256": EXPECTED["base_overlay"],
        "feature_value_cells_changed": 0,
        "feature_value_records_changed": value_changes,
        "gate_decisions_by_feature": {
            field: field_gate[field]["gate_status"] for field in SEMANTIC_FIELDS
        },
        "gate_decision_change_scope": "new gate metadata only; base feature values and evidence are preserved byte-for-byte in records",
    }
    write_json(paths["output_dir"] / "gate_diff.json", diff_payload)

    reviewed_by_id: dict[str, list[str]] = defaultdict(list)
    for row in reviewed:
        reviewed_by_id[row["observation_id"]].append(row["feature"])
    queue_records: list[dict[str, Any]] = []
    held_fields = {
        field for field in SEMANTIC_FIELDS if field_gate[field]["gate_status"] == "hold"
    }
    for oid, base_row in sorted(base_records.items()):
        items = {
            field: base_row["features"][field]["status"]
            for field in sorted(held_fields)
            if base_row["features"][field]["status"] != "unknown"
        }
        if items or oid in reviewed_by_id:
            reasons = [
                row["disagreement_category"]
                for row in reviewed
                if row["observation_id"] == oid
                and row["disagreement_category"] not in {"agree", "abstain_no_claim"}
            ]
            queue_records.append(
                {
                    "observation_id": oid,
                    "source_listing_id": base_row["source_listing_id"],
                    "property_cluster_id": base_row["property_cluster_id"],
                    "priority": "high"
                    if any(
                        x in reasons
                        for x in {
                            "extraction_error",
                            "evidence_truncated",
                            "reviewer_rule_error",
                        }
                    )
                    else "medium",
                    "held_features_with_claim": items,
                    "reviewed_features": sorted(set(reviewed_by_id.get(oid, []))),
                    "review_reasons": sorted(set(reasons)),
                }
            )
    write_json(
        paths["output_dir"] / "review_queue.json",
        {
            "schema_version": "avm-unit-semantics-field-gate-review-queue-v1",
            "status": "proposed",
            "records": queue_records,
        },
    )

    category_counts = Counter(row["disagreement_category"] for row in reviewed)
    audit_payload = {
        "schema_version": "avm-unit-semantics-field-gate-audit-v1",
        "status": "diagnostic_field_gate_not_human_approval",
        "seed": args.seed,
        "partition_policy": "train only; no test target read",
        "review_method": "independent source-clause review separate from 03b extraction and prior rule reviewer",
        "reviewed_examples_n": len(reviewed),
        "reviewed_observation_n": len({row["observation_id"] for row in reviewed}),
        "reviewed_property_cluster_n": len(
            {row["property_cluster_id"] for row in reviewed}
        ),
        "positive_negative_abstain_policy": "all three strata are retained; no easy-positive-only certification",
        "category_counts": dict(sorted(category_counts.items())),
        "source_snapshot_hash_checks": dict(sorted(source_hash_checks.items())),
        "field_stats": field_stats,
        "field_gate_criteria": gate_criteria,
        "wave2_review_validation": review_validation,
        "limitations": [
            "Independent rule review is not human adjudication and does not estimate population precision.",
            "Evidence clauses are redacted for monetary/contact/URL tokens; redaction can limit semantic context.",
            "Unknown remains unknown when a unit-scoped clause is absent or ambiguous.",
            "Existing test history is exposed; no test target was read or used.",
        ],
    }
    write_json(paths["output_dir"] / "gate_audit.json", audit_payload)
    write_json(
        paths["output_dir"] / "reviewed_examples.json",
        {
            "schema_version": "avm-unit-semantics-reviewed-examples-v1",
            "records": reviewed,
        },
    )
    write_json(
        paths["output_dir"] / "field_gate.json",
        {
            "schema_version": "avm-unit-semantics-field-gate-v1",
            "criteria": gate_criteria,
            "fields": field_gate,
            "status": "candidate_review_only",
        },
    )

    changes_text = "03c_semantics_gate: created independent field gate metadata; preserved 03b feature values and raw/base inputs.\n"
    changes_text += "No target, model, split, raw snapshot, frozen artifact or baseline was changed.\n"
    (paths["output_dir"] / "changes.txt").write_text(changes_text, encoding="utf-8")
    checks_text = (
        json.dumps(
            {
                "overlay_records": len(gate_records),
                "overlay_value_changes": len(value_changes),
                "train_only_review": True,
                "reviewed_examples": len(reviewed),
                "field_gate_statuses": {
                    k: v["gate_status"] for k, v in field_gate.items()
                },
                "source_snapshot_hash_checks": dict(source_hash_checks),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    (paths["output_dir"] / "checks.txt").write_text(checks_text, encoding="utf-8")
    limitations_text = "Independent evidence review is diagnostic, not human precision certification.\n"
    limitations_text += "Fields lacking positive/negative evidence, with disagreement, or with weak lower CI remain hold.\n"
    limitations_text += "Allowlist status is candidate-review-only and does not enable model integration.\n"
    (paths["output_dir"] / "limitations.txt").write_text(
        limitations_text, encoding="utf-8"
    )

    summary = {
        "schema_version": "avm-unit-semantics-field-gate-summary-v1",
        "status": "SEMANTICS_FIELD_GATE_DELIVERED_REVIEW_ONLY",
        "task_id": "03c_semantics_gate",
        "run_id": paths["output_dir"].name,
        "scope": "candidate semantic gate; no official model integration",
        "population": {
            "candidate_observations": len(candidate),
            "candidate_listings": len(raw_records),
            "core_B": len(partitions),
            "partitions": dict(Counter(partitions.values())),
        },
        "inputs": input_hashes,
        "reviewed_upstream": review_validation,
        "field_gate": {
            field: {
                "gate_status": data["gate_status"],
                "approval_status": data["approval_status"],
                "model_integration": data["model_integration"],
            }
            for field, data in field_gate.items()
        },
        "candidate_adoption_decisions": [
            {
                "feature_family": field,
                "decision": data["gate_status"],
                "approval_status": data["approval_status"],
                "evidence": data["evidence"],
                "model_integration": "not_integrated",
            }
            for field, data in field_gate.items()
        ],
        "changes": {
            "source_files_modified": [],
            "new_code": ["scripts/semantics_gate_candidate.py"],
            "new_artifacts": sorted(
                path.name for path in paths["output_dir"].iterdir()
            ),
        },
        "checks": {
            "input_hashes": "passed",
            "review_output_hashes": "passed",
            "overlay_one_to_one": len(gate_records)
            == len(set(row["observation_id"] for row in gate_records))
            == len(candidate),
            "overlay_feature_values_unchanged": not value_changes,
            "target_in_overlay": False,
            "test_target_read": False,
            "source_snapshot_hash_checks": dict(source_hash_checks),
            "reviewed_examples": len(reviewed),
        },
        "limitations": audit_payload["limitations"],
        "handoff": {
            "intended_consumers": ["agent06b", "agent04c"],
            "status": "conditional_research_handoff_not_model_approval",
            "artifacts": sorted(
                path.name for path in paths["output_dir"].iterdir() if path.is_file()
            )
            + ["summary.json", "manifest.json"],
        },
    }
    write_json(paths["output_dir"] / "summary.json", summary)
    output_hashes = {
        path.name: sha256_file(path)
        for path in sorted(paths["output_dir"].iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {
        "schema_version": "avm-unit-semantics-field-gate-manifest-v1",
        "status": summary["status"],
        "task_id": "03c_semantics_gate",
        "run_id": paths["output_dir"].name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "code": {
            "path": "scripts/semantics_gate_candidate.py",
            "sha256": sha256_file(Path(__file__)),
        },
        "inputs": input_hashes,
        "upstream_review_validation": review_validation,
        "population": {
            "candidate_observations": len(candidate),
            "candidate_listings": len(raw_records),
            "core_B": len(partitions),
            "overlay_records": len(gate_records),
        },
        "partitions": dict(Counter(partitions.values())),
        "outputs": output_hashes,
        "target_policy": {
            "target_field": "asking_price_vnd",
            "target_in_overlay": False,
            "target_eda": False,
            "target_imputation": False,
        },
        "adoption_policy": "all fields are candidate-review proposals or holds; no approved production history is fabricated",
    }
    write_json(paths["output_dir"] / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "output_dir": norm_path(paths["output_dir"]),
                "overlay_records": len(gate_records),
                "reviewed_examples": len(reviewed),
                "field_gate": {k: v["gate_status"] for k, v in field_gate.items()},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
