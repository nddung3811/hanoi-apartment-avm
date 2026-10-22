"""Resolve ID reconciliation and isolate unapproved project fields offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from avm.parsing.batdongsan import BatdongsanDetailParser

ROOT = Path(__file__).resolve().parents[1]
UNAPPROVED_FIELDS = (
    "project_num_towers",
    "project_num_floors",
    "project_total_units",
    "project_land_area",
    "project_construction_start_year",
    "project_completion_year",
    "project_handover_year",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def checked(root: Path, ref: dict) -> Path:
    path = (root / ref["path"].replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Input leaves repository")
    if any(
        part.lower() == "secrets" or part.lower().startswith(".env")
        for part in path.relative_to(root.resolve()).parts
    ):
        raise ValueError("Secret paths are forbidden")
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Input hash changed: {ref['path']}")
    return path


def find_row(path: Path, observation_id: str) -> dict:
    selected = [
        r for r in load(path)["records"] if r["observation_id"] == observation_id
    ]
    if len(selected) != 1:
        raise ValueError("Mapping observation cardinality must be one")
    return selected[0]


def reconcile(old: dict, new: dict, source: dict) -> dict:
    if old["source_listing_id"] != new["source_listing_id"]:
        raise ValueError("Mapping changes listing identity")
    if old["observation_type"] != "extracted_unit":
        raise ValueError("Old row must be an extracted unit")
    if new["observation_type"] != "listing_form_proxy":
        raise ValueError("Replacement must remain a listing proxy")
    if new["avm_eligibility"] == "clean":
        raise ValueError("Mapping must not promote eligibility")
    evidence = old.get("unit_tuple_evidence")
    if not evidence:
        evidence = (old.get("unit_tuple") or {}).get("evidence", "")
    rate = re.search(r"130\s*tr\s*/\s*1\s*m[²2]", evidence, re.I)
    source_rate = re.search(r"130\s*tr\s*/\s*1\s*m[²2]", source["description"], re.I)
    if not rate or not source_rate:
        raise ValueError("Source does not establish the misread per-area rate")
    if old["area_m2"] != 1 or old["asking_price_vnd"] != 130_000_000:
        raise ValueError("Unexpected old tuple")
    if (
        new["asking_price_vnd"] != source["asking_price_vnd"]
        or new["area_m2"] != source["area_m2"]
    ):
        raise ValueError("Replacement differs from primary source values")
    return {
        "status": "ACCEPTED_ID_RECONCILIATION_ONLY",
        "source_listing_id": new["source_listing_id"],
        "old_observation_id": old["observation_id"],
        "new_observation_id": new["observation_id"],
        "old_total_price_vnd": old["asking_price_vnd"],
        "old_area_m2": old["area_m2"],
        "new_total_price_vnd": new["asking_price_vnd"],
        "new_area_m2": new["area_m2"],
        "primary_price_text": source["price_text"],
        "rate_evidence": source_rate.group(0),
        "reason": "130 million VND per 1 m2 is a rate, not one apartment tuple",
        "eligibility_promoted": False,
        "source_hold_released": False,
        "release_approved": False,
    }


def isolate_fields(feature_columns: list[str], reviews: list[dict]) -> dict:
    used = sorted(set(feature_columns) & set(UNAPPROVED_FIELDS))
    if used:
        raise ValueError(f"Unapproved project fields enter model: {used}")
    holds = []
    for review in reviews:
        if review["adjudication_class"] == "supported":
            continue
        holds.append(
            {
                "project_id": review["project_id"],
                "field": review["field"],
                "emitted_value": review["emitted_value_v0_4_34"],
                "decision": "HOLD_TRUSTED_FIELD_USE",
                "reason": review["source_review_reason"],
                "snapshot_path": review["source_snapshot_fs_path"],
                "snapshot_sha256": review["source_snapshot_sha256"],
                "evidence_excerpts": review["evidence_excerpts"],
                "replacement_value": None,
            }
        )
    return {
        "status": "MODEL_FEATURE_ISOLATION_VERIFIED",
        "feature_columns": feature_columns,
        "forbidden_until_parser_signoff": list(UNAPPROVED_FIELDS),
        "unapproved_fields_used": used,
        "claim_holds": holds,
        "precision_gate": "PENDING_INDEPENDENT_REVIEW",
        "precision_pass_claim_allowed": False,
        "dataset_values_changed": False,
        "note": "A consumer policy and feature audit; not parser precision approval",
    }


def run(config_path: Path, output: Path) -> dict:
    execution_source_sha256 = digest(Path(__file__))
    output = output.resolve()
    if not output.is_relative_to((ROOT / "reports/avm/coordination_v115").resolve()):
        raise ValueError("Output must stay under a separate coordination run")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preserve existing outputs")
    output.mkdir(parents=True, exist_ok=True)
    config = load(config_path)
    refs = config["inputs"]
    paths = {key: checked(ROOT, ref) for key, ref in refs.items()}
    before = {key: digest(path) for key, path in paths.items()}
    mapping = load(paths["diff"])["comparisons"]["v1_14"]["listing_id_mapping"][0]
    html_path = checked(
        ROOT,
        {
            "path": mapping["source_evidence"]["snapshot_path"],
            "sha256": mapping["source_evidence"]["snapshot_sha256"],
        },
    )
    html = html_path.read_bytes()
    raw_records = [
        r
        for r in load(paths["raw"])["records"]
        if str(r["listing_id"]) == mapping["source_listing_id"]
    ]
    if len(raw_records) != 1 or not raw_records[0].get("url"):
        raise ValueError("Mapping source URL cardinality must be one")
    source_url = raw_records[0]["url"]
    parsed = BatdongsanDetailParser().parse(html, url=source_url)
    source = {
        "asking_price_vnd": parsed.asking_price_vnd,
        "area_m2": parsed.area_m2,
        "description": parsed.description or "",
        "price_text": parsed.price_text,
    }
    old = find_row(paths["baseline"], mapping["lost_observation_ids"][0])
    new = find_row(paths["candidate"], mapping["added_observation_ids"][0])
    decision = reconcile(old, new, source)
    decision["source_snapshot_sha256"] = digest(html_path)
    decision["reviewer"] = "assistant_source_review_authorized_by_user"
    cohort = load(paths["cohort"])
    cohort_ids = {
        obs for part in cohort["partitions"].values() for obs in part["b_ids"]
    }
    if new["observation_id"] in cohort_ids or old["observation_id"] in cohort_ids:
        raise ValueError("Proxy mapping unexpectedly enters cohort")
    decision["cohort_unchanged_and_both_ids_outside"] = True
    sample = load(paths["sample"])
    for review in sample["reviews"]:
        checked(
            ROOT,
            {
                "path": review["source_snapshot_fs_path"],
                "sha256": review["source_snapshot_sha256"],
            },
        )
    feature_manifest = load(paths["feature_manifest"])
    if (
        digest(paths["feature_dataset"])
        != feature_manifest["output_sha256"]["dataset.json"]
    ):
        raise ValueError("Feature dataset differs from saved preprocessing manifest")
    model_manifest = load(paths["model_manifest"])
    locked = model_manifest["execution_code_fingerprint"]["files"]
    if locked != feature_manifest["locked_execution_code_hashes"]:
        raise ValueError("Feature export differs from the model code lock")
    for name, expected_hash in locked.items():
        checked(ROOT, {"path": name, "sha256": expected_hash})
    columns = load(paths["feature_dataset"])["feature_columns"]
    policy = isolate_fields(columns, sample["reviews"])
    after = {key: digest(path) for key, path in paths.items()}
    if digest(Path(__file__)) != execution_source_sha256:
        raise ValueError("Execution code changed during review")
    if before != after:
        raise ValueError("Protected artifact changed during review")
    result = {
        "schema_version": "avm-p0-resolution-v1",
        "status": "MAPPING_RESOLVED_PARSER_FIELDS_ISOLATED",
        "mapping": decision,
        "parser_field_policy": policy,
        "input_sha256_before": before,
        "input_sha256_after": after,
        "source_sample_claim_hashes_verified": len(sample["reviews"]),
        "source_read_access": config["source_read_access"],
        "release_status": "PENDING_NOT_APPROVED",
        "training_performed": False,
        "candidate_modified": False,
        "cohort_modified": False,
    }
    for name, payload in (
        ("resolution_summary.json", result),
        ("observation_id_decision.json", decision),
        ("project_field_use_policy.json", policy),
    ):
        (output / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    manifest = {
        "script_sha256": execution_source_sha256,
        "config_sha256": digest(config_path),
        "command": [
            "python",
            "scripts/resolve_avm_candidate_blockers.py",
            "--config",
            str(config_path),
            "--output-dir",
            str(output),
        ],
        "outputs": {p.name: digest(p) for p in output.glob("*.json")},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config, args.output_dir)
    print(json.dumps({"status": result["status"], "output": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
