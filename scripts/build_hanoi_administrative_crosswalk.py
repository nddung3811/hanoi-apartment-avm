"""Regenerate the non-production Hanoi v0.2 candidate crosswalk offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.administrative_crosswalk import (  # noqa: E402
    summarize_crosswalk,
    validate_crosswalk,
)
from avm.hanoi_administrative_sources import (  # noqa: E402
    SOURCE_URLS,
    build_candidate_crosswalk,
    extract_candidate_edges,
    extract_clauses,
    extract_current_units,
    extract_old_candidate_units,
    sha256_file,
)

MANIFEST = ROOT / "reference/administrative/hanoi_2025_source_manifest_v0_2.json"
INTERMEDIATE = ROOT / "reference/administrative/hanoi_2025_extraction_v0_2.json"
OUTPUT = ROOT / "reference/administrative/hanoi_2025_crosswalk_v0_2.json"
SPLITS = ROOT / "reference/administrative/hanoi_2025_split_candidates_v0_2.json"
PENDING = ROOT / "reference/administrative/hanoi_2024_transition_pending_v0_2.json"


def canonical_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def build(manifest_path: Path) -> tuple[dict, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = {}
    hashes = {}
    for source_id, url in SOURCE_URLS.items():
        source = manifest["sources"][source_id]
        if source["url"] != url:
            raise ValueError(f"{source_id}: source URL differs from pinned URL")
        path = ROOT / source["local_path"]
        if not path.is_file():
            raise FileNotFoundError(f"{source_id}: raw source missing at {path}")
        actual = sha256_file(path)
        if actual != source["sha256"]:
            raise ValueError(f"{source_id}: SHA-256 mismatch")
        paths[source_id] = path
        hashes[source_id] = actual
    clauses = extract_clauses(paths["nq1656"])
    current = extract_current_units(paths["nso1027"])
    old = extract_old_candidate_units(paths["community_reconciliation"])
    edges = extract_candidate_edges(paths["community_conversion"])
    intermediate = {
        "dataset_version": manifest["dataset_version"],
        "source_sha256": hashes,
        "nq1656_clauses": clauses,
        "old_2024_candidates": old,
        "current_official": current,
        "conversion_candidate_rows": edges,
    }
    crosswalk = build_candidate_crosswalk(clauses, current, old, edges, hashes)
    validation = validate_crosswalk(crosswalk)
    if not validation.ok:
        raise ValueError("generated crosswalk invalid: " + "; ".join(validation.errors))
    return intermediate, crosswalk


def split_report(crosswalk: dict) -> dict:
    current = {unit["id"]: unit for unit in crosswalk["current_units"]}
    relations_by_old: dict[str, list[dict]] = {}
    for relation in crosswalk["relations"]:
        relations_by_old.setdefault(relation["intermediate_id"], []).append(relation)
    splits = []
    for unit in crosswalk["intermediate_units"]:
        if unit["mapping_status"] not in {"AMBIGUOUS_SPLIT", "AMBIGUOUS_INCOMPLETE"}:
            continue
        edges = relations_by_old[unit["id"]]
        splits.append(
            {
                "intermediate_code_candidate": unit["code"],
                "intermediate_name": unit["name"],
                "status": unit["mapping_status"],
                "targets": [
                    {
                        "code": current[edge["new_id"]]["code"],
                        "name": current[edge["new_id"]]["name"],
                        "source_refs": edge["source_refs"],
                        "verification_status": edge["verification_status"],
                    }
                    for edge in edges
                ],
                "resolvable_by_old_name_only": False,
                "needs": (
                    "verified 2025 baseline code and authoritative "
                    "boundary/point evidence"
                ),
            }
        )
    return {
        "dataset_version": crosswalk["dataset_version"],
        "status": "CANDIDATE_NOT_PRODUCTION",
        "split_candidates": splits,
    }


def transition_pending_report(crosswalk: dict) -> dict:
    missing = [
        {
            "code_candidate": unit["code"],
            "name": unit["name"],
            "source_refs": unit["source_refs"],
            "status": "NO_SAME_CODE_2025_CANDIDATE",
        }
        for unit in crosswalk["old_units"]
        if not unit["candidate_intermediate_ids"]
    ]
    return {
        "dataset_version": crosswalk["dataset_version"],
        "warning": "Same-code continuity is not proof even for the other 526 units",
        "units_without_same_code_candidate": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    intermediate, crosswalk = build(args.manifest)
    for path, payload in (
        (INTERMEDIATE, intermediate),
        (OUTPUT, crosswalk),
        (SPLITS, split_report(crosswalk)),
        (PENDING, transition_pending_report(crosswalk)),
    ):
        content = canonical_json(payload)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise ValueError(f"{path}: generated bytes differ")
        else:
            path.write_text(content, encoding="utf-8")
    print(
        json.dumps(
            {
                "check_only": args.check,
                "intermediate": str(INTERMEDIATE),
                "crosswalk": str(OUTPUT),
                "splits": str(SPLITS),
                "pending_2024_transition": str(PENDING),
                "summary": summarize_crosswalk(crosswalk),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
