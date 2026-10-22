"""Audit a pinned candidate without changing data, splits or release approvals."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repo_path(root: Path, value: str) -> Path:
    path = (root / value.replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact must be inside the repository")
    if any(
        p.lower() == "secrets" or p.lower().startswith(".env")
        for p in path.relative_to(root.resolve()).parts
    ):
        raise ValueError("Secret paths are forbidden")
    return path


def verify_files(root: Path, entries: list[dict]) -> list[dict]:
    results = []
    for entry in entries:
        result = {"path": entry["path"], "expected_sha256": entry["sha256"]}
        try:
            path = repo_path(root, entry["path"])
            actual = sha256(path)
            result.update(
                actual_sha256=actual,
                status="PASS" if actual == entry["sha256"] else "FAIL",
            )
        except (OSError, ValueError) as error:
            result.update(status="BLOCKED", error=str(error))
        results.append(result)
    return results


def id_checks(
    rows: list[dict], view: list[dict], cohort: dict, expected: dict | None = None
) -> dict:
    def index(records: list[dict]) -> dict:
        result = {str(row["observation_id"]): row for row in records}
        if len(result) != len(records):
            raise ValueError("Duplicate observation_id")
        return result

    candidate, metadata = index(rows), index(view)
    if set(candidate) != set(metadata):
        raise ValueError("Candidate/view ID sets differ")
    observed = set()
    entities = {"property_cluster_id": {}, "source_listing_id": {}}
    counts = {}
    city_counts = {}
    for partition, details in cohort["partitions"].items():
        b_ids, a_ids = details["b_ids"], details["a_ids"]
        b_set, a_set = set(b_ids), set(a_ids)
        if len(b_set) != len(b_ids) or len(a_set) != len(a_ids):
            raise ValueError("Duplicate partition IDs")
        if not a_set <= b_set or not b_set <= set(metadata):
            raise ValueError("Invalid A/B membership or unknown ID")
        if observed & b_set:
            raise ValueError("Observation crosses partitions")
        observed.update(b_set)
        counts[partition] = {"B": len(b_set), "A": len(a_set)}
        cities = Counter()
        for observation_id in b_ids:
            row = metadata[observation_id]
            cities[str(row["city"])] += 1
            for field, owners in entities.items():
                value = str(row[field])
                if not row[field]:
                    raise ValueError(f"Missing identity field: {field}")
                if owners.setdefault(value, partition) != partition:
                    raise ValueError(f"{field} crosses partitions")
            source = candidate[observation_id]
            if any(
                row[field] != source[field]
                for field in ("source_listing_id", "property_cluster_id", "city")
            ):
                raise ValueError("Metadata identity/source city mismatch")
            if row.get("review_hold") or row.get("exclusion_labels"):
                raise ValueError("Held observation entered cohort")
        if dict(cities) != details["city_counts"]:
            raise ValueError("Partition city counts disagree")
        city_counts[partition] = dict(sorted(cities.items()))
    if len(observed) != cohort["eligible_rows"]:
        raise ValueError("Eligible count disagrees")
    merged = cohort.get("decision_merge", {})
    for field in (
        "unresolved_audit_hold_ids",
        "source_decision_pending_ids",
        "train_exclusion_label_ids",
    ):
        if observed & set(merged.get(field, [])):
            raise ValueError(f"Pending/excluded ID entered cohort: {field}")
    if expected is not None:
        actual = {
            "candidate_rows": len(rows),
            "candidate_listings": len({r["source_listing_id"] for r in rows}),
            "eligible_B": len(observed),
            "partitions": counts,
        }
        if actual != expected:
            raise ValueError("ROW_COUNT_CHANGED_REVIEW_REQUIRED")
    return {
        "status": "PASS",
        "candidate_rows": len(rows),
        "candidate_listings": len({r["source_listing_id"] for r in rows}),
        "eligible_B": len(observed),
        "eligible_A": sum(v["A"] for v in counts.values()),
        "partitions": counts,
        "city_counts": city_counts,
        "observation_overlap": 0,
        "cluster_overlap": 0,
        "listing_overlap": 0,
        "pending_or_held_in_cohort": 0,
    }


def price_audit_coverage(rows: list[dict], report: dict) -> dict:
    candidate = {r["observation_id"]: r for r in rows}
    audited = {r["observation_id"]: r for r in report["records"]}
    if len(audited) != len(report["records"]) or set(candidate) != set(audited):
        raise ValueError("Price audit does not cover exact candidate IDs")
    for observation_id, row in candidate.items():
        current = audited[observation_id]["current"]
        if current["total_price_vnd"] != row.get("asking_price_vnd") or current[
            "area_m2"
        ] != row.get("area_m2"):
            raise ValueError("Price/area audit values differ from candidate")
    return {
        "status": "PASS",
        "rows": len(rows),
        "unique_ids": len(audited),
        "exact_id_set_match": True,
        "values_match": True,
    }


def parser_review(root: Path, sample: dict) -> dict:
    pairs = [(r["field"], r["project_id"]) for r in sample["reviews"]]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate parser sample claims")
    refs = [
        {"path": r["source_snapshot_fs_path"], "sha256": r["source_snapshot_sha256"]}
        for r in sample["reviews"]
    ]
    hashes = verify_files(root, refs)
    return {
        "status": "PENDING",
        "field_scores": sample["field_scores"],
        "precision_pass_claim_allowed": sample["precision_pass_claim_allowed"],
        "source_hash_checks": hashes,
        "reason": "Development sample is not independent parser sign-off",
    }


def write(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def audit(root: Path, config_path: Path, output: Path) -> dict:
    config = load(config_path)
    output = output.resolve()
    if not output.is_relative_to((root / "reports/avm/coordination_v115").resolve()):
        raise ValueError("Output must be a separate coordination report directory")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; preserve earlier runs")
    output.mkdir(parents=True, exist_ok=True)
    entries = config["protected_files"]
    before = verify_files(root, entries)
    result = {
        "schema_version": "avm-candidate-readiness-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "release_status": "PENDING_NOT_APPROVED",
        "candidate_modified": False,
        "split_modified": False,
        "network_used": False,
        "training_performed": False,
        "config_sha256": sha256(config_path),
        "hashes_before": before,
        "checks": {},
        "pending": config["pending"],
    }
    paths = {k: repo_path(root, v) for k, v in config["paths"].items()}
    for name, action in (
        (
            "ids_and_partitions",
            lambda: id_checks(
                load(paths["dataset"])["records"],
                load(paths["view"])["records"],
                load(paths["cohort"]),
                config["expected_counts"],
            ),
        ),
        (
            "price_audit_coverage",
            lambda: price_audit_coverage(
                load(paths["dataset"])["records"], load(paths["price_audit"])
            ),
        ),
        ("parser_review", lambda: parser_review(root, load(paths["parser_sample"]))),
    ):
        try:
            result["checks"][name] = action()
        except OSError as error:
            result["checks"][name] = {"status": "BLOCKED", "error": str(error)}
        except (ValueError, KeyError) as error:
            result["checks"][name] = {"status": "FAIL", "error": str(error)}
    # Reuse the existing audit; temporal readiness is a separate gate.
    from audit_batdongsan_release_readiness import build_audit
    from audit_batdongsan_unified import audit as integration_audit

    readiness = build_audit(paths["dataset"].parent, output / "release_queues")
    result["checks"]["release_queues"] = readiness
    try:
        result["checks"]["integration_recheck"] = {
            "status": "PASS",
            "report": integration_audit(paths["dataset"].parent),
        }
    except (OSError, ValueError) as error:
        result["checks"]["integration_recheck"] = {
            "status": "BLOCKED",
            "error": str(error),
            "historical_audit": config["paths"]["integration_evidence"],
        }
    after = verify_files(root, entries)
    result["hashes_after"] = after
    result["protected_files_changed"] = [
        a["path"]
        for b, a in zip(before, after, strict=True)
        if b.get("actual_sha256") != a.get("actual_sha256")
    ]
    result["hash_mismatches"] = [r for r in after if r["status"] == "FAIL"]
    result["unreadable_inputs"] = [r for r in after if r["status"] == "BLOCKED"]
    result["status"] = (
        "INTEGRITY_FAILED"
        if result["hash_mismatches"]
        or result["protected_files_changed"]
        or any(c.get("status") == "FAIL" for c in result["checks"].values())
        else "REVIEW_READY_WITH_BLOCKERS"
    )
    result["runtime"] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": dict(
            sorted(
                (d.metadata["Name"], d.version)
                for d in importlib.metadata.distributions()
                if d.metadata["Name"]
            )
        ),
    }
    write(output / "readiness_summary.json", result)
    files = sorted(p for p in output.rglob("*") if p.is_file())
    write(
        output / "manifest.json",
        {
            "schema_version": "avm-p0-audit-manifest-v1",
            "script_sha256": sha256(Path(__file__)),
            "command": [
                "python",
                "scripts/audit_avm_candidate_readiness.py",
                "--config",
                str(config_path),
                "--output-dir",
                str(output),
            ],
            "config_sha256": sha256(config_path),
            "outputs": [
                {"path": str(p.relative_to(output)), "sha256": sha256(p)} for p in files
            ],
        },
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(ROOT, args.config, args.output_dir)
    print(
        json.dumps(
            {
                "status": result["status"],
                "release_status": result["release_status"],
                "output": str(args.output_dir),
            }
        )
    )
    return 2 if result["status"] == "INTEGRITY_FAILED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
