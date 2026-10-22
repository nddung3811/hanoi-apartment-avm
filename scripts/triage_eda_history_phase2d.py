"""Classify historical EDA-path candidates and link exact duplicate artifacts."""

# The artifact descriptions intentionally use complete reviewer-facing sentences.
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = Path("reports/avm/phase2d_data_eda/run_20261011/eda_v1/inventory.json")
OUT = Path("reports/avm/phase2d_data_eda/run_20261011/eda_v1/broad_triage.json")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _family(path: str) -> tuple[str, str, str]:
    checks = [
        ("/04_eda/", "historical_data_eda", "Historical exploratory cohort analysis; superseded scope."),
        ("/TASK_04_eda/", "historical_data_eda_refresh", "Refresh of historical exploratory cohort analysis; superseded scope."),
        ("/24_eda_figures/", "historical_data_eda_figures", "Figure/table package; use index and source hash, not version count as independent evidence."),
        ("/TASK26_clean_submission", "submission_copy", "Submission copy; exact-hash duplicates link to canonical evidence."),
        ("/TASK27_", "presentation_derived", "Presentation package or derived figure; link to canonical input and do not count as independent EDA."),
        ("/eda_core_v4/", "pinned_historical_data_eda", "Pinned historical core-v4 data EDA; detailed A-G review is in the 36-file inventory."),
        ("/eda_error_f0_v1/", "model_error_diagnostics", "Residual/error analysis; not pure data EDA."),
        ("/TASK_04c_oof_eda/", "oof_error_diagnostics", "OOF/error analysis; not pure data EDA."),
        ("/TASK_04d_F2_error_eda/", "model_error_diagnostics", "Model/error diagnostic package; not pure data EDA."),
        ("/luna_research_plan/", "research_prompt_or_handoff", "Planning/handoff metadata, not results."),
        ("/phase2d_data_eda/", "current_phase2d_self_inventory", "Current Phase2D output; excluded from historical-EDA review denominator."),
        ("/data_cleanup/", "cleanup_metadata", "Cleanup inventory/planning; not a standalone EDA result."),
        ("/mentor_20261002/", "eda_notes", "Human-authored notes; not a frozen computed EDA artifact."),
        ("/28_final_t00_shap/", "model_explanation", "Model explanation output; not data EDA."),
    ]
    for marker, family, rationale in checks:
        if marker in path:
            return family, rationale, "Use only within the named historical scope; never as corrected-T00 evidence."
    if path.endswith("/24_full_feature_version/run_task24_full_feature_v1_luna/eda_summary.json"):
        return (
            "historical_data_eda_summary",
            "TASK24 cohort summary declares train-only target scope and covariate-only validation/test coverage.",
            "Retain as the TASK24 snapshot summary; corrected T00 calculations in Phase2D are the current anchor.",
        )
    if "offline_avm_" in path or "/v040_" in path or "/v1_13_" in path or "/v1_14_" in path:
        return (
            "historical_offline_or_regional_summary",
            "Historical crawl summary; scope must be read from its evaluation_scope/input fields and may be city-filtered.",
            "Retain as historical context only; do not pool regional runs or compare as if they shared a cohort.",
        )
    return "unclassified_candidate", "Path terms alone do not establish artifact purpose.", "UNKNOWN_UNRESOLVED; do not reuse findings."


def _brief_payload(path: Path, relative: str) -> dict[str, Any]:
    brief: dict[str, Any] = {}
    if path.suffix.lower() == ".json":
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"parse_status": "unreadable_or_invalid_json"}
        if isinstance(value, dict):
            brief["schema_version"] = value.get("schema_version")
            brief["task_id"] = value.get("task_id")
            brief["run_id"] = value.get("run_id")
            brief["evaluation_scope"] = value.get("evaluation_scope")
            brief["input"] = value.get("input")
            brief["input_rows"] = value.get("input_rows")
            brief["rows"] = value.get("rows")
            brief["filtered_rows"] = value.get("filtered_rows")
            brief["clean_candidates"] = value.get("clean_candidates")
            brief["model_ready_rows"] = value.get("model_ready_rows")
            brief["city_filter"] = value.get("city_filter")
            brief["trusted_time_only"] = value.get("trusted_time_only")
            brief["status"] = value.get("status")
            brief["counts"] = value.get("counts")
            brief["key_findings"] = value.get("key_findings")
            brief["decision"] = value.get("decision")
            brief["limitations_path"] = value.get("limitations_path")
            if isinstance(value.get("figures"), list):
                brief["figures"] = [
                    {
                        key: figure.get(key)
                        for key in ("figure_id", "title", "partition", "n", "table_path")
                        if key in figure
                    }
                    for figure in value["figures"]
                    if isinstance(figure, dict)
                ]
            brief["top_level_keys"] = sorted(value)[:80]
            brief["parse_status"] = "parsed_metadata_only"
        elif isinstance(value, list):
            brief.update(parse_status="parsed_list_metadata_only", list_length=len(value))
        else:
            brief.update(parse_status="parsed_scalar_metadata_only", value_type=type(value).__name__)
    elif path.suffix.lower() == ".csv":
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                first = stream.readline().rstrip("\r\n")
            brief.update(parse_status="header_only", header=first[:2000])
        except (OSError, UnicodeDecodeError):
            brief["parse_status"] = "unreadable_header"
    else:
        brief["parse_status"] = "hash_and_path_only"
    return brief


def main() -> None:
    inventory_path = ROOT / INVENTORY
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    candidates = inventory["broader_report_tree_census"]["candidate_path_index"]
    by_hash: dict[str, list[str]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    parse_counts: Counter[str] = Counter()
    historical_content_groups = 0
    for candidate in candidates:
        relative = candidate["path"]
        path = ROOT / Path(relative)
        family, rationale, decision = _family(relative)
        family_counts[family] += 1
        if not path.is_file():
            records.append({**candidate, "family": family, "rationale": rationale, "decision": decision, "availability": "missing_or_nonfile"})
            continue
        digest = _sha(path)
        by_hash[digest].append(relative)
        payload = _brief_payload(path, relative)
        parse_counts[payload.get("parse_status", "not_checked")] += 1
        if family in {
            "historical_data_eda",
            "historical_data_eda_refresh",
            "historical_data_eda_figures",
            "historical_data_eda_summary",
            "pinned_historical_data_eda",
            "historical_offline_or_regional_summary",
        }:
            historical_content_groups += 1
        records.append(
            {
                **candidate,
                "family": family,
                "rationale": rationale,
                "decision": decision,
                "sha256_fresh": digest,
                "payload_metadata": payload,
                "review_status": "metadata_and_hash_triage; not substantive reanalysis",
            }
        )
    duplicate_group_id = {digest: f"sha256:{digest}" for digest, paths in by_hash.items() if len(paths) > 1}
    for record in records:
        digest = record.get("sha256_fresh")
        if digest in duplicate_group_id:
            record["exact_duplicate_group"] = duplicate_group_id[digest]
            record["exact_duplicate_paths"] = by_hash[digest]
    duplicate_groups = sum(1 for paths in by_hash.values() if len(paths) > 1)
    output = {
        "schema_version": "phase2d_historical_eda_triage.v1",
        "source_inventory": str(INVENTORY).replace("\\", "/"),
        "candidate_count": len(candidates),
        "family_counts": dict(sorted(family_counts.items())),
        "candidate_files_hashed": sum(len(paths) for paths in by_hash.values()),
        "unique_sha256_count": len(by_hash),
        "exact_duplicate_group_count": duplicate_groups,
        "exact_duplicate_extra_copy_count": sum(len(paths) - 1 for paths in by_hash.values() if len(paths) > 1),
        "payload_parse_status_counts": dict(sorted(parse_counts.items())),
        "historical_eda_family_file_count_including_copies": historical_content_groups,
        "review_limit": "This pass triages all indexed paths, exact byte duplicates and parseable top-level JSON/CSV metadata. It does not reproduce old EDA, validate its source data, or infer unrecorded decisions. The 36-file pinned core-v4 bundle remains the only broad image/table content review in this task.",
        "files": records,
    }
    target = ROOT / OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in output if key != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
