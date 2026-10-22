"""Index and scope-review the pinned EDA core-v4 plots and tables."""

# The static scope descriptors intentionally use complete reviewer-facing sentences.
# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

BUNDLE_REL = Path("reports/avm/coordination_v115/eda_core_v4/run_20261006T085744Z")
OUTPUT_REL = Path("reports/avm/phase2d_data_eda/run_20261011/eda_v1")
PHASE2D_RUN_REL = Path("reports/avm/phase2d_data_eda/run_20261011")

CATEGORY_TEXT = {
    "A": {
        "purpose": "scope, inputs, cohort and join reconciliation",
        "finding": "The pinned bundle declares the B cohort of 6,263 rows and fixed partition counts 4,072/949/1,242; candidate source has 11,495 records.",
        "decision": "retain as a historical scope and provenance index",
        "gap": "counts align with corrected T00 but the audit does not claim ID-level equality with the current anchor",
        "interpretation": "scope evidence only; not proof of current pipeline reproduction",
    },
    "B": {
        "purpose": "train-B asking-price and derived recorded-area price summaries by city/district",
        "finding": "Train-B median asking price is 3.95b VND; city medians differ, with Hanoi highest at n>=30 and Binh Dinh lowest at n>=30.",
        "decision": "retain as target-only train descriptive analysis",
        "gap": "asking prices are not transactions; recorded area basis/unit semantics are not independently reconciled",
        "interpretation": "descriptive city heterogeneity can reflect composition, area, project and selection differences; not a city causal effect",
    },
    "C": {
        "purpose": "area, bedroom, bathroom, categorical and train-only structural distributions",
        "finding": "B has 393 missing bedrooms and 576 missing bathrooms; area is present for all 4,072 train-B rows.",
        "decision": "retain distributions and the train-A-derived bins with their original scope labels",
        "gap": "old candidate snapshot, not a newly computed corrected-T00 field stage map",
        "interpretation": "distribution summaries describe the records; they do not validate individual measurements",
    },
    "D": {
        "purpose": "field, city and partition missingness and withholding patterns",
        "finding": "Train-B district missingness is 130/4,072; B includes train observations absent from A because district/bedroom/bathroom values are missing.",
        "decision": "retain as historical fieldwise missingness diagnostics",
        "gap": "does not establish per-row parser or policy cause; use Phase 2D stage-linked audit for those reasons",
        "interpretation": "missingness is not a quality verdict and should not be converted to zero",
    },
    "E": {
        "purpose": "city-share, selected-covariate distribution and missingness drift across fixed splits",
        "finding": "The summary records no warnings under its configured city-share, area-median-ratio or missingness thresholds.",
        "decision": "retain as train-versus-validation/test covariate-only diagnostics",
        "gap": "threshold checks are diagnostic only and do not establish future-time stability",
        "interpretation": "split differences are descriptive; they do not justify test-target inspection or model changes",
    },
    "F": {
        "purpose": "project linkage, support, concentration and cluster/listing structure",
        "finding": "The historical bundle reports project metadata joins and support by partition and train-B project concentration.",
        "decision": "retain as source/linkage and support inventory",
        "gap": "project identifiers in this exploratory bundle are not identical evidence of a current T00 donor pool",
        "interpretation": "support counts are cohort-specific; repeated listings/clusters are not automatically data errors",
    },
    "G": {
        "purpose": "candidate/source quality classes, crosswalk and exception summaries",
        "finding": "The historical bundle retains 829 core-only exceptions and reports their original quality labels.",
        "decision": "retain as a review queue; do not relabel or exclude records from this summary alone",
        "gap": "no row-level source proof is re-adjudicated by this inventory",
        "interpretation": "quarantine/proxy labels describe an existing policy classification, not a verified listing defect",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _category(name: str) -> str:
    lower = name.casefold()
    if name in {"manifest.json", "eda_summary.json", "eda_core.py"} or lower in {
        "train_a_b_counts_missingness.csv",
        "cluster_listing_observation_counts.csv",
    }:
        return "A"
    if "price" in lower or "per_sqm" in lower:
        return "B"
    if lower.startswith("drift_") or name in {
        "05_b_city_share_by_partition.png",
        "07_covariate_drift_by_partition.png",
    }:
        return "E"
    if (
        lower.startswith("project_")
        or name == "08_project_support_and_candidate_quality.png"
    ):
        return "F"
    if (
        any(token in lower for token in ("missing", "withheld", "exception"))
        or name == "06_missingness_city_partition.png"
    ):
        return "D"
    if any(token in lower for token in ("quality", "crosswalk", "source_quality")):
        return "G"
    return "C"


def _file_metadata(path: Path, rel: str) -> dict[str, Any]:
    item: dict[str, Any] = {
        "path": rel,
        "category": _category(path.name),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }
    if path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            item["columns"] = next(reader, [])
            item["data_rows"] = sum(1 for _ in reader)
    elif path.suffix.casefold() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        item["top_level_keys"] = sorted(value) if isinstance(value, dict) else None
    elif path.suffix.casefold() == ".png":
        item["figure_variables"] = {
            "01_train_b_price_by_city.png": [
                "asking_price_vnd",
                "city_source_label",
                "train_B",
            ],
            "02_train_b_price_per_sqm_by_city.png": [
                "asking_price_vnd / area_m2",
                "city_source_label",
                "train_B",
            ],
            "03_train_b_price_by_city_district.png": [
                "asking_price_vnd",
                "city_source_label",
                "district_source_label",
                "train_B",
            ],
            "04_train_b_covariates.png": [
                "area_m2",
                "bedrooms",
                "bathrooms",
                "train_B",
            ],
            "05_b_city_share_by_partition.png": [
                "city_source_label",
                "partition",
                "cohort_B",
            ],
            "06_missingness_city_partition.png": [
                "field missingness",
                "city_source_label",
                "partition",
                "cohort_B",
            ],
            "07_covariate_drift_by_partition.png": [
                "selected covariate drift",
                "partition",
                "cohort_B",
            ],
            "08_project_support_and_candidate_quality.png": [
                "project support",
                "candidate quality classes",
                "partition",
            ],
        }.get(path.name, [])
    return item


def build(root: Path) -> dict[str, Any]:
    bundle = root / BUNDLE_REL
    summary = json.loads((bundle / "eda_summary.json").read_text(encoding="utf-8"))
    files = []
    for path in sorted(bundle.iterdir()):
        if not path.is_file():
            continue
        item = _file_metadata(path, path.relative_to(root).as_posix())
        item.update(CATEGORY_TEXT[item["category"]])
        item["review_status"] = "content_and_metadata_reviewed_in_pinned_run"
        item["keep"] = "retain with original historical scope label"
        files.append(item)
    grouped = {
        category: {
            **CATEGORY_TEXT[category],
            "assets": [item["path"] for item in files if item["category"] == category],
            "asset_count": sum(item["category"] == category for item in files),
        }
        for category in CATEGORY_TEXT
    }
    all_report_files = [
        path
        for path in (root / "reports/avm").rglob("*")
        if path.is_file()
        and not path.relative_to(root).as_posix().startswith(
            PHASE2D_RUN_REL.as_posix() + "/"
        )
    ]
    eda_name_files = [
        path for path in all_report_files if "eda" in path.name.casefold()
    ]
    keyword_files = [
        path
        for path in all_report_files
        if re.search(r"(?i)(eda|drift|missingness|covariate|plot|figure)", str(path))
    ]
    reviewed_paths = {item["path"] for item in files}
    candidate_path_index = []
    for path in sorted(keyword_files):
        relative = path.relative_to(root).as_posix()
        if relative in reviewed_paths:
            candidate_path_index.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "extension": path.suffix.casefold(),
                    "filename_keyword_hints": [
                        key
                        for key in (
                            "eda",
                            "drift",
                            "missingness",
                            "covariate",
                            "plot",
                            "figure",
                        )
                        if key in path.as_posix().casefold()
                    ],
                    "purpose": CATEGORY_TEXT[
                        next(
                            item["category"]
                            for item in files
                            if item["path"] == relative
                        )
                    ]["purpose"],
                    "finding": CATEGORY_TEXT[
                        next(
                            item["category"]
                            for item in files
                            if item["path"] == relative
                        )
                    ]["finding"],
                    "decision": "retain with original historical scope label",
                    "keep": "yes; metadata and content indexed in the pinned-run inventory",
                    "gap": CATEGORY_TEXT[
                        next(
                            item["category"]
                            for item in files
                            if item["path"] == relative
                        )
                    ]["gap"],
                    "interpretation": CATEGORY_TEXT[
                        next(
                            item["category"]
                            for item in files
                            if item["path"] == relative
                        )
                    ]["interpretation"],
                    "review_status": "content_and_metadata_reviewed_in_pinned_run",
                }
            )
        else:
            candidate_path_index.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "extension": path.suffix.casefold(),
                    "filename_keyword_hints": [
                        key
                        for key in (
                            "eda",
                            "drift",
                            "missingness",
                            "covariate",
                            "plot",
                            "figure",
                        )
                        if key in path.as_posix().casefold()
                    ],
                    "purpose": "UNKNOWN_UNREVIEWED_PATH_ONLY",
                    "finding": "UNKNOWN_CONTENT_NOT_REVIEWED",
                    "decision": "do not reuse reported findings until the parent artifact and cohort are verified",
                    "keep": "yes; retain as an inventory pointer only",
                    "gap": "content, scope, target safety, cohort and lineage not inspected for this candidate",
                    "interpretation": "filename/path match is not evidence that this is a data-EDA result",
                    "review_status": "path_only_not_content_reviewed",
                }
            )
    excluded_examples = [
        {
            "pattern": "reports/avm/offline_avm_*_eda.json",
            "count": sum(
                path.name.startswith("offline_avm_") and "_eda" in path.name
                for path in eda_name_files
            ),
            "reason": "repeated intermediate offline EDA summaries; not the full pinned core-v4 plot/table bundle",
        },
        {
            "pattern": "reports/avm/coordination_v115/eda_error_f0_v1/**",
            "count": sum(
                "eda_error_f0_v1" in path.as_posix() for path in all_report_files
            ),
            "reason": "model-error and residual diagnostics; excluded from pure data EDA",
        },
        {
            "pattern": "reports/avm/coordination_v115/luna_delivery/TASK_04*_eda/**",
            "count": sum(
                "TASK_04" in path.as_posix() and "eda" in path.as_posix().casefold()
                for path in all_report_files
            ),
            "reason": "historical task or OOF/error-focused bundles with differing scopes",
        },
        {
            "pattern": "reports/avm/v1_13_* and v1_14_*",
            "count": sum(
                re.search(r"reports/avm/v1_(?:13|14)_", path.as_posix()) is not None
                for path in all_report_files
            ),
            "reason": "older city/regional snapshots, not the corrected-T00 anchor",
        },
        {
            "pattern": "reports/avm/**/TASK27*/generated/eda24_vietnamese/**",
            "count": sum(
                "eda24_vietnamese" in path.as_posix() for path in all_report_files
            ),
            "reason": "presentation-generated figures, not an independently pinned data-analysis run",
        },
    ]
    return {
        "schema_version": "avm.phase2d-eda-v1-audit.v1",
        "bundle_path": BUNDLE_REL.as_posix(),
        "bundle_scope": summary["scope"],
        "bundle_run_id": summary["run_id"],
        "bundle_status": summary["status"],
        "inventory_completeness": {
            "files_scanned_in_pinned_run_directory": len(files),
            "files_indexed_and_reviewed": len(files),
            "png_count": sum(item["path"].endswith(".png") for item in files),
            "csv_count": sum(item["path"].endswith(".csv") for item in files),
            "other_count": sum(
                not item["path"].endswith((".png", ".csv")) for item in files
            ),
            "scope_limit": "Complete only for the pinned eda_core_v4 run directory; unrelated reports and model/reference diagnostics are excluded.",
            "excluded": [
                "Phase 2B reference audit",
                "Phase 2C variability report",
                "OOF/model error diagnostics",
                "unrelated EDA runs outside this pinned directory",
            ],
        },
        "broader_report_tree_census": {
            "scope": "file/path census only; contents are not claimed reviewed",
            "reports_avm_files": len(all_report_files),
            "files_by_extension": dict(
                sorted(
                    Counter(
                        path.suffix.casefold() or "[no_extension]"
                        for path in all_report_files
                    ).items()
                )
            ),
            "eda_in_filename_count": len(eda_name_files),
            "eda_drift_missingness_covariate_plot_figure_path_keyword_count": len(
                keyword_files
            ),
            "reviewed_in_depth_file_count": len(files),
            "reviewed_run_directory": BUNDLE_REL.as_posix(),
            "candidate_path_index_count": len(candidate_path_index),
            "candidate_path_index": candidate_path_index,
            "excluded_examples": excluded_examples,
            "interpretation": "The wider reports tree has many intermediate, repeated, regional, OOF/model-error and presentation artifacts; only the pinned core-v4 EDA run was field/table-level audited here. Counts must not be read as a claim that every broader artifact has been substantively reviewed.",
        },
        "historical_counts": summary["counts"],
        "historical_target_scope": summary["target_scope"],
        "historical_drift_warnings": summary["drift_warnings"],
        "historical_limitations": summary["limitations"],
        "categories_A_to_G": grouped,
        "files": files,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / OUTPUT_REL
    out.mkdir(parents=True, exist_ok=True)
    inventory = build(root)
    (out / "inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(inventory["inventory_completeness"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
