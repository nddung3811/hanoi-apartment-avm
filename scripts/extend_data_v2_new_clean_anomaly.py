"""Append supplementary matched price-area and outer-fit donor diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports/avm/data_v2/run_20261012"
COHORT = RUN / "candidate_attempt_004"
FIT = RUN / "baseline_quality_exclusion_attempt_002/candidate_attempt_001"
QUALITY = RUN / "quality_exclusion_attempt_001"
OUT = ROOT / "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002"
SEM = __import__("re").compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')
PINS = {
    COHORT
    / "cohort_manifest.json": "a26754e3c46bb6f0c2ff60826ca83890019851a92675e714e2899efd6a380910",
    COHORT
    / "development_rows.jsonl": "14a7de02fb5432a4fb4ebd257cbf42bd51216cee66730773980912273465aaff",
    COHORT
    / "fold_assignments.jsonl": "3d970b658cf293491cd0da3dfef377ff39601d3f51e95e726899b63c3d274bfc",
    FIT
    / "fit_manifest.json": "bd7ab347028b9ac197accad4492290b76a66c871561ba4f023791721c14871b6",
    FIT
    / "scored_oof_train_only.jsonl": "bf861a34edf931cf7650544c828962e5a5ea472f7d511120f5f4c4a75547bab5",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def q(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p10": float(np.quantile(values, 0.10)) if values else None,
        "p90": float(np.quantile(values, 0.90)) if values else None,
    }


def cluster_bootstrap(
    pairs: list[dict], field: str, *, seed: int = 42, n_boot: int = 2000
) -> dict:
    by_project: dict[str, list[dict]] = defaultdict(list)
    for row in pairs:
        by_project[row["project_id"]].append(row)
    projects = sorted(by_project)
    if not projects:
        return {"project_clusters": 0, "ci95": None}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sampled = rng.choice(projects, size=len(projects), replace=True)
        values = [row[field] for project in sampled for row in by_project[str(project)]]
        draws.append(float(np.mean(values)))
    return {
        "project_clusters": len(projects),
        "resamples": n_boot,
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "method": "percentile cluster bootstrap by matched query project_id; repeated controls remain in project cluster",
        "limitations": "does not propagate shared outer-fit/model/fold uncertainty; descriptive conditional on this deterministic matched set",
    }


def main() -> None:
    if not OUT.is_dir():
        raise FileNotFoundError("base_attempt_002_missing")
    for path, expected in PINS.items():
        if sha(path) != expected:
            raise ValueError(f"input_pin_mismatch:{path.relative_to(ROOT)}")
    rows = jsonl(COHORT / "development_rows.jsonl")
    ids = {r["observation_id"] for r in rows}
    if len(rows) != 8035 or len(ids) != 8035:
        raise ValueError("cohort_dev_identity_count")
    folds = {
        r["observation_id"]: r["fold_id"]
        for r in jsonl(COHORT / "fold_assignments.jsonl")
    }
    scored = {
        r["observation_id"]: r for r in jsonl(FIT / "scored_oof_train_only.jsonl")
    }
    if set(folds) != ids or set(scored) != ids:
        raise ValueError("dev_identity_alignment")
    ledger: dict[str, dict] = {}
    seen: set[str] = set()
    with (QUALITY / "flag_disposition_all_dev.jsonl").open("rb") as f:
        for raw in f:
            match = SEM.search(raw)
            if not match:
                raise ValueError("sidecar_identity_missing")
            oid = match.group(1).decode("utf-8")
            if oid not in ids:
                continue
            if oid in seen:
                raise ValueError("sidecar_duplicate_dev_id")
            seen.add(oid)
            ledger[oid] = json.loads(raw)
    if seen != ids:
        raise ValueError("sidecar_dev_coverage")
    data = {r["observation_id"]: r for r in rows}
    import csv

    with (OUT / "same_project_area_bed_bath_matches.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        matches = list(csv.DictReader(f))
    for m in matches:
        if m["query_id"] not in ids or m["control_id"] not in ids:
            raise ValueError("match_non_dev_id")

    ref: dict[str, dict] = {}
    fm = json.loads((FIT / "fit_manifest.json").read_text(encoding="utf-8"))
    fold_fit_rows: dict[int, list[dict]] = {}
    for fold in fm["folds"]:
        state = joblib.load(FIT / fold["scope_state_path"])
        for oid, r in zip(
            state["query_observation_ids"], state["query_references"], strict=True
        ):
            ref[oid] = dict(r)
        fit_ids = set(state["fit_observation_ids"])
        fold_fit_rows[fold["fold_id"]] = [data[oid] for oid in fit_ids]
    if set(ref) != ids:
        raise ValueError("reference_identity_coverage")

    enriched = []
    group_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for m in matches:
        qrow, crow = data[m["query_id"]], data[m["control_id"]]
        qtarget, ctarget = (
            float(scored[m["query_id"]]["target_vnd"]),
            float(scored[m["control_id"]]["target_vnd"]),
        )
        qpred, cpred = (
            float(scored[m["query_id"]]["prediction_vnd"]),
            float(scored[m["control_id"]]["prediction_vnd"]),
        )
        qarea, carea = float(qrow["area_m2"]), float(crow["area_m2"])
        r_q = math.log(float(ref[m["query_id"]]["baseline_total_price_vnd"]) / qtarget)
        r_c = math.log(
            float(ref[m["control_id"]]["baseline_total_price_vnd"]) / ctarget
        )
        f_q, f_c = math.log(qpred / qtarget), math.log(cpred / ctarget)
        pp_gap = math.log((qtarget / qarea) / (ctarget / carea))
        qrow_out = {
            "control_group": m["control_group"],
            "query_id": m["query_id"],
            "control_id": m["control_id"],
            "project_id": m["query_project_id"],
            "query_cluster": qrow["property_cluster_id"],
            "control_cluster": crow["property_cluster_id"],
            "query_fold": folds[m["query_id"]],
            "control_fold": folds[m["control_id"]],
            "abs_log_area_gap": abs(math.log(qarea / carea)),
            "query_asking_price_per_recorded_sqm_vnd": qtarget / qarea,
            "control_asking_price_per_recorded_sqm_vnd": ctarget / carea,
            "query_minus_control_log_price_per_sqm": pp_gap,
            "geometric_price_per_sqm_ratio": math.exp(pp_gap),
            "reference_log_residual_R_query": r_q,
            "reference_log_residual_R_control": r_c,
            "reference_log_residual_R_gap": r_q - r_c,
            "final_log_residual_F_query": f_q,
            "final_log_residual_F_control": f_c,
            "final_log_residual_F_gap": f_q - f_c,
        }
        enriched.append(qrow_out)
        group = m["control_group"]
        for key in (
            "query_minus_control_log_price_per_sqm",
            "reference_log_residual_R_gap",
            "final_log_residual_F_gap",
        ):
            group_values[group][key].append(qrow_out[key])

    match_summary = {}
    for group in ("old_overlap", "new_proxy"):
        pairs = [r for r in enriched if r["control_group"] == group]
        match_summary[group] = {
            "n_pairs": len(pairs),
            "query_unique_clusters": len({r["query_cluster"] for r in pairs}),
            "control_unique_clusters": len({r["control_cluster"] for r in pairs}),
            "query_projects": len({r["project_id"] for r in pairs}),
            "reused_control_rows": sum(
                n - 1 for n in Counter(r["control_id"] for r in pairs).values() if n > 1
            ),
            "mean_median_quantiles": {
                key: q(vals) for key, vals in group_values[group].items()
            },
            "query_R_mean_log_residual": statistics.mean(
                r["reference_log_residual_R_query"] for r in pairs
            ),
            "control_R_mean_log_residual": statistics.mean(
                r["reference_log_residual_R_control"] for r in pairs
            ),
            "query_F_mean_log_residual": statistics.mean(
                r["final_log_residual_F_query"] for r in pairs
            ),
            "control_F_mean_log_residual": statistics.mean(
                r["final_log_residual_F_control"] for r in pairs
            ),
            "project_cluster_bootstrap": {
                key: cluster_bootstrap(pairs, key, seed=42 + i)
                for i, key in enumerate(
                    (
                        "query_minus_control_log_price_per_sqm",
                        "reference_log_residual_R_gap",
                        "final_log_residual_F_gap",
                    )
                )
            },
        }

    # Per query, count raw same-project donors from each established group in its outer fit.
    donor_rows = []
    covered = [
        r
        for r in rows
        if ledger[r["observation_id"]]["population_group"] == "new_clean"
    ]
    for qrow in covered:
        project = qrow.get("project_id")
        fit_rows = fold_fit_rows[folds[qrow["observation_id"]]]
        donors = [r for r in fit_rows if project and r.get("project_id") == project]
        donor_counts = {}
        for group in ("old_overlap", "new_clean", "new_proxy"):
            selected = [
                r
                for r in donors
                if ledger[r["observation_id"]]["population_group"] == group
            ]
            donor_counts[f"{group}_rows"] = len(selected)
            donor_counts[f"{group}_clusters"] = len(
                {r["property_cluster_id"] for r in selected}
            )
        donor_rows.append(
            {
                "observation_id": qrow["observation_id"],
                "project_id": project,
                "fold": folds[qrow["observation_id"]],
                "same_project_outer_fit_rows": len(donors),
                "same_project_outer_fit_clusters": len(
                    {r["property_cluster_id"] for r in donors}
                ),
                **donor_counts,
            }
        )

    # Group-level support, explicitly conditional on known query project.
    donor_summary = {}
    for group in ("new_clean",):
        subset = [
            r
            for r in donor_rows
            if ledger[r["observation_id"]]["population_group"] == group
        ]
        donor_summary[group] = {
            "query_rows": len(subset),
            "known_query_project_rows": sum(bool(r["project_id"]) for r in subset),
            "outer_fit_same_project_rows_zero": sum(
                r["same_project_outer_fit_rows"] == 0 for r in subset
            ),
            "outer_fit_same_project_clusters_zero": sum(
                r["same_project_outer_fit_clusters"] == 0 for r in subset
            ),
            "median_same_project_fit_rows": statistics.median(
                r["same_project_outer_fit_rows"] for r in subset
            ),
            "median_same_project_fit_clusters": statistics.median(
                r["same_project_outer_fit_clusters"] for r in subset
            ),
            "median_fit_donor_group_counts": {
                g: {
                    "rows": statistics.median(r[f"{g}_rows"] for r in subset),
                    "clusters": statistics.median(r[f"{g}_clusters"] for r in subset),
                }
                for g in ("old_overlap", "new_clean", "new_proxy")
            },
        }

    supplement = {
        "schema_version": "avm.round2-extension.new-clean-anomaly-supplement.v1",
        "status": "DEV_ONLY_MATCHED_PRICE_AREA_AND_OUTER_FIT_DONOR_SUPPORT",
        "input_sha256": {
            str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
            for p in [
                *PINS,
                QUALITY / "flag_disposition_all_dev.jsonl",
                OUT / "same_project_area_bed_bath_matches.csv",
            ]
        },
        "definitions": {
            "R": "saved hierarchical reference anchor log residual ln(reference_baseline_total_price / actual asking_price)",
            "F": "saved final OOF model log residual ln(prediction_vnd / actual asking_price)",
            "matched_ppsqm": "ln((asking_price/recorded_area)_new_clean / (asking_price/recorded_area)_control); this uses targets only after covariate-only matching has been fixed",
            "outer_fit_donor_groups": "same project_id query and training rows in the query fold's saved fit scope, categorized by the pre-existing DEV disposition sidecar; counts do not imply those rows all contributed to hierarchical median after representative-cluster deduplication",
            "matching": "inherits 1:1-with-replacement exact project, bedrooms and bathrooms plus abs log-area caliper 0.10 from saved deterministic match table",
        },
        "matched_log_price_area_and_R_F": match_summary,
        "outer_fit_same_project_donor_support": donor_summary,
        "limitations": [
            "matched recorded-area PPSQM is an asking-price/recorded-area contrast, not verified transaction value or proof of area-basis comparability",
            "matches have project-level dependence and reused controls; bootstrap resamples query projects and is descriptive conditional on deterministic matches",
            "bootstrap does not include shared folds/model uncertainty",
            "donor group counts are distinct from reference support/fallback and do not prove causal influence on predictions",
        ],
    }
    supplement_path = OUT / "matched_price_area_and_R_F_supplement.json"
    if supplement_path.exists():
        raise FileExistsError("supplement_exists_preserve_and_increment")
    supplement_path.write_text(
        json.dumps(supplement, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    import csv

    donor_path = OUT / "outer_fit_same_project_donor_support.csv"
    if donor_path.exists():
        raise FileExistsError("donor_support_exists_preserve_and_increment")
    with donor_path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(donor_rows[0]))
        writer.writeheader()
        writer.writerows(donor_rows)
    enriched_path = OUT / "matched_price_area_and_R_F_rows.csv"
    if enriched_path.exists():
        raise FileExistsError("matched_rows_exists_preserve_and_increment")
    with enriched_path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(enriched[0]))
        writer.writeheader()
        writer.writerows(enriched)
    receipt = {
        "status": "PASS",
        "input_pins_verified": "5/5 frozen inputs; exact DEV sidecar whitelist 8,035/8,035; heldout decoded 0",
        "matched_rows": len(enriched),
        "new_outputs_sha256": {
            p.name: sha(p) for p in (supplement_path, donor_path, enriched_path)
        },
        "base_attempt_002_analysis_and_receipt_modified": False,
        "model_fits": 0,
    }
    receipt_path = OUT / "supplement_receipt.json"
    if receipt_path.exists():
        raise FileExistsError("supplement_receipt_exists_preserve_and_increment")
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "matched": match_summary,
                "donors": donor_summary,
                "hashes": receipt["new_outputs_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
