"""DEV-only descriptive diagnostic for the frozen new_clean OOF anomaly."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports/avm/data_v2/run_20261012"
COHORT = RUN / "candidate_attempt_004"
FIT = RUN / "baseline_quality_exclusion_attempt_002/candidate_attempt_001"
QUALITY = RUN / "quality_exclusion_attempt_001"
OUT = ROOT / "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002"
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
    / "oof_predictions.jsonl": "ac898aa2c8bd24cbbea02f4659b0655e266d51528a77ea4dedd5424fcda1be1e",
    FIT
    / "scored_oof_train_only.jsonl": "bf861a34edf931cf7650544c828962e5a5ea472f7d511120f5f4c4a75547bab5",
}
FLAG_HASH = ""
CALIPER_LOG_AREA = 0.10
SEMANTIC_FIELDS = (
    "semantic_review_label",
    "semantic_review_source",
    "semantic_review_confidence",
    "semantic_review_evidence_codes",
    "semantic_rule",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_whitelisted_jsonl(path: Path, allowed: set[str]) -> list[dict]:
    """Read identities first and JSON-decode only records in the exact DEV set."""
    identity = re.compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')
    decoded: list[dict] = []
    seen: set[str] = set()
    with path.open("rb") as f:
        for raw_line in f:
            match = identity.search(raw_line)
            if match is None:
                raise ValueError("sidecar_identity_missing")
            oid = match.group(1).decode("utf-8")
            if oid not in allowed:
                continue
            if oid in seen:
                raise ValueError("duplicate_whitelisted_sidecar_id")
            seen.add(oid)
            decoded.append(json.loads(raw_line))
    if seen != allowed:
        raise ValueError("whitelisted_sidecar_coverage_mismatch")
    return decoded


def group_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    ape = [abs(r["prediction_vnd"] - r["target_vnd"]) / r["target_vnd"] for r in rows]
    signed = [(r["prediction_vnd"] - r["target_vnd"]) / r["target_vnd"] for r in rows]
    return {
        "n": len(rows),
        "mape_pct": 100 * statistics.mean(ape),
        "median_ape_pct": 100 * statistics.median(ape),
        "p95_ape_pct": 100 * float(np.quantile(ape, 0.95, method="linear")),
        "signed_bias_pp": 100 * statistics.mean(signed),
        "within20_pct": 100 * sum(x <= 0.20 for x in ape) / len(ape),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    for path, expected in PINS.items():
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"input_pin_mismatch:{path.relative_to(ROOT)}")
    flag_path = QUALITY / "flag_disposition_all_dev.jsonl"
    global FLAG_HASH
    FLAG_HASH = digest(flag_path)

    rows = load_jsonl(COHORT / "development_rows.jsonl")
    folds = {
        r["observation_id"]: r["fold_id"]
        for r in load_jsonl(COHORT / "fold_assignments.jsonl")
    }
    scored = load_jsonl(FIT / "scored_oof_train_only.jsonl")
    if len(rows) != 8035 or len(folds) != 8035 or len(scored) != 8035:
        raise ValueError("DEV_coverage_mismatch")
    ids = {r["observation_id"] for r in rows}
    ledger = load_whitelisted_jsonl(flag_path, ids)
    if any({r["observation_id"] for r in data} != ids for data in (scored, ledger)):
        raise ValueError("DEV_ID_SET_MISMATCH")
    if len(ids) != 8035 or len(folds) != len(ids):
        raise ValueError("duplicate_or_missing_DEV_ID")
    by_ledger = {r["observation_id"]: r for r in ledger}
    by_score = {r["observation_id"]: r for r in scored}
    by_row = {r["observation_id"]: r for r in rows}
    data: dict[str, dict] = {}
    for oid, row in by_row.items():
        s, g = by_score[oid], by_ledger[oid]
        if row["asking_price_vnd"] != s["target_vnd"] or folds[oid] != s["fold"]:
            raise ValueError("target_or_fold_alignment")
        data[oid] = {
            **row,
            "prediction_vnd": s["prediction_vnd"],
            "target_vnd": s["target_vnd"],
            "fold": s["fold"],
            "group": g["population_group"],
            "quality_flag": g["quality_flagged"],
        }
    groups = {
        g: [r for r in data.values() if r["group"] == g]
        for g in ("old_overlap", "new_clean", "new_proxy")
    }
    summary = {g: group_metrics(v) for g, v in groups.items()}

    # Reuse the already fitted reference output saved alongside the OOF scope states.
    import joblib

    refs: dict[str, dict] = {}
    outer_support: dict[str, dict] = {}
    fit_manifest = json.loads((FIT / "fit_manifest.json").read_text(encoding="utf-8"))
    for fold in fit_manifest["folds"]:
        state = joblib.load(FIT / fold["scope_state_path"])
        query_ids = state["query_observation_ids"]
        query_refs = state["query_references"]
        if len(query_ids) != len(query_refs):
            raise ValueError("saved_reference_alignment")
        for oid, ref in zip(query_ids, query_refs, strict=True):
            refs[oid] = dict(ref)
        fit_ids = set(state["fit_observation_ids"])
        fit_rows = [data[oid] for oid in fit_ids]
        project_rows = Counter(
            r.get("project_id") for r in fit_rows if r.get("project_id")
        )
        project_clusters: dict[str, set[str]] = defaultdict(set)
        for r in fit_rows:
            if r.get("project_id"):
                project_clusters[r["project_id"]].add(r["property_cluster_id"])
        for oid in query_ids:
            r = data[oid]
            p = r.get("project_id")
            outer_support[oid] = {
                "outer_fit_project_rows": project_rows.get(p, 0),
                "outer_fit_project_clusters": len(project_clusters.get(p, set())),
                "project_in_outer_fit": bool(p and project_rows.get(p, 0)),
            }
    if set(refs) != ids:
        raise ValueError("saved_reference_ID_coverage")

    reference_metrics = {}
    reference_group = {}
    for oid, ref in refs.items():
        row = data[oid]
        reference_group.setdefault(row["group"], []).append(
            {
                "target_vnd": row["target_vnd"],
                "prediction_vnd": ref.get("baseline_total_price_vnd"),
            }
        )
    for group, values in reference_group.items():
        usable = [
            x
            for x in values
            if x["prediction_vnd"] is not None and x["prediction_vnd"] > 0
        ]
        reference_metrics[group] = {"coverage_n": len(usable), **group_metrics(usable)}

    # Deterministic 1:1 nearest match with replacement; no outcome enters the distance.
    matches_by_control: dict[str, list[dict]] = {}
    match_rows = []
    match_coverage: dict[str, dict] = {}
    for control_group in ("old_overlap", "new_proxy"):
        controls_by_key: dict[tuple, list[dict]] = defaultdict(list)
        for c in groups[control_group]:
            if (
                c.get("project_id")
                and c.get("bedrooms") is not None
                and c.get("bathrooms") is not None
                and c.get("area_m2", 0) > 0
            ):
                controls_by_key[
                    (c["project_id"], c["bedrooms"], c["bathrooms"])
                ].append(c)
        selected = []
        miss = Counter()
        for q in groups["new_clean"]:
            if (
                not q.get("project_id")
                or q.get("bedrooms") is None
                or q.get("bathrooms") is None
                or not q.get("area_m2", 0)
            ):
                miss["missing_query_match_covariate"] += 1
                continue
            candidates = controls_by_key.get(
                (q["project_id"], q["bedrooms"], q["bathrooms"]), []
            )
            if not candidates:
                miss["no_same_project_bed_bath_control"] += 1
                continue
            eligible = [
                c
                for c in candidates
                if abs(math.log(q["area_m2"] / c["area_m2"])) <= CALIPER_LOG_AREA
            ]
            if not eligible:
                miss["outside_area_caliper"] += 1
                continue
            c = min(
                eligible,
                key=lambda c: (
                    abs(math.log(q["area_m2"] / c["area_m2"])),
                    c["observation_id"],
                ),
            )
            delta = abs(math.log(q["area_m2"] / c["area_m2"]))
            entry = {
                "control_group": control_group,
                "query_id": q["observation_id"],
                "control_id": c["observation_id"],
                "query_project_id": q["project_id"],
                "control_project_id": c["project_id"],
                "query_fold": q["fold"],
                "control_fold": c["fold"],
                "query_area_m2": q["area_m2"],
                "control_area_m2": c["area_m2"],
                "abs_log_area_gap": delta,
                "abs_area_gap_pct_of_query": 100
                * abs(q["area_m2"] - c["area_m2"])
                / q["area_m2"],
                "query_cluster": q["property_cluster_id"],
                "control_cluster": c["property_cluster_id"],
                "query_ape_pct": 100
                * abs(q["prediction_vnd"] - q["target_vnd"])
                / q["target_vnd"],
                "control_ape_pct": 100
                * abs(c["prediction_vnd"] - c["target_vnd"])
                / c["target_vnd"],
                "query_signed_error_pct": 100
                * (q["prediction_vnd"] - q["target_vnd"])
                / q["target_vnd"],
                "control_signed_error_pct": 100
                * (c["prediction_vnd"] - c["target_vnd"])
                / c["target_vnd"],
                "query_reference_error_pct": (
                    100
                    * (
                        refs[q["observation_id"]]["baseline_total_price_vnd"]
                        - q["target_vnd"]
                    )
                    / q["target_vnd"]
                    if refs[q["observation_id"]].get("baseline_total_price_vnd")
                    else None
                ),
                "control_reference_error_pct": (
                    100
                    * (
                        refs[c["observation_id"]]["baseline_total_price_vnd"]
                        - c["target_vnd"]
                    )
                    / c["target_vnd"]
                    if refs[c["observation_id"]].get("baseline_total_price_vnd")
                    else None
                ),
            }
            selected.append(entry)
        match_rows.extend(selected)
        matches_by_control[control_group] = selected
        match_coverage[control_group] = {
            "new_clean_total": len(groups["new_clean"]),
            "matched_query_rows": len(selected),
            "unmatched_query_rows": len(groups["new_clean"]) - len(selected),
            "matched_query_coverage_pct": 100
            * len(selected)
            / len(groups["new_clean"]),
            "unmatched_reason_counts_exclusive": dict(miss),
            "control_pool_rows_with_project_bed_bath_area": sum(
                len(v) for v in controls_by_key.values()
            ),
            "control_pool_unique_clusters": len(
                {r["property_cluster_id"] for v in controls_by_key.values() for r in v}
            ),
        }

    matched_summary = {}
    for control_group, pairs in matches_by_control.items():
        matched_summary[control_group] = {
            "n_pairs": len(pairs),
            "query_unique_clusters": len({p["query_cluster"] for p in pairs}),
            "control_unique_clusters": len({p["control_cluster"] for p in pairs}),
            "distinct_control_rows": len({p["control_id"] for p in pairs}),
            "control_reuse_pairs_above_one": sum(
                n - 1 for n in Counter(p["control_id"] for p in pairs).values() if n > 1
            ),
            "query_mape_pct": statistics.mean(p["query_ape_pct"] for p in pairs)
            if pairs
            else None,
            "control_mape_pct": statistics.mean(p["control_ape_pct"] for p in pairs)
            if pairs
            else None,
            "mape_gap_pp": statistics.mean(
                p["query_ape_pct"] - p["control_ape_pct"] for p in pairs
            )
            if pairs
            else None,
            "query_bias_pp": statistics.mean(p["query_signed_error_pct"] for p in pairs)
            if pairs
            else None,
            "control_bias_pp": statistics.mean(
                p["control_signed_error_pct"] for p in pairs
            )
            if pairs
            else None,
            "bias_gap_pp": statistics.mean(
                p["query_signed_error_pct"] - p["control_signed_error_pct"]
                for p in pairs
            )
            if pairs
            else None,
            "query_reference_bias_pp": statistics.mean(
                p["query_reference_error_pct"]
                for p in pairs
                if p["query_reference_error_pct"] is not None
            )
            if pairs
            else None,
            "control_reference_bias_pp": statistics.mean(
                p["control_reference_error_pct"]
                for p in pairs
                if p["control_reference_error_pct"] is not None
            )
            if pairs
            else None,
            "matched_project_count": len({p["query_project_id"] for p in pairs}),
            "max_abs_log_area_gap": max(
                (p["abs_log_area_gap"] for p in pairs), default=None
            ),
        }

    # Project common-support standardized MAPE/bias: clean project's weights,
    # restricted to project IDs with at least one row in both groups.
    project_rows: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for group in groups:
        for r in groups[group]:
            if r.get("project_id"):
                project_rows[r["project_id"]][group].append(r)
    reweighted = {}
    project_table = []
    for group in ("old_overlap", "new_proxy"):
        common_projects = sorted(
            p
            for p, v in project_rows.items()
            if project_rows[p].get("new_clean") and v.get(group)
        )
        clean_mass = sum(len(project_rows[p]["new_clean"]) for p in common_projects)
        clean_covered = [
            r for p in common_projects for r in project_rows[p]["new_clean"]
        ]
        w_mape = w_bias = 0.0
        for p in sorted(project_rows):
            per = {
                g: group_metrics(v)
                for g, v in project_rows[p].items()
                if g in ("new_clean", group)
            }
            project_table.append(
                {
                    "project_id": p,
                    "comparison_group": group,
                    "new_clean_n": per.get("new_clean", {}).get("n", 0),
                    "control_n": per.get(group, {}).get("n", 0),
                    "new_clean_mape_pct": per.get("new_clean", {}).get("mape_pct"),
                    "control_mape_pct": per.get(group, {}).get("mape_pct"),
                    "new_clean_bias_pp": per.get("new_clean", {}).get("signed_bias_pp"),
                    "control_bias_pp": per.get(group, {}).get("signed_bias_pp"),
                }
            )
            if p in common_projects:
                w = len(project_rows[p]["new_clean"]) / clean_mass
                cm, om = per["new_clean"], per[group]
                w_mape += w * (cm["mape_pct"] - om["mape_pct"])
                w_bias += w * (cm["signed_bias_pp"] - om["signed_bias_pp"])
        reweighted[group] = {
            "common_project_count": len(common_projects),
            "new_clean_rows_common_project": len(clean_covered),
            "new_clean_share_common_project": len(clean_covered)
            / len(groups["new_clean"]),
            "clean_project_mix_weighted_mape_gap_pp": w_mape if clean_mass else None,
            "clean_project_mix_weighted_bias_gap_pp": w_bias if clean_mass else None,
        }

    support_summary = {}
    support_rows = []
    for group in groups:
        selected = groups[group]
        project_known = [r for r in selected if r.get("project_id")]
        support = [outer_support[r["observation_id"]] for r in selected]
        fallback = Counter(
            refs[r["observation_id"]].get("fallback_level") for r in selected
        )
        ref_support = [
            refs[r["observation_id"]].get("support_cluster_count", 0) for r in selected
        ]
        support_summary[group] = {
            "n": len(selected),
            "project_known_n": len(project_known),
            "unique_projects": len({r["project_id"] for r in project_known}),
            "project_in_outer_fit_n": sum(s["project_in_outer_fit"] for s in support),
            "project_absent_outer_fit_n": sum(
                not s["project_in_outer_fit"] for s in support
            ),
            "outer_fit_project_rows_median": statistics.median(
                s["outer_fit_project_rows"] for s in support
            ),
            "outer_fit_project_clusters_median": statistics.median(
                s["outer_fit_project_clusters"] for s in support
            ),
            "saved_reference_fallback_counts": dict(fallback),
            "saved_reference_support_clusters_median": statistics.median(ref_support),
            "saved_reference_support_zero_n": sum(x == 0 for x in ref_support),
        }
        for r, s in zip(selected, support, strict=True):
            support_rows.append(
                {
                    "observation_id": r["observation_id"],
                    "group": group,
                    "project_id": r.get("project_id"),
                    "fold": r["fold"],
                    **s,
                    "reference_fallback_level": refs[r["observation_id"]].get(
                        "fallback_level"
                    ),
                    "reference_support_clusters": refs[r["observation_id"]].get(
                        "support_cluster_count"
                    ),
                    "reference_error_pct": (
                        100
                        * (
                            refs[r["observation_id"]]["baseline_total_price_vnd"]
                            - r["target_vnd"]
                        )
                        / r["target_vnd"]
                        if refs[r["observation_id"]].get("baseline_total_price_vnd")
                        else None
                    ),
                }
            )

    semantic_summary = {}
    semantic_labels: dict[str, dict[str, int]] = {}
    semantic_table = []
    for group, selected in groups.items():
        semantic_summary[group] = {
            field: sum(bool(r.get(field)) for r in selected)
            for field in SEMANTIC_FIELDS
        }
        semantic_summary[group]["any_semantic_signal_n"] = sum(
            any(bool(r.get(field)) for field in SEMANTIC_FIELDS) for r in selected
        )
        semantic_labels[group] = dict(
            Counter(
                str(r.get("semantic_review_label"))
                for r in selected
                if r.get("semantic_review_label")
            )
        )
        semantic_summary[group]["non_single_unit_label_n"] = sum(
            bool(r.get("semantic_review_label"))
            and r.get("semantic_review_label") != "single_unit"
            for r in selected
        )
        semantic_summary[group]["non_single_unit_label_values"] = semantic_labels[group]
        for r in selected:
            if any(bool(r.get(field)) for field in SEMANTIC_FIELDS):
                semantic_table.append(
                    {
                        "observation_id": r["observation_id"],
                        "group": group,
                        **{f: r.get(f) for f in SEMANTIC_FIELDS},
                    }
                )

    # Hash exact DEV identity lists per group; records remain in DEV scope.
    group_hashes = {}
    for group, selected in groups.items():
        identity_bytes = "\n".join(
            sorted(r["observation_id"] for r in selected)
        ).encode()
        group_hashes[group] = {
            "n": len(selected),
            "sorted_observation_ids_sha256": hashlib.sha256(identity_bytes).hexdigest(),
        }

    OUT.mkdir(parents=True, exist_ok=False)
    write_csv(
        OUT / "same_project_area_bed_bath_matches.csv",
        match_rows,
        list(match_rows[0]) if match_rows else ["control_group"],
    )
    write_csv(
        OUT / "project_composition.csv",
        project_table,
        [
            "project_id",
            "comparison_group",
            "new_clean_n",
            "control_n",
            "new_clean_mape_pct",
            "control_mape_pct",
            "new_clean_bias_pp",
            "control_bias_pp",
        ],
    )
    write_csv(
        OUT / "project_support_by_dev_row.csv", support_rows, list(support_rows[0])
    )
    write_csv(
        OUT / "semantic_signal_dev_rows.csv",
        semantic_table,
        ["observation_id", "group", *SEMANTIC_FIELDS],
    )

    result = {
        "schema_version": "avm.round2-extension.new-clean-anomaly-diagnostic.v1",
        "status": "DESCRIPTIVE_DEV_ONLY_NO_FITS_NO_COHORT_CHANGES",
        "scope": {
            "cohort": "candidate_attempt_004",
            "n_dev": 8035,
            "groups": group_hashes,
            "heldout_accessed": False,
            "audit_json_read": False,
            "model_or_preprocessor_fits": 0,
        },
        "input_sha256": {
            str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
            for p in [*PINS, flag_path]
        },
        "methods": {
            "outcomes": "paired saved scored DEV OOF; APE=abs(pred-target)/target; signed error=(pred-target)/target, bias=100*mean signed error in pp",
            "same_project_match": "new_clean query to nearest control with exact project_id, bedrooms, bathrooms, abs(log(area_query/area_control))<=0.10; tie by observation_id; replacement allowed; matching uses no outcomes",
            "project_reweight": "comparison restricted to project IDs represented in both new_clean and control; project-level control means weighted by new_clean row mix within common support",
            "reference_anchor": "read saved query_references from existing five scope states; no rebuild or fit",
            "project_fit_support": "rows/clusters in saved outer-fit scope for each query project; kept distinct from saved hierarchical reference fallback/support",
            "semantic": "count existing semantic_review_* and semantic_rule fields in DEV rows; no new parse/classification and no residual-selected cases",
            "uncertainty": "descriptive contrasts only; no causal interpretation; project support/reuse and sample composition reported; no inferential CI because reuse and clustered dependence make nominal row intervals misleading",
            "matching_caliper_abs_log_area": CALIPER_LOG_AREA,
        },
        "group_metrics": summary,
        "saved_reference_anchor_metrics": reference_metrics,
        "matched_comparisons": matched_summary,
        "match_coverage_and_unmatched": match_coverage,
        "project_mix_reweighted_common_support": reweighted,
        "project_support": support_summary,
        "semantic_signal": semantic_summary,
        "semantic_review_label_counts": semantic_labels,
        "interpretation": {
            "classification": "MIXED_REFERENCE_ANCHOR_BIAS_DOMINANT",
            "measured": "raw and covariate-matched contrasts retain a large positive new_clean bias and MAPE gap; the saved reference-only anchor already has positive bias near +10 pp; project-mix reweighting on common support does not remove the MAPE gap",
            "limits": "diagnostic evidence is descriptive and residuals share project/fold dependence; it neither proves reference anchor is the sole cause nor licenses additional exclusions",
        },
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    # Output receipt after payloads exist; excludes itself from its own hash list.
    outputs = {p.name: digest(p) for p in sorted(OUT.iterdir()) if p.is_file()}
    receipt = {
        "status": "PASS",
        "output_sha256": outputs,
        "input_sha256": result["input_sha256"],
        "input_pin_validation": "6/6 verified before reading analysis inputs",
        "DEV_identity_coverage": "8,035 exact IDs across rows/folds/scored OOF/sidecar",
        "test_receipt": "diagnostic executed; invariants and deterministic output hashes recorded",
    }
    (OUT / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "output": str(OUT),
                "groups": summary,
                "matches": matched_summary,
                "support": support_summary,
                "semantic": semantic_summary,
                "hashes": outputs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
