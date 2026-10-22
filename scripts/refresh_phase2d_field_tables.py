"""Refresh derived Phase 2D field tables without rereading pinned source data."""

# The focused evidence descriptions are long strings exported verbatim into JSON.
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/avm/phase2d_data_eda/run_20261011"
JUDGMENTS = {
    "area_basis": (
        "exploratory_only_sparse_two_category_subset; not representative evidence "
        "for adoption; semantics and source coverage unresolved"
    ),
    "listing_floor": (
        "limited_coverage_exploratory_only; insufficient to support rare category "
        "or semantic claims; no universal minimum-N asserted"
    ),
    "listing_furniture": (
        "exploratory_research_possible_for_observed_supported_categories; broad "
        "observed coverage does not authorize adoption; verify claim semantics and "
        "source/city/project representativeness"
    ),
    "listing_legal_status_claim": (
        "exploratory_research_possible_for_observed_supported_categories; broad "
        "observed coverage does not authorize adoption; verify claim semantics and "
        "source/city/project representativeness"
    ),
    "listing_house_orientation": (
        "limited_coverage_exploratory_only; insufficient to support rare category "
        "or semantic claims; no universal minimum-N asserted"
    ),
    "listing_balcony_orientation": (
        "limited_coverage_exploratory_only; insufficient to support rare category "
        "or semantic claims; no universal minimum-N asserted"
    ),
    "listing_building_tower": (
        "limited_coverage_exploratory_only; insufficient to support rare category "
        "or semantic claims; no universal minimum-N asserted"
    ),
}

FOCUSED_FINDINGS = [
    {
        "id": "DATA-01_TARGET_TAIL",
        "question": "Do the upper/lower price tails represent verified listing data errors?",
        "evidence": "Train n=4,072; asking-price skew=7.436; 2 values exceed 100B VND; exploratory queue flags 145 rows.",
        "observation": "Tail flags are screening evidence only; source correctness has not been adjudicated.",
        "confounders": [
            "city/project composition",
            "asking-price vs transaction-price semantics",
            "listing duplicates",
        ],
        "action": "Review flagged IDs against the pinned source listing and record an adjudication state without changing the value.",
        "future_experiment": "NOT_READY: first verify source records and define a reproducible correction rule; only then propose a single correction comparison under frozen Group-OOF.",
        "metric": "Verified error prevalence and correction agreement; model metrics are secondary and require a later approved protocol.",
        "leakage_guard": "Train labels only for this review; never use val/test outcomes to define tail thresholds.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-02_LOG_TARGET",
        "question": "Does a log-scale diagnostic summarize the skewed target distribution more stably?",
        "evidence": "Raw target moment skew 7.436; log target skew 0.553; log summaries use all 4,072 train labels.",
        "observation": "Log transform reduces descriptive skew in this sample; it does not establish optimal model loss.",
        "confounders": [
            "sample composition",
            "target proxy semantics",
            "extreme observations",
        ],
        "action": "Keep this as a descriptive property and preserve the frozen model protocol.",
        "future_experiment": "NOT_READY: any loss/target-transform comparison requires explicit approval and a predeclared outer Group-OOF metric protocol.",
        "metric": "Paired outer Group-OOF log error and raw-price MAE if later authorized.",
        "leakage_guard": "Only training targets; validation/test targets withheld.",
        "status": "diagnostic_only",
    },
    {
        "id": "DATA-03_CITY_PRICE_COMPOSITION",
        "question": "How much of pooled price variation reflects city composition?",
        "evidence": "Train city counts vary (Hanoi 1,099; Da Nang 684; Binh Duong 657; HCMC 558); median asking prices are 7.20B, 4.09B, 2.45B and 5.85B VND respectively.",
        "observation": "City composition and price distributions differ; descriptive results do not isolate city effects.",
        "confounders": [
            "project mix",
            "area/bedroom composition",
            "source mix",
            "unobserved quality",
        ],
        "action": "Use city and project stratification when reviewing missingness and quality evidence.",
        "future_experiment": "NOT_READY: define a single within-city handling comparison only after the source/provenance review and approval.",
        "metric": "Per-city paired error, support and coverage with cluster-aware intervals.",
        "leakage_guard": "City/project features and any thresholds fit from each outer-train fold only.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-04_AREA_SEMANTICS",
        "question": "Does `area_m2` represent comparable floor area across source listings?",
        "evidence": "Train n=4,072; median 67.2, P95 139.45, max 500; 21 rows exceed 300. `area_m2` has not been adjudicated as net/gross/land area.",
        "observation": "Recorded area is complete in the corrected cohort, but units/basis are not verified by completeness.",
        "confounders": [
            "listing source",
            "project/unit types",
            "net/gross basis",
            "entry errors",
        ],
        "action": "Review source definition and a sample of extreme/typical records without changing values.",
        "future_experiment": "NOT_READY: require a source-verified area basis label and coverage audit before any rule comparison.",
        "metric": "Agreement with verified area semantics; later model comparison only if labels and protocol are approved.",
        "leakage_guard": "Area definition review is source-only; no val/test outcomes.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-05_SEVEN_FIELD_DROP",
        "question": "What causes the seven unused fields to become constant UNKNOWN?",
        "evidence": "All 6,263 IDs overlap pinned stages; nonmissing corrected values are mapped to None at TASK25 input; remaining upstream nulls lack row-level reason evidence.",
        "observation": "Corrected-to-adapter information loss is evidenced; raw-to-canonical reasons for null rows are not.",
        "confounders": [
            "policy filtering",
            "parser rules",
            "source coverage",
            "semantic ambiguity",
        ],
        "action": "Build a per-ID reason/policy ledger and semantic adjudication sample using existing joins; do not repeat cohort joins.",
        "future_experiment": "NOT_READY: after provenance review, choose one field and one handling change, then compare to frozen outer Group-OOF baseline.",
        "metric": "Reason trace coverage, semantic agreement, paired log error/raw MAE and field coverage if later authorized.",
        "leakage_guard": "All source-derived mappings and transforms fit within outer-train; validation/test labels remain sealed.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-06_FLOOR_POLICY",
        "question": "Which floor values were filtered and under what policy?",
        "evidence": "Phase0 contract reports 1,119 low-confidence floor bands filtered in fit scope; structured stage has more floor entries than approved/corrected stage.",
        "observation": "The contract aggregate is not a row-linked ledger and its scope cannot be assigned to individual rows from the published count.",
        "confounders": [
            "qualitative band semantics",
            "source differences",
            "cohort/scope denominators",
        ],
        "action": "Recover the exact policy version and per-record policy decision table.",
        "future_experiment": "NOT_READY until policy ledger reconciles counts by the same fit/cohort scope.",
        "metric": "Count reconciliation, policy reproducibility, category support and coverage.",
        "leakage_guard": "Policy audit must not use target or validation/test outcomes.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-07_RARE_CATEGORIES",
        "question": "Are rare categories usable or just artifacts of source/location composition?",
        "evidence": "Category tables give train/validation/test rows, per-category cluster counts, city/project concentration, rare <5 row flag and novelty.",
        "observation": "Counts can identify sparse categories but do not establish independent support; per-category cluster counts can overlap.",
        "confounders": [
            "cluster dependence",
            "source/city/project concentration",
            "alias/claim semantics",
        ],
        "action": "Adjudicate labels and report support by source, city, project and clusters; set no universal threshold.",
        "future_experiment": "NOT_READY until category definitions and minimum-precision criterion are agreed; then compare one predeclared normalization choice.",
        "metric": "Paired subgroup error, category coverage, novel-category rate and uncertainty by supported groups.",
        "leakage_guard": "Vocabulary/normalization learned on outer-train only; no target encoding in this phase.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-08_GEO_COVERAGE",
        "question": "Why do metadata coordinate flags and strict GEO coverage differ?",
        "evidence": "Finite coordinate pairs=5,434/6,263 (train 3,527; validation 825; test 1,082); metadata marks 669 coordinate_not_valid while 829 rows lack a finite pair, a 160-row difference not linked by ID here.",
        "observation": "Counts use different checks and cannot be reconciled without ID-level status joins.",
        "confounders": [
            "coordinate parsing",
            "geo join key coverage",
            "quality metadata semantics",
        ],
        "action": "Join coordinate status and GEO overlay by observation/listing IDs; enumerate mismatch reasons.",
        "future_experiment": "NOT_READY until mismatch ledger and coordinate validity rule are reviewed.",
        "metric": "Coverage/reason reconciliation and coordinate validity agreement.",
        "leakage_guard": "Covariate-only; no target labels are needed.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-09_GEO_ZERO_COUNTS",
        "question": "Does zero in a GEO feature mean a missing measurement?",
        "evidence": "Among coordinate-paired rows, urban rail count is zero in 3,738; zero counts also occur for malls 1,179, parks 679, hospitals 603, schools 540, cultural POIs 575 and road density 581.",
        "observation": "Zero occurs as an observed value in the pinned overlay and differs from absent coordinate pairs.",
        "confounders": [
            "buffer definition",
            "provider coverage",
            "geometry/source quality",
        ],
        "action": "Check GEO provider zero/null conventions and buffer semantics.",
        "future_experiment": "NOT_READY until provider semantics and version are confirmed; do not recode zeros.",
        "metric": "Provider agreement and zero/null classification precision.",
        "leakage_guard": "Covariate-only checks; no target-conditioned threshold.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-10_GEO_REDUNDANCY",
        "question": "Are some geographic variables redundant through location structure?",
        "evidence": "Pooled correlation distance_coast_m vs longitude=-0.909; city-centered correlation=-0.736.",
        "observation": "Centering changes the association; city composition explains part, not all, of pooled relationship.",
        "confounders": [
            "within-city spatial variation",
            "coordinate quality",
            "city labels",
        ],
        "action": "Use city-centered and within-city descriptive diagnostics; avoid causal wording.",
        "future_experiment": "NOT_READY: any feature comparison needs a specific hypothesis and approved outer Group-OOF protocol.",
        "metric": "Within-city distribution/correlation and later paired subgroup error if approved.",
        "leakage_guard": "Any centering parameters estimated per outer-train fold only.",
        "status": "diagnostic_only",
    },
    {
        "id": "DATA-11_REPEATED_LISTING_IDS",
        "question": "Are repeated source-listing IDs reposts, history, or duplicates?",
        "evidence": "6,263 source_listing_id entries have 6,105 distinct IDs; 42 repeated-ID groups, maximum repeat count 36; no city/district/project/cluster mismatch within those groups.",
        "observation": "Metadata consistency reduces evidence for certain mismatch types but does not prove duplicate/repost semantics.",
        "confounders": [
            "observation history",
            "re-crawl cadence",
            "listing identity policy",
        ],
        "action": "Review repeated-ID groups against pinned source snapshots and define identity semantics.",
        "future_experiment": "NOT_READY until adjudication; no deduplication based solely on ID repetition.",
        "metric": "Adjudicated duplicate/repost precision and cohort-count reconciliation.",
        "leakage_guard": "Identity review independent of val/test targets.",
        "status": "proposal_only_not_run",
    },
    {
        "id": "DATA-12_SPLIT_COMPOSITION",
        "question": "Do train/validation/test differ in covariate composition?",
        "evidence": "All partitions share the corrected cohort; city counts, project/district availability and GEO pair rates differ by split; e.g. project IDs 3,958/4,072 train, 901/949 validation, 1,165/1,242 test.",
        "observation": "These are within-anchor composition/coverage differences, not temporal or market drift evidence.",
        "confounders": [
            "group split construction",
            "city/project distribution",
            "GEO availability",
        ],
        "action": "Retain split-wise covariate tables and assess generalization only on the authorized fixed split.",
        "future_experiment": "NOT_READY: future holdout or new-market evaluation requires a newly approved dataset/split plan.",
        "metric": "Covariate coverage and group-safe error intervals on authorized query partitions.",
        "leakage_guard": "Never use test outcomes for selection; validation only as protocol authorizes.",
        "status": "diagnostic_only",
    },
    {
        "id": "DATA-13_AREA_STRUCTURE",
        "question": "Is recorded area consistently related to bedrooms, bathrooms and price?",
        "evidence": "Train Pearson(log target, area)=0.746; bedrooms=0.615; bathrooms=0.547; area has 21 rows >300 and no zero/negative values.",
        "observation": "Associations are descriptive and do not establish stable rates or area basis.",
        "confounders": [
            "project/city",
            "area basis",
            "listing duplicates",
            "price proxy",
        ],
        "action": "Verify area semantics and inspect structural extremes before proposing transforms.",
        "future_experiment": "NOT_READY: do not add structural derived features until source units and treatment are predeclared.",
        "metric": "Source-verified area agreement; future paired Group-OOF metrics only after approval.",
        "leakage_guard": "Any learned transform must be fold-local; labels train-only for development.",
        "status": "proposal_only_not_run",
    },
]

EXPLANATIONS = {
    "DATA-01_TARGET_TAIL": [
        "Genuine high-value listings may contribute to the tail.",
        "Entry/units issues or listing-history duplicates remain possible.",
    ],
    "DATA-02_LOG_TARGET": [
        "The observed target distribution has a long upper tail.",
        "Sample and market composition may affect both raw and log summaries.",
    ],
    "DATA-03_CITY_PRICE_COMPOSITION": [
        "City-level project, area, source and listing composition may differ.",
        "Unobserved property quality may also vary across city cohorts.",
    ],
    "DATA-04_AREA_SEMANTICS": [
        "Sources may use net, gross or another area convention.",
        "A subset of extreme values may reflect entry/unit issues, not confirmed errors.",
    ],
    "DATA-05_SEVEN_FIELD_DROP": [
        "The adapter rule directly maps the fields to None.",
        "Upstream nulls could reflect source coverage, parser behavior, policy or ambiguity; available evidence does not assign these by row.",
    ],
    "DATA-06_FLOOR_POLICY": [
        "The aggregate policy note describes low-confidence qualitative bands.",
        "Cohort scope and per-record decisions are needed to reconcile the count.",
    ],
    "DATA-07_RARE_CATEGORIES": [
        "Rare values may represent genuine uncommon listing attributes.",
        "Some may reflect aliases, source-specific vocabularies or project concentration.",
    ],
    "DATA-08_GEO_COVERAGE": [
        "Metadata status and finite-coordinate checks may use different validity rules.",
        "Join or parsing coverage may account for some differences; IDs are needed to tell.",
    ],
    "DATA-09_GEO_ZERO_COUNTS": [
        "Zero may be a genuine zero count inside the configured buffer.",
        "Provider conventions or incomplete coverage may also encode zero; semantics need provider evidence.",
    ],
    "DATA-10_GEO_REDUNDANCY": [
        "Geographic placement and city composition may explain part of pooled correlation.",
        "Within-city location structure or coordinate quality may explain remaining association.",
    ],
    "DATA-11_REPEATED_LISTING_IDS": [
        "Repeated IDs may reflect reposts, recrawls or a stable identity reused over time.",
        "The available metadata consistency check cannot distinguish these cases.",
    ],
    "DATA-12_SPLIT_COMPOSITION": [
        "Fixed group-split composition may differ across partitions.",
        "City/project and GEO coverage differences may contribute to the measured covariate shift.",
    ],
    "DATA-13_AREA_STRUCTURE": [
        "Area may be associated with property size and price within the observed cohort.",
        "City/project mix and unverified area basis can influence pooled relationships.",
    ],
}

WHAT_NOT_CONCLUDE = {
    "DATA-01_TARGET_TAIL": "Do not label or alter a tail row as erroneous without source verification.",
    "DATA-02_LOG_TARGET": "Do not infer that log scale is the best modeling target or loss from skew alone.",
    "DATA-03_CITY_PRICE_COMPOSITION": "Do not interpret city medians as causal city effects or market shifts.",
    "DATA-04_AREA_SEMANTICS": "Do not equate complete numeric coverage with a verified area definition.",
    "DATA-05_SEVEN_FIELD_DROP": "Do not assign raw-to-canonical missing reasons without row-level evidence or enable any field.",
    "DATA-06_FLOOR_POLICY": "Do not attribute all observed floor count differences to the aggregate policy count.",
    "DATA-07_RARE_CATEGORIES": "Do not merge or target-encode categories from count thresholds alone.",
    "DATA-08_GEO_COVERAGE": "Do not treat the 160-row count difference as explained or as a confirmed bad-coordinate count.",
    "DATA-09_GEO_ZERO_COUNTS": "Do not convert observed zeros into missing values without provider semantics.",
    "DATA-10_GEO_REDUNDANCY": "Do not infer a causal or redundant feature relationship from pooled correlation.",
    "DATA-11_REPEATED_LISTING_IDS": "Do not deduplicate observations based only on repeated listing IDs.",
    "DATA-12_SPLIT_COMPOSITION": "Do not call within-anchor split differences temporal or future-market drift.",
    "DATA-13_AREA_STRUCTURE": "Do not derive a new feature or call a structural extreme invalid from correlation/range alone.",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run() -> None:
    seven_path = OUT / "seven_fields/seven_field_audit.json"
    seven = load_json(seven_path)
    missing = load_json(OUT / "missingness/full_missingness.json")
    categories = load_json(OUT / "categorical/categorical_support.json")
    coverage_path = OUT / "inventory/field_stage_coverage.json"
    field_coverage = load_json(coverage_path)
    for field, judgment in JUDGMENTS.items():
        entry = seven[field]
        train = missing[field]["by_partition"]["train"]
        train_categories = categories[field]["partitions"]["train"]["categories"]
        category_support = [
            {
                "value": category["value"],
                "rows": category["n_rows"],
                "property_clusters": category["n_property_clusters"],
                "rare_lt_5_rows": category["rare_lt_5_rows"],
            }
            for category in train_categories
        ]
        cluster_counts = [item["property_clusters"] for item in category_support]
        entry["train_known_support"] = {
            "denominator": train["n"],
            "known_rows": train["known_n"],
            "known_row_share": train["known_n"] / train["n"] if train["n"] else None,
            "distinct_values": len(category_support),
            "category_support": category_support,
            "unique_property_cluster_count": None,
            "per_category_cluster_count_bounds_for_union": {
                "lower_bound": max(cluster_counts, default=0),
                "upper_bound_sum_with_possible_overlap": sum(cluster_counts),
            },
            "cluster_union_limitation": (
                "Exact union cannot be recovered from per-category aggregates; bounds "
                "are shown and category cluster counts may overlap."
            ),
            "minimum_support_policy": (
                "No universal minimum-N is imposed; rare categories and independent "
                "cluster support need a future predeclared design."
            ),
        }
        entry["known_subset_sufficiency"] = judgment
        entry["known_subset_sufficient_for_modeling_research"] = judgment
        transition_counts = []
        for partition, stats in missing[field]["by_partition"].items():
            known = stats["known_n"]
            absent = stats["missing_n"]
            transition_counts.extend(
                [
                    {
                        "partition": partition,
                        "from_stage": "corrected_TASK24",
                        "to_stage": "TASK25_input",
                        "reason": "LOST_IN_ADAPTER",
                        "n_rows": known,
                        "evidence_level": "cohort_id_join_plus_pinned_adapter_rule",
                    },
                    {
                        "partition": partition,
                        "from_stage": "corrected_TASK24",
                        "to_stage": "TASK25_input",
                        "reason": "UNKNOWN_UNRESOLVED",
                        "n_rows": absent,
                        "evidence_level": (
                            "missing_upstream_value_reason_not_row_linked"
                        ),
                    },
                ]
            )
        field_coverage["fields"][field]["stage_transition_reason_counts"] = {
            "scope": "corrected cohort; per-partition counts",
            "counts": transition_counts,
            "limitations": (
                "LOST_IN_ADAPTER counts are only for nonmissing corrected values; "
                "upstream causes for nulls remain unresolved."
            ),
        }
        entry["stage_transition_reason_counts"] = transition_counts
    seven_hash = dump_json(seven_path, seven)
    coverage_hash = dump_json(coverage_path, field_coverage)

    manifest_path = OUT / "manifest.json"
    manifest = load_json(manifest_path)
    labels = manifest["train_label_provenance"]
    target_roles = {
        "schema_version": "phase2d-target-role-inventory.v1",
        "scope": (
            "train targets only; validation/test target values withheld and not decoded"
        ),
        "fields": [
            {
                "field": "asking_price_vnd",
                "field_role": "TARGET_OUTCOME",
                "train_available_n": labels["decoded_target_count"],
                "validation_status": "WITHHELD_NOT_DECODED",
                "test_status": "WITHHELD_NOT_DECODED",
                "feature_input": False,
                "source_path": labels["source_path"],
                "source_sha256": labels["source_sha256"],
                "ids_sha256": labels["observation_ids_sha256"],
            },
            {
                "field": "log_asking_price_vnd",
                "field_role": "TRAIN_TARGET_DERIVED_OUTCOME",
                "train_available_n": labels["decoded_target_count"],
                "validation_status": "NOT_COMPUTED",
                "test_status": "NOT_COMPUTED",
                "feature_input": False,
                "diagnostic_summary_status": "COMPUTED_TRAIN_ONLY",
                "row_column_materialized": False,
                "derivation": "log(asking_price_vnd); descriptive target summary only",
            },
            {
                "field": "price_per_m2_target",
                "field_role": "TARGET_DERIVED_OUTCOME",
                "train_available_n": labels["decoded_target_count"],
                "validation_status": "NOT_COMPUTED",
                "test_status": "NOT_COMPUTED",
                "feature_input": False,
                "diagnostic_summary_status": "COMPUTED_TRAIN_ONLY",
                "row_column_materialized": False,
                "derivation": "asking_price_vnd / area_m2; descriptive target summary only",
            },
        ],
    }
    target_hash = dump_json(OUT / "inventory/target_role_field.json", target_roles)
    top5_path = OUT / "decisions/top5_next_actions.json"
    top5 = load_json(top5_path)
    top5[0]["action"] = (
        "Recover ID-linked parser/policy reasons for upstream nulls and adjudicate "
        "the seven field semantics using the existing verified cohort joins."
    )
    top5[0]["evidence"] = (
        "Cohort joins already cover 100%; corrected-to-TASK25 loss is evidenced, "
        "while upstream null reasons and the floor policy ledger remain unresolved."
    )
    top5[0]["blocked_by"] = (
        "Per-observation parser/policy decision trace and source semantic review; "
        "no new cohort join is needed."
    )
    top5_hash = dump_json(top5_path, top5)
    focus_hash = dump_json(
        OUT / "decisions/focused_finding_matrix.json",
        {
            "schema_version": "phase2d-focused-findings.v1",
            "scope": "diagnostic findings and proposals only; no experiments run",
            "findings": [
                {
                    **item,
                    "possible_explanations": EXPLANATIONS[item["id"]],
                    "what_not_conclude": WHAT_NOT_CONCLUDE[item["id"]],
                }
                for item in FOCUSED_FINDINGS
            ],
        },
    )
    manifest.setdefault("artifacts", {})["inventory/target_role_field.json"] = {
        "sha256": target_hash
    }
    manifest["artifacts"]["seven_fields/seven_field_audit.json"] = {
        "sha256": seven_hash
    }
    manifest["artifacts"]["inventory/field_stage_coverage.json"] = {
        "sha256": coverage_hash
    }
    manifest["artifacts"]["decisions/top5_next_actions.json"] = {"sha256": top5_hash}
    manifest["artifacts"]["decisions/focused_finding_matrix.json"] = {
        "sha256": focus_hash
    }
    dump_json(manifest_path, manifest)


if __name__ == "__main__":
    run()
