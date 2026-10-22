"""Compose integrated Phase 2E decision artifacts from pinned JSON outputs."""

# ruff: noqa: E501

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("reports/avm/phase2e_data_adjudication/run_20261011")
FIELDS = {
    "area_basis": (
        "Keep explicit net/gross only; do not infer missing basis.",
        "Coverage limited: 282 fit rows; raw HTML not replayed.",
        "INSUFFICIENT_EVIDENCE",
    ),
    "listing_floor": (
        "Keep numeric floors distinct from qualitative low/middle/high bands.",
        "1,119 fit IDs carry exact band plus policy_filtered evidence; numeric coverage 608 fit.",
        "REVIEW_REQUIRED",
    ),
    "listing_furniture": (
        "Keep four furnishing listing-claim categories distinct; no actual inventory claim.",
        "4,037 fit rows; 380 structured strings map through pinned parser; rich text and basic/unspecified labels need care.",
        "REVIEW_REQUIRED",
    ),
    "listing_legal_status_claim": (
        "Keep as unverified listing claims; never call verified legal status; retain mixed claims.",
        "4,445 fit rows; 5 canonical categories; 60 semantic-unknown rows.",
        "REVIEW_REQUIRED",
    ),
    "listing_house_orientation": (
        "Keep eight compass claims; never combine with balcony orientation.",
        "2,550 fit rows; compass values stable through all stages.",
        "KEEP",
    ),
    "listing_balcony_orientation": (
        "Keep eight compass claims; never combine with house orientation.",
        "2,673 fit rows; compass values stable through all stages.",
        "KEEP",
    ),
    "listing_building_tower": (
        "Keep project-scoped tower/block keys; never merge suffixes across projects.",
        "633 fit rows across 482 canonical keys; high cardinality and sparse cluster support.",
        "INSUFFICIENT_EVIDENCE",
    ),
}


def read(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def write(rel, obj):
    path = ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def compose():
    cat = read(RUN / "categories/seven_field_category_support.json")
    semantics = {}
    for name, (meaning, readiness, disposition) in FIELDS.items():
        d = cat["fields"][name]
        fit = d["nonmissing_by_partition"].get("train", 0) + d[
            "nonmissing_by_partition"
        ].get("validation", 0)
        semantics[name] = {
            "meaning_and_handling": meaning,
            "readiness": readiness,
            "disposition": disposition,
            "coverage": {
                "full": d["denominator"],
                "train_known": d["nonmissing_by_partition"].get("train", 0),
                "validation_known": d["nonmissing_by_partition"].get("validation", 0),
                "test_known_covariates": d["nonmissing_by_partition"].get("test", 0),
                "fit_known": fit,
            },
            "reason_counts": d["reason_counts"],
            "reason_by_partition": d["reason_by_partition"],
            "stage_value_counts": {
                stage: row["nonmissing"]
                for stage, row in d["stage_value_coverage"].items()
            },
            "stage_categories_with_city_district_project_cluster_support": d[
                "stage_categories"
            ],
            "source_to_canonical_mappings": d["source_to_canonical_mappings"],
            "raw_html_read": False,
            "model_input": "TASK25 None -> constant UNKNOWN; no split use",
        }
    semantic = {
        "schema_version": "phase2e-seven-field-semantics.v1",
        "cache_sha256": read(RUN / "shared/manifest.json")["cache_sha256"],
        "target_values_read": False,
        "fields": semantics,
    }
    write(RUN / "seven_fields/seven_field_semantic_adjudication.json", semantic)
    write(
        RUN / "categories/rare_category_adjudication.json",
        {
            "schema_version": "phase2e-rare-category-review.v1",
            "universal_minimum_support_threshold": None,
            "no_merge_or_normalization_applied": True,
            "review_rule": "Row, independent cluster, city, district and project support are reported; thin cluster support prompts review, never automatic merge or drop.",
            "fields": {
                f: {
                    "corrected_categories": d["observed_corrected_categories"],
                    "source_categories": d["stage_categories"],
                    "source_to_canonical_mappings": d["source_to_canonical_mappings"],
                }
                for f, d in cat["fields"].items()
            },
        },
    )
    write(
        RUN / "feature_gap/feature_gap_phase2e.json",
        {
            "schema_version": "phase2e-feature-gap.v1",
            "phase2d_gap_preserved": "reports/avm/phase2d_data_eda/run_20261011/feature_gap/feature_gap.json",
            "modeling_contract": "34 logical fields; seven audited fields are None -> constant UNKNOWN in TASK25; no information consumption. Other contract presence does not prove estimator use.",
            "fields": {
                f: {
                    "source_candidate": d["stage_value_coverage"][
                        "structured_source_candidate"
                    ]["nonmissing"],
                    "parsed": d["stage_value_coverage"]["parsed_F1_candidate"][
                        "nonmissing"
                    ],
                    "corrected": d["stage_value_coverage"]["corrected_TASK24"][
                        "nonmissing"
                    ],
                    "fit_corrected": d["nonmissing_by_partition"].get("train", 0)
                    + d["nonmissing_by_partition"].get("validation", 0),
                    "row_reasons": d["reason_counts"],
                    "gap": "corrected values do not reach fitted model",
                    "action": "proposal only",
                }
                for f, d in cat["fields"].items()
            },
            "other_gaps": [
                {
                    "scope": "area transformations",
                    "decision": "remain in backlog; no transformation selected",
                },
                {
                    "scope": "missing-reason indicators",
                    "decision": "do not infer indicators from aggregate counts; require row-level evidence and fit-scope proof",
                },
            ],
        },
    )
    write(
        RUN / "decisions/preprocessing_preparation.json",
        {
            "schema_version": "phase2e-preprocessing-preparation.v1",
            "selected_treatment": None,
            "current_t00": "seven TASK25 inputs None -> constant UNKNOWN",
            "rows": [
                {
                    "field": f,
                    "handling": "None -> constant UNKNOWN",
                    "data_quality": readiness,
                    "missing_semantics": cat["fields"][f]["reason_counts"],
                    "candidate_handling": meaning,
                    "required_experiment": (
                        "E2E-01 only"
                        if f == "listing_furniture"
                        else "Separate future one-field experiment only after review"
                    ),
                    "leakage_risk": "Use source-only values and fit-scope preprocessing; no validation/test targets.",
                    "selected": False,
                }
                for f, (meaning, readiness, _) in FIELDS.items()
            ],
        },
    )
    backlog = {
        "schema_version": "phase2e-experiment-backlog.v1",
        "experiments_run": 0,
        "sole_first_conditional_experiment": "E2E-01",
        "ranked_by": [
            "EDA evidence",
            "information gain",
            "coverage",
            "semantic confidence",
            "complexity",
            "leakage risk",
            "reversibility",
        ],
        "experiments": [
            {
                "rank": 1,
                "id": "E2E-01",
                "field": "listing_furniture",
                "single_change": "Restore only listing_furniture canonical values to its existing T00 contract slot; preserve the frozen T00 categorical UNKNOWN/rare/OHE treatment, all other 33 feature slots, model, reference, and configuration. Missing remains existing UNKNOWN; keep the four categories separate.",
                "evidence": "5,006 full-cohort known (3,285 train, 752 validation, 969 test covariates); 4,037 train+validation fit-audit known; source/canonical row mapping available; current adapter constant UNKNOWN. Information gain is a hypothesis, not measured.",
                "complexity": "low-medium",
                "expected_information_gain": "medium-high",
                "semantic_confidence": "medium; listing claim only",
                "leakage_risk": "low-medium; fit-scoped category handling required",
                "reversibility": "high",
                "protocol": "Conditional on explicit approval and a new versioned experiment configuration: fixed group folds, train-only labels, restore only this field to its existing T00 contract slot, retain the frozen T00 categorical UNKNOWN/rare/OHE handling and every other one of the 33 feature slots/model/reference/configuration. Missing stays existing UNKNOWN; no normalization, tuning, or encoding change. Compare paired errors and cluster bootstrap. Do not modify the sealed T00 anchor.",
                "status": "CONDITIONAL; NOT RUN",
            },
            {
                "rank": 2,
                "id": "E2E-02",
                "field": "listing_house_orientation",
                "single_change": "Add house compass claim only; balcony excluded.",
                "evidence": "2,550 fit rows, 8 compass values.",
                "complexity": "low",
                "expected_information_gain": "medium",
                "semantic_confidence": "high for claim",
                "leakage_risk": "low",
                "reversibility": "high",
                "status": "BACKLOG",
            },
            {
                "rank": 3,
                "id": "E2E-03",
                "field": "listing_balcony_orientation",
                "single_change": "Add balcony compass claim only; house excluded.",
                "evidence": "2,673 fit rows, 8 compass values.",
                "complexity": "low",
                "expected_information_gain": "medium",
                "semantic_confidence": "high for claim",
                "leakage_risk": "low",
                "reversibility": "high",
                "status": "BACKLOG",
            },
            {
                "rank": 4,
                "id": "E2E-04",
                "field": "listing_floor",
                "single_change": "Predeclare numeric versus separate qualitative-band representation.",
                "evidence": "608 fit numeric and 1,119 fit policy-filtered bands proven row by row.",
                "complexity": "medium",
                "expected_information_gain": "medium-high",
                "semantic_confidence": "medium-high",
                "leakage_risk": "low if fold-safe",
                "reversibility": "high",
                "status": "BACKLOG",
            },
            {
                "rank": 5,
                "id": "E2E-05",
                "field": "area_basis",
                "single_change": "Test explicit basis only; no inference for missing.",
                "evidence": "282 fit matched net/gross labels; low coverage.",
                "complexity": "low",
                "expected_information_gain": "low-medium",
                "semantic_confidence": "high for matched rows",
                "leakage_risk": "low",
                "reversibility": "high",
                "status": "BACKLOG",
            },
            {
                "rank": 6,
                "id": "E2E-06",
                "field": "listing_legal_status_claim",
                "single_change": "Claim-only categorical study; preserve mixed claims.",
                "evidence": "4,445 fit; not legal verification.",
                "complexity": "medium",
                "expected_information_gain": "medium",
                "semantic_confidence": "medium as listing claim",
                "leakage_risk": "medium",
                "reversibility": "high",
                "status": "BACKLOG; vocabulary review first",
            },
            {
                "rank": 7,
                "id": "E2E-07",
                "field": "listing_building_tower",
                "single_change": "Project-scoped key with unseen-project analysis.",
                "evidence": "633 fit / 482 categories; sparse clusters.",
                "complexity": "medium-high",
                "expected_information_gain": "uncertain",
                "semantic_confidence": "medium",
                "leakage_risk": "medium-high",
                "reversibility": "high",
                "status": "DEFER",
            },
            {
                "rank": 8,
                "id": "E2E-08",
                "field": "category normalization",
                "single_change": "Pre-register one exact source-to-canonical mapping change only after reviewed evidence; retain original values and missing states.",
                "evidence": "Source-to-canonical table is available; no normalization was applied and category merges remain unapproved.",
                "complexity": "low-medium",
                "expected_information_gain": "not assessed",
                "semantic_confidence": "field-specific",
                "leakage_risk": "low if mapping is fixed before folds; semantic collapse risk remains",
                "reversibility": "high",
                "status": "DEFER; mapping review required; NOT RUN",
            },
            {
                "rank": 9,
                "id": "E2E-09",
                "field": "missing-reason indicators",
                "single_change": "Consider one evidence-defined missingness indicator only if row-level reason coverage and train-fit semantics are stable.",
                "evidence": "Reason ledgers distinguish proven row reasons from UNKNOWN_UNRESOLVED; source/HTML-level missingness is incomplete.",
                "complexity": "medium",
                "expected_information_gain": "not assessed",
                "semantic_confidence": "mixed by reason class",
                "leakage_risk": "medium; reason generation must be available at prediction time and fit scoped",
                "reversibility": "high",
                "status": "BLOCKED pending prediction-time provenance audit; NOT RUN",
            },
            {
                "rank": 10,
                "id": "E2E-10",
                "field": "area transformations",
                "single_change": "Audit the current frozen area representation first; only a later pre-registered single transform may be studied.",
                "evidence": "This Phase 2E source audit does not isolate area-transform behavior; no transform was changed or tested.",
                "complexity": "medium",
                "expected_information_gain": "not assessed",
                "semantic_confidence": "not applicable",
                "leakage_risk": "low if fit-scope and fixed before evaluation",
                "reversibility": "high",
                "status": "HOLD for separate scope; NOT RUN",
            },
        ],
    }
    write(RUN / "decisions/experiment_backlog.json", backlog)
    bfix = read(RUN / "data_fix_register_contribution.json")["fixes"]
    field_fix = {
        "fix_id": "2E-F-01",
        "field_scope": "listing_furniture only",
        "problem": "5,006 corrected rows (4,037 fit) are routed to None by pinned adapter.",
        "evidence": {
            "cache_sha256": read(RUN / "shared/manifest.json")["cache_sha256"],
            "affected_rows": 5006,
            "affected_train_rows": 3285,
            "fit_rows": 4037,
            "canonical_categories": cat["fields"]["listing_furniture"][
                "observed_corrected_categories"
            ],
        },
        "before_semantics": "Source-linked listing furnishing claim exists in corrected F1; model sees constant UNKNOWN.",
        "proposed_after_semantics": "Only under a separately approved, new versioned experiment: restore listing_furniture canonical values to its existing T00 contract slot while retaining frozen T00 categorical UNKNOWN/rare/OHE treatment; missing stays existing UNKNOWN, the four categories remain separate, and every other one of 33 feature slots/model/reference/configuration stays fixed. Do not modify sealed T00.",
        "source_of_truth": "Pinned T24 corrected F1 and adapter contract; raw HTML not read.",
        "confidence": "High for adapter mismatch; medium for meaning/predictive value.",
        "reversibility": "High; isolated field ablation.",
        "risk": "Changes model input; needs Phase 3 approval.",
        "requires_raw_source": False,
        "changes_model_input": True,
        "classification": "ADAPTER_FIX",
        "recommended_action": "Proposal only; do not apply during Phase 2E.",
        "selected_before_modeling": False,
        "registration_status": "conditional new-version experiment proposal; not a pre-modeling data repair",
    }
    write(
        RUN / "decisions/integrated_data_fix_register.json",
        {
            "schema_version": "phase2e-data-fix-register.v1",
            "applied": False,
            "recommended_before_modeling_max3": ["2E-Q-01", "2E-G-01"],
            "conditional_model_experiment_proposals": ["2E-F-01"],
            "fixes": [field_fix, *bfix],
            "selection_note": "No model-input repair is selected before modeling. 2E-F-01 is conditional on explicit approval of a new versioned experiment and changes one model input; Queue/GEO items are documentation metadata. History remains deferred pending evidence.",
        },
    )
    write(
        RUN / "decisions/focused_decision_matrix.json",
        {
            "schema_version": "phase2e-decision-matrix.v1",
            "target_values_read": False,
            "raw_html_read": False,
            "findings": [
                {
                    "id": "F01",
                    "observation": "Seven field values reconcile to full/fit counts but TASK25 supplies constant UNKNOWN.",
                    "possible_explanations": [
                        "historical adapter intentionally withheld",
                        "adapter omission persists; intent unproven",
                    ],
                    "action": "propose one field at a time",
                    "experiment": "conditional E2E-01",
                    "what_not_to_conclude": "No predictive gain or authority for enabling all seven.",
                },
                {
                    "id": "F02",
                    "observation": "1,405 row-level floor bands carry exact policy_filtered evidence; 1,119 fit, 286 test covariates.",
                    "possible_explanations": [
                        "qualitative bands lack numeric floor precision",
                        "policy chose numeric-only canonical floor",
                    ],
                    "action": "retain bands separately for later representation review",
                    "experiment": "future floor-only study",
                    "what_not_to_conclude": "No numeric order or 1,119 full-cohort claim.",
                },
                {
                    "id": "F03",
                    "observation": "Furniture claims have 380 raw labels mapping to four accepted categories.",
                    "possible_explanations": [
                        "simple spelling variants",
                        "different furnishing/equipment claims",
                        "promotional descriptions",
                    ],
                    "action": "keep exact categories and missingness",
                    "experiment": "E2E-01 unchanged categories",
                    "what_not_to_conclude": "No verified furniture inventory or causal effect.",
                },
                {
                    "id": "F04",
                    "observation": "Legal claims are unverified; mixed claims remain separate.",
                    "possible_explanations": [
                        "ad claim",
                        "multiple claims",
                        "parser preserves claim, not legal proof",
                    ],
                    "action": "retain `_claim` name",
                    "experiment": "later claim-only experiment",
                    "what_not_to_conclude": "No verified legal status.",
                },
                {
                    "id": "F05",
                    "observation": "145 queue =131 train+8 validation+6 test; query target fields absent/null.",
                    "possible_explanations": [
                        "queue spans all partitions",
                        "target-derived flags are train-only",
                    ],
                    "action": "Phase2E erratum only; preserve Phase2D seal",
                    "experiment": "none",
                    "what_not_to_conclude": "No query-label assessment.",
                },
                {
                    "id": "F06",
                    "observation": "GEO 829 nonfinite =669 markers+160 unmarked; all 160 are test; test quality marker absent even on finite rows.",
                    "possible_explanations": [
                        "test marker not populated",
                        "stored GEO status records coordinate cases",
                        "marker absence cause unavailable",
                    ],
                    "action": "keep marker and GEO reason separate",
                    "experiment": "none",
                    "what_not_to_conclude": "No geocoder failure or validity inferred from missing marker.",
                },
                {
                    "id": "F07",
                    "observation": "42 repeated-listing groups/200 observations each have one crawler timestamp; history timestamp evidence absent.",
                    "possible_explanations": [
                        "same-crawl unit fan-out",
                        "same listing attached to units",
                        "repost possible but unproven",
                    ],
                    "action": "preserve all observations",
                    "experiment": "none until source-time evidence",
                    "what_not_to_conclude": "No repost, duplicate, or price movement conclusion.",
                },
            ],
        },
    )
    return [
        RUN / p
        for p in [
            "seven_fields/seven_field_semantic_adjudication.json",
            "categories/rare_category_adjudication.json",
            "feature_gap/feature_gap_phase2e.json",
            "decisions/preprocessing_preparation.json",
            "decisions/experiment_backlog.json",
            "decisions/integrated_data_fix_register.json",
            "decisions/focused_decision_matrix.json",
        ]
    ]


if __name__ == "__main__":
    print("\n".join(map(str, compose())))
