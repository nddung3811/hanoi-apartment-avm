"""Read-only root review of frozen Data v2; writes only a new review directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np

from avm.data.lineage import load_anchor
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from avm.modeling.models import model_config
from avm.modeling.reference_features import _fold_by_cluster
from scripts.build_data_v2_safe_index import _load_partition_boundary
from scripts.data_v2_safe_loader import index_records
from scripts.run_data_v2_t00_baseline import _feature_rows, _metrics

RUN = Path("reports/avm/data_v2/run_20261012")
PARENT = RUN / "candidate_attempt_003"
COHORT = RUN / "candidate_attempt_004"
FIT = RUN / "baseline_quality_exclusion_attempt_002/candidate_attempt_001"
QUALITY = RUN / "quality_exclusion_attempt_001"
FLAG = "city_robust_price_per_sqm_outlier_review_signal"
AUDIT = Path(
    "data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json"
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(description)


def dev_flags(path: Path, allowed: set[str]) -> tuple[set[str], dict]:
    """Index IDs first; decode records only inside the explicit DEV whitelist."""
    indices = index_records(path)
    decoded: set[str] = set()
    flagged: set[str] = set()
    with path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for item in indices:
                oid = item.identity.get("observation_id")
                if oid not in allowed:
                    continue
                require(oid not in decoded, "duplicate_dev_audit_id")
                decoded.add(oid)
                record = json.loads(data[item.start : item.end])
                if FLAG in ((record.get("review") or {}).get("suspected_causes") or []):
                    flagged.add(oid)
    require(decoded == allowed, "dev_audit_coverage_mismatch")
    return flagged, {
        "indexed_records": len(indices),
        "dev_records_decoded": len(decoded),
        "outside_dev_records_decoded": 0,
        "indexed_observation_ids": [
            item.identity.get("observation_id") for item in indices
        ],
    }


def verify_pins(root: Path, pins: dict[str, str]) -> int:
    for relative, digest in pins.items():
        require(sha(root / relative) == digest, f"pin_changed:{relative}")
    return len(pins)


def verify_frozen_inputs(root: Path) -> dict:
    cm = read(root / COHORT / "cohort_manifest.json")
    validation = read(
        root / RUN / "baseline_source_validation_quality_exclusion_v3.json"
    )
    count = verify_pins(root, validation["source_pins"])
    for name, digest in cm["sha256"].items():
        folder = (
            QUALITY
            if name in {"flagged_ids.jsonl", "flag_disposition_all_dev.jsonl"}
            else COHORT
        )
        require(sha(root / folder / name) == digest, f"cohort_pin_changed:{name}")
    old = rows(root / PARENT / "development_rows.jsonl")
    new = rows(root / COHORT / "development_rows.jsonl")
    old_by_id = {r["observation_id"]: r for r in old}
    new_by_id = {r["observation_id"]: r for r in new}
    require(len(old) == len(old_by_id) == 8075, "parent_ids_invalid")
    require(len(new) == len(new_by_id) == 8035, "revised_ids_invalid")
    flagged, access = dev_flags(root / AUDIT, set(old_by_id))
    require(set(new_by_id) == set(old_by_id) - flagged, "exclusion_membership_mismatch")
    require(
        all(new_by_id[k] == old_by_id[k] for k in new_by_id), "survivor_values_changed"
    )
    quarantine = rows(root / COHORT / "quality_review_quarantine_rows.jsonl")
    require(
        len(quarantine) == 40 and {r["observation_id"] for r in quarantine} == flagged,
        "quarantine_ids",
    )
    require(
        all(r == old_by_id[r["observation_id"]] for r in quarantine),
        "quarantine_values_changed",
    )
    flag_ledger = rows(root / QUALITY / "flagged_ids.jsonl")
    require({r["observation_id"] for r in flag_ledger} == flagged, "flag_sidecar_ids")
    counts = Counter(r["population_group"] for r in flag_ledger)
    require(
        counts == {"old_overlap": 3, "new_clean": 19, "new_proxy": 18},
        "flag_group_counts",
    )
    boundary, _ = _load_partition_boundary(
        root / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
    )
    intersections = {}
    for field, key in (
        ("observation_id", "observation_ids"),
        ("source_listing_id", "listing_ids"),
        ("property_cluster_id", "cluster_ids"),
    ):
        intersections[field] = len({r[field] for r in new} & boundary[f"heldout_{key}"])
    require(not any(intersections.values()), "dev_heldout_identity_overlap")
    indexed_ids = set(access.pop("indexed_observation_ids"))
    # This computes only ID overlap; no heldout audit record is decoded now.
    access["prior_full_parse_historical_heldout_id_overlap"] = len(
        indexed_ids & boundary["heldout_observation_ids"]
    )
    folds = rows(root / COHORT / "fold_assignments.jsonl")
    old_folds = {
        r["observation_id"]: r for r in rows(root / PARENT / "fold_assignments.jsonl")
    }
    require(
        len(folds) == 8035 and {r["observation_id"] for r in folds} == set(new_by_id),
        "fold_coverage",
    )
    require(
        all(r == old_folds[r["observation_id"]] for r in folds),
        "fold_assignment_changed",
    )
    return {
        "source_pins_verified": count,
        "rows": new,
        "folds": folds,
        "removed_by_group": dict(counts),
        "heldout_identity_overlap": intersections,
        "audit_access": access,
    }


def verify_models(root: Path, data: dict) -> dict:
    anchor = load_anchor(
        root / "configs/anchors/corrected_t00_20261010.toml", repo_root=root
    )
    contract = feature_contract(anchor.payload)
    expected_model = model_config(anchor.payload)
    fm = read(root / FIT / "fit_manifest.json")
    require(
        fm["cohort_manifest_sha256"] == sha(root / COHORT / "cohort_manifest.json"),
        "fit_cohort_binding",
    )
    require(fm["fit_count"] == fm["preprocessor_fit_count"] == 5, "fit_counts")
    for name, key in (
        ("oof_predictions.jsonl", "oof_predictions_sha256"),
        ("scored_oof_train_only.jsonl", "scored_oof_sha256"),
    ):
        require(sha(root / FIT / name) == fm[key], f"prediction_hash:{name}")
    predictions = rows(root / FIT / "scored_oof_train_only.jsonl")
    pred_by_id = {r["observation_id"]: r for r in predictions}
    require(len(predictions) == len(pred_by_id) == 8035, "prediction_coverage")
    originals = {r["observation_id"]: r for r in data["rows"]}
    require(set(originals) == set(pred_by_id), "oof_population_mismatch")
    require(
        all(
            r["asking_price_vnd"] == pred_by_id[k]["target_vnd"]
            for k, r in originals.items()
        ),
        "target_alignment",
    )
    features = _feature_rows(data["rows"])
    folds = {r["observation_id"]: r["fold_id"] for r in data["folds"]}
    reports = []
    for f in fm["folds"]:
        fid = f["fold_id"]
        for name in ("pipeline", "scope_state"):
            require(
                sha(root / FIT / f[f"{name}_path"]) == f[f"{name}_sha256"],
                f"saved_hash:{fid}:{name}",
            )
        state = joblib.load(root / FIT / f["scope_state_path"])
        pipeline = joblib.load(root / FIT / f["pipeline_path"])
        fit = [r for r in features if folds[r["observation_id"]] != fid]
        query = [
            {k: v for k, v in r.items() if k != "asking_price_vnd"}
            for r in features
            if folds[r["observation_id"]] == fid
        ]
        require(
            state["fit_observation_ids"] == [r["observation_id"] for r in fit],
            "saved_fit_order",
        )
        require(
            state["query_observation_ids"] == [r["observation_id"] for r in query],
            "saved_query_order",
        )
        matrices = build_scope_matrices(fit, query, anchor=anchor)
        hashes = {}
        for name, bundle in (("fit", matrices.fit), ("query", matrices.query)):
            digest = historical_matrix_hash(bundle.matrix)
            require(
                digest
                == historical_matrix_hash(state[f"{name}_raw_matrix"])
                == f[f"{name}_raw_matrix_sha256"],
                "rebuilt_raw_matrix_mismatch",
            )
            require(
                bundle.logical_columns == contract.logical_order,
                "logical_feature_order",
            )
            require(
                bundle.consumption_audit["seven_fields"]
                == {
                    k: len(fit if name == "fit" else query)
                    for k in bundle.consumption_audit["seven_fields"]
                },
                "seven_slots_not_unknown",
            )
            require(
                bundle.references == tuple(state[f"{name}_references"]),
                "rebuilt_references_mismatch",
            )
            encoded = pipeline.named_steps["preprocess"].transform(bundle.matrix)
            require(
                historical_matrix_hash(encoded) == f[f"{name}_encoded_matrix_sha256"],
                "encoded_hash_mismatch",
            )
            hashes[name] = digest
        names = [
            str(n) for n in pipeline.named_steps["preprocess"].get_feature_names_out()
        ]
        name_sha = hashlib.sha256(
            json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        require(
            name_sha == f["encoded_feature_names_sha256"]
            and len(names) == f["encoded_feature_width"],
            "encoded_names",
        )
        params = pipeline.named_steps["model"].get_params()
        require(
            all(
                params[k] == v == f["model_params"][k]
                for k, v in expected_model.items()
            ),
            "model_config_changed",
        )
        # Poison query labels, rebuilding features only: no estimator/preprocessor fits.
        poison = [{**r, "asking_price_vnd": -1.0} for r in query]
        poisoned = build_scope_matrices(fit, poison, anchor=anchor)
        require(
            historical_matrix_hash(poisoned.query.matrix) == hashes["query"],
            "query_target_consumed",
        )
        expected = np.array(
            [pred_by_id[r["observation_id"]]["prediction_vnd"] for r in query]
        )
        replay = np.exp(pipeline.predict(matrices.query.matrix))
        require(np.array_equal(replay, expected), "replay_mismatch")
        require(
            all(pred_by_id[r["observation_id"]]["fold"] == fid for r in query),
            "prediction_fold",
        )
        inner_map = _fold_by_cluster(
            {r["property_cluster_id"] for r in fit}, n_splits=5, seed=42
        )
        inner_checks = []
        for inner in range(5):
            iq = [r for r in fit if inner_map[r["property_cluster_id"]] == inner]
            donors = [r for r in fit if inner_map[r["property_cluster_id"]] != inner]
            overlaps = {
                k: len({r[k] for r in iq} & {r[k] for r in donors})
                for k in ("property_cluster_id", "source_listing_id")
            }
            require(not any(overlaps.values()), "inner_reference_identity_overlap")
            inner_checks.append(
                {
                    "fold": inner,
                    "query_rows": len(iq),
                    "donor_rows": len(donors),
                    "overlap": overlaps,
                }
            )
        reports.append(
            {
                "fold": fid,
                "query_rows": len(query),
                "fit_rows": len(fit),
                "raw_and_encoded_hashes_match": True,
                "references_rebuilt_match": True,
                "query_target_poison_invariant": True,
                "exact_saved_pipeline_replay": True,
                "max_absolute_replay_delta_vnd": 0,
                "encoded_width": len(names),
                "outer_isolation": matrices.isolation,
                "inner_reference_scopes": inner_checks,
            }
        )
        print(
            f"Reviewed fold {fid}: matrix/reference rebuild and pipeline replay PASS",
            flush=True,
        )
    actual = _metrics(
        np.array([r["target_vnd"] for r in predictions]),
        np.array([r["prediction_vnd"] for r in predictions]),
    )
    require(
        all(
            np.isclose(actual[k], v, rtol=1e-12, atol=1e-12)
            for k, v in fm["metrics"].items()
        ),
        "metric_mismatch",
    )
    ledger = {
        r["observation_id"]: r
        for r in rows(root / QUALITY / "flag_disposition_all_dev.jsonl")
    }
    subgroup = {}
    for group in ("old_overlap", "new_clean", "new_proxy"):
        selected = [
            r
            for r in predictions
            if ledger[r["observation_id"]]["population_group"] == group
        ]
        subgroup[group] = {
            "n": len(selected),
            **_metrics(
                np.array([r["target_vnd"] for r in selected]),
                np.array([r["prediction_vnd"] for r in selected]),
            ),
        }
    return {
        "folds": reports,
        "overall_metrics": {"n": len(predictions), **actual},
        "subgroup_metrics": subgroup,
        "new_estimator_fits": 0,
        "new_preprocessor_fits": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output", type=Path, default=RUN / "root_resume_review_attempt_001"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve()
    require(output.is_relative_to(root / RUN), "review_output_outside_data_v2_run")
    if output.exists():
        raise FileExistsError("review_attempt_exists_preserve_and_increment")
    # Byte inventory of historical evidence, including saved fold states and registries.
    preserve = [
        RUN,
        Path("reports/avm/autonomous_research_round2"),
        Path("reports/avm/phase3a_field_recovery"),
        Path("reports/avm/phase3a_furniture_recovery"),
        Path("reports/avm/phase2_research_basis"),
        Path("reports/avm/round2_extension"),
    ]
    inventory = {
        p.relative_to(root).as_posix(): sha(p)
        for folder in preserve
        for p in (root / folder).rglob("*")
        if p.is_file()
    }
    data = verify_frozen_inputs(root)
    result = verify_models(root, data)
    verified_after = verify_pins(root, inventory)
    result.update(
        {
            "schema_version": "avm.data-v2.root-resume-review.v1",
            "status": "BASELINE_TECHNICAL_PASS_WITH_RESEARCH_SCOPE_LIMITATIONS",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "reviewer": (
                "root code review and separately reconstructed diagnostics; "
                "not an independent external reviewer"
            ),
            "cohort_version": "data_v2_quality_flag_exclusion_v1",
            "cohort_manifest_sha256": sha(root / COHORT / "cohort_manifest.json"),
            "fit_manifest_sha256": sha(root / FIT / "fit_manifest.json"),
            "source_pins_verified": data["source_pins_verified"],
            "historical_files_unchanged_during_review": verified_after,
            "removed_by_group": data["removed_by_group"],
            "heldout_identity_overlap": data["heldout_identity_overlap"],
            "audit_access": data["audit_access"],
            "limitations": [
                "Prior full audit parses included 2,191 historical heldout IDs. "
                "This review decodes only parent DEV audit records; "
                "earlier access cannot be undone.",
                "The quality flag uses source-population target statistics, "
                "not fold-scoped statistics. Its adoption was informed by DEV "
                "OOF errors, although membership uses only the frozen flag.",
                "Results are conditional on the revised admission rule, "
                "not unbiased confirmation of that rule or source validity.",
                "Legacy data_anchor_id says candidate_attempt_003; actual cohort "
                "identity is candidate_attempt_004 manifest hash/cohort_version.",
                "Earlier reviewer PASS is a script run by the same agent; "
                "it is not external review.",
                "Original source validation inherits old test results; "
                "fresh targeted checks are recorded separately.",
                "Do not use a subject-price DEV exclusion as an inference "
                "feature or filter future holdout after opening its labels.",
            ],
        }
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "historical_artifact_inventory.json").write_text(
        json.dumps(inventory, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    result["historical_inventory_sha256"] = sha(
        output / "historical_artifact_inventory.json"
    )
    (output / "review_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "historical_files_verified": verified_after,
                "source_pins_verified": data["source_pins_verified"],
                "review_summary_sha256": sha(output / "review_summary.json"),
                "output": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
