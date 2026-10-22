"""Final bounded four-family AVM round on DEV_A / DEV_B.

The former validation partition is development data under this round's frozen
design. Test covariates and labels are deliberately handled only by the last
two phases, after CV selection and all four full-development fits are frozen.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from avm.data.lineage import load_anchor
from avm.diagnostics.phase2d_data import TARGET_FIELD_ALIASES
from avm.modeling.adaptive_comparables_v6 import PreparedComparableIndexV6
from avm.modeling.features.contracts import FeatureContract, feature_contract
from avm.modeling.historical_t00 import historical_matrix_hash
from avm.modeling.models import model_config, positive_target
from avm.modeling.preprocessing import build_historical_preprocessor
from avm.modeling.reference_features import ReferenceIndex
from scripts.prepare_data_v2_comparable_v6 import _validate_reference_matrix
from scripts.run_data_v2_donor_profile_block_7023_v2 import (
    PROFILE_NAMES,
    PROFILE_NUMERIC_NAMES,
    _build_candidate_preprocessor,
    _candidate_matrix,
    _feature_contract_document,
    _finite,
    _join_profile_rows,
    build_profile_features,
)
from scripts.run_data_v2_t00_closeout_7023_v1 import _feature_rows, _metrics, read_jsonl


RUN_DIR = Path("reports/avm/data_v2/run_20261013/final_4model_round_attempt_001")
T00_ROOT = Path("reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1")
EXTENDED_ROOT = Path("reports/avm/data_v2/run_20261012/extracted_cleanup_t00_attempt_003")
HELDOUT_ROOT = Path("reports/avm/data_v2/run_20261013/heldout_query_packet_7023_v1")
VALIDATION_LABELS = Path(
    "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
    "sealed_validation_baseline_attempt_001/validation_baseline_run_v3/"
    "validation_baseline_packet.jsonl"
)
VALIDATION_RECEIPT = VALIDATION_LABELS.with_name("validation_baseline_receipt.json")
MODEL_DATASET = Path(
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
)
ANCHOR_PATH = Path("configs/anchors/corrected_t00_20261010.toml")
DONOR_CONTRACT_PATH = Path(
    "reports/avm/data_v2/run_20261013/donor_profile_full_block_attempt_001/"
    "feature_contract_18_final_v1.json"
)
EXPECTED = {"trusted": 7023, "extended": 8025, "validation": 949, "test": 1242}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected_json_object:{path}")
    return value


def _id_hash(ids: Iterable[str]) -> str:
    ordered = sorted(str(value) for value in ids)
    if len(ordered) != len(set(ordered)):
        raise ValueError("duplicate_observation_ids_for_hash")
    return hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()


def _jsonl_hash(rows: list[Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _check_unique(rows: list[dict[str, Any]], label: str) -> set[str]:
    ids = [str(row["observation_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate_observation_ids:{label}")
    return set(ids)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if a < b:
            self.parent[b] = a
        else:
            self.parent[a] = b


def _identity_components(rows: list[dict[str, Any]]) -> dict[str, str]:
    uf = _UnionFind()
    row_tokens: dict[str, tuple[str, str]] = {}
    for row in rows:
        oid = str(row["observation_id"])
        listing = str(row.get("source_listing_id") or "").strip()
        cluster = str(row.get("property_cluster_id") or "").strip()
        if not listing or not cluster:
            raise ValueError(f"missing_identity_for_grouping:{oid}")
        listing_token, cluster_token = f"L:{listing}", f"C:{cluster}"
        uf.union(listing_token, cluster_token)
        row_tokens[oid] = (listing_token, cluster_token)
    roots: dict[str, list[str]] = {}
    for oid, tokens in row_tokens.items():
        root = min(uf.find(tokens[0]), uf.find(tokens[1]))
        roots.setdefault(root, []).append(oid)
    component_by_id = {}
    for root, ids in roots.items():
        component = "component:" + hashlib.sha256(root.encode("utf-8")).hexdigest()[:20]
        for oid in ids:
            component_by_id[oid] = component
    return component_by_id


def _assign_grouped_folds(rows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, str]]:
    ordered = sorted(rows, key=lambda row: str(row["observation_id"]))
    components = _identity_components(ordered)
    groups = np.asarray([components[str(row["observation_id"])] for row in ordered], dtype=object)
    ids = [str(row["observation_id"]) for row in ordered]
    if len(set(groups)) < 5:
        raise ValueError("fewer_than_five_identity_components")
    fold_by_id: dict[str, int] = {}
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    dummy = np.zeros((len(ordered), 1), dtype=np.uint8)
    for fold_id, (_, query_idx) in enumerate(splitter.split(dummy, groups=groups)):
        for index in query_idx.tolist():
            fold_by_id[ids[index]] = fold_id
    if set(fold_by_id) != set(ids):
        raise ValueError("grouped_fold_id_coverage_mismatch")
    return fold_by_id, components


def _verify_fold_isolation(rows: list[dict[str, Any]], fold_by_id: Mapping[str, int]) -> list[dict[str, Any]]:
    result = []
    component_by_id = _identity_components(rows)
    for fold_id in range(5):
        fit = [row for row in rows if fold_by_id[str(row["observation_id"])] != fold_id]
        query = [row for row in rows if fold_by_id[str(row["observation_id"])] == fold_id]
        fit_listings = {str(row["source_listing_id"]) for row in fit}
        query_listings = {str(row["source_listing_id"]) for row in query}
        fit_clusters = {str(row["property_cluster_id"]) for row in fit}
        query_clusters = {str(row["property_cluster_id"]) for row in query}
        listing_overlap = fit_listings & query_listings
        cluster_overlap = fit_clusters & query_clusters
        if listing_overlap or cluster_overlap:
            raise ValueError(f"identity_overlap_in_fold:{fold_id}")
        result.append({
            "fold_id": fold_id,
            "fit_rows": len(fit),
            "query_rows": len(query),
            "fit_components": len({component_by_id[str(row["observation_id"])] for row in fit}),
            "query_components": len({component_by_id[str(row["observation_id"])] for row in query}),
            "fit_query_source_listing_overlap_count": len(listing_overlap),
            "fit_query_property_cluster_overlap_count": len(cluster_overlap),
        })
    return result


_OBS_RE = re.compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')


def _read_jsonl_subset_by_id(path: Path, wanted: set[str]) -> list[dict[str, Any]]:
    """Decode only selected target-free packet rows; all other lines are skipped."""
    output: list[dict[str, Any]] = []
    with path.open("rb") as stream:
        for raw in stream:
            match = _OBS_RE.search(raw)
            if not match:
                raise ValueError("targetfree_packet_row_missing_observation_id")
            oid = match.group(1).decode("utf-8")
            if oid in wanted:
                row = json.loads(raw.decode("utf-8"))
                if set(TARGET_FIELD_ALIASES) & set(row):
                    raise ValueError("target_alias_present_in_targetfree_packet")
                output.append(row)
    observed = [str(row["observation_id"]) for row in output]
    if set(observed) != wanted or len(observed) != len(wanted):
        raise ValueError("targetfree_subset_id_mismatch")
    return output


def _packet_to_record(query: dict[str, Any], provenance: dict[str, Any], target: float) -> dict[str, Any]:
    if str(query["observation_id"]) != str(provenance["observation_id"]):
        raise ValueError("heldout_query_provenance_id_mismatch")
    row = {
        "observation_id": str(query["observation_id"]),
        "source_listing_id": str(provenance["source_listing_id"]),
        "property_cluster_id": str(provenance["property_cluster_id"]),
        "asking_price_vnd": float(target),
        "area_m2": query.get("area_m2"),
        "bedrooms": query.get("bedrooms"),
        "bathrooms": query.get("bathrooms"),
        "city": query.get("city"),
        "district": query.get("district"),
        "project_id": query.get("project_id"),
        "origin_partition": "former_validation",
        "origin_group": "former_validation",
        "partition_role": "development",
    }
    geo = query.get("_geo_values") or {}
    if not isinstance(geo, Mapping):
        raise ValueError("heldout_geo_values_not_object")
    row.update({str(key): value for key, value in geo.items()})
    if not math.isfinite(float(row["area_m2"])) or float(row["area_m2"]) <= 0:
        raise ValueError("former_validation_area_not_positive")
    return row


def prepare(root: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    if output.exists():
        raise FileExistsError("final_4model_round_output_exists_append_only")
    output.mkdir(parents=True)
    cohort = root / T00_ROOT / "cohort"
    inputs = {
        "trusted_manifest": root / T00_ROOT / "cohort/cohort_manifest.json",
        "trusted_rows": cohort / "development_rows.jsonl",
        "extended_manifest": root / EXTENDED_ROOT / "cohort_manifest.json",
        "extended_rows": root / EXTENDED_ROOT / "development_rows.jsonl",
        "research_new_clean": cohort / "research_only_excluded_new_clean_rows.jsonl",
        "membership_ledger": cohort / "population_membership_ledger.jsonl",
        "heldout_manifest": root / HELDOUT_ROOT / "query_packet_manifest.json",
        "heldout_rows": root / HELDOUT_ROOT / "targetfree_inference_rows.jsonl",
        "partition_provenance": root / HELDOUT_ROOT / "partition_provenance.jsonl",
        "validation_labels": root / VALIDATION_LABELS,
        "validation_receipt": root / VALIDATION_RECEIPT,
        "anchor": root / ANCHOR_PATH,
        "donor_contract": root / DONOR_CONTRACT_PATH,
    }
    for label, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"final_round_input_missing:{label}:{path}")
    trusted_manifest = _read_json(inputs["trusted_manifest"])
    extended_manifest = _read_json(inputs["extended_manifest"])
    packet_manifest = _read_json(inputs["heldout_manifest"])
    validation_receipt = _read_json(inputs["validation_receipt"])
    donor_contract = _read_json(inputs["donor_contract"])
    if int(trusted_manifest["counts"]["development_rows"]) != EXPECTED["trusted"]:
        raise ValueError("trusted_7023_manifest_count_mismatch")
    if int(extended_manifest["counts"]["development_rows"]) != EXPECTED["extended"]:
        raise ValueError("extended_8025_manifest_count_mismatch")
    if int(packet_manifest["scope"]["validation"]) != EXPECTED["validation"] or int(packet_manifest["scope"]["test"]) != EXPECTED["test"]:
        raise ValueError("heldout_query_packet_partition_count_mismatch")
    if validation_receipt.get("status") != "PASS" or int(validation_receipt.get("validation_baseline_rows", -1)) != EXPECTED["validation"]:
        raise ValueError("former_validation_label_packet_not_exact_pass")
    if int(validation_receipt.get("test_baseline_rows", -1)) != 0 or int(validation_receipt.get("test_targets_decoded", -1)) != 0:
        raise ValueError("former_validation_packet_has_test_target_access")
    if donor_contract.get("contract_sha256") not in (None, _sha(inputs["donor_contract"])):
        raise ValueError("donor_profile_contract_hash_self_pin_mismatch")

    trusted = read_jsonl(inputs["trusted_rows"])
    extended = read_jsonl(inputs["extended_rows"])
    new_clean_rows = read_jsonl(inputs["research_new_clean"])
    membership_rows = read_jsonl(inputs["membership_ledger"])
    if len(trusted) != EXPECTED["trusted"] or len(extended) != EXPECTED["extended"] or len(new_clean_rows) != 1002:
        raise ValueError("frozen_dev_source_count_mismatch")
    trusted_ids = _check_unique(trusted, "trusted")
    extended_ids = _check_unique(extended, "extended")
    new_clean_ids = _check_unique(new_clean_rows, "new_clean")
    if not trusted_ids <= extended_ids or not new_clean_ids <= extended_ids:
        raise ValueError("trusted_or_newclean_not_subset_of_extended")
    if len(extended_ids - trusted_ids) != 1002 or extended_ids - trusted_ids != new_clean_ids:
        raise ValueError("extended_minus_trusted_not_exact_newclean")
    membership = {str(row["observation_id"]): str(row["population_group"]) for row in membership_rows}
    if len(membership) != len(membership_rows):
        raise ValueError("membership_ledger_duplicate_ids")
    if {identifier for identifier, group in membership.items() if group == "new_clean" and identifier in extended_ids} != new_clean_ids:
        raise ValueError("membership_newclean_id_set_mismatch")
    extended_by_id = {str(row["observation_id"]): row for row in extended}
    trusted_by_id = {str(row["observation_id"]): row for row in trusted}
    for identifier in sorted(trusted_ids):
        ext_row, trust_row = extended_by_id[identifier], trusted_by_id[identifier]
        for field in ("source_listing_id", "property_cluster_id", "asking_price_vnd", "area_m2"):
            if ext_row.get(field) != trust_row.get(field):
                raise ValueError(f"trusted_extended_row_mismatch:{identifier}:{field}")

    provenance_rows = read_jsonl(inputs["partition_provenance"])
    provenance = {str(row["observation_id"]): row for row in provenance_rows}
    if len(provenance) != len(provenance_rows):
        raise ValueError("heldout_provenance_duplicate_ids")
    validation_ids = {oid for oid, row in provenance.items() if row.get("partition") == "validation"}
    test_provenance = [row for row in provenance.values() if row.get("partition") == "test"]
    if len(validation_ids) != EXPECTED["validation"] or len(test_provenance) != EXPECTED["test"]:
        raise ValueError("heldout_provenance_partition_count_mismatch")
    baseline_rows = read_jsonl(inputs["validation_labels"])
    if len(baseline_rows) != EXPECTED["validation"] or {str(row["observation_id"]) for row in baseline_rows} != validation_ids:
        raise ValueError("former_validation_labels_id_set_mismatch")
    packet_rows = _read_jsonl_subset_by_id(inputs["heldout_rows"], validation_ids)
    packet_by_id = {str(row["observation_id"]): row for row in packet_rows}
    labels_by_id = {str(row["observation_id"]): row for row in baseline_rows}
    val_records = []
    for oid in sorted(validation_ids):
        label = labels_by_id[oid]
        query = packet_by_id[oid]
        if label.get("partition") != "validation":
            raise ValueError(f"former_validation_label_partition_mismatch:{oid}")
        q_area, label_area = float(query["area_m2"]), float(label["baseline_area_m2"])
        if not math.isclose(q_area, label_area, rel_tol=0.0, abs_tol=0.0):
            raise ValueError(f"former_validation_target_packet_area_mismatch:{oid}")
        target = float(label["baseline_asking_price_vnd"])
        if not math.isfinite(target) or target <= 0:
            raise ValueError(f"former_validation_target_invalid:{oid}")
        val_records.append(_packet_to_record(query, provenance[oid], target))
    if _check_unique(val_records, "former_validation") != validation_ids:
        raise ValueError("former_validation_id_set_mismatch")
    if validation_ids & extended_ids:
        raise ValueError("former_validation_overlaps_extended_observation_ids")

    def annotate(row: dict[str, Any], partition: str) -> dict[str, Any]:
        oid = str(row["observation_id"])
        group = membership.get(oid)
        if group not in {"old_overlap", "new_proxy", "new_clean"}:
            raise ValueError(f"unexpected_dev_population_group:{oid}:{group}")
        result = dict(row)
        result["origin_partition"] = "extended_dev"
        result["origin_group"] = group
        result["partition_role"] = "development"
        return result

    trusted_rows = [annotate(row, "trusted") for row in trusted]
    extended_rows = [annotate(row, "extended") for row in extended]
    dev_a = sorted([*trusted_rows, *val_records], key=lambda row: str(row["observation_id"]))
    dev_b = sorted([*extended_rows, *val_records], key=lambda row: str(row["observation_id"]))
    if len(dev_a) != 7972 or len(dev_b) != 8974:
        raise ValueError("dev_a_or_dev_b_exact_row_count_mismatch")
    ids_a, ids_b = _check_unique(dev_a, "DEV_A"), _check_unique(dev_b, "DEV_B")
    if ids_a & ids_b != trusted_ids | validation_ids:
        raise ValueError("dev_a_dev_b_expected_intersection_mismatch")
    if _check_unique(val_records, "former_validation") != validation_ids:
        raise ValueError("val_role_merge_id_mismatch")

    trusted_identity = {
        str(row["source_listing_id"]) for row in trusted
    }, {str(row["property_cluster_id"]) for row in trusted}
    test_listings = {str(row["source_listing_id"]) for row in test_provenance}
    test_clusters = {str(row["property_cluster_id"]) for row in test_provenance}
    if trusted_identity[0] & test_listings or trusted_identity[1] & test_clusters:
        raise ValueError("test_identity_overlaps_frozen_trusted_dev")
    ext_listings = {str(row["source_listing_id"]) for row in extended}
    ext_clusters = {str(row["property_cluster_id"]) for row in extended}
    if ext_listings & test_listings or ext_clusters & test_clusters:
        raise ValueError("test_identity_overlaps_extended_dev")
    val_listings = {str(row["source_listing_id"]) for row in val_records}
    val_clusters = {str(row["property_cluster_id"]) for row in val_records}
    if val_listings & test_listings or val_clusters & test_clusters:
        raise ValueError("test_identity_overlaps_merged_validation_dev")

    data_summaries = {}
    for name, rows in (("DEV_A", dev_a), ("DEV_B", dev_b)):
        fold_by_id, component_by_id = _assign_grouped_folds(rows)
        fold_audit = _verify_fold_isolation(rows, fold_by_id)
        data_dir = output / name
        data_dir.mkdir()
        row_path, fold_path = data_dir / "development_rows.jsonl", data_dir / "fold_assignments.jsonl"
        _write_jsonl(row_path, rows)
        fold_rows = [
            {
                "observation_id": str(row["observation_id"]),
                "source_listing_id": str(row["source_listing_id"]),
                "property_cluster_id": str(row["property_cluster_id"]),
                "identity_component_id": component_by_id[str(row["observation_id"])],
                "fold_id": fold_by_id[str(row["observation_id"])],
                "origin_group": row["origin_group"],
            }
            for row in rows
        ]
        _write_jsonl(fold_path, fold_rows)
        data_summaries[name] = {
            "row_count": len(rows),
            "sorted_id_hash": _id_hash(row["observation_id"] for row in rows),
            "rows_sha256": _sha(row_path),
            "fold_count": len(fold_rows),
            "fold_assignments_sha256": _sha(fold_path),
            "origin_group_counts": dict(Counter(str(row["origin_group"]) for row in rows)),
            "folds": fold_audit,
            "identity_component_count": len(set(component_by_id.values())),
            "ids": sorted(str(row["observation_id"]) for row in rows),
        }
    source_pins = {label: _sha(path) for label, path in inputs.items()}
    manifest = {
        "schema_version": "avm.final-four-model-round.scope-manifest.v1",
        "status": "DEV_A_DEV_B_FROZEN_TEST_LABELS_UNOPENED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope": {"DEV_A": {"trusted": 7023, "former_validation": 949, "total": 7972},
                  "DEV_B": {"extended": 8025, "former_validation": 949, "total": 8974},
                  "test": 1242},
        "source_pins": source_pins,
        "source_hashes": {
            "trusted_manifest": trusted_manifest.get("files", {}),
            "extended_manifest": extended_manifest.get("files", {}),
            "heldout_targetfree_query_sha256": packet_manifest["outputs"]["inference_rows_sha256"],
            "validation_label_packet_sha256": validation_receipt["output_packet_sha256"],
            "validation_id_hash_from_receipt": validation_receipt["validation_observation_ids_sha256"],
        },
        "populations": data_summaries,
        "checks": {
            "trusted_ids_7023": len(trusted_ids) == 7023,
            "extended_ids_8025": len(extended_ids) == 8025,
            "new_clean_1002_exact_delta": extended_ids - trusted_ids == new_clean_ids,
            "former_validation_949_added_once": len(validation_ids) == 949 and not (validation_ids & extended_ids),
            "former_validation_area_matches_targetfree_query": True,
            "test_1242_target_rows_not_opened": True,
            "test_listing_cluster_excluded_from_both_dev_pools": True,
            "connected_identity_folds_no_listing_or_cluster_overlap": True,
            "validation_role_reclassified_as_development": True,
        },
        "test_partition_identity_only": {
            "row_count": len(test_provenance),
            "sorted_id_hash": _id_hash(row["observation_id"] for row in test_provenance),
            "identity_hash": _canonical_hash(sorted((str(row["observation_id"]), str(row["source_listing_id"]), str(row["property_cluster_id"])) for row in test_provenance)),
            "test_targets_opened": False,
        },
        "target_policy": {
            "former_validation_targets_used_as_development_labels": True,
            "test_targets_opened": False,
            "fresh_future_holdout_accessed": False,
            "qa_10216_branch_reopened": False,
        },
    }
    _write_json(output / "scope_manifest.json", manifest)
    return manifest


def _load_scoped_dataset(
    root: Path, scope_name: str, fold_assignment_path: Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, str]]:
    scope_dir = root / scope_name
    rows = read_jsonl(scope_dir / "development_rows.jsonl")
    fold_path = fold_assignment_path or (scope_dir / "fold_assignments.jsonl")
    fold_rows = read_jsonl(fold_path)
    fold_by_id = {str(row["observation_id"]): int(row["fold_id"]) for row in fold_rows}
    component_by_id = {str(row["observation_id"]): str(row["identity_component_id"]) for row in fold_rows}
    if len(rows) != len(fold_rows) or set(fold_by_id) != {str(row["observation_id"]) for row in rows}:
        raise ValueError(f"frozen_scope_fold_membership_mismatch:{scope_name}")
    return rows, fold_by_id, component_by_id


def build_devb_fold_extension(root: Path, output: Path) -> dict[str, Any]:
    """Keep DEV_A folds fixed and extend that map to DEV_B by connected identity component."""
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    a_rows = read_jsonl(output / "DEV_A/development_rows.jsonl")
    b_rows = read_jsonl(output / "DEV_B/development_rows.jsonl")
    a_assignment = read_jsonl(output / "DEV_A/fold_assignments.jsonl")
    a_fold = {str(row["observation_id"]): int(row["fold_id"]) for row in a_assignment}
    a_by_id = {str(row["observation_id"]): row for row in a_rows}
    b_ids = {str(row["observation_id"]) for row in b_rows}
    if len(a_by_id) != len(a_rows) or set(a_fold) != set(a_by_id):
        raise ValueError("dev_a_fold_membership_invalid_before_extension")
    if not set(a_by_id).issubset(b_ids):
        raise ValueError("dev_b_does_not_contain_all_dev_a_ids")
    if len(b_rows) != 8974 or len(a_rows) != 7972:
        raise ValueError("unexpected_scope_size_for_shared_fold_extension")

    component_by_id = _identity_components(b_rows)
    members_by_component: dict[str, list[str]] = defaultdict(list)
    b_by_id = {str(row["observation_id"]): row for row in b_rows}
    for identifier, component in component_by_id.items():
        members_by_component[component].append(identifier)

    fold_by_id: dict[str, int] = {}
    pending_new_components: list[tuple[str, list[str]]] = []
    conflict_components = []
    inherited_extra = []
    for component, identifiers in members_by_component.items():
        shared = sorted(set(identifiers) & set(a_by_id))
        inherited_folds = {a_fold[identifier] for identifier in shared}
        if len(inherited_folds) > 1:
            conflict_components.append({
                "identity_component_id": component,
                "shared_row_count": len(shared),
                "dev_a_fold_ids": sorted(inherited_folds),
                "shared_observation_ids": shared,
            })
            continue
        if inherited_folds:
            assigned_fold = next(iter(inherited_folds))
            for identifier in identifiers:
                fold_by_id[identifier] = assigned_fold
            inherited_extra.extend(identifier for identifier in identifiers if identifier not in a_by_id)
        else:
            pending_new_components.append((component, sorted(identifiers)))

    if conflict_components:
        raise ValueError(f"devb_components_merge_dev_a_folds:{json.dumps(conflict_components, sort_keys=True)}")

    fold_loads = [0] * 5
    for identifier, fold_id in a_fold.items():
        fold_loads[fold_id] += 1
    pending_new_components.sort(key=lambda item: (-len(item[1]), item[0]))
    new_only_component_assignment = []
    for component, identifiers in pending_new_components:
        fold_id = min(range(5), key=lambda value: (fold_loads[value], value))
        for identifier in identifiers:
            fold_by_id[identifier] = fold_id
        fold_loads[fold_id] += len(identifiers)
        new_only_component_assignment.append({
            "identity_component_id": component,
            "row_count": len(identifiers),
            "fold_id": fold_id,
        })

    if set(fold_by_id) != b_ids or any(fold_by_id[identifier] != a_fold[identifier] for identifier in a_by_id):
        raise ValueError("devb_extension_map_coverage_or_shared_fold_parity_failure")
    isolation = _verify_fold_isolation(b_rows, fold_by_id)
    extension_rows = []
    for row in sorted(b_rows, key=lambda item: str(item["observation_id"])):
        oid = str(row["observation_id"])
        extension_rows.append({
            "observation_id": oid,
            "source_listing_id": str(row["source_listing_id"]),
            "property_cluster_id": str(row["property_cluster_id"]),
            "identity_component_id": component_by_id[oid],
            "fold_id": fold_by_id[oid],
            "origin_group": str(row["origin_group"]),
        })
    assignment_path = output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl"
    _write_jsonl(assignment_path, extension_rows)
    manifest = {
        "schema_version": "avm.final-four-model-round-devb-shared-fold-extension.v1",
        "status": "DEV_B_FOLDS_EXTEND_DEV_A_MAP",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dev_a_rows": len(a_rows),
        "dev_b_rows": len(b_rows),
        "shared_rows": len(a_by_id),
        "shared_row_fold_parity_count": len(a_by_id),
        "shared_row_fold_parity": True,
        "dev_a_fold_assignment_sha256": _sha(output / "DEV_A/fold_assignments.jsonl"),
        "dev_b_original_independent_fold_assignment_sha256": _sha(output / "DEV_B/fold_assignments.jsonl"),
        "dev_b_extended_fold_assignment_path": str(assignment_path.relative_to(output)),
        "dev_b_extended_fold_assignment_sha256": _sha(assignment_path),
        "identity_component_count_dev_b": len(members_by_component),
        "components_merging_dev_a_folds": len(conflict_components),
        "shared_rows_in_conflicting_components": 0,
        "additional_rows_inherited_from_existing_dev_a_component": len(inherited_extra),
        "new_components_assigned_deterministically": len(pending_new_components),
        "fold_row_loads": {str(index): count for index, count in enumerate(fold_loads)},
        "fold_identity_overlap_checks": isolation,
        "new_only_component_assignment_sha256": _canonical_hash(new_only_component_assignment),
        "additional_rows_by_origin_group": dict(Counter(str(row["origin_group"]) for row in b_rows if str(row["observation_id"]) not in a_by_id)),
        "test_targets_opened": False,
    }
    _write_json(output / "devb_fold_extension_manifest_v1.json", manifest)
    return manifest


def _assert_no_identity_overlap(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], label: str) -> None:
    overlap_listing = {str(row["source_listing_id"]) for row in fit_rows} & {str(row["source_listing_id"]) for row in query_rows}
    overlap_cluster = {str(row["property_cluster_id"]) for row in fit_rows} & {str(row["property_cluster_id"]) for row in query_rows}
    if overlap_listing or overlap_cluster:
        raise ValueError(f"identity_overlap:{label}:listing={len(overlap_listing)}:cluster={len(overlap_cluster)}")


def _fold_rows(rows: list[dict[str, Any]], fold_by_id: Mapping[str, int], fold_id: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fit = [row for row in rows if fold_by_id[str(row["observation_id"])] != fold_id]
    query = [row for row in rows if fold_by_id[str(row["observation_id"])] == fold_id]
    if not fit or not query:
        raise ValueError(f"empty_grouped_fold:{fold_id}")
    _assert_no_identity_overlap(fit, query, f"outer_fold_{fold_id}")
    return fit, query


def _targetless(row: Mapping[str, Any]) -> dict[str, Any]:
    result = {str(key): value for key, value in row.items() if key not in TARGET_FIELD_ALIASES}
    leaked = TARGET_FIELD_ALIASES & set(result)
    if leaked:
        raise ValueError(f"target_alias_not_stripped:{sorted(leaked)}")
    return result


def _historical_replay_geo_row(query: Mapping[str, Any]) -> dict[str, Any]:
    """Expose authoritative packet GEO to the historical flat-row adapter.

    Used only at the historical replay boundary. Training/OOF construction and
    frozen packet contents remain unchanged. None and zero retain their meaning.
    """
    if TARGET_FIELD_ALIASES & set(query):
        raise ValueError("target_key_in_historical_replay_query")
    geo = query.get("_geo_values")
    if not isinstance(geo, Mapping):
        raise ValueError("historical_replay_geo_mapping_missing")
    from scripts.run_data_v2_t00_closeout_7023_v1 import GEO_FIELDS

    return {**query, **{field: geo.get(field) for field in GEO_FIELDS}}


def _refs_to_dict(refs: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row["observation_id"]): row for row in refs}
    expected = {str(row["observation_id"]) for row in rows}
    if len(result) != len(refs) or set(result) != expected:
        raise ValueError("reference_feature_id_alignment_mismatch")
    return result


def _reference_log(reference: Mapping[str, Any]) -> float:
    raw = _finite(reference.get("reference_ppsqm"))
    if raw is None or raw <= 0:
        raise ValueError("reference_index_value_not_positive_finite")
    return math.log(raw)


def _compact_audit(audit: Mapping[str, Any], *, inner_fold: int | None = None, outer_fold: int | None = None) -> dict[str, Any]:
    donors = audit.get("selected_donors", [])
    profile_features = {
        str(name): (None if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)) else value)
        for name, value in audit.get("profile_features", {}).items()
    }
    return {
        "observation_id": str(audit["observation_id"]),
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "parent_level": audit.get("parent_level"),
        "selected_donor_count": len(donors),
        "selected_donor_ids": [str(item["observation_id"]) for item in donors],
        "selected_donor_listings": [str(item["source_listing_id"]) for item in donors],
        "selected_donor_clusters": [str(item["property_cluster_id"]) for item in donors],
        "selected_donor_tiers": [str(item["tier"]) for item in donors],
        "profile_features": profile_features,
    }


def _build_training_matrices(
    rows: list[dict[str, Any]],
    contract: FeatureContract,
    *,
    include_profile: bool,
    audit_path: Path | None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: str(row["observation_id"]))
    feature_rows = _feature_rows(ordered)
    fold_by_id, components = _assign_grouped_folds(ordered)
    base_by_id: dict[str, list[Any]] = {}
    profile_by_id: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    fold_counts = []
    for inner_fold in range(5):
        fit_rows = [row for row in feature_rows if fold_by_id[str(row["observation_id"])] != inner_fold]
        query_full = [row for row in feature_rows if fold_by_id[str(row["observation_id"])] == inner_fold]
        _assert_no_identity_overlap(fit_rows, query_full, f"nested_fold_{inner_fold}")
        query_rows = [_targetless(row) for row in query_full]
        ref_index = ReferenceIndex(fit_rows, smoothing_strength=0.0)
        references = ref_index.transform(query_rows)
        ref_by_id = _refs_to_dict(references, query_rows)
        bundle = __import__("avm.modeling.features.contracts", fromlist=["build_historical_matrix"]).build_historical_matrix(
            query_rows, references, fit_rows=feature_rows, contract=contract
        )
        for row, values in zip(query_rows, bundle.matrix.tolist(), strict=True):
            base_by_id[str(row["observation_id"])] = values
        if include_profile:
            v6_index = PreparedComparableIndexV6(fit_rows)
            fit_by_id = {str(row["observation_id"]): row for row in fit_rows}
            for query in query_rows:
                oid = str(query["observation_id"])
                ref = ref_by_id[oid]
                ref_log = _reference_log(ref)
                v6 = v6_index.transform(query, t00_reference_log_ppsqm=ref_log)
                if int(v6["query_listing_overlap_count"]) or int(v6["query_cluster_overlap_count"]):
                    raise ValueError(f"nested_v6_identity_overlap:{inner_fold}:{oid}")
                profile, audit = build_profile_features(
                    query, v6, fit_rows, t00_reference_log_ppsqm=ref_log,
                    permitted_fit_by_id=fit_by_id,
                )
                profile_by_id[oid] = profile
                audit_rows.append(_compact_audit(audit, inner_fold=inner_fold))
        fold_counts.append({"fold_id": inner_fold, "fit_rows": len(fit_rows), "query_rows": len(query_rows)})
    expected_ids = {str(row["observation_id"]) for row in ordered}
    if set(base_by_id) != expected_ids or len(base_by_id) != len(ordered):
        raise ValueError("nested_base_training_feature_id_set_mismatch")
    x34 = np.asarray([base_by_id[str(row["observation_id"])] for row in ordered], dtype=object)
    if x34.shape != (len(ordered), 34):
        raise ValueError(f"nested_t00_matrix_width_mismatch:{x34.shape}")
    x52 = None
    if include_profile:
        if set(profile_by_id) != expected_ids:
            raise ValueError("nested_profile_training_feature_id_set_mismatch")
        profile = _join_profile_rows(ordered, [profile_by_id[str(row["observation_id"])] for row in ordered], fold_id=-1)
        x52 = np.column_stack((x34, profile))
        if x52.shape != (len(ordered), 52):
            raise ValueError(f"nested_profile_training_matrix_width_mismatch:{x52.shape}")
    if audit_path is not None and include_profile:
        _write_jsonl(audit_path, audit_rows)
    details = {
        "nested_folds": fold_counts,
        "nested_training_rows": len(ordered),
        "identity_component_count": len(set(components.values())),
        "t00_matrix_sha256": historical_matrix_hash(x34),
        "profile_matrix_sha256": historical_matrix_hash(x52) if x52 is not None else None,
        "profile_nested_audit_sha256": _sha(audit_path) if audit_path and audit_path.exists() else None,
        "query_targets_stripped": True,
        "listing_cluster_fit_query_overlap_count": 0,
    }
    return x34, x52, details


def _build_outer_query_matrices(
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    contract: FeatureContract,
    *,
    include_profile: bool,
    outer_fold: int,
    audit_path: Path | None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    fit_features = _feature_rows(fit_rows)
    query_full_features = _feature_rows(query_rows)
    query_features = [_targetless(row) for row in query_full_features]
    ref_index = ReferenceIndex(fit_features, smoothing_strength=0.0)
    references = ref_index.transform(query_features)
    refs_by_id = _refs_to_dict(references, query_features)
    from avm.modeling.features.contracts import build_historical_matrix

    bundle = build_historical_matrix(query_features, references, fit_rows=fit_features, contract=contract)
    x34 = np.asarray(bundle.matrix, dtype=object)
    if x34.shape != (len(query_rows), 34):
        raise ValueError(f"outer_query_t00_matrix_width_mismatch:{outer_fold}:{x34.shape}")
    x52 = None
    audits = []
    if include_profile:
        index = PreparedComparableIndexV6(fit_features)
        fit_by_id = {str(row["observation_id"]): row for row in fit_features}
        profiles = []
        for query in query_features:
            oid = str(query["observation_id"])
            ref_log = _reference_log(refs_by_id[oid])
            v6 = index.transform(query, t00_reference_log_ppsqm=ref_log)
            if int(v6["query_listing_overlap_count"]) or int(v6["query_cluster_overlap_count"]):
                raise ValueError(f"outer_v6_identity_overlap:{outer_fold}:{oid}")
            profile, audit = build_profile_features(
                query, v6, fit_features, t00_reference_log_ppsqm=ref_log,
                permitted_fit_by_id=fit_by_id,
            )
            profiles.append(profile)
            audits.append(_compact_audit(audit, outer_fold=outer_fold))
        profile_matrix = _join_profile_rows(query_features, profiles, fold_id=outer_fold)
        x52 = np.column_stack((x34, profile_matrix))
        if x52.shape != (len(query_rows), 52):
            raise ValueError(f"outer_query_profile_matrix_width_mismatch:{outer_fold}:{x52.shape}")
        if audit_path is not None:
            _write_jsonl(audit_path, audits)
    return x34, x52, {
        "query_rows": len(query_rows),
        "t00_matrix_sha256": historical_matrix_hash(x34),
        "profile_matrix_sha256": historical_matrix_hash(x52) if x52 is not None else None,
        "v6_query_audit_sha256": _sha(audit_path) if audit_path and audit_path.exists() else None,
        "query_targets_stripped": all(not (TARGET_FIELD_ALIASES & set(row)) for row in query_features),
        "listing_cluster_fit_query_overlap_count": 0,
    }


def materialize_features(
    root: Path,
    output: Path,
    cache_name: str = "fold_feature_cache",
    *,
    scope_names: tuple[str, ...] = ("DEV_A", "DEV_B"),
    fold_assignment_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    scope_manifest_path = output / "scope_manifest.json"
    if not scope_manifest_path.is_file():
        raise FileNotFoundError("frozen_scope_manifest_required_before_features")
    scope_manifest = _read_json(scope_manifest_path)
    if scope_manifest.get("status") != "DEV_A_DEV_B_FROZEN_TEST_LABELS_UNOPENED":
        raise ValueError("scope_manifest_not_frozen")
    anchor = load_anchor(root / ANCHOR_PATH, repo_root=root)
    contract = feature_contract(anchor.payload)
    if len(contract.logical_order) != 34:
        raise ValueError("frozen_t00_feature_contract_not_34")
    donor_contract = _read_json(root / DONOR_CONTRACT_PATH)
    expected_profile_names = tuple(item["name"] for item in donor_contract["profile_slots"])
    if expected_profile_names != tuple(PROFILE_NAMES):
        raise ValueError("frozen_donor_profile_contract_slot_order_mismatch")
    if len(PROFILE_NAMES) != 18:
        raise ValueError("frozen_donor_profile_contract_not_18")
    feature_root = output / cache_name
    if feature_root.exists():
        raise FileExistsError("fold_feature_cache_already_exists_append_only")
    feature_root.mkdir()
    if not scope_names or any(name not in {"DEV_A", "DEV_B"} for name in scope_names) or len(set(scope_names)) != len(scope_names):
        raise ValueError("invalid_feature_cache_scope_names")
    overrides = dict(fold_assignment_overrides or {})
    if set(overrides) - set(scope_names):
        raise ValueError("fold_assignment_override_for_unrequested_scope")
    summaries = {}
    fold_input_hashes = {}
    for scope_name in scope_names:
        override_path = (output / overrides[scope_name]).resolve() if scope_name in overrides else None
        rows, fold_by_id, _ = _load_scoped_dataset(output, scope_name, override_path)
        fold_path = override_path or (output / scope_name / "fold_assignments.jsonl")
        fold_input_hashes[scope_name] = {
            "path": str(fold_path.relative_to(output)),
            "sha256": _sha(fold_path),
        }
        scope_out = feature_root / scope_name
        scope_out.mkdir()
        fold_summaries = []
        for fold_id in range(5):
            fit_rows, query_rows = _fold_rows(rows, fold_by_id, fold_id)
            fold_dir = scope_out / f"fold_{fold_id}"
            fold_dir.mkdir()
            fit_audit_path = fold_dir / "nested_fit_v6_selection.jsonl"
            query_audit_path = fold_dir / "outer_query_v6_selection.jsonl"
            x_fit34, x_fit52, fit_detail = _build_training_matrices(
                fit_rows, contract, include_profile=True, audit_path=fit_audit_path
            )
            x_query34, x_query52, query_detail = _build_outer_query_matrices(
                fit_rows, query_rows, contract, include_profile=True,
                outer_fold=fold_id, audit_path=query_audit_path,
            )
            fit_order = [str(row["observation_id"]) for row in sorted(fit_rows, key=lambda row: str(row["observation_id"]))]
            query_order = [str(row["observation_id"]) for row in query_rows]
            npz_path = fold_dir / "fold_feature_matrices.npz"
            np.savez_compressed(
                npz_path,
                fit_observation_ids=np.asarray(fit_order, dtype=str),
                query_observation_ids=np.asarray(query_order, dtype=str),
                fit_34=np.asarray(x_fit34, dtype=object),
                query_34=np.asarray(x_query34, dtype=object),
                fit_52=np.asarray(x_fit52, dtype=object),
                query_52=np.asarray(x_query52, dtype=object),
            )
            fold_summaries.append({
                "fold_id": fold_id,
                "fit_rows": len(fit_rows), "query_rows": len(query_rows),
                "fit_query_source_listing_overlap_count": 0,
                "fit_query_property_cluster_overlap_count": 0,
                "fit_matrix_34_sha256": historical_matrix_hash(x_fit34),
                "query_matrix_34_sha256": historical_matrix_hash(x_query34),
                "fit_matrix_52_sha256": historical_matrix_hash(x_fit52),
                "query_matrix_52_sha256": historical_matrix_hash(x_query52),
                "matrix_npz_path": str(npz_path.relative_to(output)),
                "matrix_npz_sha256": _sha(npz_path),
                "nested_fit_audit_path": str(fit_audit_path.relative_to(output)),
                "nested_fit_audit_sha256": _sha(fit_audit_path),
                "outer_query_audit_path": str(query_audit_path.relative_to(output)),
                "outer_query_audit_sha256": _sha(query_audit_path),
                "fit_construction": fit_detail,
                "query_construction": query_detail,
                "all_outer_query_targets_removed": bool(query_detail["query_targets_stripped"]),
            })
        summaries[scope_name] = {
            "rows": len(rows),
            "folds": fold_summaries,
        }
    result = {
        "schema_version": "avm.final-four-model-round-feature-cache-manifest.v1",
        "status": "FOLD_FEATURES_MATERIALIZED_TARGET_SAFE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope_manifest_sha256": _sha(scope_manifest_path),
        "anchor_sha256": _sha(root / ANCHOR_PATH),
        "t00_logical_contract_width": 34,
        "donor_profile_contract_sha256": _sha(root / DONOR_CONTRACT_PATH),
        "v6_engine_sha256": _sha(root / "src/avm/modeling/adaptive_comparables_v6.py"),
        "entrypoint_sha256": _sha(root / Path(__file__).relative_to(root)),
        "scope_names": list(scope_names),
        "fold_assignment_inputs": fold_input_hashes,
        "families": summaries,
        "test_rows_or_labels_read": False,
        "qa_10216_reopened": False,
    }
    _write_json(feature_root / "feature_cache_manifest.json", result)
    return result


def _search_configurations(anchor_payload: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Small, fixed three-config grid per requested model family."""
    lgbm_t00 = model_config(dict(anchor_payload))
    lgbm_configs = [
        {"config_id": "lgbm_t00_anchor", "params": {**lgbm_t00, "verbosity": -1}},
        {
            "config_id": "lgbm_compact_leaves15",
            "params": {
                "n_estimators": 180, "num_leaves": 15, "learning_rate": 0.05,
                "min_child_samples": 15, "reg_lambda": 1.0, "reg_alpha": 0.0,
                "subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0,
                "objective": "regression", "random_state": 42, "n_jobs": 1,
                "deterministic": True, "force_col_wise": True, "verbosity": -1,
            },
        },
        {
            "config_id": "lgbm_compact_leaves31",
            "params": {
                "n_estimators": 240, "num_leaves": 31, "learning_rate": 0.035,
                "min_child_samples": 25, "reg_lambda": 2.0, "reg_alpha": 0.0,
                "subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0,
                "objective": "regression", "random_state": 42, "n_jobs": 1,
                "deterministic": True, "force_col_wise": True, "verbosity": -1,
            },
        },
    ]
    return {
        "LightGBM": lgbm_configs,
        "XGBoost": [
            {"config_id": "xgb_depth3_leaf1", "params": {"n_estimators": 180, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 1.0}},
            {"config_id": "xgb_depth4_leaf5", "params": {"n_estimators": 260, "max_depth": 4, "learning_rate": 0.04, "min_child_weight": 5.0}},
            {"config_id": "xgb_depth5_leaf2", "params": {"n_estimators": 320, "max_depth": 5, "learning_rate": 0.035, "min_child_weight": 2.0}},
        ],
        "CatBoost": [
            {"config_id": "cat_depth4_l2_3", "params": {"iterations": 180, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 3.0}},
            {"config_id": "cat_depth5_l2_5", "params": {"iterations": 260, "depth": 5, "learning_rate": 0.04, "l2_leaf_reg": 5.0}},
            {"config_id": "cat_depth6_l2_10", "params": {"iterations": 320, "depth": 6, "learning_rate": 0.035, "l2_leaf_reg": 10.0}},
        ],
        "ExtraTreesRegressor": [
            {"config_id": "extra_240_leaf2_all", "params": {"n_estimators": 240, "min_samples_leaf": 2, "max_features": 1.0}},
            {"config_id": "extra_320_leaf3_80pct", "params": {"n_estimators": 320, "min_samples_leaf": 3, "max_features": 0.8}},
            {"config_id": "extra_400_leaf4_sqrt", "params": {"n_estimators": 400, "min_samples_leaf": 4, "max_features": 1.0}},
        ],
    }


def freeze_search_config_manifest(root: Path, output: Path) -> dict[str, Any]:
    """Freeze the bounded search before any estimator fit in this round."""
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    scope = _read_json(output / "scope_manifest.json")
    fold_ext = _read_json(output / "devb_fold_extension_manifest_v1.json")
    a_cache = _read_json(output / "fold_feature_cache_attempt_004/feature_cache_manifest.json")
    b_cache = _read_json(output / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json")
    donor_contract_path = root / DONOR_CONTRACT_PATH
    anchor = load_anchor(root / ANCHOR_PATH, repo_root=root)
    configs = _search_configurations(anchor.payload)
    if set(configs) != {"LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor"}:
        raise ValueError("model_family_registry_mismatch")
    if any(len(items) != 3 for items in configs.values()):
        raise ValueError("search_grid_must_have_exactly_three_configs_per_family")
    if fold_ext.get("shared_row_fold_parity_count") != 7972 or fold_ext.get("components_merging_dev_a_folds") != 0:
        raise ValueError("shared_fold_extension_not_valid")
    if a_cache.get("families", {}).get("DEV_A", {}).get("rows") != 7972:
        raise ValueError("dev_a_feature_cache_invalid")
    if b_cache.get("families", {}).get("DEV_B", {}).get("rows") != 8974:
        raise ValueError("dev_b_shared_feature_cache_invalid")
    manifest = {
        "schema_version": "avm.final-four-model-round-search-config.v1",
        "status": "BOUNDED_SEARCH_FROZEN_BEFORE_CV",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope_manifest_sha256": _sha(output / "scope_manifest.json"),
        "devb_fold_extension_manifest_sha256": _sha(output / "devb_fold_extension_manifest_v1.json"),
        "dev_a_feature_cache_manifest_sha256": _sha(output / "fold_feature_cache_attempt_004/feature_cache_manifest.json"),
        "dev_b_feature_cache_manifest_sha256": _sha(output / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json"),
        "anchor_sha256": _sha(root / ANCHOR_PATH),
        "base_feature_width": 34,
        "donor_profile_width": 18,
        "donor_profile_contract_sha256": _sha(donor_contract_path),
        "populations": {"DEV_A": 7972, "DEV_B": 8974},
        "feature_widths": [34, 52],
        "search_grid": configs,
        "cv_design": {
            "splitter": "GroupKFold(n_splits=5, shuffle=True, random_state=42)",
            "identity_groups": "connected components of source_listing_id/property_cluster_id",
            "dev_a_fold_map": "existing deterministic DEV_A grouped fold map retained",
            "dev_b_fold_map": "DEV_A map extended to DEV_B without reshuffling any shared row",
            "primary_selection_metric": "pooled OOF MAPE across the five query folds",
            "tie_breakers": ["P95 APE", "MdAPE", "absolute signed bias", "Within20 descending", "34 slots before 52", "DEV_A before DEV_B", "config_id lexical"],
            "target": "log(asking_price_vnd)",
            "test_targets_opened": False,
        },
        "test_access_policy": "No test labels read before final four configurations and target-free predictions are hash-frozen.",
        "estimator_fit_count_planned": 240,
        "estimator_fit_count_at_freeze": 0,
    }
    path = output / "search_config_manifest_v1.json"
    if path.exists():
        raise FileExistsError("search_config_manifest_is_append_only")
    _write_json(path, manifest)
    manifest["manifest_sha256"] = _sha(path)
    return manifest


def _build_estimator(family: str, config: Mapping[str, Any], seed: int):
    params = dict(config["params"])
    if family == "LightGBM":
        from lightgbm import LGBMRegressor
        params["random_state"] = seed
        return LGBMRegressor(**params)
    if family == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(
            **params, objective="reg:squarederror", tree_method="hist", n_jobs=1,
            random_state=seed, verbosity=0,
        )
    if family == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            **params, loss_function="RMSE", random_seed=seed, thread_count=1,
            verbose=False, allow_writing_files=False,
        )
    if family == "ExtraTreesRegressor":
        return ExtraTreesRegressor(**params, criterion="squared_error", n_jobs=1, random_state=seed)
    raise ValueError(f"unsupported_model_family:{family}")


def _hash_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    h = hashlib.sha256()
    h.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    h.update(array.tobytes(order="C"))
    return h.hexdigest()


def materialize_encoded_cv_cache(root: Path, output: Path, cache_name: str = "encoded_cv_cache_v1") -> dict[str, Any]:
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    config_manifest_path = output / "search_config_manifest_v1.json"
    if not config_manifest_path.is_file():
        raise FileNotFoundError("search_grid_must_be_frozen_before_encoding")
    config_manifest = _read_json(config_manifest_path)
    if config_manifest.get("status") != "BOUNDED_SEARCH_FROZEN_BEFORE_CV":
        raise ValueError("search_grid_not_frozen")
    encoded_root = output / cache_name
    if encoded_root.exists():
        raise FileExistsError("encoded_cv_cache_append_only")
    encoded_root.mkdir()
    anchor = load_anchor(root / ANCHOR_PATH, repo_root=root)
    contract = feature_contract(anchor.payload)
    fold_cache_paths = {
        "DEV_A": output / "fold_feature_cache_attempt_004/DEV_A",
        "DEV_B": output / "fold_feature_cache_devb_shared_v1/DEV_B",
    }
    scope_paths = {scope: output / scope / "development_rows.jsonl" for scope in ("DEV_A", "DEV_B")}
    summaries = {}
    for scope_name in ("DEV_A", "DEV_B"):
        rows = read_jsonl(scope_paths[scope_name])
        by_id = {str(row["observation_id"]): row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError(f"duplicate_scope_ids:{scope_name}")
        scope_out = encoded_root / scope_name
        scope_out.mkdir()
        fold_records = []
        for fold_id in range(5):
            source = fold_cache_paths[scope_name] / f"fold_{fold_id}/fold_feature_matrices.npz"
            with np.load(source, allow_pickle=True) as data:
                fit_ids = [str(value) for value in data["fit_observation_ids"].tolist()]
                query_ids = [str(value) for value in data["query_observation_ids"].tolist()]
                matrices = {width: (data[f"fit_{width}"], data[f"query_{width}"]) for width in (34, 52)}
            if len(fit_ids) != len(set(fit_ids)) or len(query_ids) != len(set(query_ids)) or set(fit_ids) & set(query_ids):
                raise ValueError(f"cv_matrix_id_overlap:{scope_name}:{fold_id}")
            if set(fit_ids) | set(query_ids) != set(by_id):
                raise ValueError(f"cv_matrix_scope_membership_mismatch:{scope_name}:{fold_id}")
            fold_out = scope_out / f"fold_{fold_id}"
            fold_out.mkdir()
            feature_summaries = {}
            for width, (fit_raw, query_raw) in matrices.items():
                preprocessor = build_historical_preprocessor(contract) if width == 34 else _build_candidate_preprocessor(contract)
                x_fit = np.asarray(preprocessor.fit_transform(fit_raw), dtype=np.float64)
                x_query = np.asarray(preprocessor.transform(query_raw), dtype=np.float64)
                names = [str(name) for name in preprocessor.get_feature_names_out()]
                if x_fit.ndim != 2 or x_query.ndim != 2 or x_fit.shape[1] != x_query.shape[1] or x_fit.shape[1] != len(names):
                    raise ValueError(f"encoded_width_mismatch:{scope_name}:{fold_id}:{width}")
                path = fold_out / f"encoded_{width}.npz"
                np.savez_compressed(
                    path,
                    fit_observation_ids=np.asarray(fit_ids, dtype=str),
                    query_observation_ids=np.asarray(query_ids, dtype=str),
                    fit_encoded=x_fit,
                    query_encoded=x_query,
                )
                names_path = fold_out / f"encoded_{width}_feature_names.json"
                _write_json(names_path, {"feature_names": names, "encoded_width": len(names), "logical_width": width})
                feature_summaries[str(width)] = {
                    "encoded_width": len(names),
                    "fit_hash": _hash_array(x_fit),
                    "query_hash": _hash_array(x_query),
                    "npz_path": str(path.relative_to(output)),
                    "npz_sha256": _sha(path),
                    "names_path": str(names_path.relative_to(output)),
                    "names_sha256": _sha(names_path),
                    "fit_rows": len(fit_ids),
                    "query_rows": len(query_ids),
                }
            fold_records.append({"fold_id": fold_id, "features": feature_summaries})
        summaries[scope_name] = {"rows": len(rows), "folds": fold_records}
    manifest = {
        "schema_version": "avm.final-four-model-round-encoded-cv-cache.v1",
        "status": "ENCODED_FOLD_MATRICES_READY_FOR_CV",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "search_config_manifest_sha256": _sha(config_manifest_path),
        "scope_manifest_sha256": _sha(output / "scope_manifest.json"),
        "feature_cache_dev_a_sha256": _sha(output / "fold_feature_cache_attempt_004/feature_cache_manifest.json"),
        "feature_cache_dev_b_sha256": _sha(output / "fold_feature_cache_devb_shared_v1/feature_cache_manifest.json"),
        "fold_extension_manifest_sha256": _sha(output / "devb_fold_extension_manifest_v1.json"),
        "families": summaries,
        "test_rows_or_labels_read": False,
    }
    _write_json(encoded_root / "encoded_cv_cache_manifest.json", manifest)
    return manifest


def run_grouped_cv(root: Path, output: Path, encoded_cache_name: str = "encoded_cv_cache_v1") -> dict[str, Any]:
    """Fit the frozen bounded grid on grouped OOF matrices; this phase never reads test labels."""
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    config_path = output / "search_config_manifest_v1.json"
    config_manifest = _read_json(config_path)
    encoded_root = output / encoded_cache_name
    encoded_manifest_path = encoded_root / "encoded_cv_cache_manifest.json"
    encoded_manifest = _read_json(encoded_manifest_path)
    if encoded_manifest.get("status") != "ENCODED_FOLD_MATRICES_READY_FOR_CV":
        raise ValueError("encoded_cv_cache_not_frozen")
    if encoded_manifest.get("search_config_manifest_sha256") != _sha(config_path):
        raise ValueError("encoded_cache_config_pin_mismatch")
    prediction_root = output / "cv_predictions_v1"
    if prediction_root.exists():
        raise FileExistsError("cv_predictions_append_only")
    prediction_root.mkdir()
    rows_by_scope = {scope: read_jsonl(output / scope / "development_rows.jsonl") for scope in ("DEV_A", "DEV_B")}
    fold_by_id_by_scope = {
        "DEV_A": {str(row["observation_id"]): int(row["fold_id"]) for row in read_jsonl(output / "DEV_A/fold_assignments.jsonl")},
        "DEV_B": {str(row["observation_id"]): int(row["fold_id"]) for row in read_jsonl(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl")},
    }
    origin_by_id = {scope: {str(row["observation_id"]): str(row["origin_group"]) for row in rows} for scope, rows in rows_by_scope.items()}
    row_by_id = {scope: {str(row["observation_id"]): row for row in rows} for scope, rows in rows_by_scope.items()}
    configs = config_manifest["search_grid"]
    cv_rows = []
    summary = []
    fit_count = 0
    started = time.perf_counter()
    for scope_name in ("DEV_A", "DEV_B"):
        for width in (34, 52):
            for family, family_configs in configs.items():
                for candidate in family_configs:
                    candidate_started = time.perf_counter()
                    prediction_rows = []
                    fold_metrics = {}
                    for fold_id in range(5):
                        fold_dir = encoded_root / scope_name / f"fold_{fold_id}"
                        with np.load(fold_dir / f"encoded_{width}.npz", allow_pickle=False) as data:
                            fit_ids = [str(value) for value in data["fit_observation_ids"].tolist()]
                            query_ids = [str(value) for value in data["query_observation_ids"].tolist()]
                            x_fit = data["fit_encoded"]
                            x_query = data["query_encoded"]
                        fold_map = fold_by_id_by_scope[scope_name]
                        if any(fold_map[oid] == fold_id for oid in fit_ids) or any(fold_map[oid] != fold_id for oid in query_ids):
                            raise ValueError(f"oof_fold_assignment_matrix_mismatch:{scope_name}:{fold_id}")
                        fit_rows = [row_by_id[scope_name][oid] for oid in fit_ids]
                        query_rows = [row_by_id[scope_name][oid] for oid in query_ids]
                        y_fit = np.log(positive_target(fit_rows))
                        y_true = positive_target(query_rows)
                        estimator = _build_estimator(family, candidate, seed=42 + fold_id)
                        fit_started = time.perf_counter()
                        estimator.fit(x_fit, y_fit)
                        fit_seconds = time.perf_counter() - fit_started
                        with np.errstate(over="ignore", invalid="ignore"):
                            prediction = np.exp(np.asarray(estimator.predict(x_query), dtype=float))
                        if not np.isfinite(prediction).all() or (prediction <= 0).any():
                            raise ValueError(f"nonfinite_prediction:{scope_name}:{width}:{family}:{candidate['config_id']}:{fold_id}")
                        fit_count += 1
                        fold_metrics[str(fold_id)] = {
                            "n": len(query_ids),
                            "metrics": _metrics(y_true, prediction),
                            "fit_runtime_seconds": fit_seconds,
                        }
                        for oid, truth, predicted in zip(query_ids, y_true, prediction, strict=True):
                            row = row_by_id[scope_name][oid]
                            prediction_rows.append({
                                "population": scope_name,
                                "feature_width": width,
                                "model_family": family,
                                "config_id": candidate["config_id"],
                                "fold_id": fold_id,
                                "observation_id": oid,
                                "source_listing_id": str(row["source_listing_id"]),
                                "property_cluster_id": str(row["property_cluster_id"]),
                                "origin_group": origin_by_id[scope_name][oid],
                                "target_vnd": float(truth),
                                "prediction_vnd": float(predicted),
                            })
                    expected = {str(row["observation_id"]) for row in rows_by_scope[scope_name]}
                    observed = [row["observation_id"] for row in prediction_rows]
                    if len(observed) != len(expected) or set(observed) != expected:
                        raise ValueError(f"oof_prediction_coverage_mismatch:{scope_name}:{width}:{family}:{candidate['config_id']}")
                    y_all = np.asarray([row["target_vnd"] for row in prediction_rows], dtype=float)
                    p_all = np.asarray([row["prediction_vnd"] for row in prediction_rows], dtype=float)
                    pooled_metrics = _metrics(y_all, p_all)
                    fold_mape = np.asarray([fold_metrics[str(index)]["metrics"]["mape_fraction"] for index in range(5)], dtype=float)
                    candidate_key = f"{scope_name}__{width}__{family}__{candidate['config_id']}"
                    output_path = prediction_root / f"{candidate_key}.jsonl"
                    _write_jsonl(output_path, prediction_rows)
                    summary.append({
                        "population": scope_name,
                        "population_rows": len(expected),
                        "feature_width": width,
                        "model_family": family,
                        "config_id": candidate["config_id"],
                        "params": candidate["params"],
                        "pooled_oof_metrics": pooled_metrics,
                        "mean_fold_mape_fraction": float(fold_mape.mean()),
                        "std_fold_mape_fraction": float(fold_mape.std(ddof=0)),
                        "fold_metrics": fold_metrics,
                        "oof_rows": len(prediction_rows),
                        "oof_predictions_path": str(output_path.relative_to(output)),
                        "oof_predictions_sha256": _sha(output_path),
                        "candidate_runtime_seconds": time.perf_counter() - candidate_started,
                    })
                    progress = {
                        "completed_candidates": len(summary),
                        "total_candidates": 48,
                        "completed_estimator_fits": fit_count,
                        "total_estimator_fits": 240,
                        "last_candidate": candidate_key,
                        "last_candidate_mape_fraction": pooled_metrics["mape_fraction"],
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                    _write_json(output / "cv_progress_v1.json", progress)
                    print(json.dumps(progress), flush=True)
    summary_path = output / "grouped_cv_candidate_summary_v1.json"
    _write_json(summary_path, {
        "schema_version": "avm.final-four-model-round-grouped-cv-summary.v1",
        "status": "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "search_config_manifest_sha256": _sha(config_path),
        "encoded_cv_cache_manifest_sha256": _sha(encoded_manifest_path),
        "total_estimator_fits": fit_count,
        "expected_estimator_fits": 240,
        "candidates": summary,
        "runtime_seconds": time.perf_counter() - started,
        "test_labels_opened": False,
    })
    return _read_json(summary_path)


def freeze_final_configurations(root: Path, output: Path) -> dict[str, Any]:
    """Select one DEV-OOF winner per family and freeze it before test access."""
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    summary_path = output / "grouped_cv_candidate_summary_v1.json"
    search_path = output / "search_config_manifest_v1.json"
    scope_path = output / "scope_manifest.json"
    extension_path = output / "devb_fold_extension_manifest_v1.json"
    summary = _read_json(summary_path)
    search = _read_json(search_path)
    scope = _read_json(scope_path)
    extension = _read_json(extension_path)
    if summary.get("status") != "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED":
        raise ValueError("grouped_cv_not_complete_before_selection")
    if int(summary.get("total_estimator_fits", -1)) != 240 or len(summary.get("candidates", [])) != 48:
        raise ValueError("grouped_cv_candidate_or_fit_count_mismatch")
    if search.get("status") != "BOUNDED_SEARCH_FROZEN_BEFORE_CV":
        raise ValueError("search_grid_not_frozen_before_cv")
    if scope.get("scope", {}).get("DEV_A", {}).get("total") != 7972 or scope.get("scope", {}).get("DEV_B", {}).get("total") != 8974:
        raise ValueError("frozen_population_counts_mismatch")
    if extension.get("shared_row_fold_parity") is not True or extension.get("shared_row_fold_parity_count") != 7972:
        raise ValueError("shared_row_fold_parity_not_pass")

    rows_by_scope = {name: read_jsonl(output / name / "development_rows.jsonl") for name in ("DEV_A", "DEV_B")}
    folds_by_scope = {
        "DEV_A": read_jsonl(output / "DEV_A/fold_assignments.jsonl"),
        "DEV_B": read_jsonl(output / "DEV_B/fold_assignments_extend_dev_a_v1.jsonl"),
    }
    fold_maps = {
        name: {str(row["observation_id"]): int(row["fold_id"]) for row in records}
        for name, records in folds_by_scope.items()
    }
    for name in ("DEV_A", "DEV_B"):
        _verify_fold_isolation(rows_by_scope[name], fold_maps[name])
    common = set(fold_maps["DEV_A"]) & set(fold_maps["DEV_B"])
    if len(common) != 7972 or any(fold_maps["DEV_A"][oid] != fold_maps["DEV_B"][oid] for oid in common):
        raise ValueError("shared_dev_a_dev_b_fold_parity_failure")

    candidates = summary["candidates"]
    family_names = ("LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor")
    if {row["model_family"] for row in candidates} != set(family_names):
        raise ValueError("model_family_coverage_mismatch")
    scope_ids = {name: {str(row["observation_id"]) for row in records} for name, records in rows_by_scope.items()}
    checked_files = 0
    for candidate in candidates:
        prediction_path = output / candidate["oof_predictions_path"]
        if _sha(prediction_path) != candidate["oof_predictions_sha256"]:
            raise ValueError(f"oof_prediction_hash_mismatch:{prediction_path.name}")
        predictions = read_jsonl(prediction_path)
        population = str(candidate["population"])
        expected_ids = scope_ids[population]
        observed_ids = [str(row["observation_id"]) for row in predictions]
        if len(observed_ids) != len(expected_ids) or set(observed_ids) != expected_ids:
            raise ValueError(f"oof_prediction_id_coverage_mismatch:{prediction_path.name}")
        if any(int(row["fold_id"]) != fold_maps[population][str(row["observation_id"])] for row in predictions):
            raise ValueError(f"oof_prediction_fold_mismatch:{prediction_path.name}")
        recomputed = _metrics(
            np.asarray([float(row["target_vnd"]) for row in predictions]),
            np.asarray([float(row["prediction_vnd"]) for row in predictions]),
        )
        for key, expected in candidate["pooled_oof_metrics"].items():
            if not math.isclose(float(recomputed[key]), float(expected), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"oof_metric_recomputation_mismatch:{prediction_path.name}:{key}")
        checked_files += 1

    def rank(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        metrics = candidate["pooled_oof_metrics"]
        return (
            float(metrics["mape_fraction"]),
            float(metrics["p95_ape_fraction"]),
            float(metrics["mdape_fraction"]),
            abs(float(metrics["signed_percentage_bias"])),
            -float(metrics["within_20_fraction"]),
            int(candidate["feature_width"]),
            str(candidate["population"]),
            str(candidate["config_id"]),
        )

    winners = {}
    for family in family_names:
        family_candidates = [row for row in candidates if row["model_family"] == family]
        if len(family_candidates) != 12:
            raise ValueError(f"candidate_grid_cardinality_mismatch:{family}:{len(family_candidates)}")
        winner = min(family_candidates, key=rank)
        winners[family] = {
            "population": winner["population"],
            "feature_width": int(winner["feature_width"]),
            "config_id": winner["config_id"],
            "params": winner["params"],
            "pooled_oof_metrics": winner["pooled_oof_metrics"],
            "mean_fold_mape_fraction": winner["mean_fold_mape_fraction"],
            "std_fold_mape_fraction": winner["std_fold_mape_fraction"],
            "fold_metrics": winner["fold_metrics"],
            "oof_predictions_path": winner["oof_predictions_path"],
            "oof_predictions_sha256": winner["oof_predictions_sha256"],
            "candidate_runtime_seconds": winner["candidate_runtime_seconds"],
        }
    out_path = output / "selected_final_configs_frozen_v1.json"
    if out_path.exists():
        raise FileExistsError("final_configuration_freeze_is_append_only")
    frozen = {
        "schema_version": "avm.final-four-model-round-selected-configs.v1",
        "status": "FOUR_FINAL_CONFIGS_FROZEN_BEFORE_TEST",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope_manifest_sha256": _sha(scope_path),
        "search_config_manifest_sha256": _sha(search_path),
        "grouped_cv_summary_sha256": _sha(summary_path),
        "devb_fold_extension_manifest_sha256": _sha(extension_path),
        "shared_row_fold_parity_count": len(common),
        "cv_oof_files_verified": checked_files,
        "estimator_fits_verified": summary["total_estimator_fits"],
        "selection_rule": search["cv_design"]["primary_selection_metric"],
        "tie_breakers": search["cv_design"]["tie_breakers"],
        "selected_models": winners,
        "test_labels_opened": False,
    }
    _write_json(out_path, frozen)
    return {**frozen, "frozen_manifest_path": str(out_path.relative_to(root)), "frozen_manifest_sha256": _sha(out_path)}


def fit_final_models_and_freeze_test_predictions(root: Path, output: Path) -> dict[str, Any]:
    """Full-fit the four frozen winners, replay them, and freeze target-free test predictions."""
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    selected_path = output / "selected_final_configs_frozen_v1.json"
    scope_path = output / "scope_manifest.json"
    selected = _read_json(selected_path)
    scope = _read_json(scope_path)
    if selected.get("status") != "FOUR_FINAL_CONFIGS_FROZEN_BEFORE_TEST":
        raise ValueError("final_model_configs_not_frozen_before_full_fit")
    if selected.get("test_labels_opened") is not False:
        raise ValueError("test_labels_already_opened_before_full_fit")
    models_root = output / "full_fit_pretest_v1"
    if models_root.exists():
        raise FileExistsError("pretest_full_fit_is_append_only")
    models_root.mkdir()

    anchor = load_anchor(root / ANCHOR_PATH, repo_root=root)
    contract = feature_contract(anchor.payload)
    selected_models = selected["selected_models"]
    selected_populations = sorted({str(item["population"]) for item in selected_models.values()})
    training_rows_by_scope = {}
    training_matrices_by_scope = {}
    training_details_by_scope = {}
    training_audit_hashes = {}
    for population in selected_populations:
        row_path = output / population / "development_rows.jsonl"
        rows = read_jsonl(row_path)
        expected_rows = int(scope["scope"][population]["total"])
        if len(rows) != expected_rows:
            raise ValueError(f"selected_training_population_count_mismatch:{population}")
        audit_path = models_root / f"nested_profile_training_audit_{population}.jsonl"
        x34, x52, details = _build_training_matrices(rows, contract, include_profile=True, audit_path=audit_path)
        if x52 is None:
            raise ValueError(f"full_fit_profile_matrix_missing:{population}")
        details["development_rows_sha256"] = _sha(row_path)
        details["training_id_hash"] = _id_hash(str(row["observation_id"]) for row in rows)
        training_rows_by_scope[population] = rows
        training_matrices_by_scope[population] = {34: x34, 52: x52}
        training_details_by_scope[population] = details
        training_audit_hashes[population] = _sha(audit_path)

    heldout_root = root / HELDOUT_ROOT
    packet_manifest_path = heldout_root / "query_packet_manifest.json"
    packet_manifest = _read_json(packet_manifest_path)
    provenance_path = heldout_root / "partition_provenance.jsonl"
    provenance_rows = read_jsonl(provenance_path)
    test_provenance = [row for row in provenance_rows if row.get("partition") == "test"]
    if len(test_provenance) != EXPECTED["test"]:
        raise ValueError("test_identity_provenance_count_mismatch")
    test_prov_by_id = {str(row["observation_id"]): row for row in test_provenance}
    test_ids = set(test_prov_by_id)
    if len(test_ids) != EXPECTED["test"]:
        raise ValueError("test_identity_provenance_duplicate_ids")
    query_path = heldout_root / "targetfree_inference_rows.jsonl"
    if _sha(query_path) != packet_manifest["outputs"]["inference_rows_sha256"]:
        raise ValueError("targetfree_test_query_packet_hash_mismatch")
    test_query_packet = _read_jsonl_subset_by_id(query_path, test_ids)
    test_queries = []
    for query in test_query_packet:
        oid = str(query["observation_id"])
        provenance = test_prov_by_id[oid]
        for field in ("source_listing_id", "property_cluster_id"):
            if str(query.get(field)) != str(provenance[field]):
                raise ValueError(f"test_query_identity_mismatch:{oid}:{field}")
        if TARGET_FIELD_ALIASES & set(query):
            raise ValueError("target_key_in_frozen_test_query")
        test_queries.append({**_historical_replay_geo_row(query), "origin_partition": "test", "origin_group": "test", "partition_role": "heldout"})
    if {str(row["observation_id"]) for row in test_queries} != test_ids:
        raise ValueError("test_query_exact_id_set_mismatch")

    query_feature_matrices = {}
    query_audit_hashes = {}
    for population in selected_populations:
        fit_rows = training_rows_by_scope[population]
        for width in (34, 52):
            audit_path = models_root / f"test_query_profile_audit_{population}_{width}.jsonl" if width == 52 else None
            x34, x52, details = _build_outer_query_matrices(
                fit_rows, test_queries, contract, include_profile=(width == 52), outer_fold=99, audit_path=audit_path
            )
            matrix = x34 if width == 34 else x52
            if matrix is None or matrix.shape != (EXPECTED["test"], width):
                raise ValueError(f"frozen_test_feature_matrix_shape_mismatch:{population}:{width}")
            query_feature_matrices[(population, width)] = matrix
            if audit_path is not None:
                query_audit_hashes[f"{population}:{width}"] = _sha(audit_path)
            if not details["query_targets_stripped"]:
                raise ValueError("test_query_target_not_stripped_before_features")
            if int(details["listing_cluster_fit_query_overlap_count"]) != 0:
                raise ValueError("test_query_feature_identity_overlap")

    model_records = {}
    prediction_rows = []
    model_objects = {}
    for family, selected_model in selected_models.items():
        population = str(selected_model["population"])
        width = int(selected_model["feature_width"])
        rows = training_rows_by_scope[population]
        x_train = training_matrices_by_scope[population][width]
        x_test = query_feature_matrices[(population, width)]
        y_train = np.log(positive_target(rows))
        preprocessor = build_historical_preprocessor(contract) if width == 34 else _build_candidate_preprocessor(contract)
        estimator = _build_estimator(family, selected_model, seed=42)
        pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])
        pipeline.fit(x_train, y_train)
        encoded_names = [str(value) for value in pipeline.named_steps["preprocessor"].get_feature_names_out()]
        model_path = models_root / f"{family.lower().replace(' ', '_')}_selected_pipeline.joblib"
        joblib.dump(pipeline, model_path)
        if not model_path.is_file():
            raise ValueError(f"full_fit_model_not_written:{family}")
        reloaded = joblib.load(model_path)
        first_log_prediction = np.asarray(pipeline.predict(x_test), dtype=float)
        replay_log_prediction = np.asarray(reloaded.predict(x_test), dtype=float)
        if not np.array_equal(first_log_prediction, replay_log_prediction):
            raise ValueError(f"saved_pipeline_replay_mismatch:{family}")
        with np.errstate(over="ignore", invalid="ignore"):
            prediction = np.exp(replay_log_prediction)
        if len(prediction) != EXPECTED["test"] or not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError(f"invalid_targetfree_test_predictions:{family}")
        model_objects[family] = reloaded
        model_records[family] = {
            "population": population,
            "training_rows": len(rows),
            "training_rows_sha256": _sha(output / population / "development_rows.jsonl"),
            "training_id_hash": training_details_by_scope[population]["training_id_hash"],
            "feature_width": width,
            "feature_matrix_sha256": historical_matrix_hash(x_train),
            "encoded_feature_names_sha256": _canonical_hash(encoded_names),
            "config_id": selected_model["config_id"],
            "params": selected_model["params"],
            "selected_oof_predictions_sha256": selected_model["oof_predictions_sha256"],
            "pipeline_path": str(model_path.relative_to(output)),
            "pipeline_sha256": _sha(model_path),
            "pipeline_replay_exact": True,
            "test_log_prediction_sha256": _hash_array(replay_log_prediction),
            "test_prediction_sha256": _hash_array(prediction),
        }
        for row, predicted in zip(test_queries, prediction, strict=True):
            prediction_rows.append({
                "observation_id": str(row["observation_id"]),
                "model_family": family,
                "population": population,
                "feature_width": width,
                "config_id": selected_model["config_id"],
                "prediction_vnd": float(predicted),
            })

    prediction_path = models_root / "test_targetfree_predictions_v1.jsonl"
    _write_jsonl(prediction_path, prediction_rows)
    if len(prediction_rows) != 4 * EXPECTED["test"]:
        raise ValueError("targetfree_test_prediction_row_count_mismatch")
    manifest_path = models_root / "pretest_models_and_predictions_frozen_v1.json"
    if manifest_path.exists():
        raise FileExistsError("pretest_freeze_manifest_is_append_only")
    frozen = {
        "schema_version": "avm.final-four-model-round-pretest-freeze.v1",
        "status": "FOUR_MODELS_AND_TARGETFREE_TEST_PREDICTIONS_FROZEN",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "selected_config_manifest_sha256": _sha(selected_path),
        "scope_manifest_sha256": _sha(scope_path),
        "targetfree_query_packet_manifest_sha256": _sha(packet_manifest_path),
        "targetfree_query_packet_sha256": _sha(query_path),
        "test_partition_identity_sha256": scope["test_partition_identity_only"]["identity_hash"],
        "test_rows": EXPECTED["test"],
        "test_predictions_path": str(prediction_path.relative_to(output)),
        "test_predictions_sha256": _sha(prediction_path),
        "test_prediction_rows": len(prediction_rows),
        "selected_models": model_records,
        "nested_training_construction": training_details_by_scope,
        "nested_training_audit_sha256": training_audit_hashes,
        "test_query_audit_sha256": query_audit_hashes,
        "query_target_keys_present": False,
        "test_listing_cluster_fit_overlap_count": 0,
        "saved_pipeline_replay_all_exact": all(item["pipeline_replay_exact"] for item in model_records.values()),
        "test_labels_opened": False,
    }
    _write_json(manifest_path, frozen)
    return {**frozen, "manifest_path": str(manifest_path.relative_to(root)), "manifest_sha256": _sha(manifest_path)}


def _decode_one_top_level_field(data: Any, item: Any, wanted_field: str) -> Any:
    """Decode one requested field from an indexed source object; skip all others."""
    from scripts.data_v2_safe_loader import _decoded_string, _skip_value, _space

    pos = _space(data, item.start + 1)
    found = []
    while data[pos] != ord("}"):
        key, pos = _decoded_string(data, pos)
        pos = _space(data, pos)
        if data[pos] != ord(":"):
            raise ValueError("test_target_source_object_colon_invalid")
        value_start = _space(data, pos + 1)
        value_end = _skip_value(data, value_start)
        if key == wanted_field:
            found.append(json.loads(data[value_start:value_end]))
        pos = _space(data, value_end)
        if data[pos] == ord("}"):
            break
        if data[pos] != ord(","):
            raise ValueError("test_target_source_object_separator_invalid")
        pos = _space(data, pos + 1)
    if len(found) != 1:
        raise ValueError(f"test_target_field_missing_or_duplicated:{wanted_field}:{len(found)}")
    return found[0]


def score_frozen_test_once(root: Path, output: Path) -> dict[str, Any]:
    """Read only the frozen test targets after all configurations and predictions are pinned."""
    import mmap
    from scripts.data_v2_safe_loader import index_records

    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    freeze_path = output / "full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json"
    frozen = _read_json(freeze_path)
    packet_manifest = _read_json(root / HELDOUT_ROOT / "query_packet_manifest.json")
    model_data_path = root / MODEL_DATASET
    if frozen.get("status") != "FOUR_MODELS_AND_TARGETFREE_TEST_PREDICTIONS_FROZEN" or frozen.get("test_labels_opened") is not False:
        raise ValueError("test_score_before_pretest_freeze")
    if frozen.get("targetfree_query_packet_manifest_sha256") != _sha(root / HELDOUT_ROOT / "query_packet_manifest.json"):
        raise ValueError("targetfree_packet_manifest_changed_after_freeze")
    if frozen.get("targetfree_query_packet_sha256") != packet_manifest["outputs"]["inference_rows_sha256"]:
        raise ValueError("targetfree_packet_changed_after_freeze")
    if _sha(model_data_path) != packet_manifest["inputs"]["canonical_source_sha256"]:
        raise ValueError("canonical_test_target_source_hash_mismatch")
    if not frozen.get("saved_pipeline_replay_all_exact"):
        raise ValueError("saved_pipeline_replay_not_pass")
    prediction_path = output / frozen["test_predictions_path"]
    if _sha(prediction_path) != frozen["test_predictions_sha256"]:
        raise ValueError("frozen_test_prediction_hash_mismatch")
    test_provenance = [row for row in read_jsonl(root / HELDOUT_ROOT / "partition_provenance.jsonl") if row.get("partition") == "test"]
    test_by_id = {str(row["observation_id"]): row for row in test_provenance}
    if len(test_by_id) != EXPECTED["test"]:
        raise ValueError("frozen_test_provenance_id_count_mismatch")

    indexed = index_records(model_data_path)
    source_by_id = {}
    for item in indexed:
        oid = str(item.identity.get("observation_id") or "")
        if oid in test_by_id:
            if oid in source_by_id:
                raise ValueError(f"duplicate_test_source_identity:{oid}")
            source_by_id[oid] = item
    if set(source_by_id) != set(test_by_id):
        raise ValueError("canonical_test_target_id_set_mismatch")
    targets = {}
    with model_data_path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for oid, item in source_by_id.items():
                provenance = test_by_id[oid]
                if item.identity.get("source_listing_id") != provenance.get("source_listing_id") or item.identity.get("property_cluster_id") != provenance.get("property_cluster_id"):
                    raise ValueError(f"canonical_test_identity_mismatch:{oid}")
                value = _decode_one_top_level_field(data, item, "asking_price_vnd")
                target = float(value)
                if not math.isfinite(target) or target <= 0:
                    raise ValueError(f"canonical_test_target_not_positive_finite:{oid}")
                targets[oid] = target
    if len(targets) != EXPECTED["test"]:
        raise ValueError("test_target_decode_count_mismatch")

    scored_predictions = read_jsonl(prediction_path)
    predictions_by_family = defaultdict(dict)
    for row in scored_predictions:
        family = str(row["model_family"])
        oid = str(row["observation_id"])
        if oid in predictions_by_family[family]:
            raise ValueError(f"duplicate_test_prediction:{family}:{oid}")
        predictions_by_family[family][oid] = float(row["prediction_vnd"])
    if set(predictions_by_family) != {"LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor"}:
        raise ValueError("test_prediction_model_family_coverage_mismatch")

    metrics = {}
    scored_rows = []
    for family, family_predictions in predictions_by_family.items():
        if set(family_predictions) != set(targets):
            raise ValueError(f"test_prediction_id_set_mismatch:{family}")
        y = np.asarray([targets[oid] for oid in sorted(targets)], dtype=float)
        p = np.asarray([family_predictions[oid] for oid in sorted(targets)], dtype=float)
        metrics[family] = _metrics(y, p)
        for oid in sorted(targets):
            scored_rows.append({"observation_id": oid, "model_family": family, "target_vnd": targets[oid], "prediction_vnd": family_predictions[oid]})

    score_path = output / "test_scored_predictions_once_v1.jsonl"
    score_manifest_path = output / "test_scoring_once_manifest_v1.json"
    if score_path.exists() or score_manifest_path.exists():
        raise FileExistsError("test_scoring_is_single_use_append_only")
    _write_jsonl(score_path, scored_rows)
    result = {
        "schema_version": "avm.final-four-model-round-test-once-score.v1",
        "status": "FROZEN_MODELS_SCORED_ON_TEST_ONCE_NO_TUNING",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "pretest_freeze_manifest_sha256": _sha(freeze_path),
        "canonical_source_sha256": _sha(model_data_path),
        "test_target_field": "asking_price_vnd",
        "test_target_rows_decoded": len(targets),
        "test_prediction_source_sha256": _sha(prediction_path),
        "scored_predictions_path": str(score_path.relative_to(output)),
        "scored_predictions_sha256": _sha(score_path),
        "scored_rows": len(scored_rows),
        "metrics": metrics,
        "test_scored_once": True,
        "post_test_tuning": False,
    }
    _write_json(score_manifest_path, result)
    return {**result, "score_manifest_path": str(score_manifest_path.relative_to(root)), "score_manifest_sha256": _sha(score_manifest_path)}


def summarize_final_round_after_test(root: Path, output: Path) -> dict[str, Any]:
    """Create the frozen four-model result table and paired, descriptive findings."""
    root = root.resolve()
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    selected_path = output / "selected_final_configs_frozen_v1.json"
    cv_path = output / "grouped_cv_candidate_summary_v1.json"
    score_path = output / "test_scoring_once_manifest_v1.json"
    selected = _read_json(selected_path)
    cv = _read_json(cv_path)
    scored = _read_json(score_path)
    if selected.get("status") != "FOUR_FINAL_CONFIGS_FROZEN_BEFORE_TEST":
        raise ValueError("final_result_without_pretest_configuration_freeze")
    if cv.get("status") != "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED" or int(cv.get("total_estimator_fits", -1)) != 240:
        raise ValueError("final_result_without_complete_grouped_cv")
    if scored.get("status") != "FROZEN_MODELS_SCORED_ON_TEST_ONCE_NO_TUNING" or scored.get("post_test_tuning") is not False:
        raise ValueError("final_result_without_single_frozen_test_score")
    if scored.get("pretest_freeze_manifest_sha256") != _sha(output / "full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json"):
        raise ValueError("test_score_pretest_freeze_pin_mismatch")

    candidates = cv["candidates"]
    by_key = {
        (str(row["population"]), int(row["feature_width"]), str(row["model_family"]), str(row["config_id"])): row
        for row in candidates
    }

    def read_candidate(population: str, width: int, family: str, config_id: str) -> dict[str, dict[str, Any]]:
        item = by_key[(population, width, family, config_id)]
        path = output / item["oof_predictions_path"]
        if _sha(path) != item["oof_predictions_sha256"]:
            raise ValueError(f"candidate_oof_hash_mismatch:{path.name}")
        rows = read_jsonl(path)
        result = {str(row["observation_id"]): row for row in rows}
        if len(result) != len(rows):
            raise ValueError(f"candidate_oof_duplicate_id:{path.name}")
        return result

    def paired_effect(left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]], *, label: str) -> dict[str, Any]:
        common_ids = sorted(set(left) & set(right))
        if not common_ids:
            raise ValueError(f"paired_candidate_no_common_ids:{label}")
        target_left = np.asarray([float(left[oid]["target_vnd"]) for oid in common_ids])
        target_right = np.asarray([float(right[oid]["target_vnd"]) for oid in common_ids])
        fold_left = [int(left[oid]["fold_id"]) for oid in common_ids]
        fold_right = [int(right[oid]["fold_id"]) for oid in common_ids]
        if not np.array_equal(target_left, target_right) or fold_left != fold_right:
            raise ValueError(f"paired_candidate_target_or_fold_mismatch:{label}")
        target = target_left
        pred_left = np.asarray([float(left[oid]["prediction_vnd"]) for oid in common_ids])
        pred_right = np.asarray([float(right[oid]["prediction_vnd"]) for oid in common_ids])
        ape_left = np.abs(pred_left - target) / target
        ape_right = np.abs(pred_right - target) / target
        delta = ape_right - ape_left
        return {
            "n": len(common_ids),
            "left_mape_fraction": float(ape_left.mean()),
            "right_mape_fraction": float(ape_right.mean()),
            "delta_mape_pp_right_minus_left": float(delta.mean() * 100.0),
            "right_wins": int(np.sum(delta < -1e-12)),
            "left_wins": int(np.sum(delta > 1e-12)),
            "ties": int(np.sum(np.abs(delta) <= 1e-12)),
        }

    donor_effects = []
    for population in ("DEV_A", "DEV_B"):
        for family in ("LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor"):
            family_configs = sorted({str(row["config_id"]) for row in candidates if row["population"] == population and row["model_family"] == family and int(row["feature_width"]) == 34})
            for config_id in family_configs:
                left = read_candidate(population, 34, family, config_id)
                right = read_candidate(population, 52, family, config_id)
                effect = paired_effect(left, right, label=f"profile:{population}:{family}:{config_id}")
                donor_effects.append({"population": population, "model_family": family, "config_id": config_id, **effect})
    donor_means = {}
    for population in ("DEV_A", "DEV_B"):
        for family in ("LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor"):
            group = [row for row in donor_effects if row["population"] == population and row["model_family"] == family]
            donor_means[f"{population}:{family}"] = {
                "matched_candidate_pairs": len(group),
                "mean_delta_mape_pp_52_minus_34": float(np.mean([row["delta_mape_pp_right_minus_left"] for row in group])),
                "median_delta_mape_pp_52_minus_34": float(np.median([row["delta_mape_pp_right_minus_left"] for row in group])),
                "mean_52_wins": float(np.mean([row["right_wins"] for row in group])),
                "mean_34_wins": float(np.mean([row["left_wins"] for row in group])),
            }
    donor_profile_finding = {
        "paired_candidate_comparisons": len(donor_effects),
        "mean_delta_mape_pp_52_minus_34": float(np.mean([row["delta_mape_pp_right_minus_left"] for row in donor_effects])),
        "per_population_family": donor_means,
        "final_winners_using_52_slots": [family for family, item in selected["selected_models"].items() if int(item["feature_width"]) == 52],
        "prior_frozen_7023_same_anchor_finding": {"T00_mape": 0.10874, "donorprofile_mape": 0.10924, "promotion_recommendation": "T00"},
        "interpretation": "Matched OOF ablation is descriptive across the frozen bounded grid; it does not authorize post-test model changes.",
    }

    # On the selected configuration per family, compare A and B on their exact shared rows.
    population_effects = {}
    for family, item in selected["selected_models"].items():
        width, config_id = int(item["feature_width"]), str(item["config_id"])
        a = read_candidate("DEV_A", width, family, config_id)
        b = read_candidate("DEV_B", width, family, config_id)
        effect = paired_effect(a, b, label=f"population:selected:{family}:{config_id}")
        population_effects[family] = effect

    # Also summarize every like-for-like configuration on all shared DEV_A IDs.
    all_population_effects = []
    for width in (34, 52):
        for family in ("LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor"):
            configs = sorted({str(row["config_id"]) for row in candidates if row["population"] == "DEV_A" and row["model_family"] == family and int(row["feature_width"]) == width})
            for config_id in configs:
                a = read_candidate("DEV_A", width, family, config_id)
                b = read_candidate("DEV_B", width, family, config_id)
                effect = paired_effect(a, b, label=f"population:all:{family}:{width}:{config_id}")
                all_population_effects.append({"model_family": family, "feature_width": width, "config_id": config_id, **effect})
    dev_a_vs_b = {
        "shared_rows": 7972,
        "shared_fold_parity": True,
        "selected_candidate_pairs": population_effects,
        "all_like_for_like_candidate_pairs": len(all_population_effects),
        "mean_delta_mape_pp_dev_b_minus_dev_a": float(np.mean([row["delta_mape_pp_right_minus_left"] for row in all_population_effects])),
        "by_family_selected_candidate_delta_mape_pp": {family: item["delta_mape_pp_right_minus_left"] for family, item in population_effects.items()},
        "interpretation": "Paired same-ID/same-fold descriptive comparison; DEV_B adds the 1,002 new_clean rows to the training population. No test data participates.",
    }

    table = []
    for family, item in selected["selected_models"].items():
        cvm = item["pooled_oof_metrics"]
        tm = scored["metrics"][family]
        full_model = _read_json(output / "full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json")["selected_models"][family]
        table.append({
            "model_family": family,
            "development_population": item["population"],
            "development_rows": 7972 if item["population"] == "DEV_A" else 8974,
            "logical_feature_width": int(item["feature_width"]),
            "config_id": item["config_id"],
            "params": item["params"],
            "oof_mape_percent": 100 * float(cvm["mape_fraction"]),
            "oof_mdape_percent": 100 * float(cvm["mdape_fraction"]),
            "oof_mae_vnd": float(cvm["mae_vnd"]),
            "oof_rmse_vnd": float(cvm["rmse_vnd"]),
            "oof_p95_ape_percent": 100 * float(cvm["p95_ape_fraction"]),
            "oof_signed_bias_pp": float(cvm["signed_percentage_bias"]),
            "oof_within20_percent": 100 * float(cvm["within_20_fraction"]),
            "test_mape_percent": 100 * float(tm["mape_fraction"]),
            "test_mdape_percent": 100 * float(tm["mdape_fraction"]),
            "test_mae_vnd": float(tm["mae_vnd"]),
            "test_rmse_vnd": float(tm["rmse_vnd"]),
            "test_p90_ape_percent": 100 * float(tm["p90_ape_fraction"]),
            "test_p95_ape_percent": 100 * float(tm["p95_ape_fraction"]),
            "test_signed_bias_pp": float(tm["signed_percentage_bias"]),
            "test_within20_percent": 100 * float(tm["within_20_fraction"]),
            "full_pipeline_sha256": full_model["pipeline_sha256"],
            "test_prediction_sha256": full_model["test_prediction_sha256"],
        })
    result = {
        "schema_version": "avm.final-four-model-round-results.v1",
        "status": "FINAL_4MODEL_ROUND_COMPLETE_NO_POST_TEST_TUNING",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "DEV_A_N": 7972,
        "DEV_B_N": 8974,
        "shared_row_fold_parity": 7972,
        "grouped_cv_candidates": len(candidates),
        "grouped_cv_estimator_fits": cv["total_estimator_fits"],
        "selected_config_manifest_sha256": _sha(selected_path),
        "test_score_manifest_sha256": _sha(score_path),
        "test_scored_once": True,
        "post_test_tuning": False,
        "final_4model_table": table,
        "donorprofile_finding": donor_profile_finding,
        "dev_a_vs_dev_b_finding": dev_a_vs_b,
    }
    out_json = output / "final_4model_results_v1.json"
    out_csv = output / "final_4model_table_v1.csv"
    if out_json.exists() or out_csv.exists():
        raise FileExistsError("final_4model_result_table_is_append_only")
    _write_json(out_json, result)
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in table[0] if key != "params"])
        writer.writeheader()
        for row in table:
            writer.writerow({key: value for key, value in row.items() if key != "params"})
    return {**result, "results_path": str(out_json.relative_to(root)), "results_sha256": _sha(out_json), "table_csv_path": str(out_csv.relative_to(root)), "table_csv_sha256": _sha(out_csv)}
