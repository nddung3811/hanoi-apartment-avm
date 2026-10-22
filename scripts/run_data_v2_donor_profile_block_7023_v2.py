"""Fit the frozen 52-slot donor-profile candidate on the trusted 7,023 DEV rows.

The 34 T00 inputs are rebuilt unchanged. All appended profile fields are derived
from the exact donor IDs returned by PreparedComparableIndexV6 for the relevant
nested/outer fit pool. This entry point never reads validation/test packets.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import joblib
import lightgbm
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.data.lineage import load_anchor
from avm.diagnostics.phase2d_data import TARGET_FIELD_ALIASES
from avm.modeling.adaptive_comparables_v6 import (
    MAX_DONORS_V6,
    TIER_COSTS_V6,
    PreparedComparableIndexV6,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from avm.modeling.models import build_historical_pipeline, positive_target
from avm.modeling.preprocessing import fit_transform_scope
from avm.modeling.reference_features import _fold_by_cluster
from scripts.prepare_data_v2_comparable_v6 import _validate_reference_matrix
from scripts.run_data_v2_t00_closeout_7023_v1 import (
    _encoded_feature_names,
    _feature_rows,
    _fold_split,
    _metrics,
    read_jsonl,
)


DEFAULT_PROTOCOL = Path(
    "reports/avm/data_v2/run_20261013/donor_profile_full_block_attempt_001/"
    "rationale_protocol_v2.json"
)
BASE_NUMERIC_SLOTS = 34
CANDIDATE_WIDTH = 52
NUMERIC_PROFILE_SLOTS = 17
CATEGORICAL_PROFILE_SLOTS = 1
TIE_EPSILON = 1e-12

PROFILE_NUMERIC_NAMES = (
    "comparable_log_ppsqm",
    "comparable_log_estimated_subject_price",
    "comparable_premium_log_ppsqm",
    "weighted_mean_selected_donor_area_m2",
    "log_subject_to_weighted_donor_area_ratio",
    "weighted_mean_selected_donor_bedrooms",
    "subject_minus_weighted_donor_bedrooms",
    "weighted_mean_selected_donor_bathrooms",
    "subject_minus_weighted_donor_bathrooms",
    "selected_donor_area_relative_iqr",
    "selected_donor_ppsqm_relative_iqr",
    "best_selected_donor_similarity",
    "mean_selected_donor_similarity",
    "effective_selected_donor_n",
    "selected_donor_count",
    "same_project_similarity_weighted_share",
    "same_city_district_similarity_weighted_share",
)
PROFILE_CATEGORICAL_NAMES = ("selected_parent_fallback_tier",)
PROFILE_NAMES = PROFILE_NUMERIC_NAMES + PROFILE_CATEGORICAL_NAMES

PROFILE_DEPENDENCIES = {
    "comparable_log_ppsqm": {
        "target_derived": True,
        "direct_target_value": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "unchanged V6 shrunk weighted-median log donor ppsqm",
        "missing_or_fallback": "V6 selected-set price estimate; V6 parent fallback when selected set is empty",
        "kind": "numeric",
    },
    "comparable_log_estimated_subject_price": {
        "target_derived": True,
        "direct_target_value": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "comparable_log_ppsqm + log(target-free subject area_m2)",
        "missing_or_fallback": "NaN if comparable estimate or subject area is not finite/positive",
        "kind": "numeric",
    },
    "comparable_premium_log_ppsqm": {
        "target_derived": True,
        "direct_target_value": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "V6 estimate - exact same-row T00 reference_ppsqm_log",
        "missing_or_fallback": "V6 parent fallback is retained inside comparable estimate",
        "kind": "numeric",
    },
    "weighted_mean_selected_donor_area_m2": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "similarity-weighted mean over exact V6 selected donors; finite positive areas only",
        "missing_or_fallback": "NaN if no selected donor has valid positive area; no broader-pool fallback",
        "kind": "numeric",
    },
    "log_subject_to_weighted_donor_area_ratio": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "log(subject area_m2 / selected-donor similarity-weighted mean area_m2)",
        "missing_or_fallback": "NaN if either area is not finite/positive",
        "kind": "numeric",
    },
    "weighted_mean_selected_donor_bedrooms": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "similarity-weighted mean over exact V6 selected donors with finite bedrooms",
        "missing_or_fallback": "NaN if no selected donor has finite bedrooms; renormalize over valid selected donors",
        "kind": "numeric",
    },
    "subject_minus_weighted_donor_bedrooms": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "subject bedrooms - selected-donor similarity-weighted mean bedrooms",
        "missing_or_fallback": "NaN if either operand is missing",
        "kind": "numeric",
    },
    "weighted_mean_selected_donor_bathrooms": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "similarity-weighted mean over exact V6 selected donors with finite bathrooms",
        "missing_or_fallback": "NaN if no selected donor has finite bathrooms; renormalize over valid selected donors",
        "kind": "numeric",
    },
    "subject_minus_weighted_donor_bathrooms": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "subject bathrooms - selected-donor similarity-weighted mean bathrooms",
        "missing_or_fallback": "NaN if either operand is missing",
        "kind": "numeric",
    },
    "selected_donor_area_relative_iqr": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "(linear Q75 - linear Q25) / median of valid positive areas in exact V6 selected set",
        "missing_or_fallback": "0 with one valid donor; NaN with none; no broader-pool fallback",
        "kind": "numeric",
    },
    "selected_donor_ppsqm_relative_iqr": {
        "target_derived": True,
        "direct_target_value": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "(linear Q75 - linear Q25) / median of asking_price_vnd/area_m2 for exact V6 selected donors",
        "missing_or_fallback": "0 with one valid donor; NaN with none; no broader-pool fallback",
        "kind": "numeric",
    },
    "best_selected_donor_similarity": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "max exp(-score_i^2/2) across exact selected V6 donors; score=structural_distance+tier_cost",
        "missing_or_fallback": "NaN for empty selected set",
        "kind": "numeric",
    },
    "mean_selected_donor_similarity": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "arithmetic mean exp(-score_i^2/2) across exact selected V6 donors",
        "missing_or_fallback": "NaN for empty selected set",
        "kind": "numeric",
    },
    "effective_selected_donor_n": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "(sum similarity)^2 / sum(similarity^2) over exact selected V6 donors",
        "missing_or_fallback": "0 for empty selected set; assert parity with V6 effective_support",
        "kind": "numeric",
    },
    "selected_donor_count": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "count of exact selected V6 donor rows, bounded by frozen V6 max-donor rule",
        "missing_or_fallback": "0 for empty selected set; no substitution with T00 support",
        "kind": "numeric",
    },
    "same_project_similarity_weighted_share": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "sum normalized V6 similarity weights for selected donors returned as same_project",
        "missing_or_fallback": "0 for empty selected set",
        "kind": "numeric",
    },
    "same_city_district_similarity_weighted_share": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "sum normalized V6 similarity weights for selected donors returned as same_city_district",
        "missing_or_fallback": "0 for empty selected set",
        "kind": "numeric",
    },
    "selected_parent_fallback_tier": {
        "target_derived": False,
        "direct_target_value": False,
        "target_eligibility_dependency": True,
        "membership_uses_target_eligibility": True,
        "aggregation": "unchanged V6 parent_level category: city_district, city, or global",
        "missing_or_fallback": "Use V6 parent_level; candidate categorical imputation to UNKNOWN",
        "kind": "categorical",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_safe(row.get(key)) for key in fieldnames})


def _jsonl_sha(rows: list[dict[str, Any]]) -> str:
    payload = "".join(
        json.dumps(_json_safe(row), ensure_ascii=False, separators=(",", ":"))
        + "\n"
        for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(_json_safe(row), ensure_ascii=False, separators=(",", ":"))
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected_json_object:{path}")
    return value


def _relative(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean_text(value: Any) -> str | None:
    if value is None or str(value).strip().casefold() in {"", "unknown", "none"}:
        return None
    return str(value)


def _sorted_id_set_hash(rows: list[dict[str, Any]]) -> str:
    ids = sorted(str(row["observation_id"]) for row in rows)
    if len(set(ids)) != len(ids):
        raise ValueError("candidate_duplicate_observation_ids")
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _strip_target_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): value for key, value in row.items() if key not in TARGET_FIELD_ALIASES}


def _assert_targetless(row: Mapping[str, Any], *, label: str) -> None:
    leaked = sorted(TARGET_FIELD_ALIASES & set(row))
    if leaked:
        raise ValueError(f"target_alias_in_query:{label}:{','.join(leaked)}")


def _slot_values(protocol: dict[str, Any]) -> tuple[str, ...]:
    features = protocol.get("candidate_features")
    if not isinstance(features, list):
        raise ValueError("candidate_feature_contract_missing")
    names = tuple(str(item.get("name")) for item in features)
    if names != PROFILE_NAMES:
        raise ValueError(f"candidate_18_slot_order_mismatch:{names}")
    if tuple(str(item.get("kind")) for item in features) != tuple(
        ["numeric"] * NUMERIC_PROFILE_SLOTS + ["categorical"]
    ):
        raise ValueError("candidate_18_slot_types_mismatch")
    accounting = protocol.get("feature_accounting", {})
    if (
        accounting.get("base_t00_slots") != BASE_NUMERIC_SLOTS
        or accounting.get("added_numeric_slots") != NUMERIC_PROFILE_SLOTS
        or accounting.get("added_categorical_slots") != CATEGORICAL_PROFILE_SLOTS
        or accounting.get("candidate_logical_slots_total") != CANDIDATE_WIDTH
        or accounting.get("added_feature_slots_total") != len(PROFILE_NAMES)
        or protocol.get("frozen_t00_control", {}).get("candidate_logical_width")
        != CANDIDATE_WIDTH
    ):
        raise ValueError("candidate_feature_accounting_mismatch")
    return names


def _feature_contract_document(
    root: Path, protocol: dict[str, Any], protocol_path: Path
) -> dict[str, Any]:
    _slot_values(protocol)
    anchor = load_anchor(
        _relative(root, protocol["frozen_t00_control"]["anchor_path"]),
        repo_root=root,
    )
    base = feature_contract(anchor.payload)
    source_rows = {str(item["name"]): item for item in protocol["candidate_features"]}
    slots = []
    for offset, name in enumerate(PROFILE_NAMES, start=1):
        spec = source_rows[name]
        dependency = PROFILE_DEPENDENCIES[name]
        weight_formula = (
            "V6 unchanged selected-donor weights: s_i=exp(-score_i^2/2), score_i=structural_distance_i+frozen_tier_cost; w_i=s_i/sum(s_i)."
            if name
            in {
                "weighted_mean_selected_donor_area_m2",
                "weighted_mean_selected_donor_bedrooms",
                "weighted_mean_selected_donor_bathrooms",
                "same_project_similarity_weighted_share",
                "same_city_district_similarity_weighted_share",
            }
            else "Unweighted aggregation over exact V6 selected donor rows."
            if name
            in {
                "selected_donor_area_relative_iqr",
                "selected_donor_ppsqm_relative_iqr",
            }
            else "V6 internally uses normalized similarity weights for its selected-set weighted median, followed by alpha=N_eff/(N_eff+2) shrinkage to the permitted fit-pool parent median."
            if name == "comparable_log_ppsqm"
            else "V6 selected-donor membership/similarity summary; see formula and aggregation field."
        )
        if name == "comparable_premium_log_ppsqm":
            weight_formula = "Reuse V6 price estimate; premium is its difference from the exact saved T00 reference_ppsqm_log."
        elif name == "comparable_log_estimated_subject_price":
            weight_formula = "Reuse V6 price estimate; add target-free subject log area."
        elif name in {"best_selected_donor_similarity", "mean_selected_donor_similarity"}:
            weight_formula = "Per selected donor s_i=exp(-(structural_distance_i+frozen_tier_cost_i)^2/2); no re-ranking or added donor."
        elif name in {"effective_selected_donor_n", "selected_donor_count", "selected_parent_fallback_tier"}:
            weight_formula = "Derived from unchanged PreparedComparableIndexV6 output; selected-set fields use only returned selected donors."
        slots.append(
            {
                "logical_slot_position_1_based": BASE_NUMERIC_SLOTS + offset,
                "profile_block_order_1_based": offset,
                "name": name,
                "dtype": "float64" if spec["kind"] == "numeric" else "categorical_string",
                "kind": spec["kind"],
                "formula": spec["formula"],
                "implemented_aggregation": dependency["aggregation"],
                "donor_source": (
                    "PreparedComparableIndexV6 output comparable_log_ppsqm; its unchanged price donors are the V6 selected_donor_ids from the same fit pool, with V6 parent fallback."
                    if name == "comparable_log_ppsqm"
                    else "V6 output plus target-free subject area and/or the saved same-row T00 reference_ppsqm_log."
                    if name in {"comparable_log_estimated_subject_price", "comparable_premium_log_ppsqm"}
                    else "Only exact selected_donor_ids emitted by PreparedComparableIndexV6 and uniquely joined to rows in that same permitted nested/outer fit pool."
                ),
                "target_derived": bool(dependency["direct_target_value"]),
                "direct_target_value_dependency": bool(dependency["direct_target_value"]),
                "target_eligibility_dependency": True,
                "target_eligibility_dependency_note": "V6 donor representatives must have finite positive asking_price_vnd and area_m2; therefore selected-set membership/scope may depend on target availability, but structural profile values do not use the target magnitude unless direct_target_value_dependency is true.",
                "weights": weight_formula,
                "missing_fallback": dependency["missing_or_fallback"],
                "aggregation": dependency["aggregation"],
            }
        )
    return {
        "schema_version": "avm.data-v2.selected-v6-donor-profile-feature-contract.v1",
        "status": "FROZEN_IMPLEMENTATION_CONTRACT_NO_FIT",
        "experiment_id": protocol["experiment_id"],
        "protocol_path": str(protocol_path.relative_to(root)),
        "protocol_sha256": sha256(protocol_path),
        "implementation_entrypoint_path": Path(__file__).resolve().relative_to(root).as_posix(),
        "implementation_entrypoint_sha256": sha256(Path(__file__).resolve()),
        "donor_engine": "PreparedComparableIndexV6",
        "donor_engine_path": protocol["selected_donor_engine"]["module_path"],
        "donor_engine_sha256": sha256(
            _relative(root, protocol["selected_donor_engine"]["module_path"])
        ),
        "membership_rule": "Use the exact selected_donor_ids/order/cluster/tier/structural_distance returned by PreparedComparableIndexV6; join to exactly one permitted fit-pool row. No ReferenceIndex donor membership is used for the added block.",
        "base_t00_logical_width": len(base.logical_order),
        "base_t00_logical_order": list(base.logical_order),
        "candidate_logical_width": CANDIDATE_WIDTH,
        "profile_slot_count": len(slots),
        "profile_slots": slots,
        "numeric_missingness": "Added numeric fields are median-imputed and individually missing-indicated using outer-fit rows only.",
        "categorical_missingness": "V6 parent_level categorical is imputed to UNKNOWN and one-hot encoded using outer-fit rows only.",
        "base_t00_referenceindex_features": "All 34 original T00 slots, including its existing fold-safe ReferenceIndex values, remain unchanged as the raw and encoded prefix.",
        "heldout_inference": "Not performed here. A later target-free query starts from the 34-slot base packet; V6 must then be run against the frozen trusted training donor pool to materialize these 18 slots.",
        "fit_performed": False,
        "heldout_content_opened": False,
    }


def freeze_feature_contract(
    root: Path, protocol_path: Path, output_path: Path
) -> dict[str, Any]:
    root = root.resolve()
    protocol_path = protocol_path if protocol_path.is_absolute() else root / protocol_path
    output_path = output_path if output_path.is_absolute() else root / output_path
    protocol, _ = _verify_inputs(root, protocol_path)
    if output_path.exists():
        raise FileExistsError("donor_profile_feature_contract_exists_preserve_and_use_new_path")
    document = _feature_contract_document(root, protocol, protocol_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "status": document["status"],
        "path": str(output_path.relative_to(root)),
        "sha256": sha256(output_path),
        "profile_slot_count": document["profile_slot_count"],
        "candidate_logical_width": document["candidate_logical_width"],
        "fit_performed": False,
        "heldout_content_opened": False,
    }


def _verify_inputs(root: Path, protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = _read_json(protocol_path)
    if protocol.get("schema_version") != "avm.data-v2.donor-profile-full-block-7023-rationale-protocol.v2":
        raise ValueError("donor_profile_protocol_schema_mismatch")
    if protocol.get("protocol_id") != "FINAL-7023-DONOR-PROFILE-BLOCK-V2":
        raise ValueError("donor_profile_protocol_id_mismatch")
    _slot_values(protocol)
    scope = protocol["frozen_scope"]
    control = protocol["frozen_t00_control"]
    engine = protocol["selected_donor_engine"]
    expected_files = (
        (scope["cohort_manifest_path"], scope["cohort_manifest_sha256"]),
        (scope["development_rows_path"], scope["development_rows_sha256"]),
        (scope["fold_assignments_path"], scope["fold_assignments_sha256"]),
        (scope["population_membership_ledger_path"], scope["population_membership_ledger_sha256"]),
        (control["fit_manifest_path"], control["fit_manifest_sha256"]),
        (control["oof_predictions_path"], control["oof_predictions_sha256"]),
        (control["independent_review_receipt_path"], control["independent_review_receipt_sha256"]),
        (control["feature_contract_path"], control["feature_contract_sha256"]),
        (control["anchor_path"], control["anchor_sha256"]),
        (engine["module_path"], engine["module_sha256"]),
        (engine["existing_runner_path"], engine["existing_runner_sha256"]),
        (engine["existing_v6_protocol_path"], engine["existing_v6_protocol_sha256"]),
    )
    for relative, expected in expected_files:
        path = _relative(root, str(relative))
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"frozen_input_hash_mismatch:{relative}")
    if scope.get("development_rows") != 7023 or scope.get("outer_folds") != 5:
        raise ValueError("frozen_scope_dimensions_mismatch")
    return protocol, {
        "protocol_path": protocol_path,
        "protocol_sha256": sha256(protocol_path),
        "input_hashes": {str(path): digest for path, digest in expected_files},
    }


def _population_groups(root: Path, protocol: dict[str, Any]) -> dict[str, str]:
    relative = protocol["frozen_scope"]["population_membership_ledger_path"]
    rows = read_jsonl(_relative(root, relative))
    groups = {
        str(row["observation_id"]): str(row["population_group"])
        for row in rows
        if row.get("selected_for_development") is True
    }
    if len(groups) != 7023 or set(groups.values()) != {"old_overlap", "new_proxy"}:
        raise ValueError("population_group_ledger_scope_mismatch")
    return groups


def _finite_weighted_mean(
    donors: list[dict[str, Any]], weights: np.ndarray, field: str, *, positive: bool = False
) -> float:
    values = np.asarray([_finite(row.get(field)) for row in donors], dtype=object)
    valid = np.asarray(
        [value is not None and (not positive or float(value) > 0) for value in values],
        dtype=bool,
    )
    if not valid.any():
        return math.nan
    valid_values = np.asarray([float(values[i]) for i in np.flatnonzero(valid)], dtype=float)
    valid_weights = weights[valid]
    total = float(valid_weights.sum())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"selected_donor_valid_weights_zero:{field}")
    return float(np.dot(valid_values, valid_weights / total))


def _relative_iqr(values: list[float]) -> float:
    if not values:
        return math.nan
    if len(values) == 1:
        return 0.0
    array = np.asarray(values, dtype=float)
    center = float(np.median(array))
    if not math.isfinite(center) or center <= 0:
        return math.nan
    return float(
        (np.quantile(array, 0.75, method="linear") - np.quantile(array, 0.25, method="linear"))
        / center
    )


def _tier_for(query: Mapping[str, Any], donor: Mapping[str, Any]) -> str:
    if _clean_text(query.get("city")) != _clean_text(donor.get("city")):
        raise ValueError("v6_selected_donor_city_mismatch")
    query_project = _clean_text(query.get("project_id"))
    donor_project = _clean_text(donor.get("project_id"))
    if query_project is not None and query_project == donor_project:
        return "same_project"
    query_district = _clean_text(query.get("district"))
    donor_district = _clean_text(donor.get("district"))
    if query_district is not None and query_district == donor_district:
        return "same_city_district"
    return "same_city"


def build_profile_features(
    query: Mapping[str, Any],
    v6_feature: Mapping[str, Any],
    permitted_fit_pool: list[dict[str, Any]],
    *,
    t00_reference_log_ppsqm: float,
    permitted_fit_by_id: Mapping[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Join returned V6 IDs only; compute no new selection or broader fallback."""

    _assert_targetless(query, label=str(query.get("observation_id")))
    qid = str(query["observation_id"])
    query_listing = str(query["source_listing_id"])
    query_cluster = str(query["property_cluster_id"])
    if permitted_fit_by_id is None:
        fit_by_id: dict[str, dict[str, Any]] = {}
        for row in permitted_fit_pool:
            identifier = str(row["observation_id"])
            if identifier in fit_by_id:
                raise ValueError(f"permitted_fit_pool_duplicate_observation:{identifier}")
            fit_by_id[identifier] = row
    else:
        fit_by_id = permitted_fit_by_id

    selected = v6_feature.get("selected_donor_ids")
    if not isinstance(selected, list):
        raise ValueError(f"v6_selected_ids_missing:{qid}")
    if len(selected) > MAX_DONORS_V6:
        raise ValueError(f"v6_selected_set_exceeds_max_donors:{qid}")
    joined: list[dict[str, Any]] = []
    raw_similarity: list[float] = []
    log_similarity: list[float] = []
    membership = []
    identities_seen: set[str] = set()
    for rank, item in enumerate(selected):
        identifier = str(item["observation_id"])
        if identifier in identities_seen:
            raise ValueError(f"v6_selected_duplicate_observation:{qid}:{identifier}")
        identities_seen.add(identifier)
        donor = fit_by_id.get(identifier)
        if donor is None:
            raise ValueError(f"v6_selected_donor_outside_fit_pool:{qid}:{identifier}")
        if str(donor["source_listing_id"]) != str(item["source_listing_id"]):
            raise ValueError(f"v6_selected_listing_identity_mismatch:{qid}:{identifier}")
        if str(donor["property_cluster_id"]) != str(item["property_cluster_id"]):
            raise ValueError(f"v6_selected_cluster_identity_mismatch:{qid}:{identifier}")
        if identifier == qid or str(donor["source_listing_id"]) == query_listing or str(
            donor["property_cluster_id"]
        ) == query_cluster:
            raise ValueError(f"v6_selected_query_identity_overlap:{qid}:{identifier}")
        tier = _tier_for(query, donor)
        if tier != item.get("tier"):
            raise ValueError(f"v6_selected_tier_mismatch:{qid}:{identifier}")
        distance = _finite(item.get("structural_distance"))
        if distance is None or distance < 0:
            raise ValueError(f"v6_selected_distance_invalid:{qid}:{identifier}")
        score = distance + TIER_COSTS_V6[tier]
        log_weight = -(score**2) / 2.0
        similarity = math.exp(log_weight)  # may underflow; keep literal s_i for reporting.
        if not math.isfinite(log_weight) or not math.isfinite(similarity):
            raise ValueError(f"v6_selected_similarity_invalid:{qid}:{identifier}")
        joined.append(donor)
        raw_similarity.append(similarity)
        log_similarity.append(log_weight)
        membership.append(
            {
                "rank": rank,
                "observation_id": identifier,
                "source_listing_id": str(item["source_listing_id"]),
                "property_cluster_id": str(item["property_cluster_id"]),
                "tier": tier,
                "structural_distance": distance,
                "score_with_frozen_tier_cost": score,
                "similarity": similarity,
            }
        )
    if len({str(row["property_cluster_id"]) for row in joined}) != len(joined):
        raise ValueError(f"v6_selected_cluster_duplicate:{qid}")
    similarities = np.asarray(raw_similarity, dtype=float)
    if len(similarities):
        # Match V6's max-log stabilization exactly. The common scale cancels in
        # normalized weights and effective N, while avoiding exp underflow.
        stable_weights = np.exp(np.asarray(log_similarity) - max(log_similarity))
        weight_sum = float(stable_weights.sum())
        weight_square_sum = float(np.square(stable_weights).sum())
        if weight_sum <= 0 or weight_square_sum <= 0:
            raise ValueError(f"v6_selected_similarity_sum_invalid:{qid}")
        weights = stable_weights / weight_sum
        effective_n = weight_sum**2 / weight_square_sum
        best_similarity = float(similarities.max())
        mean_similarity = float(similarities.mean())
        same_project_share = float(
            sum(weight for weight, item in zip(weights, membership, strict=True) if item["tier"] == "same_project")
        )
        same_district_share = float(
            sum(weight for weight, item in zip(weights, membership, strict=True) if item["tier"] == "same_city_district")
        )
        if not math.isclose(
            effective_n,
            float(v6_feature["effective_support"]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(f"v6_effective_support_profile_parity_mismatch:{qid}")
    else:
        weights = np.asarray([], dtype=float)
        effective_n = 0.0
        best_similarity = math.nan
        mean_similarity = math.nan
        same_project_share = 0.0
        same_district_share = 0.0
    if int(v6_feature.get("selected_donor_count", -1)) != len(selected):
        raise ValueError(f"v6_selected_count_profile_parity_mismatch:{qid}")

    comparable_log = _finite(v6_feature.get("comparable_log_ppsqm"))
    premium_log = _finite(v6_feature.get("comparable_premium_log_ppsqm"))
    if comparable_log is None or premium_log is None:
        raise ValueError(f"v6_price_features_not_finite:{qid}")
    if not math.isclose(
        premium_log,
        comparable_log - t00_reference_log_ppsqm,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(f"v6_premium_anchor_mismatch:{qid}")
    subject_area = _finite(query.get("area_m2"))
    if subject_area is None or subject_area <= 0:
        raise ValueError(f"subject_area_invalid_for_profile:{qid}")
    donor_area = _finite_weighted_mean(joined, weights, "area_m2", positive=True)
    subject_bed = _finite(query.get("bedrooms"))
    donor_bed = _finite_weighted_mean(joined, weights, "bedrooms")
    subject_bath = _finite(query.get("bathrooms"))
    donor_bath = _finite_weighted_mean(joined, weights, "bathrooms")
    donor_areas = [
        float(value)
        for row in joined
        if (value := _finite(row.get("area_m2"))) is not None and value > 0
    ]
    donor_ppsqm = []
    for row in joined:
        price = _finite(row.get("asking_price_vnd"))
        area = _finite(row.get("area_m2"))
        if price is not None and price > 0 and area is not None and area > 0:
            donor_ppsqm.append(price / area)
    estimated_subject_price = comparable_log + math.log(subject_area)
    values: dict[str, Any] = {
        "comparable_log_ppsqm": comparable_log,
        "comparable_log_estimated_subject_price": estimated_subject_price,
        "comparable_premium_log_ppsqm": premium_log,
        "weighted_mean_selected_donor_area_m2": donor_area,
        "log_subject_to_weighted_donor_area_ratio": (
            math.log(subject_area / donor_area)
            if math.isfinite(donor_area) and donor_area > 0
            else math.nan
        ),
        "weighted_mean_selected_donor_bedrooms": donor_bed,
        "subject_minus_weighted_donor_bedrooms": (
            subject_bed - donor_bed
            if subject_bed is not None and math.isfinite(donor_bed)
            else math.nan
        ),
        "weighted_mean_selected_donor_bathrooms": donor_bath,
        "subject_minus_weighted_donor_bathrooms": (
            subject_bath - donor_bath
            if subject_bath is not None and math.isfinite(donor_bath)
            else math.nan
        ),
        "selected_donor_area_relative_iqr": _relative_iqr(donor_areas),
        "selected_donor_ppsqm_relative_iqr": _relative_iqr(donor_ppsqm),
        "best_selected_donor_similarity": best_similarity,
        "mean_selected_donor_similarity": mean_similarity,
        "effective_selected_donor_n": effective_n,
        "selected_donor_count": float(len(selected)),
        "same_project_similarity_weighted_share": same_project_share,
        "same_city_district_similarity_weighted_share": same_district_share,
        "selected_parent_fallback_tier": str(v6_feature["parent_level"]),
    }
    if tuple(values) != PROFILE_NAMES:
        raise AssertionError("profile_feature_order_internal_mismatch")
    result = {"observation_id": qid, **values}
    audit = {
        "observation_id": qid,
        "parent_level": str(v6_feature["parent_level"]),
        "v6_selected_donor_count": int(v6_feature["selected_donor_count"]),
        "v6_effective_support": float(v6_feature["effective_support"]),
        "selected_donors": membership,
        "profile_features": values,
    }
    return result, audit


def build_nested_profile_features(
    rows: list[dict[str, Any]],
    reference_log_by_id: Mapping[str, float],
    expected_fold_by_id: Mapping[str, int],
    *,
    outer_fold_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build nested query features, explicitly stripping every target alias."""

    by_id = {str(row["observation_id"]): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(expected_fold_by_id):
        raise ValueError(f"nested_profile_input_id_set_mismatch:{outer_fold_id}")
    if set(reference_log_by_id) != set(by_id):
        raise ValueError(f"nested_profile_reference_id_set_mismatch:{outer_fold_id}")
    cluster_by_id = {
        identifier: str(row["property_cluster_id"])
        for identifier, row in by_id.items()
    }
    fold_by_cluster = _fold_by_cluster(
        set(cluster_by_id.values()), n_splits=5, seed=42
    )
    observed_fold_by_id = {
        identifier: fold_by_cluster[cluster]
        for identifier, cluster in cluster_by_id.items()
    }
    if observed_fold_by_id != dict(expected_fold_by_id):
        raise ValueError(f"nested_profile_t00_fold_mapping_mismatch:{outer_fold_id}")

    all_features: list[dict[str, Any]] = []
    all_audit: list[dict[str, Any]] = []
    for inner_fold in sorted(set(fold_by_cluster.values())):
        held_clusters = {
            cluster for cluster, assigned in fold_by_cluster.items()
            if assigned == inner_fold
        }
        inner_fit = [
            row for row in rows
            if str(row["property_cluster_id"]) not in held_clusters
        ]
        inner_query = [
            row for row in rows
            if str(row["property_cluster_id"]) in held_clusters
        ]
        inner_index = PreparedComparableIndexV6(inner_fit)
        inner_fit_by_id = {str(row["observation_id"]): row for row in inner_fit}
        if len(inner_fit_by_id) != len(inner_fit):
            raise ValueError(f"nested_profile_fit_pool_duplicate_ids:{outer_fold_id}:{inner_fold}")
        inner_fit_id_hash = _canonical_json_sha(
            sorted(str(row["observation_id"]) for row in inner_fit)
        )
        for query_with_target in inner_query:
            query = _strip_target_fields(query_with_target)
            identifier = str(query["observation_id"])
            _assert_targetless(
                query, label=f"nested:{outer_fold_id}:{inner_fold}:{identifier}"
            )
            v6_feature = inner_index.transform(
                query,
                t00_reference_log_ppsqm=reference_log_by_id[identifier],
            )
            if (
                int(v6_feature["query_listing_overlap_count"])
                or int(v6_feature["query_cluster_overlap_count"])
            ):
                raise ValueError(
                    f"nested_v6_query_identity_overlap:{outer_fold_id}:{inner_fold}:{identifier}"
                )
            feature, audit = build_profile_features(
                query,
                v6_feature,
                inner_fit,
                t00_reference_log_ppsqm=reference_log_by_id[identifier],
                permitted_fit_by_id=inner_fit_by_id,
            )
            feature["inner_fold"] = inner_fold
            audit["inner_fold"] = inner_fold
            audit["permitted_inner_fit_observation_ids_sha256"] = inner_fit_id_hash
            all_features.append(feature)
            all_audit.append(audit)
    if {str(row["observation_id"]) for row in all_features} != set(by_id):
        raise ValueError(f"nested_profile_output_id_set_mismatch:{outer_fold_id}")
    return all_features, all_audit


def _join_profile_rows(
    rows: list[dict[str, Any]], features: list[dict[str, Any]], *, fold_id: int
) -> np.ndarray:
    ids = [str(row["observation_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate_matrix_observation_ids:{fold_id}")
    by_id = {str(row["observation_id"]): row for row in features}
    if len(by_id) != len(features) or set(by_id) != set(ids):
        raise ValueError(f"profile_feature_id_alignment_mismatch:{fold_id}")
    matrix = []
    for identifier in ids:
        feature = by_id[identifier]
        matrix.append(
            [
                float(feature[name]) if _finite(feature[name]) is not None else math.nan
                for name in PROFILE_NUMERIC_NAMES
            ]
            + [str(feature[PROFILE_CATEGORICAL_NAMES[0]])]
        )
    return np.asarray(matrix, dtype=object)


def _candidate_matrix(base: Any, rows: list[dict[str, Any]], features: list[dict[str, Any]], *, fold_id: int) -> np.ndarray:
    profile = _join_profile_rows(rows, features, fold_id=fold_id)
    base_array = np.asarray(base, dtype=object)
    if base_array.shape != (len(rows), BASE_NUMERIC_SLOTS):
        raise ValueError(f"t00_base_matrix_shape_mismatch:{fold_id}:{base_array.shape}")
    output = np.column_stack((base_array, profile))
    if output.shape != (len(rows), CANDIDATE_WIDTH):
        raise ValueError(f"candidate_matrix_shape_mismatch:{fold_id}:{output.shape}")
    if historical_matrix_hash(output[:, :BASE_NUMERIC_SLOTS]) != historical_matrix_hash(base_array):
        raise ValueError(f"t00_34_slot_prefix_changed:{fold_id}")
    return output


def _build_candidate_preprocessor(base_contract: Any) -> ColumnTransformer:
    if len(base_contract.logical_order) != BASE_NUMERIC_SLOTS:
        raise ValueError("t00_logical_feature_count_mismatch")
    # Reuse the same base transformer definitions as the locked historical preprocessor.
    from avm.modeling.preprocessing import build_historical_preprocessor

    base_preprocessor = build_historical_preprocessor(base_contract)
    numeric_indices = list(
        range(BASE_NUMERIC_SLOTS, BASE_NUMERIC_SLOTS + NUMERIC_PROFILE_SLOTS)
    )
    category_index = BASE_NUMERIC_SLOTS + NUMERIC_PROFILE_SLOTS
    transformers = copy.deepcopy(base_preprocessor.transformers)
    transformers.extend(
        [
            (
                "donor_profile_numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_indices,
            ),
            ("donor_profile_missing", MissingIndicator(features="all"), numeric_indices),
            (
                "donor_profile_fallback",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                [category_index],
            ),
        ]
    )
    return ColumnTransformer(transformers, sparse_threshold=0)


def _write_matrix_rows(
    output: Path,
    *,
    fold_id: int,
    rows: list[dict[str, Any]],
    matrix: np.ndarray,
    logical_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    if matrix.shape != (len(rows), len(logical_names)):
        raise ValueError(f"matrix_row_export_shape_mismatch:{fold_id}")
    exported = []
    for row, values in zip(rows, matrix.tolist(), strict=True):
        exported.append(
            {
                "observation_id": str(row["observation_id"]),
                "fold_id": fold_id,
                "logical_features": {
                    name: _json_safe(value) for name, value in zip(logical_names, values, strict=True)
                },
            }
        )
    _write_jsonl(output, exported)
    return exported


def _group_metrics(
    scored: list[dict[str, Any]], group_by_id: Mapping[str, str], fold_by_id: Mapping[str, int]
) -> dict[str, Any]:
    y = np.asarray([float(row["target_vnd"]) for row in scored], dtype=float)
    prediction = np.asarray([float(row["prediction_vnd"]) for row in scored], dtype=float)
    result: dict[str, Any] = {"overall": _metrics(y, prediction)}
    for group in ("old_overlap", "new_proxy"):
        chosen = [row for row in scored if group_by_id[row["observation_id"]] == group]
        result[group] = _metrics(
            np.asarray([float(row["target_vnd"]) for row in chosen]),
            np.asarray([float(row["prediction_vnd"]) for row in chosen]),
        )
    folds: dict[str, Any] = {}
    for fold in range(5):
        chosen = [row for row in scored if fold_by_id[row["observation_id"]] == fold]
        folds[str(fold)] = _metrics(
            np.asarray([float(row["target_vnd"]) for row in chosen]),
            np.asarray([float(row["prediction_vnd"]) for row in chosen]),
        )
    result["folds"] = folds
    return result


def _paired_analysis(
    candidate: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    group_by_id: Mapping[str, str],
    fold_by_id: Mapping[str, int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base = {str(row["observation_id"]): row for row in baseline}
    cand = {str(row["observation_id"]): row for row in candidate}
    if len(base) != len(baseline) or len(cand) != len(candidate) or set(base) != set(cand):
        raise ValueError("paired_oof_id_set_mismatch")
    pairs = []
    for identifier in sorted(cand):
        left = base[identifier]
        right = cand[identifier]
        if int(left["fold"]) != int(right["fold"]) or int(right["fold"]) != fold_by_id[identifier]:
            raise ValueError(f"paired_oof_fold_mismatch:{identifier}")
        if not math.isclose(float(left["target_vnd"]), float(right["target_vnd"]), rel_tol=0, abs_tol=0):
            raise ValueError(f"paired_oof_target_mismatch:{identifier}")
        y = float(right["target_vnd"])
        base_ape = abs(float(left["prediction_vnd"]) - y) / y
        cand_ape = abs(float(right["prediction_vnd"]) - y) / y
        pairs.append(
            {
                "observation_id": identifier,
                "property_cluster_id": str(right["property_cluster_id"]),
                "population_group": group_by_id[identifier],
                "fold": int(right["fold"]),
                "target_vnd": y,
                "t00_prediction_vnd": float(left["prediction_vnd"]),
                "candidate_prediction_vnd": float(right["prediction_vnd"]),
                "t00_ape_fraction": base_ape,
                "candidate_ape_fraction": cand_ape,
                "delta_ape_fraction_candidate_minus_t00": cand_ape - base_ape,
                "rowwise_result": (
                    "win" if cand_ape < base_ape - TIE_EPSILON else
                    "loss" if cand_ape > base_ape + TIE_EPSILON else "tie"
                ),
            }
        )

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            raise ValueError("paired_oof_empty_group")
        y = np.asarray([item["target_vnd"] for item in items], dtype=float)
        old = np.asarray([item["t00_prediction_vnd"] for item in items], dtype=float)
        new = np.asarray([item["candidate_prediction_vnd"] for item in items], dtype=float)
        old_metrics = _metrics(y, old)
        new_metrics = _metrics(y, new)
        counts = Counter(item["rowwise_result"] for item in items)
        return {
            "n": len(items),
            "t00_metrics": old_metrics,
            "candidate_metrics": new_metrics,
            "delta_metrics_candidate_minus_t00": {
                key: (new_metrics[key] - old_metrics[key])
                if new_metrics[key] is not None and old_metrics[key] is not None
                else None
                for key in old_metrics
            },
            "rowwise_ape": {
                "wins": counts["win"],
                "ties": counts["tie"],
                "losses": counts["loss"],
                "tie_epsilon_fraction": TIE_EPSILON,
            },
        }

    summaries: dict[str, Any] = {"overall": summarize(pairs)}
    for group in ("old_overlap", "new_proxy"):
        summaries[group] = summarize([item for item in pairs if item["population_group"] == group])
    summaries["folds"] = {
        str(fold): summarize([item for item in pairs if item["fold"] == fold])
        for fold in range(5)
    }
    # Paired property-cluster bootstrap on overall MAPE delta; OOF labels only.
    cluster_members: dict[str, list[dict[str, Any]]] = {}
    for item in pairs:
        cluster_members.setdefault(item["property_cluster_id"], []).append(item)
    clusters = sorted(cluster_members)
    rng = np.random.default_rng(42)
    delta_samples = np.empty(2000, dtype=float)
    for sample_index in range(len(delta_samples)):
        selected_clusters = rng.choice(clusters, size=len(clusters), replace=True)
        sampled = [item for cluster in selected_clusters for item in cluster_members[str(cluster)]]
        delta_samples[sample_index] = float(
            np.mean([item["candidate_ape_fraction"] - item["t00_ape_fraction"] for item in sampled])
        )
    summaries["overall"]["cluster_bootstrap_mape_delta_fraction"] = {
        "resamples": len(delta_samples),
        "seed": 42,
        "cluster_count": len(clusters),
        "mean": float(delta_samples.mean()),
        "ci_2_5": float(np.quantile(delta_samples, 0.025, method="linear")),
        "ci_97_5": float(np.quantile(delta_samples, 0.975, method="linear")),
    }
    return summaries, pairs


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def fit_candidate(root: Path, protocol_path: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    protocol_path = protocol_path if protocol_path.is_absolute() else root / protocol_path
    output = output if output.is_absolute() else root / output
    protocol, protocol_provenance = _verify_inputs(root, protocol_path)
    if output.exists():
        raise FileExistsError("donor_profile_candidate_output_exists_preserve_and_use_new_attempt")
    frozen_contract_path = protocol_path.with_name("feature_contract_18_final_v1.json")
    if not frozen_contract_path.is_file():
        raise ValueError("donor_profile_feature_contract_not_frozen")
    frozen_contract = _read_json(frozen_contract_path)
    implementation_contract = _feature_contract_document(root, protocol, protocol_path)
    if frozen_contract != implementation_contract:
        raise ValueError("donor_profile_frozen_feature_contract_implementation_mismatch")
    frozen_contract_sha = sha256(frozen_contract_path)

    scope = protocol["frozen_scope"]
    control = protocol["frozen_t00_control"]
    anchor_path = _relative(root, control["anchor_path"])
    cohort_rows_path = _relative(root, scope["development_rows_path"])
    fold_path = _relative(root, scope["fold_assignments_path"])
    population_groups = _population_groups(root, protocol)
    rows = read_jsonl(cohort_rows_path)
    fold_rows = read_jsonl(fold_path)
    if len(rows) != 7023 or _sorted_id_set_hash(rows) != scope[
        "canonical_sorted_observation_id_set_sha256_lf_no_trailing_newline"
    ]:
        raise ValueError("frozen_7023_row_id_hash_mismatch")
    feature_rows = _feature_rows(rows)
    all_ids = {str(row["observation_id"]) for row in feature_rows}
    if all_ids != set(population_groups):
        raise ValueError("frozen_population_group_id_set_mismatch")
    anchor = load_anchor(anchor_path, repo_root=root)
    base_contract = feature_contract(anchor.payload)
    if len(base_contract.logical_order) != BASE_NUMERIC_SLOTS:
        raise ValueError("t00_base_contract_not_34")
    baseline_fit_path = _relative(root, control["fit_manifest_path"])
    baseline_fit = _read_json(baseline_fit_path)
    if baseline_fit.get("candidate_rows") != 7023 or baseline_fit.get("oof_rows") != 7023:
        raise ValueError("frozen_t00_fit_manifest_scope_mismatch")
    baseline_oof_path = _relative(root, control["oof_predictions_path"])
    baseline_oof = read_jsonl(baseline_oof_path)
    baseline_oof_by_id = {str(row["observation_id"]): row for row in baseline_oof}
    if len(baseline_oof_by_id) != 7023 or set(baseline_oof_by_id) != all_ids:
        raise ValueError("frozen_t00_oof_prediction_id_set_mismatch")
    baseline_scored_path = baseline_oof_path.with_name("scored_oof_train_only.jsonl")
    if not baseline_scored_path.is_file():
        raise ValueError("frozen_t00_scored_oof_missing")
    expected_fold_counts = {str(key): int(value) for key, value in scope["fold_query_counts"].items()}
    actual_fold_counts = Counter(str(row["fold_id"]) for row in fold_rows)
    if dict(actual_fold_counts) != expected_fold_counts:
        raise ValueError("frozen_fold_query_count_mismatch")

    output.mkdir(parents=True, exist_ok=False)
    profile_metadata_path = output / "feature_contract_18.json"
    profile_metadata = _feature_contract_document(root, protocol, protocol_path)
    profile_metadata["target_aliases_removed_from_each_query"] = sorted(TARGET_FIELD_ALIASES)
    profile_metadata["selection_max_donors"] = MAX_DONORS_V6
    profile_metadata["selection_tier_costs"] = TIER_COSTS_V6
    profile_metadata["base_referenceindex_slots_unchanged"] = True
    profile_metadata_path.write_text(
        json.dumps(profile_metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    profile_metadata_sha = sha256(profile_metadata_path)

    fold_summaries = []
    all_prediction_rows: list[dict[str, Any]] = []
    fold_query_encodings: list[dict[str, Any]] = []
    for fold_id, (outer_fit, outer_query) in enumerate(_fold_split(feature_rows, fold_rows)):
        baseline_fold = baseline_fit["folds"][fold_id]
        query_targetless = [_strip_target_fields(row) for row in outer_query]
        for row in query_targetless:
            _assert_targetless(row, label=f"outer:{fold_id}:{row['observation_id']}")
        matrices = build_scope_matrices(outer_fit, query_targetless, anchor=anchor)
        if matrices.fit.matrix.shape != (len(outer_fit), BASE_NUMERIC_SLOTS) or matrices.query.matrix.shape != (
            len(outer_query), BASE_NUMERIC_SLOTS
        ):
            raise ValueError(f"t00_matrix_shape_mismatch:{fold_id}")
        if historical_matrix_hash(matrices.fit.matrix) != baseline_fold["fit_raw_matrix_sha256"]:
            raise ValueError(f"frozen_t00_fit_raw_matrix_mismatch:{fold_id}")
        if historical_matrix_hash(matrices.query.matrix) != baseline_fold["query_raw_matrix_sha256"]:
            raise ValueError(f"frozen_t00_query_raw_matrix_mismatch:{fold_id}")
        fit_ids = [str(row["observation_id"]) for row in outer_fit]
        query_ids = [str(row["observation_id"]) for row in outer_query]
        fit_references = {str(item["observation_id"]): item for item in matrices.fit.references}
        query_references = {str(item["observation_id"]): item for item in matrices.query.references}
        if set(fit_references) != set(fit_ids) or set(query_references) != set(query_ids):
            raise ValueError(f"t00_reference_id_set_mismatch:{fold_id}")
        fit_reference_log = _validate_reference_matrix(
            ids=fit_ids,
            base_matrix=matrices.fit.matrix,
            reference_rows=fit_references,
            feature_contract_order=tuple(base_contract.logical_order),
        )
        query_reference_log = _validate_reference_matrix(
            ids=query_ids,
            base_matrix=matrices.query.matrix,
            reference_rows=query_references,
            feature_contract_order=tuple(base_contract.logical_order),
        )
        inner_expected_folds = {
            identifier: int(fit_references[identifier]["oof_fold"]) for identifier in fit_ids
        }
        forbidden_target_aliases = TARGET_FIELD_ALIASES - {"asking_price_vnd"}
        if any(forbidden_target_aliases & set(row) for row in outer_fit):
            raise ValueError(f"noncanonical_target_alias_in_inner_rows:{fold_id}")
        fit_feature_rows, fit_selection_audit = build_nested_profile_features(
            outer_fit,
            fit_reference_log,
            inner_expected_folds,
            outer_fold_id=fold_id,
        )
        if {str(row["observation_id"]) for row in fit_feature_rows} != set(fit_ids):
            raise ValueError(f"nested_train_profile_feature_id_set_mismatch:{fold_id}")

        outer_index = PreparedComparableIndexV6(outer_fit)
        outer_fit_by_id = {str(row["observation_id"]): row for row in outer_fit}
        if len(outer_fit_by_id) != len(outer_fit):
            raise ValueError(f"outer_profile_fit_pool_duplicate_ids:{fold_id}")
        query_profile_rows = []
        query_selection_audit = []
        query_by_id = {str(row["observation_id"]): row for row in query_targetless}
        for identifier in query_ids:
            v6 = outer_index.transform(
                query_by_id[identifier],
                t00_reference_log_ppsqm=query_reference_log[identifier],
            )
            feature, audit = build_profile_features(
                query_by_id[identifier],
                v6,
                outer_fit,
                t00_reference_log_ppsqm=query_reference_log[identifier],
                permitted_fit_by_id=outer_fit_by_id,
            )
            query_profile_rows.append(feature)
            query_selection_audit.append(audit)

        fit_candidate_matrix = _candidate_matrix(
            matrices.fit.matrix, outer_fit, fit_feature_rows, fold_id=fold_id
        )
        query_candidate_matrix = _candidate_matrix(
            matrices.query.matrix, outer_query, query_profile_rows, fold_id=fold_id
        )
        candidate_pipeline = build_historical_pipeline(base_contract, anchor.payload)
        expected_model_params = baseline_fold["model_params"]
        actual_model_params = candidate_pipeline.named_steps["model"].get_params()
        for key, expected_value in expected_model_params.items():
            if actual_model_params.get(key) != expected_value:
                raise ValueError(f"candidate_t00_model_parameter_mismatch:{fold_id}:{key}")
        candidate_preprocessor = _build_candidate_preprocessor(base_contract)
        candidate_pipeline.set_params(preprocess=candidate_preprocessor)
        fit_started = time.perf_counter()
        fit_encoded, query_encoded = fit_transform_scope(
            candidate_preprocessor, fit_candidate_matrix, query_candidate_matrix
        )
        candidate_encoded_names = _encoded_feature_names(
            candidate_preprocessor, fit_encoded, query_encoded
        )
        baseline_pipeline_path = Path(str(baseline_fold["pipeline_path"]))
        if not baseline_pipeline_path.is_absolute():
            # Each frozen path is relative to its candidate_attempt_001 directory.
            baseline_pipeline_path = baseline_fit_path.parent / baseline_pipeline_path
        if not baseline_pipeline_path.is_file() or sha256(baseline_pipeline_path) != baseline_fold[
            "pipeline_sha256"
        ]:
            raise ValueError(f"frozen_t00_pipeline_hash_mismatch:{fold_id}")
        baseline_pipeline = joblib.load(baseline_pipeline_path)
        baseline_preprocessor = baseline_pipeline.named_steps["preprocess"]
        baseline_names = [str(value) for value in baseline_preprocessor.get_feature_names_out()]
        candidate_base_fit = baseline_preprocessor.transform(matrices.fit.matrix)
        candidate_base_query = baseline_preprocessor.transform(matrices.query.matrix)
        if candidate_encoded_names[: len(baseline_names)] != baseline_names:
            raise ValueError(f"candidate_encoded_feature_name_prefix_mismatch:{fold_id}")
        if not np.array_equal(fit_encoded[:, : len(baseline_names)], candidate_base_fit):
            raise ValueError(f"candidate_encoded_fit_prefix_changed:{fold_id}")
        if not np.array_equal(query_encoded[:, : len(baseline_names)], candidate_base_query):
            raise ValueError(f"candidate_encoded_query_prefix_changed:{fold_id}")
        candidate_names = tuple(base_contract.logical_order) + PROFILE_NAMES
        if len(candidate_names) != CANDIDATE_WIDTH:
            raise AssertionError("candidate_logical_width_internal_mismatch")
        if not np.isfinite(np.asarray(fit_encoded, dtype=np.float64)).all() or not np.isfinite(
            np.asarray(query_encoded, dtype=np.float64)
        ).all():
            raise ValueError(f"candidate_encoded_nonfinite:{fold_id}")
        candidate_pipeline.named_steps["model"].fit(fit_encoded, np.log(positive_target(outer_fit)))
        predictions = np.exp(candidate_pipeline.named_steps["model"].predict(query_encoded))
        if not np.isfinite(predictions).all() or (predictions <= 0).any():
            raise ValueError(f"candidate_invalid_prediction:{fold_id}")

        fold_dir = output / f"fold_{fold_id}"
        fold_dir.mkdir()
        pipeline_path = fold_dir / "pipeline.joblib"
        joblib.dump(candidate_pipeline, pipeline_path)
        loaded_pipeline = joblib.load(pipeline_path)
        replay = np.exp(loaded_pipeline.predict(query_candidate_matrix))
        if not np.array_equal(replay, predictions):
            raise ValueError(f"candidate_pipeline_replay_mismatch:{fold_id}")

        fit_features_path = fold_dir / "fit_profile_features_and_donors.jsonl"
        query_features_path = fold_dir / "query_profile_features_and_donors.jsonl"
        _write_jsonl(fit_features_path, fit_selection_audit)
        _write_jsonl(query_features_path, query_selection_audit)
        fit_raw_features_path = fold_dir / "fit_candidate_raw_features.jsonl"
        query_raw_features_path = fold_dir / "query_candidate_raw_features.jsonl"
        fit_matrix_rows = _write_matrix_rows(
            fit_raw_features_path,
            fold_id=fold_id,
            rows=outer_fit,
            matrix=fit_candidate_matrix,
            logical_names=candidate_names,
        )
        query_matrix_rows = _write_matrix_rows(
            query_raw_features_path,
            fold_id=fold_id,
            rows=outer_query,
            matrix=query_candidate_matrix,
            logical_names=candidate_names,
        )
        fit_encoded_names_path = fold_dir / "encoded_feature_names.json"
        fit_encoded_names_path.write_text(
            json.dumps(candidate_encoded_names, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        scope_state_path = fold_dir / "oof_shap_scope_state.joblib"
        joblib.dump(
            {
                "fold_id": fold_id,
                "query_observation_ids": query_ids,
                "query_property_cluster_ids": [str(row["property_cluster_id"]) for row in outer_query],
                "query_raw_matrix": query_candidate_matrix,
                "query_encoded_matrix": query_encoded,
                "encoded_feature_names": candidate_encoded_names,
                "logical_feature_names": candidate_names,
                "query_selection_audit": query_selection_audit,
                "fit_selection_audit_sha256": sha256(fit_features_path),
                "query_selection_audit_sha256": sha256(query_features_path),
                "target_fields_removed_from_queries": sorted(TARGET_FIELD_ALIASES),
                "query_targets_saved": False,
            },
            scope_state_path,
        )
        # OOF predictions are serialized before any outer query target is read for scoring.
        for row, prediction in zip(outer_query, predictions, strict=True):
            all_prediction_rows.append(
                {
                    "observation_id": str(row["observation_id"]),
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "fold": fold_id,
                    "prediction_vnd": float(prediction),
                }
            )
        fold_summary = {
            "fold_id": fold_id,
            "fit_rows": len(outer_fit),
            "query_rows": len(outer_query),
            "fit_observation_ids_sha256": _canonical_json_sha(sorted(fit_ids)),
            "query_observation_ids_sha256": _canonical_json_sha(sorted(query_ids)),
            "fit_query_cluster_overlap_count": len(
                {str(row["property_cluster_id"]) for row in outer_fit}
                & {str(row["property_cluster_id"]) for row in outer_query}
            ),
            "fit_query_listing_overlap_count": len(
                {str(row["source_listing_id"]) for row in outer_fit}
                & {str(row["source_listing_id"]) for row in outer_query}
            ),
            "fit_t00_34_raw_sha256": historical_matrix_hash(matrices.fit.matrix),
            "query_t00_34_raw_sha256": historical_matrix_hash(matrices.query.matrix),
            "fit_candidate_52_raw_sha256": historical_matrix_hash(fit_candidate_matrix),
            "query_candidate_52_raw_sha256": historical_matrix_hash(query_candidate_matrix),
            "fit_candidate_features_rows_sha256": _jsonl_sha(fit_matrix_rows),
            "query_candidate_features_rows_sha256": _jsonl_sha(query_matrix_rows),
            "fit_nested_v6_selection_sha256": sha256(fit_features_path),
            "query_v6_selection_sha256": sha256(query_features_path),
            "candidate_encoded_feature_names_sha256": _canonical_json_sha(candidate_encoded_names),
            "candidate_encoded_width": len(candidate_encoded_names),
            "t00_encoded_feature_names_sha256": _canonical_json_sha(baseline_names),
            "t00_encoded_prefix_unchanged": True,
            "fit_encoded_matrix_sha256": historical_matrix_hash(fit_encoded),
            "query_encoded_matrix_sha256": historical_matrix_hash(query_encoded),
            "pipeline_path": str(pipeline_path.relative_to(output)),
            "pipeline_sha256": sha256(pipeline_path),
            "scope_state_path": str(scope_state_path.relative_to(output)),
            "scope_state_sha256": sha256(scope_state_path),
            "fit_profile_features_path": str(fit_features_path.relative_to(output)),
            "fit_profile_features_sha256": sha256(fit_features_path),
            "query_profile_features_path": str(query_features_path.relative_to(output)),
            "query_profile_features_sha256": sha256(query_features_path),
            "fit_raw_features_path": str(fit_raw_features_path.relative_to(output)),
            "fit_raw_features_sha256": sha256(fit_raw_features_path),
            "query_raw_features_path": str(query_raw_features_path.relative_to(output)),
            "query_raw_features_sha256": sha256(query_raw_features_path),
            "prediction_replay_exact": True,
            "fit_seconds": time.perf_counter() - fit_started,
            "model_params": candidate_pipeline.named_steps["model"].get_params(),
            "metrics": None,
        }
        if fold_summary["fit_query_cluster_overlap_count"] or fold_summary["fit_query_listing_overlap_count"]:
            raise ValueError(f"candidate_outer_identity_overlap:{fold_id}")
        fold_summaries.append(fold_summary)
        fold_query_encodings.append(
            {
                "fold_id": fold_id,
                "encoded_feature_names": candidate_encoded_names,
                "query_encoded_matrix": query_encoded,
                "query_ids": query_ids,
            }
        )

    all_prediction_rows.sort(key=lambda row: row["observation_id"])
    if len(all_prediction_rows) != 7023 or {row["observation_id"] for row in all_prediction_rows} != all_ids:
        raise ValueError("candidate_oof_prediction_membership_mismatch")
    unscored_oof_path = output / "oof_predictions_target_free.jsonl"
    _write_jsonl(unscored_oof_path, all_prediction_rows)

    # Labels are joined only after every fold prediction has been written and replayed.
    target_by_id = {str(row["observation_id"]): float(row["asking_price_vnd"]) for row in rows}
    scored_oof = [
        {**row, "target_vnd": target_by_id[row["observation_id"]]}
        for row in all_prediction_rows
    ]
    scored_oof_path = output / "scored_oof_train_only.jsonl"
    _write_jsonl(scored_oof_path, scored_oof)
    baseline_scored = read_jsonl(baseline_scored_path)
    baseline_scored_by_id = {str(row["observation_id"]): row for row in baseline_scored}
    if len(baseline_scored_by_id) != 7023 or set(baseline_scored_by_id) != all_ids:
        raise ValueError("frozen_t00_scored_oof_id_set_mismatch")
    paired_baseline = [
        {
            "observation_id": row["observation_id"],
            "property_cluster_id": row["property_cluster_id"],
            "fold": row["fold"],
            "target_vnd": float(baseline_scored_by_id[row["observation_id"]]["target_vnd"]),
            "prediction_vnd": float(baseline_scored_by_id[row["observation_id"]]["prediction_vnd"]),
        }
        for row in scored_oof
    ]
    paired_summary, paired_rows = _paired_analysis(
        scored_oof,
        paired_baseline,
        population_groups,
        {str(row["observation_id"]): int(row["fold_id"]) for row in fold_rows},
    )
    paired_path = output / "paired_oof_rows_vs_t00.jsonl"
    _write_jsonl(paired_path, paired_rows)
    candidate_metrics = _group_metrics(
        scored_oof,
        population_groups,
        {str(row["observation_id"]): int(row["fold_id"]) for row in fold_rows},
    )
    # Save target-free, fold-specific query encoded matrices for OOF TreeSHAP.
    for item in fold_query_encodings:
        npz_path = output / f"fold_{item['fold_id']}" / "oof_query_encoded_matrix.npz"
        np.savez_compressed(
            npz_path,
            observation_ids=np.asarray(item["query_ids"], dtype=str),
            encoded_feature_names=np.asarray(item["encoded_feature_names"], dtype=str),
            query_encoded_matrix=np.asarray(item["query_encoded_matrix"], dtype=np.float64),
        )
        fold_summaries[int(item["fold_id"])]["query_encoded_matrix_npz_path"] = str(npz_path.relative_to(output))
        fold_summaries[int(item["fold_id"])]["query_encoded_matrix_npz_sha256"] = sha256(npz_path)

    paired_metrics_path = output / "paired_oof_summary_vs_t00.json"
    paired_metrics_path.write_text(
        json.dumps(paired_summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    result = {
        "schema_version": "avm.data-v2.donor-profile-full-block-7023-fit-manifest.v1",
        "status": "FIVE_FOLD_OOF_FIT_COMPLETE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "experiment_id": protocol["experiment_id"],
        "protocol_path": str(protocol_path.relative_to(root)),
        "protocol_sha256": protocol_provenance["protocol_sha256"],
        "input_hashes": protocol_provenance["input_hashes"],
        "runtime": _runtime_versions(),
        "candidate_logical_width": CANDIDATE_WIDTH,
        "base_t00_logical_width": BASE_NUMERIC_SLOTS,
        "added_profile_logical_width": len(PROFILE_NAMES),
        "profile_contract_path": profile_metadata_path.name,
        "profile_contract_sha256": profile_metadata_sha,
        "frozen_profile_contract_path": str(frozen_contract_path.relative_to(root)),
        "frozen_profile_contract_sha256": frozen_contract_sha,
        "profile_names": list(PROFILE_NAMES),
        "profile_dependencies": PROFILE_DEPENDENCIES,
        "donor_source": "exact selected_donor_ids returned by PreparedComparableIndexV6; no ReferenceIndex donor membership reused",
        "donor_engine_sha256": sha256(_relative(root, protocol["selected_donor_engine"]["module_path"])),
        "cohort_rows": len(rows),
        "oof_rows": len(all_prediction_rows),
        "cohort_id_sorted_hash": _sorted_id_set_hash(rows),
        "cohort_rows_sha256": sha256(cohort_rows_path),
        "fold_assignments_sha256": sha256(fold_path),
        "cohort_manifest_sha256": sha256(_relative(root, scope["cohort_manifest_path"])),
        "heldout_packets_opened": False,
        "validation_test_targets_accessed": False,
        "fresh_future_holdout_accessed": False,
        "predictions_frozen_before_query_target_scoring": True,
        "preprocessor_fit_count": 5,
        "estimator_fit_count": 5,
        "baseline_refit_count": 0,
        "oof_predictions_target_free_path": unscored_oof_path.name,
        "oof_predictions_target_free_sha256": sha256(unscored_oof_path),
        "scored_oof_train_only_path": scored_oof_path.name,
        "scored_oof_train_only_sha256": sha256(scored_oof_path),
        "paired_oof_rows_path": paired_path.name,
        "paired_oof_rows_sha256": sha256(paired_path),
        "paired_oof_summary_path": paired_metrics_path.name,
        "paired_oof_summary_sha256": sha256(paired_metrics_path),
        "candidate_metrics_by_group_and_fold": candidate_metrics,
        "paired_metrics_vs_t00": paired_summary,
        "oof_shap_state": "Fold-specific, target-free query raw/encoded matrices and names saved beside each pipeline; no SHAP values generated by this runner.",
        "folds": fold_summaries,
    }
    manifest_path = output / "fit_manifest.json"
    manifest_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    result["fit_manifest_sha256"] = sha256(manifest_path)
    # The manifest hash is kept in a separate receipt to avoid a self-referential hash.
    receipt_path = output / "fit_receipt.json"
    receipt_path.write_text(
        json.dumps(
            {
                "fit_manifest_path": manifest_path.name,
                "fit_manifest_sha256": result["fit_manifest_sha256"],
                "protocol_sha256": result["protocol_sha256"],
                "oof_predictions_target_free_sha256": result["oof_predictions_target_free_sha256"],
                "scored_oof_train_only_sha256": result["scored_oof_train_only_sha256"],
                "paired_oof_summary_sha256": result["paired_oof_summary_sha256"],
                "fold_pipeline_hashes": [item["pipeline_sha256"] for item in fold_summaries],
                "fold_oof_encoded_matrix_hashes": [item["query_encoded_matrix_npz_sha256"] for item in fold_summaries],
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--freeze-contract-only", action="store_true")
    parser.add_argument(
        "--contract-output",
        type=Path,
        default=Path(
            "reports/avm/data_v2/run_20261013/donor_profile_full_block_attempt_001/"
            "feature_contract_18_v2.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/avm/data_v2/run_20261013/donor_profile_full_block_attempt_001/"
            "candidate_attempt_001"
        ),
    )
    args = parser.parse_args()
    if args.freeze_contract_only:
        result = freeze_feature_contract(args.root, args.protocol, args.contract_output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    result = fit_candidate(args.root, args.protocol, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
