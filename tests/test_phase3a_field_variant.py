from __future__ import annotations

import json
import tomllib
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import OneHotEncoder

from avm.diagnostics.strict_json import strict_json_load
from avm.experiments.phase3a_field_variant import (
    BALCONY_ORIENTATION,
    HOUSE_ORIENTATION,
    apply_field_values,
    assert_only_field_changed,
    projection_hash,
    read_phase2e_field_values,
    sha256_file,
)
from avm.experiments.phase3a_single_field import (
    BALCONY_EXPERIMENT,
    PLAN_REL,
    PROTOCOL_REL,
    _require_runtime_environment,
    validate_plan_protocol,
)

PHASE2E_LEDGER_SHA256 = (
    "570f9f0db809edab0c8bbe4e632384286c509243e898e94fc8fa6c06481778f3"
)


def _ledger_row(observation_id: str, *, value: str | None) -> dict:
    stages = {
        "structured_source_candidate": {
            "key_or_alias_paths": ["listing_house_orientation"]
        },
        "parsed_F1_candidate": {
            "key_or_alias_paths": ["features.listing_entrance_orientation"]
        },
        "approved_F1": {
            "key_or_alias_paths": ["f1_values.listing_entrance_orientation"]
        },
        "corrected_TASK24": {
            "key_or_alias_paths": ["f1_values.listing_entrance_orientation"]
        },
    }
    return {
        "observation_id": observation_id,
        "partition": "train",
        "target_values_included": False,
        "fields": {
            "listing_house_orientation": {
                "source_to_adapter": stages,
                "corrected_f1_value": value,
            }
        },
    }


def test_house_variant_reads_pinned_phase2e_rows_train_only_scope() -> None:
    root = Path(__file__).resolve().parents[1]
    values, audit = read_phase2e_field_values(
        root
        / "reports/avm/phase2e_data_adjudication/run_20261011/provenance"
        / "seven_field_row_ledger.jsonl",
        HOUSE_ORIENTATION,
        expected_sha256=PHASE2E_LEDGER_SHA256,
    )
    assert len(values) == 6263
    assert audit["known_by_partition"] == {
        "train": 2095,
        "validation": 455,
        "test": 633,
    }
    assert audit["unknown_by_partition"] == {
        "train": 1977,
        "validation": 494,
        "test": 609,
    }
    assert audit["corrected_path_key_presence_rows"] == 6263
    assert audit["corrected_path_nonmissing_value_rows"] == 3183
    assert audit["target_values_included"] is False


def test_balcony_variant_reads_pinned_phase2e_rows_train_only_scope() -> None:
    root = Path(__file__).resolve().parents[1]
    values, audit = read_phase2e_field_values(
        root
        / "reports/avm/phase2e_data_adjudication/run_20261011/provenance"
        / "seven_field_row_ledger.jsonl",
        BALCONY_ORIENTATION,
        expected_sha256=PHASE2E_LEDGER_SHA256,
    )
    assert len(values) == 6263
    assert audit["known_by_partition"] == {
        "train": 2185,
        "validation": 488,
        "test": 684,
    }
    assert audit["unknown_by_partition"] == {
        "train": 1887,
        "validation": 461,
        "test": 558,
    }
    assert audit["corrected_path_key_presence_rows"] == 6263
    assert audit["corrected_path_nonmissing_value_rows"] == 3357
    assert audit["target_values_included"] is False


def test_ledger_reader_fails_closed_on_wrong_value_path(tmp_path: Path) -> None:
    ledger = tmp_path / "rows.jsonl"
    row = _ledger_row("train-1", value="NE")
    row["fields"]["listing_house_orientation"]["source_to_adapter"]["corrected_TASK24"][
        "key_or_alias_paths"
    ] = ["f1_values.incorrect_path"]
    ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="phase2e_value_without_exact_corrected_path"):
        read_phase2e_field_values(
            ledger, HOUSE_ORIENTATION, expected_sha256=sha256_file(ledger)
        )


def test_replacement_changes_only_the_named_logical_slot() -> None:
    logical = ("area_log", "listing_house_orientation", "city")
    rows = {
        "a": {"observation_id": "a", "area_log": 2.0, "city": "Hanoi"},
        "b": {"observation_id": "b", "area_log": 3.0, "city": "Hanoi"},
    }
    values = {"a": "NE", "b": None}
    prepared = apply_field_values(
        rows, values, variant=HOUSE_ORIENTATION, logical_order=logical
    )
    control = np.asarray([[2.0, "UNKNOWN", "Hanoi"], [3.0, "UNKNOWN", "Hanoi"]])
    candidate = np.asarray([[2.0, "NE", "Hanoi"], [3.0, "UNKNOWN", "Hanoi"]])

    audit = assert_only_field_changed(
        control, candidate, logical, "listing_house_orientation"
    )
    assert audit["changed_slot_index"] == 1
    assert audit["unchanged_slot_count"] == 2
    assert audit["changed_cell_count"] == 1
    assert projection_hash(control, logical, "listing_house_orientation") == (
        projection_hash(candidate, logical, "listing_house_orientation")
    )
    assert prepared["a"]["listing_house_orientation"] == "NE"
    assert prepared["b"]["listing_house_orientation"] is None
    assert "asking_price_vnd" not in prepared["a"]


def test_replacement_rejects_non_target_slot_mutation() -> None:
    logical = ("area_log", "listing_house_orientation", "city")
    control = np.asarray([[2.0, "UNKNOWN", "Hanoi"]])
    candidate = np.asarray([[2.1, "NE", "Hanoi"]])
    with pytest.raises(ValueError, match="variant_other_logical_input_changed"):
        assert_only_field_changed(
            control, candidate, logical, "listing_house_orientation"
        )


def test_saved_control_preprocessor_has_exact_house_slot_and_ohe_name() -> None:
    root = Path(__file__).resolve().parents[1]
    states = joblib.load(
        root / "reports/avm/phase2_research_basis/run_20261011/oof/fold_states.joblib"
    )
    state = states["0"]
    logical_order = state["feature_contract"].logical_order
    assert logical_order.count("listing_house_orientation") == 1
    slot = logical_order.index("listing_house_orientation")
    names = list(state["pipeline"].named_steps["preprocess"].get_feature_names_out())
    assert f"categorical__x{slot}_UNKNOWN" in names

    # Exercise sklearn's exact named-column convention with the frozen
    # eight compass tokens and UNKNOWN; no compass normalization is applied.
    compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "UNKNOWN"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    matrix = encoder.fit_transform(np.asarray(compass, dtype=object).reshape(-1, 1))
    names = list(encoder.get_feature_names_out([f"x{slot}"]))
    assert matrix.shape == (9, 9)
    assert set(names) == {f"x{slot}_{value}" for value in compass}


def test_actual_house_plan_and_protocol_validate_without_fitting() -> None:
    root = Path(__file__).resolve().parents[1]
    plan = strict_json_load(root / PLAN_REL)
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    validate_plan_protocol(plan, protocol)
    assert plan["scope"]["candidate_fields_changed"] == ["listing_house_orientation"]
    assert protocol["analysis"]["bootstrap_resamples"] == 2000


def test_actual_balcony_plan_and_protocol_validate_without_fitting() -> None:
    root = Path(__file__).resolve().parents[1]
    plan = strict_json_load(root / BALCONY_EXPERIMENT.plan_rel)
    protocol = tomllib.loads(
        (root / BALCONY_EXPERIMENT.protocol_rel).read_text(encoding="utf-8")
    )
    validate_plan_protocol(plan, protocol, BALCONY_EXPERIMENT)
    assert plan["scope"]["candidate_fields_changed"] == [
        "listing_balcony_orientation"
    ]
    assert plan["scope"]["unchanged_logical_slots"] == 33
    assert protocol["scope"]["baseline"] == "original corrected T00"


def test_runtime_environment_must_match_prefit_pins_exactly() -> None:
    frozen = {
        "python_version": "3.12.10",
        "numpy_version": "2.5.3",
        "lightgbm_version": "4.7.0",
    }
    _require_runtime_environment(frozen, dict(frozen))
    changed = {**frozen, "numpy_version": "2.5.4"}
    with pytest.raises(
        ValueError, match="phase3a_runtime_environment_changed_after_preflight"
    ):
        _require_runtime_environment(frozen, changed)
