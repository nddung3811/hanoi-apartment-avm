from __future__ import annotations

import json

import pytest

from avm.diagnostics.round2_paired_oof import analyze_paired_oof


def _rows() -> tuple[list[dict], list[dict]]:
    control = []
    candidate = []
    examples = (
        (100.0, 110.0, 105.0),
        (200.0, 180.0, 190.0),
        (300.0, 330.0, 340.0),
        (400.0, 440.0, 420.0),
    )
    for index, (target, control_prediction, candidate_prediction) in enumerate(
        examples
    ):
        common = {
            "observation_id": f"obs-{index}",
            "property_cluster_id": f"cluster-{index}",
            "fold": index % 2,
            "target_vnd": target,
            "context": "a" if index < 2 else "b",
        }
        control.append({**common, "prediction_vnd": control_prediction})
        candidate.append({**common, "prediction_vnd": candidate_prediction})
    return control, candidate


def test_bias_and_r2_keep_their_native_units() -> None:
    control, candidate = _rows()
    result = analyze_paired_oof(
        control,
        candidate,
        expected_rows=4,
        n_resamples=20,
        seed=42,
    )
    raw = result["overall"]["delta_candidate_minus_control_raw"]
    reported = result["overall"]["delta_candidate_minus_control_reported"]
    units = result["overall"]["reported_units"]
    assert reported["signed_percentage_bias"] == pytest.approx(
        raw["signed_percentage_bias"]
    )
    assert units["signed_percentage_bias"] == "percentage_points"
    assert reported["r2"] == pytest.approx(raw["r2"])
    assert units["r2"] == "r2_units"
    assert reported["mape_fraction"] == pytest.approx(raw["mape_fraction"] * 100)
    assert units["mape_fraction"] == "percentage_points"
    assert result["paired_cluster_bootstrap"]["metrics"]["signed_percentage_bias"][
        "mean_delta_reported"
    ] == pytest.approx(
        result["paired_cluster_bootstrap"]["metrics"]["signed_percentage_bias"][
            "mean_delta_raw"
        ]
    )


def test_context_and_tail_diagnostics_are_descriptive() -> None:
    control, candidate = _rows()
    result = analyze_paired_oof(
        control,
        candidate,
        expected_rows=4,
        n_resamples=5,
        context_fields=("context",),
    )
    assert result["context_groups"]["context"]["a"]["n_observations"] == 2
    assert result["context_groups"]["context"]["a"]["small_support_descriptive"]
    assert "control_ape_bottom_50pct" in result["residual_diagnostics"][
        "control_ape_rank_groups"
    ]
    assert result["fit_count"] == 0


def test_single_row_context_groups_serialize_with_undefined_r2_as_null() -> None:
    control, candidate = _rows()
    for index, (left, right) in enumerate(zip(control, candidate, strict=True)):
        left["context"] = f"single-{index}"
        right["context"] = f"single-{index}"
    result = analyze_paired_oof(
        control,
        candidate,
        expected_rows=4,
        n_resamples=10,
        context_fields=("context",),
    )
    group = result["context_groups"]["context"]["single-0"]
    assert group["delta_candidate_minus_control_raw"]["r2"] is None
    json.dumps(result, allow_nan=False)


def test_pair_validation_rejects_target_or_cluster_mismatch() -> None:
    control, candidate = _rows()
    candidate[0]["target_vnd"] += 1
    with pytest.raises(ValueError, match="paired_oof_scope_mismatch:target_vnd"):
        analyze_paired_oof(control, candidate, expected_rows=4, n_resamples=2)
