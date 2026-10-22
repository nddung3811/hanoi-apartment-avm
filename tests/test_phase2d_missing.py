from __future__ import annotations

from types import SimpleNamespace

import pytest

from avm.diagnostics.phase2d_missing import (
    _is_missing,
    analyze_phase2d_fields,
    classify_row_missing_reason,
    write_phase2d_field_artifacts,
)


def _data(rows):
    inventory = [
        {
            "field": "listing_floor",
            "observed_values_in_corrected_artifact_stages": ["f1_values"],
            "stage_status": {"TASK25_input": "CONSTANT_UNKNOWN"},
            "source_or_missing_reason": (
                "1,119 low-confidence qualitative floor bands policy_filtered by F1."
            ),
            "consumption_status": "NOT_CONSUMED",
            "logical_model_field": True,
            "stage_evidence": {
                "structured_source": {
                    "n_nonmissing": 3,
                    "field_path": "records[].listing_floor",
                },
                "parsed_F1_candidate": {"n_nonmissing": 3},
                "approved_F1": {"n_nonmissing": 2},
            },
        },
        {
            "field": "city",
            "observed_values_in_corrected_artifact_stages": [
                "corrected_TASK24_top_level"
            ],
            "stage_status": {},
            "source_or_missing_reason": "UNKNOWN_UNRESOLVED",
            "consumption_status": "CONSUMED",
            "logical_model_field": True,
            "stage_evidence": None,
        },
    ]
    return SimpleNamespace(
        corrected_rows=tuple(rows), u0_rows=(), field_inventory=tuple(inventory)
    )


def _labels(rows, values):
    return SimpleNamespace(
        target_field="asking_price_vnd",
        labels={
            str(row["observation_id"]): value
            for row, value in zip(rows, values, strict=True)
        },
    )


def test_missingness_is_partitioned_and_targets_are_train_only():
    rows = [
        {
            "observation_id": "t1",
            "property_cluster_id": "c1",
            "partition": "train",
            "city": "A",
            "listing_floor": "1-5",
        },
        {
            "observation_id": "t2",
            "property_cluster_id": "c2",
            "partition": "train",
            "city": "A",
            "listing_floor": None,
        },
        {
            "observation_id": "v1",
            "property_cluster_id": "c3",
            "partition": "validation",
            "city": "B",
            "listing_floor": "6-10",
        },
        {
            "observation_id": "x1",
            "property_cluster_id": "c4",
            "partition": "test",
            "city": "C",
            "listing_floor": None,
        },
    ]
    result = analyze_phase2d_fields(_data(rows), _labels(rows[:2], [100.0, 200.0]))

    assert result["scope"]["model_fit_count"] == 0
    assert (
        result["missingness"]["listing_floor"]["by_partition"]["train"]["missing_n"]
        == 1
    )
    assert (
        result["missingness"]["listing_floor"]["target_summary_train_only"]["missing"][
            "median"
        ]
        == 200.0
    )
    assert (
        result["missingness"]["listing_floor"]["target_summary_train_only"]["known"][
            "median"
        ]
        == 100.0
    )
    assert (
        result["missingness"]["listing_floor"]["target_summary_scope"] == "train_only"
    )
    assert result["categorical_support"]["listing_floor"]["partitions"]["validation"][
        "categories"
    ][0]["novel_vs_train"]
    assert "target_vnd" not in str(result)


def test_nulls_do_not_receive_guessed_per_row_missing_reasons():
    rows = [
        {
            "observation_id": "t",
            "property_cluster_id": "c",
            "partition": "train",
            "city": None,
        },
    ]
    result = analyze_phase2d_fields(_data(rows))
    city = result["missingness"]["city"]
    assert city["row_missing_reason"] == "UNKNOWN_UNRESOLVED"
    assert city["reason_note"].startswith(
        "Per-row missing reason is UNKNOWN_UNRESOLVED"
    )
    assert city["consumption_status"] == "CONSUMED"
    assert "NOT_CONSUMED" not in city["stage_reason_classes_supported"]


def test_rejects_label_mapping_that_contains_validation_or_test_ids():
    rows = [
        {
            "observation_id": "t",
            "property_cluster_id": "c1",
            "partition": "train",
            "city": "A",
        },
        {
            "observation_id": "v",
            "property_cluster_id": "c2",
            "partition": "validation",
            "city": "B",
        },
    ]
    labels = SimpleNamespace(
        target_field="asking_price_vnd", labels={"t": 1.0, "v": 2.0}
    )
    with pytest.raises(ValueError, match="exactly the corrected train IDs"):
        analyze_phase2d_fields(_data(rows), labels)


def test_target_in_covariate_rows_is_rejected():
    rows = [
        {
            "observation_id": "t",
            "property_cluster_id": "c",
            "partition": "train",
            "city": "A",
            "asking_price_vnd": 10,
        },
    ]
    with pytest.raises(ValueError, match="must not contain target fields"):
        analyze_phase2d_fields(_data(rows))


def test_missing_sentinel_and_artifact_hashes(tmp_path):
    assert _is_missing(None)
    assert not _is_missing(" UNKNOWN ")
    assert not _is_missing(" UNKNOWN_UNRESOLVED ")
    assert not _is_missing("unknown floor band")
    rows = [
        {
            "observation_id": "t",
            "property_cluster_id": "c",
            "partition": "train",
            "city": "A",
        }
    ]
    result = analyze_phase2d_fields(_data(rows))
    hashes = write_phase2d_field_artifacts(result, tmp_path)
    assert "inventory/field_inventory.json" in hashes
    assert "missingness/full_missingness.json" in hashes
    assert "decisions/decision_matrix.json" in hashes
    assert "manifest.json" in hashes
    assert "inventory/target_role_field.json" in hashes
    assert (tmp_path / "manifest.json").exists()


def test_seven_field_support_is_descriptive_and_target_fields_stay_separate():
    rows = [
        {
            "observation_id": f"t{i}",
            "property_cluster_id": f"c{i // 2}",
            "partition": "train",
            "city": "A",
            "project_id": f"p{i % 2}",
            "area_basis": "net" if i < 3 else None,
        }
        for i in range(4)
    ]
    labels = _labels(rows, [100.0, 200.0, 300.0, 400.0])
    result = analyze_phase2d_fields(_data(rows), labels)
    area_basis = result["seven_field_audit"]["area_basis"]
    assert area_basis["train_known_support"]["known_rows"] == 3
    assert area_basis["train_known_support"]["property_clusters"] == 2
    assert "exploratory" in area_basis["known_subset_sufficiency"]
    roles = {item["field"]: item for item in result["target_role_inventory"]["fields"]}
    assert roles["asking_price_vnd"]["train_available_n"] == 4
    assert roles["asking_price_vnd"]["validation_status"] == "WITHHELD_NOT_DECODED"
    assert roles["log_asking_price_vnd"]["train_available_n"] == 4
    assert (
        roles["log_asking_price_vnd"]["diagnostic_summary_status"]
        == "COMPUTED_TRAIN_ONLY"
    )
    assert not roles["log_asking_price_vnd"]["row_column_materialized"]


def test_seven_field_stage_aliases_and_unknown_are_preserved_separately():
    rows = [
        {
            "observation_id": "t1",
            "property_cluster_id": "c1",
            "partition": "train",
            "f1_values": {"listing_floor_claim": "8-10"},
        },
        {
            "observation_id": "t2",
            "property_cluster_id": "c2",
            "partition": "train",
            "f1_values": {"listing_floor_claim": "UNKNOWN"},
        },
    ]
    result = analyze_phase2d_fields(_data(rows))
    floor = result["missingness"]["listing_floor"]
    assert floor["by_partition"]["train"]["missing_n"] == 0
    assert floor["by_partition"]["train"]["semantic_unknown_n"] == 1
    assert (
        result["seven_field_audit"]["listing_floor"][
            "observed_corrected_artifact_stages"
        ]["f1_values"]["n_nonmissing"]
        == 2
    )


def test_u0_historical_covariate_counts_are_separate_from_corrected_partitions():
    data = _data(
        [
            {
                "observation_id": "t1",
                "property_cluster_id": "c1",
                "partition": "train",
                "city": "A",
            }
        ]
    )
    data.u0_rows = (
        {"observation_id": "u1", "partition": "train", "city": "A"},
        {"observation_id": "u2", "partition": "validation", "city": None},
    )
    result = analyze_phase2d_fields(data)
    city = result["missingness"]["city"]
    assert city["u0_historical_covariate_coverage_by_partition"]["train"]["n"] == 1
    assert (
        city["u0_historical_covariate_coverage_by_partition"]["validation"]["missing_n"]
        == 1
    )
    assert result["co_missing_patterns"]["train"]["row_denominator"] == 1
    id_item = next(
        item for item in result["inventory"] if item["field"] == "observation_id"
    )
    assert id_item["field_role"] == "identifier_or_partition_metadata"
    assert id_item["field_role_exclusion_reason"]


@pytest.mark.parametrize(
    ("evidence", "expected", "level"),
    [
        ({"semantic_unknown": True}, "SEMANTICALLY_UNKNOWN", "id_linked_value"),
        (
            {"adapter_lost": True, "upstream_nonmissing": True},
            "LOST_IN_ADAPTER",
            "id_linked_stage_transition",
        ),
        ({"policy_filtered": True}, "POLICY_FILTERED", "id_linked_policy_trace"),
        ({"parser_failed": True}, "PARSER_FAILED", "id_linked_parser_trace"),
        ({"structured_field_absent": True}, "STRUCTURALLY_ABSENT", "stage_schema"),
        (
            {"source_key_present": True, "source_value_missing": True},
            "SOURCE_MISSING",
            "id_linked_source",
        ),
        ({}, "UNKNOWN_UNRESOLVED", "unresolved"),
    ],
)
def test_row_reason_classifier_requires_supported_stage_evidence(
    evidence, expected, level
):
    assert classify_row_missing_reason(evidence) == {
        "reason": expected,
        "evidence_level": level,
    }
