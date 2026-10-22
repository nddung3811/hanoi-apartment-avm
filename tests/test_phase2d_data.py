from __future__ import annotations

import json

from avm.diagnostics.phase2d_data import TARGET_FIELD, _iter_records


def _write_records(path, rows):
    path.write_text(json.dumps({"records": rows}), encoding="utf-8")


def test_covariate_loader_skips_every_target_value(tmp_path) -> None:
    path = tmp_path / "observations.json"
    _write_records(
        path,
        [
            {"observation_id": "tr", "partition": "train", TARGET_FIELD: 100},
            {"observation_id": "va", "partition": "validation", TARGET_FIELD: 200},
            {"observation_id": "te", "partition": "test", TARGET_FIELD: 300},
        ],
    )

    rows = list(_iter_records(path))

    assert all(TARGET_FIELD not in row for row in rows)
    assert _iter_records.last_counters["target_decoded_train"] == 0
    assert _iter_records.last_counters["target_skipped"] == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }


def test_train_label_gate_decodes_only_exact_train_ids(tmp_path) -> None:
    path = tmp_path / "observations.json"
    _write_records(
        path,
        [
            {"observation_id": "tr", "partition": "train", TARGET_FIELD: 100},
            {"observation_id": "va", "partition": "validation", TARGET_FIELD: 200},
            {"observation_id": "te", "partition": "test", TARGET_FIELD: 300},
        ],
    )

    rows = list(
        _iter_records(
            path,
            decode_targets_for_train=True,
            allowed_train_ids={"tr"},
            partition_map={"tr": "train", "va": "validation", "te": "test"},
        )
    )

    labels = {
        row["observation_id"]: row[TARGET_FIELD] for row in rows if TARGET_FIELD in row
    }
    assert labels == {"tr": 100}
    assert _iter_records.last_counters["target_decoded_train"] == 1
    assert _iter_records.last_counters["target_skipped"] == {"validation": 1, "test": 1}


def test_train_label_gate_defers_decode_until_partition_and_id_are_known(
    tmp_path,
) -> None:
    path = tmp_path / "observations.json"
    _write_records(
        path,
        [
            {TARGET_FIELD: 100, "observation_id": "tr", "partition": "train"},
            {TARGET_FIELD: 200, "observation_id": "va", "partition": "validation"},
        ],
    )

    rows = list(
        _iter_records(
            path,
            decode_targets_for_train=True,
            allowed_train_ids={"tr"},
            partition_map={"tr": "train", "va": "validation"},
        )
    )

    assert [row.get(TARGET_FIELD) for row in rows] == [100, None]
    assert _iter_records.last_counters["target_decoded_train"] == 1
    assert _iter_records.last_counters["target_skipped"] == {"validation": 1}


def test_train_label_gate_refuses_nontrain_id_even_if_listed(tmp_path) -> None:
    path = tmp_path / "observations.json"
    _write_records(
        path, [{"observation_id": "te", "partition": "test", TARGET_FIELD: 300}]
    )

    rows = list(
        _iter_records(
            path,
            decode_targets_for_train=True,
            allowed_train_ids={"te"},
            partition_map={"te": "test"},
        )
    )

    assert TARGET_FIELD not in rows[0]
    assert _iter_records.last_counters["target_decoded_train"] == 0
