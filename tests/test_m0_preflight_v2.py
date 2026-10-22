from avm.modeling.m0_target_loader_v2 import read_fit_targets


def test_preflight_loader_maps_fit_labels_and_skips_query_values(tmp_path):
    path = tmp_path / "rows.jsonl"
    lines = [
        '{"asking_price_vnd":12345,"observation_id":"fit-1"}',
        '{"asking_price_vnd":{"nested":"poison"},"observation_id":"query-1"}',
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    targets, stats = read_fit_targets(path, {"fit-1"})

    assert targets == {"fit-1": 12345.0}
    assert stats == {
        "rows_scanned": 2,
        "identity_values_decoded": 2,
        "fit_target_values_decoded": 1,
        "nonfit_target_values_decoded": 0,
    }
