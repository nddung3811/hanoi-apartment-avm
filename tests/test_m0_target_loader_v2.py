import pytest

from avm.modeling import m0_target_loader_v2 as loader


def test_loader_accepts_target_before_or_after_top_level_identity():
    before = '{"asking_price_vnd":12345,"observation_id":"fit-1"}'
    after = '{"observation_id":"fit-1","asking_price_vnd":12345}'
    assert loader.fit_target_from_json_line(before, {"fit-1"}) == (
        "fit-1",
        12345.0,
    )
    assert loader.fit_target_from_json_line(after, {"fit-1"}) == (
        "fit-1",
        12345.0,
    )


def test_nonfit_target_never_calls_numeric_target_decoder(monkeypatch):
    def forbidden(*args):
        raise AssertionError("nonfit_target_decoder_called")

    monkeypatch.setattr(loader, "_decode_target_value", forbidden)
    line = (
        '{"asking_price_vnd":{"nested":["poison price text",999]},'
        '"metadata":{"asking_price_vnd":3},"observation_id":"query-1"}'
    )
    stats = {}
    assert loader.fit_target_from_json_line(line, {"fit-1"}, stats=stats) is None
    assert stats["nonfit_target_values_decoded"] == 0
    assert stats.get("fit_target_values_decoded", 0) == 0


@pytest.mark.parametrize(
    "line",
    [
        '{"observation_id":"fit-1","observation_id":"fit-2","asking_price_vnd":1}',
        '{"asking_price_vnd":1,"observation_id":"fit-1","asking_price_vnd":2}',
    ],
)
def test_loader_rejects_duplicate_identity_or_target(line):
    with pytest.raises(ValueError, match="duplicate_top_level_key"):
        loader.fit_target_from_json_line(line, {"fit-1"})


def test_loader_skips_nested_escaped_values_and_preserves_exact_fit_whitelist():
    query = (
        '{"metadata":{"quote":"\\"asking_price_vnd\\":3",'
        '"items":[{"asking_price_vnd":7}]},'
        '"asking_price_vnd":"not numeric and never decoded",'
        '"observation_id":"query-2"}'
    )
    fit = (
        '{"metadata":{"quote":"\\"observation_id\\":\\"fake\\""},'
        '"asking_price_vnd":98765,"observation_id":"fit-2"}'
    )
    assert loader.fit_target_from_json_line(query, {"fit-2"}) is None
    assert loader.fit_target_from_json_line(fit, {"fit-2"}) == (
        "fit-2",
        98765.0,
    )


@pytest.mark.parametrize(
    "line",
    [
        '{"observation_id":"fit-1","asking_price_vnd":1,}',
        '{"observation_id":"fit-1","asking_price_vnd":1} trailing',
        '{"observation_id":"fit-1","metadata":{"bad":,},"asking_price_vnd":1}',
    ],
)
def test_loader_rejects_malformed_or_trailing_json(line):
    with pytest.raises(ValueError):
        loader.fit_target_from_json_line(line, {"fit-1"})
