from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

MODULE_PATH = (
    Path(__file__).parents[1] / "experiments/scraping/batdongsan_nationwide_planner.py"
)
SPEC = importlib.util.spec_from_file_location(
    "batdongsan_nationwide_planner", MODULE_PATH
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_plan_uses_sale_categories_and_keeps_natural_partition_strategy() -> None:
    plan = MODULE.build_plan(
        '<a href="/ban-can-ho-chung-cu-tp-da-nang">Da Nang</a>'
        '<a href="/ban-nha-rieng-tp-da-nang">not apartment</a>'
    )

    urls = [partition["category_url"] for partition in plan["partitions"]]
    assert plan["scope"] == "current_apartments_for_sale"
    assert plan["distribution_policy"] == (
        "natural_partition_distribution_no_artificial_quota"
    )
    assert "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-da-nang" in urls
    assert all("ban-nha-rieng" not in url for url in urls)
    assert len(urls) == len(set(urls))


def test_hcm_location_urls_keep_their_parent_city() -> None:
    plan = MODULE.build_plan(
        '<a href="/ban-can-ho-chung-cu-quan-7">Quận 7</a>'
    )
    children = [
        item for item in plan["partitions"]
        if item.get("parent_partition_id") == "market_hcm"
    ]

    assert len(children) == 24
    assert len({item["category_url"] for item in children}) == 24
    assert all(item["market"] == "Ho Chi Minh City" for item in children)
    assert {item["category_url"] for item in children} >= {
        "https://batdongsan.com.vn/ban-can-ho-chung-cu-quan-2",
        "https://batdongsan.com.vn/ban-can-ho-chung-cu-quan-7",
        "https://batdongsan.com.vn/ban-can-ho-chung-cu-quan-9",
        "https://batdongsan.com.vn/ban-can-ho-chung-cu-thu-duc",
    }
    assert [
        item for item in children if item["partition_id"] == "market_hcm_quan-7"
    ] == [
        {
            "partition_id": "market_hcm_quan-7",
            "market": "Ho Chi Minh City",
            "category_url": "https://batdongsan.com.vn/ban-can-ho-chung-cu-quan-7",
            "discovery_source": "navigation_html",
            "parent_partition_id": "market_hcm",
        }
    ]


def test_saved_city_only_plan_gains_hcm_children_without_resetting_checkpoint() -> None:
    old_plan = {
        "scope": "current_apartments_for_sale",
        "partitions": [
            {
                "partition_id": "market_hcm",
                "market": "Ho Chi Minh City",
                "category_url": (
                    "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ho-chi-minh"
                ),
            }
        ],
    }
    checkpoint = MODULE.new_checkpoint(old_plan)
    checkpoint["partitions"]["market_hcm"]["status"] = "EXHAUSTED"
    checkpoint["next_page_by_partition"]["market_hcm"] = 32
    checkpoint["global_discovered_listing_ids"] = ["known"]

    added = MODULE.merge_plan_into_checkpoint(
        checkpoint, MODULE._canonicalize_plan(old_plan)
    )

    assert len(added) == 24
    assert checkpoint["partitions"]["market_hcm"]["status"] == "EXHAUSTED"
    assert checkpoint["next_page_by_partition"]["market_hcm"] == 32
    assert checkpoint["global_discovered_listing_ids"] == ["known"]
    assert checkpoint["partitions"]["market_hcm_quan-7"]["status"] == "PENDING"


def test_checkpoint_deduplicates_listing_ids_globally() -> None:
    plan = MODULE.build_plan()
    checkpoint = MODULE.new_checkpoint(plan)
    partition_id = plan["partitions"][0]["partition_id"]
    first = [{"listing_id": "1", "url": "https://batdongsan.com.vn/x-pr1"}]
    second = [
        {"listing_id": "1", "url": "https://batdongsan.com.vn/x-pr1"},
        {"listing_id": "2", "url": "https://batdongsan.com.vn/x-pr2"},
    ]

    assert MODULE.merge_discovery(checkpoint, partition_id, first) == first
    assert MODULE.merge_discovery(checkpoint, partition_id, second) == [second[1]]
    assert checkpoint["global_discovered_listing_ids"] == ["1", "2"]


def test_merge_plan_adds_partition_without_resetting_existing_progress() -> None:
    plan = MODULE.build_plan()
    checkpoint = MODULE.new_checkpoint(plan)
    checkpoint["partitions"]["market_hanoi"]["status"] = "EXHAUSTED"
    checkpoint["next_page_by_partition"]["market_hanoi"] = 137
    checkpoint["global_discovered_listing_ids"] = ["known"]

    extended = {
        **plan,
        "partitions": [
            *plan["partitions"],
            {
                "partition_id": "market_test_province",
                "market": "Test Province",
                "category_url": (
                    "https://batdongsan.com.vn/ban-can-ho-chung-cu-tinh-test"
                ),
                "discovery_source": "test_registry",
            },
        ],
    }

    added = MODULE.merge_plan_into_checkpoint(checkpoint, extended)

    assert added == ["market_test_province"]
    assert checkpoint["partitions"]["market_hanoi"]["status"] == "EXHAUSTED"
    assert checkpoint["next_page_by_partition"]["market_hanoi"] == 137
    assert checkpoint["global_discovered_listing_ids"] == ["known"]
    assert checkpoint["next_page_by_partition"]["market_test_province"] == 1
    assert checkpoint["partitions"]["market_test_province"]["status"] == "PENDING"


def test_atomic_writer_retries_transient_windows_permission_error(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "checkpoint.json"
    calls = 0
    real_replace = MODULE.os.replace

    def flaky_replace(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("simulated sharing violation")
        real_replace(source, destination)

    monkeypatch.setattr(MODULE.os, "replace", flaky_replace)
    MODULE.write_json_atomic(path, {"state": "new"})

    assert calls == 3
    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "new"}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_writer_preserves_old_file_on_permanent_permission_error(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "checkpoint.json"
    MODULE.write_json_atomic(path, {"state": "old"})

    def fail_replace(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise PermissionError("permanent sharing violation")

    monkeypatch.setattr(MODULE.os, "replace", fail_replace)
    try:
        MODULE.write_json_atomic(path, {"state": "new"})
    except PermissionError:
        pass
    else:
        raise AssertionError("expected PermissionError")

    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "old"}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_writer_removes_old_stale_temp(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    stale = tmp_path / ".checkpoint.json.123.stale.tmp"
    stale.write_text("stale", encoding="utf-8")
    os.utime(stale, (0, 0))

    MODULE.write_json_atomic(path, {"state": "new"})

    assert not stale.exists()
