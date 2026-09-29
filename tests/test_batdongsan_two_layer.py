from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = (
    Path(__file__).parents[1] / "experiments/scraping/build_batdongsan_two_layer.py"
)
SPEC = importlib.util.spec_from_file_location("build_batdongsan_two_layer", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_two_layer_has_one_listing_row_per_url_and_no_form_clean_multi_rows() -> None:
    listing, observations, report = MODULE.build()

    assert len(listing["records"]) == 86
    assert len({record["listing_id"] for record in listing["records"]}) == 86
    assert report["listing_layer_counts"] == {
        "single_unit": 40,
        "multi_unit": 45,
        "uncertain": 1,
    }
    assert report["observation_total"] == 89
    assert report["proxy_count"] == 42
    assert report["price_target_by_eligibility"] == {
        "clean": {
            "usable": 45,
            "questionable": 0,
            "unusable": 0,
            "missing": 2,
            "unknown": 0,
            "evidence_based": 47,
        },
        "proxy": {
            "usable": 0,
            "questionable": 36,
            "unusable": 0,
            "missing": 5,
            "unknown": 0,
            "evidence_based": 41,
        },
        "quarantine": {
            "usable": 0,
            "questionable": 0,
            "unusable": 1,
            "missing": 0,
            "unknown": 0,
            "evidence_based": 1,
        },
    }
    assert report["conflicts"]["semantic_conflict_categories"] == {
        "uncertain_to_truly_single_unit": 16,
        "uncertain_to_multi_unit_extractable": 2,
        "uncertain_to_multi_unit_unextractable": 4,
        "uncertain_label_only_to_still_uncertain": 1,
    }
    assert report["conflicts"]["semantic_conflicts_unknown"] == 0
    assert all(
        not (
            record["observation_type"] in {"listing_form_proxy", "uncertain_form_proxy"}
            and record["row_status"] == "clean"
        )
        for record in observations["observations"]
    )


def test_only_explicit_multi_unit_tuples_are_clean_observations() -> None:
    _, observations, _ = MODULE.build()
    extracted = [
        record
        for record in observations["observations"]
        if record["observation_type"] == "extracted_unit"
    ]

    assert len(extracted) == 7
    assert all(record["row_status"] == "clean" for record in extracted)
    assert all(record["price_vnd"] and record["area_m2"] for record in extracted)
