"""Record the completed human map review for the Geo V4 audit sample."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data" / "quality" / "geo_manual_review_18.json"
TEMPLATE = ROOT / "data" / "quality" / "geo_manual_review_template.json"

RESULTS = {
    "geo-v4-review-01-46089321": (
        "PASS",
        "1 km buffer is centered correctly; the two intersecting green "
        "polygons and four zero-intersection nearby polygons are spatially "
        "plausible.",
    ),
    "geo-v4-review-02-44851294": (
        "PASS",
        "1 km buffer is centered correctly; the single sampled green "
        "contribution and nearby zero-intersection polygons are spatially "
        "plausible.",
    ),
    "geo-v4-review-03-46262209": (
        "PASS",
        "1 km buffer is centered correctly; water contributors lie on or near "
        "the buffer and the small union share is plausible.",
    ),
    "geo-v4-review-04-46298760": (
        "PASS",
        "1 km buffer is centered correctly; water contributors and the small "
        "reported union share are spatially plausible.",
    ),
    "geo-v4-review-05-46273875": (
        "PASS",
        "3 km buffer is centered correctly; the two industrial polygons near "
        "the eastern buffer edge plausibly produce the small share.",
    ),
    "geo-v4-review-06-46275596": (
        "PASS",
        "3 km buffer is centered correctly; the two industrial contributors "
        "near the eastern side are spatially plausible.",
    ),
    "geo-v4-review-07-46002303": (
        "PASS",
        "3 km buffer and commercial contributor polygons are spatially "
        "coherent; the small union share is plausible.",
    ),
    "geo-v4-review-08-46248427": (
        "PASS",
        "3 km buffer and commercial contributor polygons are spatially "
        "coherent; the small union share is plausible.",
    ),
    "geo-v4-review-09-37484807": (
        "PASS",
        "Selected nearest geometry is Ho Thanh Cong; its boundary is visibly "
        "nearest and the 118 m distance is plausible.",
    ),
    "geo-v4-review-10-41924361": (
        "PASS",
        "Selected nearest geometry is Dong Da/Hoang Cau Lake; ordering and "
        "211 m boundary distance are plausible.",
    ),
    "geo-v4-review-11-41924361": (
        "PASS",
        "Selected Ngo Si Lien water works polygon is the nearest industrial "
        "candidate; ordering and 2.05 km distance are plausible.",
    ),
    "geo-v4-review-12-42527084": (
        "PASS",
        "Selected Rang Dong factory polygon is the nearest industrial "
        "candidate; ordering and 2.18 km distance are plausible.",
    ),
    "geo-v4-review-13-37484807": (
        "PASS",
        "Indira Gandhi Park boundary is visibly nearest; 65.9 m boundary "
        "distance is plausible (candidate label location is not the distance "
        "anchor).",
    ),
    "geo-v4-review-14-42527084": (
        "PASS",
        "Selected grass/park relation is visibly the nearest park geometry; "
        "247 m distance is plausible.",
    ),
    "geo-v4-review-15-37484807": (
        "PASS",
        "All five counted park geometries are represented and fall within the "
        "1 km threshold by boundary distance.",
    ),
    "geo-v4-review-16-41924361": (
        "PASS",
        "All eight exported park contributors have boundary distances within "
        "1 km; the count and geometries are spatially coherent.",
    ),
    "geo-v4-review-17-42527084": (
        "PASS",
        "Selected way/1021075000 is visibly the nearest canal geometry; "
        "ordering and the 391 m distance are plausible.",
    ),
    "geo-v4-review-18-37484807": (
        "PASS",
        "Selected way/332762598 (To Lich River) is visibly the nearest river "
        "geometry; ordering and the 906 m distance are plausible.",
    ),
}


def main() -> None:
    package = json.loads(PACKAGE.read_text(encoding="utf-8"))
    completed = []
    counts = {"PASS": 0, "QUESTIONABLE": 0, "FAIL": 0}
    for case in package["cases"]:
        status, reason = RESULTS[case["case_id"]]
        case["review"] = {"map_review": status, "reason": reason}
        counts[status] += 1
        completed.append(
            {
                "case_id": case["case_id"],
                "feature": case["feature"],
                "expected": None,
                "computed": case.get("predicted_value"),
                "map_review": status,
                "reason": reason,
            }
        )
    package["status_counts"] = counts
    package["geo_readiness"] = "READY WITH DOCUMENTED LIMITATIONS"
    package["documented_limitations"] = [
        "Land-share intersections are sampling-based and quantized by the "
        "configured grid resolution.",
        "Nearest and count semantics inherit the completeness and tagging "
        "quality of the frozen OSM source layers.",
    ]
    PACKAGE.write_text(
        json.dumps(package, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    template["cases"] = completed
    template["status_counts"] = counts
    template["geo_readiness"] = package["geo_readiness"]
    template["documented_limitations"] = package["documented_limitations"]
    TEMPLATE.write_text(
        json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
