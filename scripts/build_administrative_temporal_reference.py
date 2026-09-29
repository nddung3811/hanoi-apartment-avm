"""Build/check a partitioned generic graph from the pinned Hanoi v0.2 fixture.

This does not fetch sources, resolve addresses, or modify listing/GEO data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.administrative_reference import (  # noqa: E402
    canonical_json,
    partition_graph,
)
from avm.administrative_temporal import (  # noqa: E402
    coverage_report,
    validate_graph,
    validate_source_registry,
)
from avm.hanoi_administrative_adapter import (  # noqa: E402
    graph_from_hanoi_v0_2,
    registry_from_hanoi_manifest,
)

REFERENCE = ROOT / "reference/administrative"
LEGACY = REFERENCE / "hanoi_2025_crosswalk_v0_2.json"
MANIFEST = REFERENCE / "hanoi_2025_source_manifest_v0_2.json"
OUTPUT = REFERENCE / "temporal_v1"
SCOPE_NAMES = REFERENCE / "historical_province_scope_names_v1.json"


def hanoi_inputs() -> tuple[dict, dict, list[dict], dict]:
    legacy = json.loads(LEGACY.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    registry = registry_from_hanoi_manifest(manifest)
    graph = graph_from_hanoi_v0_2(legacy, registry)
    expected = [
        {
            "province_context": "01",
            "province_name": "Hà Nội",
            "epoch_id": epoch_id,
            "level": "ward",
            "expected_units": count,
            "relation_expected": epoch_id != "2025-07-01",
            "expectation_source": (
                "hanoi_2025_crosswalk_v0_2.json; "
                "candidate catalog for historical epochs"
            ),
        }
        for epoch_id, count in (
            ("2024-09-01", 579),
            ("2025-01-01", 526),
            ("2025-07-01", 126),
        )
    ]
    scope_names = json.loads(SCOPE_NAMES.read_text(encoding="utf-8"))
    names = scope_names["province_names"]
    if (
        scope_names.get("schema_version") != "vn-admin-scope-name-index-v1"
        or len(names) != 63
        or len(set(names)) != 63
        or names.count("Hà Nội") != 1
    ):
        raise ValueError("historical province name index is not the 63-scope fixture")
    expected.extend(
        {
            "province_context": None,
            "province_name": name,
            "epoch_id": "pre-2025-provincial-rearrangement",
            "level": "ward",
            "expected_units": None,
            "relation_expected": False,
            "expectation_source": scope_names["source_url"],
            "scope_status": "NAME_ONLY_CODE_NOT_PINNED",
        }
        for name in names
        if name != "Hà Nội"
    )
    return graph, registry, expected, scope_names


def artifacts(
    graph: dict,
    registry: dict,
    expected: list[dict],
    scope_names: dict | None = None,
    *,
    hanoi_demo: bool = False,
) -> dict[str, dict]:
    registry_validation = validate_source_registry(registry)
    if not registry_validation.ok:
        raise ValueError(
            "source registry invalid: " + "; ".join(registry_validation.errors)
        )
    graph_validation = validate_graph(graph, registry)
    if not graph_validation.ok:
        raise ValueError("graph invalid: " + "; ".join(graph_validation.errors))
    coverage = coverage_report(graph, expected)
    if hanoi_demo:
        if scope_names is None:
            raise ValueError("Hanoi demo requires historical scope index")
        coverage["historical_province_scope_target"] = len(
            scope_names["province_names"]
        )
        coverage["province_scopes_with_units"] = len(
            {unit["province_context"] for unit in graph["units"]}
        )
        coverage["province_scopes_without_units"] = sum(
            row["coverage_status"] == "NO_DATA" for row in coverage["rows"]
        )
        coverage["scope_catalog_status"] = (
            "NAME_ONLY_FROM_OFFICIAL_NOTICE; historical province codes "
            "and ward counts not pinned for missing scopes"
        )
    outputs = {
        "sources/registry_v1.json": registry,
        **partition_graph(graph),
        "derived/coverage_v1.json": coverage,
    }
    if scope_names is not None:
        outputs["sources/historical_province_scope_names_v1.json"] = scope_names
    outputs["derived/manifest_v1.json"] = {
        "schema_version": "vn-admin-reference-manifest-v1",
        "dataset_version": graph["dataset_version"],
        "source_registry_version": registry["registry_version"],
        "normalized_input_sha256": graph.get("normalized_input_sha256"),
        "artifact_sha256": {
            path: hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
            for path, payload in sorted(outputs.items())
        },
    }
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    parser.add_argument("--graph", type=Path, help="generic graph JSON input")
    parser.add_argument("--source-registry", type=Path)
    parser.add_argument("--expectations", type=Path, help="JSON list of coverage rows")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.graph is not None:
        if args.source_registry is None or args.expectations is None:
            parser.error("--graph requires --source-registry and --expectations")
        graph = json.loads(args.graph.read_text(encoding="utf-8"))
        registry = json.loads(args.source_registry.read_text(encoding="utf-8"))
        expected = json.loads(args.expectations.read_text(encoding="utf-8"))
        outputs = artifacts(graph, registry, expected)
    else:
        if args.source_registry is not None or args.expectations is not None:
            parser.error("--source-registry/--expectations require --graph")
        outputs = artifacts(*hanoi_inputs(), hanoi_demo=True)
    for relative, payload in outputs.items():
        path = args.output / relative
        content = canonical_json(payload)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise ValueError(f"{path}: generated bytes differ")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
    print(
        json.dumps({"check_only": args.check, "artifacts": sorted(outputs)}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
