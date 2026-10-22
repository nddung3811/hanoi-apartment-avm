"""Build the pinned, target-free GEO overlay for snapshot protocol v3."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from avm.modeling.geo_features_v3 import build_geo_overlay


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeling-view", required=True, type=Path)
    parser.add_argument("--geo-dataset", required=True, type=Path)
    parser.add_argument("--geo-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    base = _load(args.modeling_view)
    geo = _load(args.geo_dataset)
    base_rows = base.get("records") if isinstance(base, dict) else None
    geo_rows = geo.get("records") if isinstance(geo, dict) else None
    if not isinstance(base_rows, list) or not isinstance(geo_rows, list):
        raise ValueError("Inputs must contain records lists")
    dataset_sha = _sha(args.geo_dataset)
    report_sha = _sha(args.geo_report)
    payload, audit = build_geo_overlay(
        base_rows,
        geo_rows,
        geo_dataset_sha256=dataset_sha,
        geo_report_sha256=report_sha,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": "avm-feature-geo-manifest-v1",
        "status": "built_target_free_pending_model_selection",
        "inputs": {
            "modeling_view": str(args.modeling_view),
            "modeling_view_sha256": _sha(args.modeling_view),
            "geo_dataset": str(args.geo_dataset),
            "geo_dataset_sha256": dataset_sha,
            "geo_report": str(args.geo_report),
            "geo_report_sha256": report_sha,
        },
        "output": {"path": str(args.output), "sha256": _sha(args.output)},
        "audit": audit,
    }
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    print(args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
