"""Rebuild a target-free T00 train cache through the pinned Phase1 adapter."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.data.lineage import load_anchor  # noqa: E402
from avm.diagnostics.phase2d_data import (  # noqa: E402
    TARGET_FIELD_ALIASES,
    load_phase2d_covariates,
)
from avm.modeling.features.contracts import (  # noqa: E402
    adapt_corrected_t00_rows,
    feature_contract,
)

OUTPUT_REL = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_C/"
    "c1_relative_donor_iqr/source_cache_v2/t00_control_train_covariates.jsonl"
)
MANIFEST_REL = OUTPUT_REL.with_name("cache_manifest.json")
EXPECTED_PARTITIONS = {"train": 4072, "validation": 949, "test": 1242}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build(root: Path = ROOT) -> tuple[Path, Path]:
    output = root / OUTPUT_REL
    manifest_path = root / MANIFEST_REL
    if output.exists() or manifest_path.exists():
        raise FileExistsError("t00_cache_v2_already_exists")

    data = load_phase2d_covariates(root)
    anchor = load_anchor(
        root / "configs/anchors/corrected_t00_20261010.toml", repo_root=root
    )
    contract = feature_contract(anchor.payload)
    if len(contract.logical_order) != 34:
        raise ValueError("t00_cache_logical_contract_not_34")
    source_rows: list[dict[str, Any]] = []
    geo_rows: list[dict[str, Any]] = []
    for row in data.corrected_rows:
        clean = dict(row)
        geo = clean.pop("geo", {})
        clean.pop("anchor_id", None)
        clean.pop("row_role", None)
        if any(key in clean for key in TARGET_FIELD_ALIASES):
            raise ValueError("t00_cache_source_contains_target_alias")
        source_rows.append(clean)
        geo_rows.append(
            {
                "observation_id": clean.get("observation_id"),
                "source_listing_id": clean.get("source_listing_id"),
                "geo_values": geo.get("geo_values", {})
                if isinstance(geo, dict)
                else {},
            }
        )

    adapted = adapt_corrected_t00_rows(
        source_rows,
        geo_rows,
        expected_partition_counts=EXPECTED_PARTITIONS,
    )
    if adapted.audit.get("target_fields_read") != []:
        raise ValueError("t00_cache_adapter_read_target")
    rows = [
        dict(row)
        for row in adapted.rows
        if row.get("partition") == "train"
    ]
    rows.sort(key=lambda row: str(row["observation_id"]))
    if len(rows) != 4072 or len({row["observation_id"] for row in rows}) != 4072:
        raise ValueError("t00_cache_train_scope_mismatch")
    for row in rows:
        if row.get("listing_house_orientation") is not None:
            raise ValueError("t00_cache_house_slot_not_from_locked_adapter")
        if any(key in row for key in TARGET_FIELD_ALIASES):
            raise ValueError("t00_cache_adapter_output_contains_target_alias")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    manifest = {
        "schema_version": "avm.r2-t00-control-cache.v1",
        "status": "TARGET_FREE_T00_ADAPTER_CACHE",
        "source_adapter": "avm.modeling.features.contracts.adapt_corrected_t00_rows",
        "source_loader": "avm.diagnostics.phase2d_data.load_phase2d_covariates",
        "source_anchor": "configs/anchors/corrected_t00_20261010.toml",
        "source_anchor_sha256": _sha256(
            root / "configs/anchors/corrected_t00_20261010.toml"
        ),
        "phase2d_verification": data.verification,
        "phase2d_coverage": data.coverage,
        "adapter_audit": adapted.audit,
        "rows": len(rows),
        "train_ids_sha256": hashlib.sha256(
            json.dumps(
                sorted(str(row["observation_id"]) for row in rows),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "logical_input_count": len(contract.logical_order),
        "logical_order": list(contract.logical_order),
        "listing_house_orientation": {
            "adapter_value": "null",
            "reason": "explicit seven-field None policy in frozen T00 adapter",
            "variant_source_overrides_applied": False,
        },
        "target_fields_read": [],
        "heldout_targets_opened": False,
        "query_source_opened": False,
        "output_path": OUTPUT_REL.as_posix(),
        "output_sha256": _sha256(output),
    }
    _write_json(manifest_path, manifest)
    return output, manifest_path


if __name__ == "__main__":
    cache_path, manifest_path = build()
    print(cache_path.relative_to(ROOT).as_posix())
    print(_sha256(cache_path))
    print(manifest_path.relative_to(ROOT).as_posix())
    print(_sha256(manifest_path))
