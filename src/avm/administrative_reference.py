"""Province-neutral parser contract and partitioned reference-artifact format."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class SourceParser(Protocol):
    """A document-specific parser; output must pass the generic graph contract."""

    parser_version: str

    def parse(self, raw_path: Path, source: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class AddressResolutionRequest:
    """Future resolver input; none of these hints is itself a verified unit ID."""

    address_raw: str | None
    listing_date: str | None
    province: str | None
    district: str | None
    ward: str | None
    latitude: float | None
    longitude: float | None
    project_id: str | None
    target_epoch_id: str


@dataclass(frozen=True, slots=True)
class AddressResolutionResult:
    """Future resolver output must retain all candidates and evidence paths."""

    status: str
    source_epoch_id: str | None
    source_unit_candidates: tuple[str, ...]
    target_unit_candidates: tuple[str, ...]
    evidence_paths: tuple[tuple[str, ...], ...]


class AdministrativeResolver(Protocol):
    """Interface only; no listing-address resolution is implemented here."""

    def resolve(
        self, request: AddressResolutionRequest, *, graph: dict[str, Any]
    ) -> AddressResolutionResult: ...


def partition_graph(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Split output by scope/epoch; caller chooses where to write files."""

    result = {}
    for epoch in graph["epochs"]:
        provinces = sorted(
            {
                unit["province_context"]
                for unit in graph["units"]
                if unit["epoch_id"] == epoch["id"]
            }
        )
        for province in provinces:
            scope = f"vn-{province}"
            vintage = epoch["id"].replace("-", "_").replace("@", "_")
            result[f"units/{scope}_{vintage}.json"] = {
                "schema_version": graph["schema_version"],
                "dataset_version": graph["dataset_version"],
                "normalized_input_sha256": graph.get("normalized_input_sha256"),
                "province_context": province,
                "epoch": epoch,
                "units": [
                    unit
                    for unit in graph["units"]
                    if unit["epoch_id"] == epoch["id"]
                    and unit["province_context"] == province
                ],
            }
    unit_by_id = {unit["id"]: unit for unit in graph["units"]}
    pairs = sorted(
        {
            (
                unit_by_id[edge["source_unit_id"]]["province_context"],
                edge["source_epoch_id"],
                edge["target_epoch_id"],
            )
            for edge in graph["relations"]
        }
    )
    for province, source_epoch, target_epoch in pairs:
        scope = f"vn-{province}"
        filename = (
            f"relations/{scope}_{source_epoch.replace('-', '_').replace('@', '_')}"
            f"_to_{target_epoch.replace('-', '_').replace('@', '_')}.json"
        )
        result[filename] = {
            "schema_version": graph["schema_version"],
            "dataset_version": graph["dataset_version"],
            "normalized_input_sha256": graph.get("normalized_input_sha256"),
            "source_province_context": province,
            "source_registry_version": graph["source_registry_version"],
            "source_epoch_id": source_epoch,
            "target_epoch_id": target_epoch,
            "relations": [
                edge
                for edge in graph["relations"]
                if (
                    unit_by_id[edge["source_unit_id"]]["province_context"],
                    edge["source_epoch_id"],
                    edge["target_epoch_id"],
                )
                == (province, source_epoch, target_epoch)
            ],
        }
    return result


def canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
