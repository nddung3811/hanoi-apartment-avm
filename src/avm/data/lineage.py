"""Resolve and verify content-pinned research anchors."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AnchorSpec:
    """A parsed anchor whose paths are always interpreted from the repository root."""

    path: Path
    repo_root: Path
    payload: dict[str, Any]

    @property
    def anchor_id(self) -> str:
        return str(self.payload["anchor"]["id"])

    def section(self, name: str) -> dict[str, Any]:
        value = self.payload.get(name)
        if not isinstance(value, dict):
            raise ValueError(f"Anchor section is missing or invalid: {name}")
        return value

    def path_for(self, section: str, key: str) -> Path:
        value = self.section(section).get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Anchor path is missing: [{section}].{key}")
        candidate = (self.repo_root / value).resolve()
        try:
            candidate.relative_to(self.repo_root)
        except ValueError as exc:
            raise ValueError(f"Anchor path escapes repository root: {value}") from exc
        return candidate


@dataclass(frozen=True)
class AnchorVerification:
    anchor_id: str
    checked: tuple[dict[str, str], ...]
    unpinned_optional_paths: tuple[dict[str, str], ...]
    verification_status: str
    claim_status: str


_REQUIRED_SECTIONS = {
    "anchor",
    "dataset",
    "splits",
    "features",
    "reference",
    "preprocessing",
    "model",
    "environment",
    "code",
    "artifacts",
    "fitted_objects",
    "verification",
}
_OPTIONAL_UNPINNED_PATHS = {
    ("artifacts", "verification_manifest_path"),
    ("code", "snapshot_manifest_path"),
}
_REQUIRED_PATHS_BY_KIND = {
    "historical_baseline": {
        ("dataset", "path"),
        ("dataset", "strict_geo_path"),
        ("splits", "partition_path"),
        ("splits", "fold_path"),
        ("features", "contract_path"),
        ("reference", "path"),
        ("preprocessing", "path"),
        ("preprocessing", "config_path"),
        ("environment", "requirements_lock_path"),
        ("code", "manifest_path"),
        ("artifacts", "expected_predictions_path"),
        ("artifacts", "predictions_path"),
        ("artifacts", "metrics_path"),
        ("artifacts", "verification_manifest_path"),
    },
    "corrected_fixed_baseline": {
        ("dataset", "path"),
        ("dataset", "manifest_path"),
        ("dataset", "strict_geo_path"),
        ("splits", "partition_source_path"),
        ("splits", "fold_path"),
        ("features", "lock_path"),
        ("features", "matrix_contract_path"),
        ("reference", "path"),
        ("preprocessing", "path"),
        ("code", "task25_module_path"),
        ("code", "task21_adapter_path"),
        ("code", "snapshot_manifest_path"),
        ("artifacts", "predictions_path"),
        ("artifacts", "metrics_path"),
        ("artifacts", "matrix_contract_path"),
        ("artifacts", "validation_replay_path"),
    },
}


def _validate_anchor_path_contract(payload: dict[str, Any]) -> None:
    anchor = payload.get("anchor")
    kind = anchor.get("kind") if isinstance(anchor, dict) else None
    required = _REQUIRED_PATHS_BY_KIND.get(kind)
    if required is None:
        raise ValueError(f"Unsupported anchor kind: {kind!r}")
    all_hashes = {
        key: value
        for section in payload.values()
        if isinstance(section, dict)
        for key, value in section.items()
        if key.endswith("_sha256") and isinstance(value, str) and value.strip()
    }
    for section_name, path_key in sorted(required):
        section = payload.get(section_name)
        value = section.get(path_key) if isinstance(section, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Mandatory anchor path missing: [{section_name}].{path_key}"
            )
        hash_key = (
            "sha256"
            if path_key == "path"
            else path_key.removesuffix("_path") + "_sha256"
        )
        has_hash = (
            isinstance(section, dict)
            and isinstance(section.get(hash_key), str)
            and bool(section[hash_key].strip())
        ) or hash_key in all_hashes
        if not has_hash and (section_name, path_key) not in _OPTIONAL_UNPINNED_PATHS:
            raise ValueError(
                f"Mandatory SHA-256 pin missing: [{section_name}].{path_key}"
            )


def load_anchor(path: Path, *, repo_root: Path) -> AnchorSpec:
    """Load TOML metadata only; this function never opens data or label artifacts."""

    root = repo_root.resolve()
    anchor_path = path.resolve() if path.is_absolute() else (root / path).resolve()
    try:
        anchor_path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Anchor TOML must be inside the repository") from exc
    payload = tomllib.loads(anchor_path.read_text(encoding="utf-8"))
    missing = sorted(_REQUIRED_SECTIONS - payload.keys())
    if missing:
        raise ValueError(f"Anchor sections missing: {', '.join(missing)}")
    if payload["anchor"].get("schema_version") != "avm-anchor.v1":
        raise ValueError("Unsupported anchor schema_version")
    if not payload["anchor"].get("id"):
        raise ValueError("Anchor id is required")
    _validate_anchor_path_contract(payload)
    return AnchorSpec(anchor_path, root, payload)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_anchor(
    anchor: AnchorSpec,
    *,
    required_scope: str = "metadata",
) -> AnchorVerification:
    """Verify metadata pins only; never load data, labels, transforms, or models.

    Only ``metadata`` is implemented here. Validation and fit reproduction must
    be run separately and represented by their own evidence artifacts.
    """

    if required_scope != "metadata":
        raise ValueError("verify_anchor supports metadata scope only")
    _validate_anchor_path_contract(anchor.payload)
    checked: list[dict[str, str]] = []
    optional: list[dict[str, str]] = []
    hashes = {
        key: value
        for section in anchor.payload.values()
        if isinstance(section, dict)
        for key, value in section.items()
        if key.endswith("_sha256") and isinstance(value, str)
    }
    for section_name, section in anchor.payload.items():
        if not isinstance(section, dict):
            continue
        for path_key, path_value in section.items():
            if path_key != "path" and not path_key.endswith("_path"):
                continue
            if not isinstance(path_value, str):
                continue
            hash_key = (
                "sha256"
                if path_key == "path"
                else path_key.removesuffix("_path") + "_sha256"
            )
            expected = section.get(hash_key, hashes.get(hash_key))
            file_path = anchor.path_for(section_name, path_key)
            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Anchor artifact missing: [{section_name}].{path_key}"
                )
            if expected is None:
                if (section_name, path_key) in _OPTIONAL_UNPINNED_PATHS:
                    optional.append(
                        {"section": section_name, "key": path_key, "path": path_value}
                    )
                    continue
                raise ValueError(
                    f"Anchor path has no declared SHA-256: [{section_name}].{path_key}"
                )
            actual = _sha256(file_path)
            if actual != expected:
                message = (
                    f"Anchor hash mismatch [{section_name}].{path_key}: "
                    f"{actual} != {expected}"
                )
                raise ValueError(message)
            checked.append({"section": section_name, "key": path_key, "sha256": actual})
    verification_status = str(anchor.section("verification").get("status", "unknown"))
    claim_status = str(anchor.section("anchor").get("claim_status", "unknown"))
    return AnchorVerification(
        anchor.anchor_id,
        tuple(checked),
        tuple(optional),
        verification_status,
        claim_status,
    )
