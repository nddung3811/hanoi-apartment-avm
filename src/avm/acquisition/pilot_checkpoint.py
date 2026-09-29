"""Atomic, validated state for bounded acquisition pilots."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class CheckpointValidationError(ValueError):
    """Raised when a pilot checkpoint is malformed or internally inconsistent."""


TERMINAL_PHASES = {"completed", "failed"}
CHECKPOINT_REPLACE_ATTEMPTS = 3
CHECKPOINT_REPLACE_DELAY_SECONDS = 0.05
STALE_TEMP_AGE_SECONDS = 3600


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _unique_strings(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise CheckpointValidationError(f"{name} must be a list of strings")
    if len(value) != len(set(value)):
        raise CheckpointValidationError(f"{name} contains duplicates")
    return value


@dataclass
class PilotCheckpoint:
    """Serializable pilot state, with enough evidence to resume safely."""

    run_id: str
    started_at: str
    last_updated_at: str
    current_phase: str
    current_category_page: int | None = None
    category_pages_attempted: list[int] = field(default_factory=list)
    category_pages_valid: list[int] = field(default_factory=list)
    category_pages_failed: list[int] = field(default_factory=list)
    discovered_listing_ids: list[str] = field(default_factory=list)
    discovered_listing_urls: list[str] = field(default_factory=list)
    detail_attempted_ids: list[str] = field(default_factory=list)
    detail_success_ids: list[str] = field(default_factory=list)
    detail_failed_ids: list[str] = field(default_factory=list)
    parsed_ids: list[str] = field(default_factory=list)
    parser_failed_ids: list[str] = field(default_factory=list)
    snapshot_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    last_error: str | None = None
    schema_version: int = 1
    config: dict[str, Any] = field(default_factory=dict)
    category_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    warmup_diagnostic: dict[str, Any] | None = None
    detail_attempts: list[dict[str, Any]] = field(default_factory=list)
    category_observations: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    page_counts: dict[str, int] = field(default_factory=dict)
    category_failures: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    active_operation: dict[str, Any] | None = None

    @classmethod
    def new(cls, *, config: dict[str, Any]) -> PilotCheckpoint:
        now = _now()
        return cls(
            run_id=uuid.uuid4().hex,
            started_at=now,
            last_updated_at=now,
            current_phase="initialized",
            config=dict(config),
        )

    def touch(self) -> None:
        self.last_updated_at = _now()

    def validate(self) -> None:
        if self.schema_version != 1:
            raise CheckpointValidationError("unsupported checkpoint schema_version")
        if not self.run_id or not isinstance(self.run_id, str):
            raise CheckpointValidationError("run_id must be a non-empty string")
        if not self.started_at or not self.last_updated_at:
            raise CheckpointValidationError("checkpoint timestamps are required")
        if not isinstance(self.current_phase, str) or not self.current_phase:
            raise CheckpointValidationError("current_phase is required")
        if self.current_category_page is not None and self.current_category_page < 1:
            raise CheckpointValidationError("current_category_page must be positive")

        for name in (
            "discovered_listing_ids",
            "discovered_listing_urls",
            "detail_attempted_ids",
            "detail_success_ids",
            "detail_failed_ids",
            "parsed_ids",
            "parser_failed_ids",
            "snapshot_ids",
        ):
            _unique_strings(getattr(self, name), name)

        for name in (
            "category_pages_attempted",
            "category_pages_valid",
            "category_pages_failed",
        ):
            values = getattr(self, name)
            if not isinstance(values, list) or any(
                not isinstance(item, int) or item < 1 for item in values
            ):
                raise CheckpointValidationError(
                    f"{name} must contain positive integers"
                )
            if len(values) != len(set(values)):
                raise CheckpointValidationError(f"{name} contains duplicates")

        attempted_pages = set(self.category_pages_attempted)
        if not set(self.category_pages_valid) <= attempted_pages:
            raise CheckpointValidationError("valid category page was not attempted")
        if not set(self.category_pages_failed) <= attempted_pages:
            raise CheckpointValidationError("failed category page was not attempted")
        if set(self.category_pages_valid) & set(self.category_pages_failed):
            raise CheckpointValidationError("category page cannot be valid and failed")

        attempted = set(self.detail_attempted_ids)
        success = set(self.detail_success_ids)
        failed = set(self.detail_failed_ids)
        parsed = set(self.parsed_ids)
        parser_failed = set(self.parser_failed_ids)
        if not success <= attempted or not failed <= attempted:
            raise CheckpointValidationError("detail result is not a prior attempt")
        if success & failed:
            raise CheckpointValidationError("detail cannot be success and failure")
        if parsed & parser_failed:
            raise CheckpointValidationError(
                "listing cannot be parsed and parser-failed"
            )
        if not parsed <= success or not parser_failed <= attempted:
            raise CheckpointValidationError("parser result has no valid attempt")
        if not set(self.snapshot_ids) <= success:
            raise CheckpointValidationError("snapshot has no successful detail")
        if len(self.discovered_listing_ids) != len(self.discovered_listing_urls):
            raise CheckpointValidationError("discovered IDs and URLs must be paired")
        if len(self.warnings) != len(set(self.warnings)):
            raise CheckpointValidationError("warnings contains duplicates")
        if self.active_operation is not None:
            if not isinstance(self.active_operation, dict):
                raise CheckpointValidationError("active_operation must be an object")
            if self.active_operation.get("kind") not in {"category", "detail"}:
                raise CheckpointValidationError("active_operation.kind is invalid")
            for key in ("started_at", "deadline_at"):
                if not isinstance(self.active_operation.get(key), str):
                    raise CheckpointValidationError(
                        f"active_operation.{key} is required"
                    )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Any) -> PilotCheckpoint:
        if not isinstance(value, dict):
            raise CheckpointValidationError("checkpoint root must be an object")
        try:
            checkpoint = cls(**value)
        except TypeError as error:
            raise CheckpointValidationError(
                f"invalid checkpoint fields: {error}"
            ) from error
        checkpoint.validate()
        return checkpoint


def write_checkpoint(path: Path, checkpoint: PilotCheckpoint) -> None:
    """Atomically replace *path*, preserving the old file if replacement fails."""

    payload = json.dumps(checkpoint.to_dict(), ensure_ascii=False, indent=2).encode(
        "utf-8"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    stale_cutoff = time.time() - STALE_TEMP_AGE_SECONDS
    stale_pattern = f".{path.name}.*.tmp"
    for stale in path.parent.glob(stale_pattern):
        try:
            if stale.stat().st_mtime < stale_cutoff:
                stale.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            # A stale file owned by another process must not block this write.
            pass
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(CHECKPOINT_REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt + 1 == CHECKPOINT_REPLACE_ATTEMPTS:
                    raise
                time.sleep(CHECKPOINT_REPLACE_DELAY_SECONDS)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def load_checkpoint(path: Path) -> PilotCheckpoint:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise CheckpointValidationError(f"checkpoint does not exist: {path}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointValidationError(f"cannot read checkpoint: {error}") from error
    return PilotCheckpoint.from_dict(value)
