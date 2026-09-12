"""Immutable, content-addressed storage for raw response bodies."""

from __future__ import annotations

import gzip
import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_SOURCE_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True, slots=True)
class StoredPayload:
    """Result of writing or reusing one content-addressed payload."""

    sha256: str
    path: Path
    created: bool

    @property
    def storage_path(self) -> str:
        """Portable path string suitable for snapshot metadata."""

        return self.path.as_posix()


class RawPayloadStore:
    """Store gzip-compressed bodies without ever overwriting an existing path."""

    def __init__(self, root: Path | str = Path("data/raw")) -> None:
        self.root = Path(root)

    def store(
        self,
        body: bytes,
        *,
        source: str,
        fetched_at_utc: datetime,
    ) -> StoredPayload:
        """Write a body once and return its content-addressed storage details."""

        _validate_source(source)
        fetched_at_utc = _as_utc(fetched_at_utc)
        digest = hashlib.sha256(body).hexdigest()
        target = (
            self.root
            / source
            / f"{fetched_at_utc:%Y}"
            / f"{fetched_at_utc:%m}"
            / f"{fetched_at_utc:%d}"
            / f"{digest}.html.gz"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        compressed = gzip.compress(body, mtime=0)

        existing_target = self._find_existing_payload(digest)
        if existing_target is not None:
            existing = self.read(existing_target)
            if hashlib.sha256(existing).hexdigest() != digest:
                raise ValueError(f"Payload integrity mismatch: {existing_target}")
            return StoredPayload(digest, existing_target, created=False)

        try:
            with target.open("xb") as file:
                file.write(compressed)
        except FileExistsError:
            existing = self.read(target)
            if hashlib.sha256(existing).hexdigest() != digest:
                raise ValueError(f"Payload integrity mismatch: {target}") from None
            return StoredPayload(digest, target, created=False)

        return StoredPayload(digest, target, created=True)

    def _find_existing_payload(self, digest: str) -> Path | None:
        for candidate in self.root.rglob(f"{digest}.html.gz"):
            return candidate
        return None

    def read(self, storage_path: Path | str) -> bytes:
        """Read and decompress one stored raw response body."""

        target = self._resolve_storage_path(storage_path)
        with gzip.open(target, "rb") as file:
            body = file.read()
        digest = hashlib.sha256(body).hexdigest()
        if target.name.removesuffix(".html.gz") != digest:
            raise ValueError(f"Payload integrity mismatch: {target}")
        return body

    def _resolve_storage_path(self, storage_path: Path | str) -> Path:
        candidate = Path(storage_path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        candidate = candidate.resolve()
        root = self.root.resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "Storage path must remain under the raw storage root"
            ) from error
        return candidate


def _validate_source(source: str) -> None:
    if not _SOURCE_SEGMENT.fullmatch(source):
        raise ValueError("source must be one safe path segment")


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(UTC)
