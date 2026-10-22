"""Versioned contracts for controlled AVM runs and their provenance."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

RUN_SCHEMA_VERSION = "avm.run-record.v1"
RUN_KINDS = frozenset({"reproduction", "experiment"})
RUN_STATUSES = frozenset(
    {
        "planned",
        "running",
        "fresh_reproduced",
        "historical_replay",
        "historical_only",
        "failed",
        "parity_failed",
    }
)
EXPERIMENT_REQUIRED_FIELDS = (
    "experiment_id",
    "hypothesis",
    "control_run_id",
    "single_change",
    "data_version",
    "cohort_version",
    "split_version",
    "feature_version",
    "reference_version",
    "preprocessing_version",
    "model_config",
    "environment",
    "code_revision",
)


@dataclass(frozen=True, slots=True)
class ArtifactPin:
    """A run artifact identified by a repository-relative path and content hash."""

    path: str
    sha256: str
    role: str
    media_type: str = "application/json"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    """Pre-registered metadata for a future one-change experiment."""

    experiment_id: str
    hypothesis: str
    control_run_id: str
    single_change: str
    data_version: str
    cohort_version: str
    split_version: str
    feature_version: str
    reference_version: str
    preprocessing_version: str
    model_config: dict[str, Any]
    environment: dict[str, Any]
    code_revision: str
    protocol_version: str = ""
    planned_metrics: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def validate(self) -> None:
        for name in EXPERIMENT_REQUIRED_FIELDS:
            value = getattr(self, name)
            if value is None or value == "" or value == {}:
                raise ValueError(f"Experiment field is required: {name}")
        if not self.single_change.strip():
            raise ValueError("An experiment must declare exactly one single_change")
        if not self.hypothesis.strip():
            raise ValueError("An experiment must declare a hypothesis")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """Immutable provenance record for a reproduction or a future experiment."""

    run_id: str
    run_kind: str
    status: str
    created_at_utc: str
    anchor_id: str | None = None
    scope: str | None = None
    control_run_id: str | None = None
    experiment_id: str | None = None
    hypothesis: str | None = None
    single_change: str | None = None
    versions: dict[str, str] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    code_revision: dict[str, Any] = field(default_factory=dict)
    command: tuple[str, ...] = ()
    cohort: dict[str, Any] = field(default_factory=dict)
    split_audit: dict[str, Any] = field(default_factory=dict)
    parity: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    fitted_objects: dict[str, Any] = field(default_factory=dict)
    artifacts: tuple[ArtifactPin, ...] = ()
    limitations: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if self.run_kind not in RUN_KINDS:
            raise ValueError(f"Unknown run_kind: {self.run_kind}")
        if self.status not in RUN_STATUSES:
            raise ValueError(f"Unknown run status: {self.status}")
        if not self.created_at_utc.strip():
            raise ValueError("created_at_utc must not be empty")
        if self.run_kind == "experiment":
            if not all(
                (
                    self.experiment_id,
                    self.hypothesis,
                    self.control_run_id,
                    self.single_change,
                )
            ):
                raise ValueError(
                    "Experiment runs require experiment_id, hypothesis, "
                    "control_run_id, and single_change"
                )
        if self.status == "fresh_reproduced":
            if self.parity.get("status") != "PASS":
                raise ValueError("Fresh reproduction requires successful parity")
            if self.parity.get("fresh_fit_performed") is not True:
                raise ValueError("Fresh reproduction requires a recorded fresh fit")
            artifact_roles = {item.role for item in self.artifacts}
            if not {"predictions", "metrics"}.issubset(artifact_roles):
                raise ValueError(
                    "Fresh reproduction requires predictions and metrics artifacts"
                )
        for artifact in self.artifacts:
            validate_artifact_pin(artifact)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        payload = asdict(self)
        payload["schema_version"] = RUN_SCHEMA_VERSION
        return payload


def validate_artifact_pin(pin: ArtifactPin) -> None:
    path_parts = pin.path.replace("\\", "/").split("/")
    if (
        not pin.path
        or pin.path.startswith(("/", "\\"))
        or ":" in pin.path
        or any(part in {"", ".", ".."} for part in path_parts)
    ):
        raise ValueError(f"Artifact path must be repository-relative: {pin.path!r}")
    if len(pin.sha256) != 64 or any(c not in "0123456789abcdef" for c in pin.sha256):
        raise ValueError(f"Artifact SHA-256 is invalid: {pin.path}")
    if not pin.role:
        raise ValueError("Artifact role must not be empty")


def validate_experiment_payload(payload: dict[str, Any]) -> None:
    missing = [name for name in EXPERIMENT_REQUIRED_FIELDS if not payload.get(name)]
    if missing:
        raise ValueError(f"Experiment metadata missing: {', '.join(missing)}")
    if not str(payload["single_change"]).strip():
        raise ValueError("An experiment must declare exactly one single_change")
