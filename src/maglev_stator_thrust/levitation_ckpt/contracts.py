"""Contracts and exceptions for the SQLite WAL levitation checkpoint ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass


class OptimisticLockConflict(RuntimeError):
    """Raised when a commit's expected control version does not match the active tip."""


class IdempotencyDigestMismatch(ValueError):
    """Raised when an existing batch_key is replayed with a divergent payload digest."""


@dataclass(frozen=True)
class CheckpointRecord:
    """Committed or rolled-back control checkpoint stored in levitation_versions."""

    version: int
    batch_key: str
    parent_version: int
    weights: tuple[float, float, float, float]
    bias: float
    total_thrust_n: float
    active_count: int
    status: str
    digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class SegmentBatchRecord:
    """Per-sector telemetry commit record stored in segment_batches."""

    batch_key: str
    version: int
    sector_id: str
    reading_count: int
    exact_thrust_ratio: str
    retracted: bool
    payload_json: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data.pop("payload_json", None)
        return data


@dataclass(frozen=True)
class EddyHoldRecord:
    """Audit record for quarantined or attenuated eddy-current sectors."""

    hold_id: int
    version: int
    sector_id: str
    action: str
    anomaly_score: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CommitResult:
    """Outcome of a transactional checkpoint commit or idempotent replay."""

    accepted: bool
    idempotent_replay: bool
    version: int
    batch_key: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of rolling back the checkpoint tip to a prior committed version."""

    rolled_back_from: int
    restored_version: int
    invalidated_versions: tuple[int, ...]
    restored_weights: tuple[float, float, float, float]
    restored_bias: float
    restored_active_count: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["invalidated_versions"] = list(self.invalidated_versions)
        data["restored_weights"] = list(self.restored_weights)
        return data
