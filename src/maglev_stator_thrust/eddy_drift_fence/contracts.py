"""Contracts for eddy-current anomaly attenuation and version fencing."""

from __future__ import annotations

from dataclasses import dataclass


class VersionFenceViolation(RuntimeError):
    """Raised when an incoming sector payload violates the active control epoch."""


@dataclass(frozen=True)
class DriftFenceConfig:
    """Thresholds for eddy-current braking anomaly quarantine and attenuation."""

    z_attenuate_threshold: float = 2.5
    z_quarantine_threshold: float = 4.0
    min_attenuation_weight: float = 0.1
    score_temperature: float = 1.0
    max_eddy_temp_c: float = 135.0
    min_propulsion_thrust_n: float = -500.0
    mad_floor_n: float = 250.0


@dataclass(frozen=True)
class SectorDriftDecision:
    """Per-sector eddy-current braking risk classification and attenuation weight."""

    sector_id: str
    control_version: int
    anomaly_score: float
    normalized_risk: float
    attenuation_weight: float
    action: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "sector_id": self.sector_id,
            "control_version": self.control_version,
            "anomaly_score": self.anomaly_score,
            "normalized_risk": self.normalized_risk,
            "attenuation_weight": self.attenuation_weight,
            "action": self.action,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DriftFenceReport:
    """Aggregated drift gate decisions across all evaluated stator sectors."""

    control_version: int
    decisions: tuple[SectorDriftDecision, ...]
    quarantined_sectors: tuple[str, ...]
    attenuated_sectors: tuple[str, ...]
    normalized_risks: dict[str, float]
    attenuation_map: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "control_version": self.control_version,
            "decisions": [d.to_dict() for d in self.decisions],
            "quarantined_sectors": list(self.quarantined_sectors),
            "attenuated_sectors": list(self.attenuated_sectors),
            "normalized_risks": dict(self.normalized_risks),
            "attenuation_map": dict(self.attenuation_map),
        }
