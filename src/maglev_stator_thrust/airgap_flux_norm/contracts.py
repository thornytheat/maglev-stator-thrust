"""Contracts for shifted centered moments and flux-ripple confidence weights."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NormConfig:
    """Numerical safeguards for channel standardization and confidence weights."""

    min_std_floor: float = 1e-9
    ripple_temperature: float = 1.0
    max_z_clip: float = 12.0
    nominal_airgap_mm: float = 10.0


@dataclass(frozen=True)
class ChannelMoments:
    """Shift-anchored centered moment summary for a single telemetry channel."""

    channel: str
    count: int
    anchor_shift: float
    mean: float
    variance: float
    std: float
    m2_exact_num: int
    m2_exact_den: int
    mean_exact_num: int
    mean_exact_den: int
    is_degenerate: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "count": self.count,
            "anchor_shift": self.anchor_shift,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "is_degenerate": self.is_degenerate,
        }


@dataclass(frozen=True)
class SectorFluxProfile:
    """Normalized feature matrix and flux-ripple confidence profile per sector."""

    sector_id: str
    sample_count: int
    airgap_moments: ChannelMoments
    id_moments: ChannelMoments
    iq_moments: ChannelMoments
    temp_moments: ChannelMoments
    flux_confidence: tuple[float, ...]
    standardized_features: tuple[tuple[float, float, float, float], ...]
    empty_guard_triggered: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "sector_id": self.sector_id,
            "sample_count": self.sample_count,
            "airgap_moments": self.airgap_moments.to_dict(),
            "id_moments": self.id_moments.to_dict(),
            "iq_moments": self.iq_moments.to_dict(),
            "temp_moments": self.temp_moments.to_dict(),
            "flux_confidence": list(self.flux_confidence),
            "empty_guard_triggered": self.empty_guard_triggered,
        }
