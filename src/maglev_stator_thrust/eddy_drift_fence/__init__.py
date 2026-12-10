"""Eddy-current braking anomaly gate, outlier attenuation, and version fencing."""

from .contracts import (
    DriftFenceConfig,
    DriftFenceReport,
    SectorDriftDecision,
    VersionFenceViolation,
)
from .service import EddyDriftFence

__all__ = [
    "DriftFenceConfig",
    "DriftFenceReport",
    "EddyDriftFence",
    "SectorDriftDecision",
    "VersionFenceViolation",
]
