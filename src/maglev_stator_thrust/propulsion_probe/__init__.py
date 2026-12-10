"""Parity verification across batching topologies and tracemalloc linear-memory probe."""

from .contracts import (
    LinearMemoryReport,
    MemoryProbePoint,
    ParityScenarioResult,
    ParitySuiteReport,
)
from .service import PropulsionParityProbe

__all__ = [
    "LinearMemoryReport",
    "MemoryProbePoint",
    "ParityScenarioResult",
    "ParitySuiteReport",
    "PropulsionParityProbe",
]
