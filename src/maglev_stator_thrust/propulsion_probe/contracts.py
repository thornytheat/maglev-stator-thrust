"""Contracts for execution-topology parity verification and tracemalloc probes."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ParityScenarioResult:
    """Outcome of running the thrust alignment flow under one execution topology."""

    scenario: str
    active_count: int
    total_thrust_n: float
    exact_thrust_ratio: str
    weights: tuple[float, float, float, float]
    bias: float
    max_abs_diff: float
    ratio_exact_match: bool
    passed: bool

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class ParitySuiteReport:
    """Full comparison report across single, micro, full, shuffled, multi-sector, and padded runs."""

    reference_scenario: str
    tolerance: float
    all_passed: bool
    max_observed_diff: float
    scenarios: tuple[ParityScenarioResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_scenario": self.reference_scenario,
            "tolerance": self.tolerance,
            "all_passed": self.all_passed,
            "max_observed_diff": self.max_observed_diff,
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


@dataclass(frozen=True)
class MemoryProbePoint:
    """Single tracemalloc peak memory and latency sample at a given telemetry volume."""

    item_count: int
    peak_kb: float
    elapsed_ms: float
    bytes_per_item: float

    def to_dict(self) -> dict[str, object]:
        return {
            "item_count": self.item_count,
            "peak_kb": round(self.peak_kb, 3),
            "elapsed_ms": round(self.elapsed_ms, 3),
            "bytes_per_item": round(self.bytes_per_item, 3),
        }


@dataclass(frozen=True)
class LinearMemoryReport:
    """Linearity assessment across ascending telemetry volumes."""

    points: tuple[MemoryProbePoint, ...]
    peak_kb_max: float
    growth_ratio: float
    is_linear: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "points": [p.to_dict() for p in self.points],
            "peak_kb_max": round(self.peak_kb_max, 3),
            "growth_ratio": round(self.growth_ratio, 4),
            "is_linear": self.is_linear,
        }
