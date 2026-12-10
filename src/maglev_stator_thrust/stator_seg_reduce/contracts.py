"""Contracts for exact quantized stator segment thrust accumulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SegmentAccumulator:
    """Commutative, associative rational accumulator for one stator sector or aggregate."""

    sector_id: str
    active_count: int
    thrust_sum_un: int
    weighted_thrust_num: int
    weighted_thrust_den: int
    weight_sum_num: int
    weight_sum_den: int
    airgap_sum_um: int
    speed_sum_um: int
    flux_energy_num: int
    flux_energy_den: int
    peak_temp_mc: int
    reading_ids: frozenset[str]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["reading_ids"] = sorted(self.reading_ids)
        return data


@dataclass(frozen=True)
class ReducedSectorThrust:
    """Finalized thrust and propulsion metrics derived from exact rational sums."""

    sector_id: str
    active_count: int
    total_thrust_n: float
    mean_thrust_n: float
    weighted_thrust_n: float
    mean_airgap_mm: float
    mean_speed_mps: float
    peak_stator_temp_c: float
    flux_energy_j: float
    exact_thrust_ratio: str
    exact_weighted_ratio: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionDelta:
    """Exact difference record when late or faulty readings are retracted."""

    sector_id: str
    retracted_ids: tuple[str, ...]
    removed_count: int
    thrust_delta_n: float
    remaining_count: int
    remaining_exact_thrust_ratio: str
