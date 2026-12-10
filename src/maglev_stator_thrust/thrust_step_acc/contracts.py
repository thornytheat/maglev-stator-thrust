"""Contracts for micro-batch electromagnetic thrust gradient stepping."""

from __future__ import annotations

from dataclasses import asdict, dataclass


class StaleControlVersionError(RuntimeError):
    """Raised when a micro-batch gradient targets a stale or mismatched control version."""


@dataclass(frozen=True)
class StepConfig:
    """Hyperparameters for gradient stepping, L2 clipping, and speed-band decay."""

    base_lr: float = 0.02
    l2_norm_cap: float = 5.0
    l2_reg: float = 1e-4
    speed_band_decay: float = 0.85
    high_speed_band_mps: float = 80.0
    thrust_scale_kn: float = 1_000.0
    grad_quant_scale: int = 1_000_000


@dataclass(frozen=True)
class ThrustModelState:
    """Versioned linear thrust model parameters over standardized stator features."""

    control_version: int
    weights: tuple[float, float, float, float]
    bias: float
    accumulated_samples: int
    effective_lr: float
    last_grad_norm: float
    clipped_steps: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class MicroGradBuffer:
    """Exact quantized gradient accumulator supporting order-invariant micro-batch merging."""

    control_version: int
    grad_w_units: tuple[int, int, int, int]
    grad_b_units: int
    loss_units: int
    weight_sum_units: int
    sample_count: int
    quant_scale: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["grad_w_units"] = list(self.grad_w_units)
        return data


@dataclass(frozen=True)
class StepAudit:
    """Audit trail for a single committed model parameter step."""

    old_version: int
    new_version: int
    applied_samples: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    mean_sq_error: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
