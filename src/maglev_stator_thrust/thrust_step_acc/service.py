"""Exact micro-batch thrust gradient accumulation, norm cap, and version fencing."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Sequence

from ..airgap_flux_norm.contracts import SectorFluxProfile
from ..guideway_slices.contracts import StatorReading
from .contracts import (
    MicroGradBuffer,
    StaleControlVersionError,
    StepAudit,
    StepConfig,
    ThrustModelState,
)


class ThrustGradientAccumulator:
    """Maintains version-fenced thrust weights and exact micro-batch gradient buffers."""

    def __init__(
        self,
        config: StepConfig | None = None,
        initial_weights: tuple[float, float, float, float] = (0.15, 0.35, 0.95, -0.10),
        initial_bias: float = 48.0,
        initial_version: int = 1,
    ) -> None:
        self._config = config or StepConfig()
        if self._config.base_lr <= 0.0 or self._config.l2_norm_cap <= 0.0:
            raise ValueError("base_lr and l2_norm_cap must be positive")
        if not (0.0 < self._config.speed_band_decay <= 1.0):
            raise ValueError("speed_band_decay must be in (0, 1]")
        w = tuple(float(v) for v in initial_weights)
        self._state = ThrustModelState(
            initial_version, (w[0], w[1], w[2], w[3]), float(initial_bias), 0, self._config.base_lr, 0.0, 0
        )
        self._pending = self.empty_buffer(initial_version)

    @property
    def config(self) -> StepConfig:
        return self._config

    @property
    def state(self) -> ThrustModelState:
        return self._state

    @property
    def pending_buffer(self) -> MicroGradBuffer:
        return self._pending

    def empty_buffer(self, control_version: int | None = None) -> MicroGradBuffer:
        ver = self._state.control_version if control_version is None else control_version
        return MicroGradBuffer(ver, (0, 0, 0, 0), 0, 0, 0, 0, self._config.grad_quant_scale)

    def _quantize(self, value: float) -> int:
        if not math.isfinite(value):
            raise ValueError(f"non-finite gradient term: {value}")
        return int(round(value * self._config.grad_quant_scale))

    def predict_kn(self, feature_vec: tuple[float, float, float, float], state: ThrustModelState | None = None) -> float:
        """Predict electromagnetic thrust in kN from 4 standardized stator features."""
        model = state or self._state
        return model.bias + math.fsum(w_i * z_i for w_i, z_i in zip(model.weights, feature_vec))

    def compute_speed_band_lr(self, mean_speed_mps: float) -> float:
        """Apply deterministic speed-band exponential decay to learning rate."""
        if not math.isfinite(mean_speed_mps) or mean_speed_mps <= 0.0:
            return self._config.base_lr
        band = max(0, min(8, int(mean_speed_mps // self._config.high_speed_band_mps)))
        return self._config.base_lr * (self._config.speed_band_decay ** band)

    def compute_micro_buffer(
        self,
        features: Sequence[tuple[float, float, float, float]],
        readings: Sequence[StatorReading],
        sample_weights: Sequence[float] | None = None,
        control_version: int | None = None,
    ) -> MicroGradBuffer:
        """Compute exact quantized gradient contribution for one micro-batch."""
        ver = self._state.control_version if control_version is None else control_version
        if ver != self._state.control_version:
            raise StaleControlVersionError(f"micro-batch version={ver} != active={self._state.control_version}")
        if len(features) != len(readings):
            raise ValueError("features and readings must have identical length")
        if not features:
            return self.empty_buffer(ver)

        if sample_weights is None:
            weights_seq = [1.0] * len(features)
        elif len(sample_weights) != len(features):
            raise ValueError("sample_weights length mismatch")
        else:
            weights_seq = [max(0.0, float(w)) for w in sample_weights]

        gw = [0, 0, 0, 0]
        gb = loss_u = w_sum_u = used = 0
        scale_kn = self._config.thrust_scale_kn

        for feat, reading, s_weight in zip(features, readings, weights_seq):
            if reading.is_padding or reading.coasting_flag or not reading.sensor_valid or s_weight <= 0.0:
                continue
            err = self.predict_kn(feat, self._state) - (reading.measured_thrust_n / scale_kn)
            gb += self._quantize(err * s_weight)
            for idx in range(4):
                gw[idx] += self._quantize(err * feat[idx] * s_weight)
            loss_u += self._quantize(0.5 * err * err * s_weight)
            w_sum_u += self._quantize(s_weight)
            used += 1

        return MicroGradBuffer(ver, (gw[0], gw[1], gw[2], gw[3]), gb, loss_u, w_sum_u, used, self._config.grad_quant_scale)

    def merge_buffers(self, buffers: Iterable[MicroGradBuffer]) -> MicroGradBuffer:
        """Associative, order-invariant exact sum of version-checked gradient buffers."""
        gw = [0, 0, 0, 0]
        gb = loss_u = w_sum_u = count = 0
        expected_ver = self._state.control_version
        for buf in buffers:
            if buf.control_version != expected_ver:
                raise StaleControlVersionError(f"buffer version={buf.control_version} != active={expected_ver}")
            if buf.quant_scale != self._config.grad_quant_scale:
                raise ValueError("incompatible gradient quantization scale")
            for idx in range(4):
                gw[idx] += buf.grad_w_units[idx]
            gb += buf.grad_b_units
            loss_u += buf.loss_units
            w_sum_u += buf.weight_sum_units
            count += buf.sample_count
        return MicroGradBuffer(expected_ver, (gw[0], gw[1], gw[2], gw[3]), gb, loss_u, w_sum_u, count, self._config.grad_quant_scale)

    def accumulate_profile(
        self,
        profile: SectorFluxProfile,
        readings: Sequence[StatorReading],
        attenuation_weight: float = 1.0,
        control_version: int | None = None,
    ) -> MicroGradBuffer:
        """Stage a sector profile's micro-batch gradient into the pending buffer."""
        ver = self._state.control_version if control_version is None else control_version
        if ver != self._state.control_version:
            raise StaleControlVersionError(f"staged profile version={ver} != active={self._state.control_version}")
        if profile.empty_guard_triggered or attenuation_weight <= 0.0 or not readings:
            return self._pending
        ordered = sorted(readings, key=lambda item: item.canonical_key())
        buf = self.compute_micro_buffer(
            profile.standardized_features, ordered, [attenuation_weight] * len(ordered), control_version=ver
        )
        self._pending = self.merge_buffers((self._pending, buf))
        return self._pending

    def apply_buffer(
        self,
        buffer: MicroGradBuffer,
        mean_speed_mps: float = 90.0,
    ) -> tuple[ThrustModelState, StepAudit]:
        """Apply an accumulated gradient buffer with L2 norm cap and speed-band decay."""
        if buffer.control_version != self._state.control_version:
            raise StaleControlVersionError(f"buffer version={buffer.control_version} != active={self._state.control_version}")
        old_ver = self._state.control_version
        eff_lr = self.compute_speed_band_lr(mean_speed_mps)
        if buffer.sample_count == 0 or buffer.weight_sum_units <= 0:
            return self._state, StepAudit(old_ver, old_ver, 0, 0.0, 0.0, False, eff_lr, 0.0)

        denom = Fraction(buffer.weight_sum_units, buffer.quant_scale)
        reg = self._config.l2_reg
        avg_gw = [
            float(Fraction(buffer.grad_w_units[i], buffer.quant_scale) / denom) + reg * self._state.weights[i]
            for i in range(4)
        ]
        avg_gb = float(Fraction(buffer.grad_b_units, buffer.quant_scale) / denom)
        mse = float(Fraction(buffer.loss_units, buffer.quant_scale) / denom) * 2.0

        raw_norm = math.sqrt(math.fsum([g * g for g in avg_gw] + [avg_gb * avg_gb]))
        cap = self._config.l2_norm_cap
        was_clipped = raw_norm > cap and raw_norm > 0.0
        scale = (cap / raw_norm) if was_clipped else 1.0
        clipped_norm = raw_norm * scale

        new_w = tuple(self._state.weights[i] - eff_lr * avg_gw[i] * scale for i in range(4))
        new_b = self._state.bias - eff_lr * avg_gb * scale
        new_ver = old_ver + 1
        self._state = ThrustModelState(
            new_ver, (new_w[0], new_w[1], new_w[2], new_w[3]), new_b,
            self._state.accumulated_samples + buffer.sample_count,
            eff_lr, clipped_norm, self._state.clipped_steps + (1 if was_clipped else 0),
        )
        self._pending = self.empty_buffer(new_ver)
        return self._state, StepAudit(old_ver, new_ver, buffer.sample_count, raw_norm, clipped_norm, was_clipped, eff_lr, mse)

    def commit_pending_step(self, mean_speed_mps: float = 90.0) -> tuple[ThrustModelState, StepAudit]:
        return self.apply_buffer(self._pending, mean_speed_mps=mean_speed_mps)

    def reset_to_checkpoint(
        self,
        control_version: int,
        weights: tuple[float, float, float, float],
        bias: float,
        accumulated_samples: int = 0,
        effective_lr: float | None = None,
        last_grad_norm: float | None = None,
        clipped_steps: int | None = None,
    ) -> ThrustModelState:
        """Reset parameters and discard any in-flight pending micro-batch gradients."""
        self._state = ThrustModelState(
            control_version,
            (float(weights[0]), float(weights[1]), float(weights[2]), float(weights[3])),
            float(bias),
            int(accumulated_samples),
            self._config.base_lr if effective_lr is None else float(effective_lr),
            0.0 if last_grad_norm is None else float(last_grad_norm),
            0 if clipped_steps is None else int(clipped_steps),
        )
        self._pending = self.empty_buffer(control_version)
        return self._state
