"""Shift-invariant centered moment computation and extreme-safe flux weighting."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Sequence

from ..guideway_slices.contracts import SlicedSegment, StatorReading
from .contracts import ChannelMoments, NormConfig, SectorFluxProfile


class AirgapFluxNormalizer:
    """Computes cancellation-safe moments and flux-ripple confidence weights."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        if self._config.min_std_floor <= 0.0:
            raise ValueError("min_std_floor must be positive")
        if self._config.ripple_temperature <= 0.0:
            raise ValueError("ripple_temperature must be positive")

    @property
    def config(self) -> NormConfig:
        return self._config

    def empty_moments(self, channel: str) -> ChannelMoments:
        return ChannelMoments(
            channel=channel,
            count=0,
            anchor_shift=0.0,
            mean=0.0,
            variance=0.0,
            std=0.0,
            m2_exact_num=0,
            m2_exact_den=1,
            mean_exact_num=0,
            mean_exact_den=1,
            is_degenerate=True,
        )

    def compute_channel_moments(
        self,
        channel: str,
        values: Sequence[float],
    ) -> ChannelMoments:
        """Compute order-invariant shifted centered moments without large-offset loss."""
        clean = [float(v) for v in values if math.isfinite(v)]
        count = len(clean)
        if count == 0:
            return self.empty_moments(channel)

        ordered = sorted(clean)
        anchor_val = ordered[0]
        anchor_frac = Fraction(anchor_val)
        shifted_fracs = [Fraction(v) - anchor_frac for v in ordered]

        delta_sum = sum(shifted_fracs, Fraction(0))
        delta_mean = delta_sum / count
        exact_mean = anchor_frac + delta_mean

        m2_exact = sum((d - delta_mean) * (d - delta_mean) for d in shifted_fracs)
        var_exact = m2_exact / count
        variance = float(var_exact)
        if variance < 0.0:
            variance = 0.0
        std = math.sqrt(variance)
        degenerate = count < 2 or std <= self._config.min_std_floor

        return ChannelMoments(
            channel=channel,
            count=count,
            anchor_shift=anchor_val,
            mean=float(exact_mean),
            variance=variance,
            std=std,
            m2_exact_num=m2_exact.numerator,
            m2_exact_den=m2_exact.denominator,
            mean_exact_num=exact_mean.numerator,
            mean_exact_den=exact_mean.denominator,
            is_degenerate=degenerate,
        )

    def merge_channel_moments(
        self,
        left: ChannelMoments,
        right: ChannelMoments,
    ) -> ChannelMoments:
        """Merge two partition moment summaries with exact parallel variance combination."""
        if left.channel != right.channel:
            raise ValueError(f"channel mismatch: {left.channel} vs {right.channel}")
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        total_count = left.count + right.count
        mean_l = Fraction(left.mean_exact_num, left.mean_exact_den)
        mean_r = Fraction(right.mean_exact_num, right.mean_exact_den)
        m2_l = Fraction(left.m2_exact_num, left.m2_exact_den)
        m2_r = Fraction(right.m2_exact_num, right.m2_exact_den)

        delta = mean_r - mean_l
        combined_mean = (mean_l * left.count + mean_r * right.count) / total_count
        cross_term = (delta * delta * left.count * right.count) / total_count
        combined_m2 = m2_l + m2_r + cross_term

        var_exact = combined_m2 / total_count
        variance = max(0.0, float(var_exact))
        std = math.sqrt(variance)
        anchor = min(left.anchor_shift, right.anchor_shift)
        degenerate = total_count < 2 or std <= self._config.min_std_floor

        return ChannelMoments(
            channel=left.channel,
            count=total_count,
            anchor_shift=anchor,
            mean=float(combined_mean),
            variance=variance,
            std=std,
            m2_exact_num=combined_m2.numerator,
            m2_exact_den=combined_m2.denominator,
            mean_exact_num=combined_mean.numerator,
            mean_exact_den=combined_mean.denominator,
            is_degenerate=degenerate,
        )

    def merge_many_moments(self, summaries: Iterable[ChannelMoments], channel: str) -> ChannelMoments:
        """Fold an arbitrary sequence of partition moments into one combined summary."""
        acc = self.empty_moments(channel)
        for item in summaries:
            acc = self.merge_channel_moments(acc, item)
        return acc

    def standardize_value(self, value: float, moments: ChannelMoments) -> float:
        """Standardize one observation with zero-variance protection and z-score cap."""
        if not math.isfinite(value) or moments.count == 0 or moments.is_degenerate:
            return 0.0
        mean_exact = Fraction(moments.mean_exact_num, moments.mean_exact_den)
        diff = float(Fraction(value) - mean_exact)
        z_val = diff / moments.std
        cap = self._config.max_z_clip
        if z_val > cap:
            return cap
        if z_val < -cap:
            return -cap
        return z_val

    def compute_safe_confidence_weights(self, raw_scores: Sequence[float]) -> tuple[float, ...]:
        """Normalize extreme ripple scores via max-shifted exponentials without overflow."""
        if not raw_scores:
            return ()
        finite_scores = [float(s) if math.isfinite(s) else -1e9 for s in raw_scores]
        temp = self._config.ripple_temperature
        scaled = [s / temp for s in finite_scores]
        peak = max(scaled)

        shifted_exps: list[float] = []
        for s in scaled:
            diff = s - peak
            if diff < -700.0:
                shifted_exps.append(0.0)
            else:
                shifted_exps.append(math.exp(diff))

        denom = math.fsum(sorted(shifted_exps))
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(raw_scores)
            return tuple(uniform for _ in raw_scores)
        return tuple(val / denom for val in shifted_exps)

    def _raw_flux_ripple_score(self, reading: StatorReading) -> float:
        """Negative electromagnetic ripple penalty: smoother airgap and iq earn higher weight."""
        gap_dev = abs(reading.airgap_mm - self._config.nominal_airgap_mm)
        current_ratio = abs(reading.id_current_a) / (abs(reading.iq_current_a) + 1.0)
        thermal_drag = max(0.0, reading.stator_temp_c - 75.0) * 0.04
        return -(gap_dev * 0.8 + current_ratio * 0.35 + thermal_drag)

    def normalize_readings(
        self,
        sector_id: str,
        readings: Sequence[StatorReading],
        shared_moments: tuple[ChannelMoments, ChannelMoments, ChannelMoments, ChannelMoments] | None = None,
    ) -> SectorFluxProfile:
        """Build a standardized feature profile and confidence weights for a sector."""
        ordered = sorted(readings, key=lambda item: item.canonical_key())
        if not ordered:
            return SectorFluxProfile(
                sector_id=sector_id,
                sample_count=0,
                airgap_moments=self.empty_moments("airgap_mm"),
                id_moments=self.empty_moments("id_current_a"),
                iq_moments=self.empty_moments("iq_current_a"),
                temp_moments=self.empty_moments("stator_temp_c"),
                flux_confidence=(),
                standardized_features=(),
                empty_guard_triggered=True,
            )

        if shared_moments is not None:
            gap_m, id_m, iq_m, temp_m = shared_moments
        else:
            gap_m = self.compute_channel_moments("airgap_mm", [r.airgap_mm for r in ordered])
            id_m = self.compute_channel_moments("id_current_a", [r.id_current_a for r in ordered])
            iq_m = self.compute_channel_moments("iq_current_a", [r.iq_current_a for r in ordered])
            temp_m = self.compute_channel_moments("stator_temp_c", [r.stator_temp_c for r in ordered])

        scores = [self._raw_flux_ripple_score(r) for r in ordered]
        weights = self.compute_safe_confidence_weights(scores)
        features = tuple(
            (
                self.standardize_value(r.airgap_mm, gap_m),
                self.standardize_value(r.id_current_a, id_m),
                self.standardize_value(r.iq_current_a, iq_m),
                self.standardize_value(r.stator_temp_c, temp_m),
            )
            for r in ordered
        )

        return SectorFluxProfile(
            sector_id=sector_id,
            sample_count=len(ordered),
            airgap_moments=gap_m,
            id_moments=id_m,
            iq_moments=iq_m,
            temp_moments=temp_m,
            flux_confidence=weights,
            standardized_features=features,
            empty_guard_triggered=False,
        )

    def normalize_segment(self, segment: SlicedSegment) -> SectorFluxProfile:
        return self.normalize_readings(segment.sector_id, segment.active_readings)
