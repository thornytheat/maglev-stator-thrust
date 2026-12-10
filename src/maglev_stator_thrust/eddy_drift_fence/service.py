"""Eddy-current outlier sector quarantine, safe score scaling, and epoch fence."""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Mapping, Sequence

from ..stator_seg_reduce.contracts import ReducedSectorThrust
from .contracts import (
    DriftFenceConfig,
    DriftFenceReport,
    SectorDriftDecision,
    VersionFenceViolation,
)


class EddyDriftFence:
    """Evaluates per-sector eddy braking anomalies and enforces control-version fences."""

    def __init__(
        self,
        config: DriftFenceConfig | None = None,
        active_version: int = 1,
        revoked_versions: Iterable[int] | None = None,
    ) -> None:
        self._config = config or DriftFenceConfig()
        if self._config.score_temperature <= 0.0:
            raise ValueError("score_temperature must be positive")
        if self._config.z_quarantine_threshold <= self._config.z_attenuate_threshold:
            raise ValueError("z_quarantine_threshold must exceed z_attenuate_threshold")
        self._active_version = active_version
        self._revoked_versions: set[int] = {int(v) for v in revoked_versions} if revoked_versions else set()
        self._revoked_versions.discard(self._active_version)

    @property
    def config(self) -> DriftFenceConfig:
        return self._config

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def revoked_versions(self) -> frozenset[int]:
        return frozenset(self._revoked_versions)

    def advance_version(self, new_version: int) -> None:
        if new_version < 1:
            raise ValueError("control version must be >= 1")
        self._active_version = new_version
        self._revoked_versions.discard(new_version)

    def apply_rollback_fence(self, restored_version: int, invalidated: Sequence[int]) -> None:
        """Record rolled-back control versions so stale sectors are permanently blocked."""
        self._active_version = restored_version
        for ver in invalidated:
            if ver != restored_version:
                self._revoked_versions.add(ver)

    def verify_version(self, payload_version: int) -> None:
        """Reject payloads from revoked, stale, or ahead-of-epoch control versions."""
        if payload_version in self._revoked_versions:
            raise VersionFenceViolation(
                f"control_version={payload_version} was invalidated by rollback"
            )
        if payload_version != self._active_version:
            raise VersionFenceViolation(
                f"stale or mismatched control_version={payload_version}; active={self._active_version}"
            )

    def normalize_extreme_scores(
        self,
        raw_scores: Mapping[str, float],
        temperature: float | None = None,
    ) -> dict[str, float]:
        """Overflow/underflow-safe max-shifted exponential normalization of sector scores."""
        if not raw_scores:
            return {}
        temp = self._config.score_temperature if temperature is None else temperature
        if temp <= 0.0:
            raise ValueError("temperature must be positive")

        ordered_keys = sorted(raw_scores.keys())
        scaled: dict[str, float] = {}
        for key in ordered_keys:
            val = float(raw_scores[key])
            if not math.isfinite(val):
                val = 1e6 if val > 0 else -1e6
            scaled[key] = val / temp

        peak = max(scaled.values())
        shifted: dict[str, float] = {}
        for key in ordered_keys:
            diff = scaled[key] - peak
            if diff < -700.0:
                shifted[key] = 0.0
            else:
                shifted[key] = math.exp(diff)

        total = math.fsum(sorted(shifted.values()))
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(ordered_keys)
            return {key: uniform for key in ordered_keys}
        return {key: shifted[key] / total for key in ordered_keys}

    def compute_log_partition(
        self,
        raw_scores: Sequence[float],
        temperature: float | None = None,
    ) -> float:
        """Compute shifted log-sum-of-exponentials safely across extreme score magnitudes."""
        if not raw_scores:
            return float("-inf")
        temp = self._config.score_temperature if temperature is None else temperature
        scaled = [float(s) / temp for s in raw_scores if math.isfinite(s)]
        if not scaled:
            return float("-inf")
        peak = max(scaled)
        shifted = [math.exp(s - peak) if (s - peak) >= -700.0 else 0.0 for s in scaled]
        return peak + math.log(math.fsum(sorted(shifted)))

    def _robust_center_and_scale(self, values: Sequence[float]) -> tuple[float, float]:
        ordered = sorted(values)
        center = statistics.median(ordered)
        abs_devs = sorted(abs(v - center) for v in ordered)
        mad = statistics.median(abs_devs)
        robust_scale = max(1.4826 * mad, self._config.mad_floor_n)
        return center, robust_scale

    def _score_sector(
        self,
        sector: ReducedSectorThrust,
        center_thrust: float,
        thrust_scale: float,
    ) -> tuple[float, str]:
        if sector.active_count == 0:
            return 0.0, "empty_sector"
        thrust_z = abs(sector.mean_thrust_n - center_thrust) / thrust_scale
        temp_excess = max(0.0, sector.peak_stator_temp_c - self._config.max_eddy_temp_c)
        temp_penalty = temp_excess * 0.4
        polarity_penalty = 0.0
        reasons: list[str] = []

        if sector.mean_thrust_n < self._config.min_propulsion_thrust_n:
            polarity_penalty = 6.0
            reasons.append("reverse_eddy_braking_thrust")
        if temp_excess > 0.0:
            reasons.append("stator_thermal_excursion")
        if thrust_z >= self._config.z_attenuate_threshold:
            reasons.append("thrust_deviation_outlier")

        score = thrust_z + temp_penalty + polarity_penalty
        reason = ",".join(reasons) if reasons else "nominal"
        return score, reason

    def evaluate_sectors(
        self,
        sectors: Sequence[ReducedSectorThrust],
        control_version: int,
    ) -> DriftFenceReport:
        """Evaluate all reduced sectors in deterministic order and produce attenuation weights."""
        self.verify_version(control_version)
        ordered = sorted(sectors, key=lambda item: item.sector_id)
        if not ordered:
            return DriftFenceReport(
                control_version=control_version,
                decisions=(),
                quarantined_sectors=(),
                attenuated_sectors=(),
                normalized_risks={},
                attenuation_map={},
            )

        active_thrusts = [s.mean_thrust_n for s in ordered if s.active_count > 0]
        if active_thrusts:
            center_thrust, thrust_scale = self._robust_center_and_scale(active_thrusts)
        else:
            center_thrust, thrust_scale = 0.0, self._config.mad_floor_n

        raw_scores: dict[str, float] = {}
        reasons: dict[str, str] = {}
        for sec in ordered:
            score, reason = self._score_sector(sec, center_thrust, thrust_scale)
            raw_scores[sec.sector_id] = score
            reasons[sec.sector_id] = reason

        risks = self.normalize_extreme_scores(raw_scores)
        decisions: list[SectorDriftDecision] = []
        quarantined: list[str] = []
        attenuated: list[str] = []
        attenuation_map: dict[str, float] = {}

        z_att = self._config.z_attenuate_threshold
        z_quar = self._config.z_quarantine_threshold
        min_w = self._config.min_attenuation_weight

        for sec in ordered:
            sid = sec.sector_id
            score = raw_scores[sid]
            reason = reasons[sid]
            force_quarantine = (
                sec.active_count > 0
                and (
                    sec.peak_stator_temp_c > self._config.max_eddy_temp_c
                    or sec.mean_thrust_n < self._config.min_propulsion_thrust_n
                )
            )
            if sec.active_count == 0:
                action = "accept"
                weight = 0.0
            elif force_quarantine or score >= z_quar:
                action = "quarantine"
                weight = 0.0
                quarantined.append(sid)
            elif score >= z_att:
                action = "attenuate"
                span = z_quar - z_att
                frac = (score - z_att) / span
                weight = max(min_w, 1.0 - frac * (1.0 - min_w))
                attenuated.append(sid)
            else:
                action = "accept"
                weight = 1.0

            attenuation_map[sid] = weight
            decisions.append(
                SectorDriftDecision(
                    sector_id=sid,
                    control_version=control_version,
                    anomaly_score=score,
                    normalized_risk=risks[sid],
                    attenuation_weight=weight,
                    action=action,
                    reason=reason,
                )
            )

        return DriftFenceReport(
            control_version=control_version,
            decisions=tuple(decisions),
            quarantined_sectors=tuple(quarantined),
            attenuated_sectors=tuple(attenuated),
            normalized_risks=risks,
            attenuation_map=attenuation_map,
        )
