"""Tests for airgap_flux_norm shifted centered moments and extreme-safe weights."""

from __future__ import annotations

import math
import random
import unittest

from maglev_stator_thrust.airgap_flux_norm import AirgapFluxNormalizer, NormConfig
from maglev_stator_thrust.guideway_slices import StatorReading


def _reading(rid: str, airgap: float, iq: float = 680.0, temp: float = 62.0) -> StatorReading:
    return StatorReading(
        reading_id=rid,
        sector_id="SEC-NORM",
        substation_id="SUB-01",
        event_ts_ms=1_000_000,
        airgap_mm=airgap,
        id_current_a=410.0,
        iq_current_a=iq,
        stator_temp_c=temp,
        speed_mps=92.0,
        measured_thrust_n=48_000.0,
    )


class TestAirgapFluxNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = AirgapFluxNormalizer(NormConfig())

    def test_large_offset_moments_preserve_precision(self) -> None:
        offset = 1e9
        vals = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        moments = self.norm.compute_channel_moments("airgap_mm", vals)
        self.assertAlmostEqual(moments.mean, offset + 2.5, places=6)
        self.assertAlmostEqual(moments.variance, 1.25, places=12)
        self.assertAlmostEqual(moments.std, math.sqrt(1.25), places=12)
        self.assertFalse(moments.is_degenerate)

    def test_parallel_moment_merge_matches_full_batch(self) -> None:
        vals = [9.72, 9.88, 10.04, 10.19, 9.95, 10.31, 9.64, 10.12]
        full = self.norm.compute_channel_moments("airgap_mm", vals)

        shuffled = list(vals)
        random.Random(27).shuffle(shuffled)
        parts = [
            self.norm.compute_channel_moments("airgap_mm", shuffled[i : i + 2])
            for i in range(0, len(shuffled), 2)
        ]
        merged = self.norm.merge_many_moments(parts, "airgap_mm")
        self.assertEqual(merged.count, full.count)
        self.assertEqual(merged.mean_exact_num, full.mean_exact_num)
        self.assertEqual(merged.mean_exact_den, full.mean_exact_den)
        self.assertEqual(merged.m2_exact_num, full.m2_exact_num)
        self.assertEqual(merged.m2_exact_den, full.m2_exact_den)
        self.assertAlmostEqual(merged.variance, full.variance, places=15)

    def test_zero_variance_guard_avoids_nan(self) -> None:
        readings = [_reading(f"C{i}", airgap=10.0, iq=680.0, temp=62.0) for i in range(4)]
        profile = self.norm.normalize_readings("SEC-CONST", readings)
        self.assertTrue(profile.airgap_moments.is_degenerate)
        self.assertFalse(profile.empty_guard_triggered)
        for row in profile.standardized_features:
            self.assertEqual(row, (0.0, 0.0, 0.0, 0.0))

    def test_empty_sector_guard_returns_valid_profile(self) -> None:
        profile = self.norm.normalize_readings("SEC-EMPTY", [])
        self.assertTrue(profile.empty_guard_triggered)
        self.assertEqual(profile.sample_count, 0)
        self.assertEqual(profile.flux_confidence, ())
        self.assertEqual(profile.standardized_features, ())

    def test_extreme_flux_ripple_confidence_weights_no_overflow(self) -> None:
        huge_pos = self.norm.compute_safe_confidence_weights([10_000.0, 9_999.0, 9_998.0])
        huge_neg = self.norm.compute_safe_confidence_weights([-10_000.0, -10_001.0, -10_002.0])
        for weights in (huge_pos, huge_neg):
            self.assertEqual(len(weights), 3)
            self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights))
            self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertAlmostEqual(huge_pos[0], huge_neg[0], places=12)

    def test_standardize_clips_extreme_z_and_is_order_invariant(self) -> None:
        readings = [
            _reading("R1", airgap=9.8, iq=670.0, temp=60.0),
            _reading("R2", airgap=10.0, iq=685.0, temp=62.0),
            _reading("R3", airgap=10.2, iq=700.0, temp=64.0),
        ]
        p1 = self.norm.normalize_readings("SEC-A", readings)
        p2 = self.norm.normalize_readings("SEC-A", list(reversed(readings)))
        self.assertEqual(p1.standardized_features, p2.standardized_features)
        self.assertEqual(p1.flux_confidence, p2.flux_confidence)

        clipped = self.norm.standardize_value(1000.0, p1.airgap_moments)
        self.assertEqual(clipped, self.norm.config.max_z_clip)


if __name__ == "__main__":
    unittest.main()
