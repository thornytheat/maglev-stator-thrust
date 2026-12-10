"""Tests for eddy_drift_fence anomaly attenuation, safe score scaling, and epoch fence."""

from __future__ import annotations

import math
import unittest

from maglev_stator_thrust.eddy_drift_fence import (
    DriftFenceConfig,
    EddyDriftFence,
    VersionFenceViolation,
)
from maglev_stator_thrust.stator_seg_reduce import ReducedSectorThrust


def _sector(
    sid: str,
    mean_thrust: float,
    peak_temp: float = 62.0,
    count: int = 4,
) -> ReducedSectorThrust:
    return ReducedSectorThrust(
        sector_id=sid,
        active_count=count,
        total_thrust_n=mean_thrust * count,
        mean_thrust_n=mean_thrust,
        weighted_thrust_n=mean_thrust,
        mean_airgap_mm=10.0,
        mean_speed_mps=94.0,
        peak_stator_temp_c=peak_temp,
        flux_energy_j=120.0,
        exact_thrust_ratio=str(int(round(mean_thrust * count))),
        exact_weighted_ratio=str(int(round(mean_thrust))),
    )


class TestEddyDriftFence(unittest.TestCase):
    def setUp(self) -> None:
        self.fence = EddyDriftFence(DriftFenceConfig(), active_version=1)

    def test_extreme_scores_avoid_overflow_and_underflow(self) -> None:
        high = self.fence.normalize_extreme_scores({"A": 50_000.0, "B": 49_999.0, "C": 49_998.0})
        low = self.fence.normalize_extreme_scores({"A": -50_000.0, "B": -50_001.0, "C": -50_002.0})
        for dist in (high, low):
            self.assertTrue(all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in dist.values()))
            self.assertAlmostEqual(sum(dist.values()), 1.0, places=12)
        self.assertAlmostEqual(high["A"], low["A"], places=12)

    def test_thermal_excursion_and_reverse_thrust_quarantined(self) -> None:
        sectors = [
            _sector("SEC-01", 48_100.0, peak_temp=62.0),
            _sector("SEC-02", 48_300.0, peak_temp=63.0),
            _sector("SEC-03", 48_000.0, peak_temp=61.0),
            _sector("SEC-HOT", 48_150.0, peak_temp=148.0),
            _sector("SEC-BRAKE", -12_500.0, peak_temp=70.0),
        ]
        report = self.fence.evaluate_sectors(sectors, control_version=1)
        self.assertIn("SEC-HOT", report.quarantined_sectors)
        self.assertIn("SEC-BRAKE", report.quarantined_sectors)
        self.assertEqual(report.attenuation_map["SEC-HOT"], 0.0)
        self.assertEqual(report.attenuation_map["SEC-BRAKE"], 0.0)
        self.assertEqual(report.attenuation_map["SEC-01"], 1.0)

    def test_moderate_outlier_sector_attenuated_smoothly(self) -> None:
        sectors = [
            _sector("SEC-01", 48_000.0),
            _sector("SEC-02", 48_100.0),
            _sector("SEC-03", 47_950.0),
            _sector("SEC-04", 48_050.0),
            _sector("SEC-DRIFT", 48_800.0),
        ]
        report = self.fence.evaluate_sectors(sectors, control_version=1)
        self.assertIn("SEC-DRIFT", report.attenuated_sectors)
        w = report.attenuation_map["SEC-DRIFT"]
        self.assertGreater(w, 0.0)
        self.assertLess(w, 1.0)

    def test_stale_and_revoked_versions_rejected(self) -> None:
        self.fence.advance_version(3)
        with self.assertRaises(VersionFenceViolation):
            self.fence.evaluate_sectors([_sector("SEC-01", 48_000.0)], control_version=2)

        self.fence.apply_rollback_fence(restored_version=1, invalidated=[2, 3])
        with self.assertRaises(VersionFenceViolation):
            self.fence.verify_version(3)
        self.fence.verify_version(1)

    def test_sector_evaluation_is_order_invariant(self) -> None:
        sectors = [
            _sector("SEC-01", 48_000.0),
            _sector("SEC-02", 48_200.0),
            _sector("SEC-03", 47_900.0),
            _sector("SEC-04", 51_900.0),
        ]
        r1 = self.fence.evaluate_sectors(sectors, control_version=1)
        r2 = self.fence.evaluate_sectors(list(reversed(sectors)), control_version=1)
        self.assertEqual(r1.attenuation_map, r2.attenuation_map)
        self.assertEqual(r1.normalized_risks, r2.normalized_risks)

    def test_log_partition_matches_extreme_scale_shift(self) -> None:
        base = self.fence.compute_log_partition([1.0, 2.0, 3.0])
        shifted = self.fence.compute_log_partition([10_001.0, 10_002.0, 10_003.0])
        self.assertAlmostEqual(shifted - base, 10_000.0, places=9)


if __name__ == "__main__":
    unittest.main()
