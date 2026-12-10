"""Tests for propulsion_probe multi-topology parity and tracemalloc linear memory."""

from __future__ import annotations

import unittest

from maglev_stator_thrust.pipeline import StatorPropulsionPipeline
from maglev_stator_thrust.propulsion_probe import PropulsionParityProbe


class TestPropulsionProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = PropulsionParityProbe(tolerance=1e-12)
        self.cutoff = 1_733_740_860_000
        self.readings = self.probe.generate_guideway_telemetry(24, seed=42, cutoff_ts_ms=self.cutoff)

    def test_parity_suite_passes_all_six_topologies(self) -> None:
        report = self.probe.run_parity_suite(self.readings, cutoff_ts_ms=self.cutoff, micro_batch_size=3)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.scenarios), 6)
        self.assertLessEqual(report.max_observed_diff, 1e-12)
        for item in report.scenarios:
            self.assertTrue(item.ratio_exact_match)
            self.assertTrue(item.passed)

    def test_parity_suite_detects_padded_and_shuffled_invariance(self) -> None:
        report = self.probe.run_parity_suite(self.readings, cutoff_ts_ms=self.cutoff, micro_batch_size=5)
        by_name = {item.scenario: item for item in report.scenarios}
        self.assertEqual(by_name["padded_coasting"].active_count, by_name["full_batch"].active_count)
        self.assertEqual(by_name["padded_coasting"].exact_thrust_ratio, by_name["single_item"].exact_thrust_ratio)
        self.assertEqual(by_name["shuffled"].weights, by_name["multi_sector"].weights)

    def test_linear_memory_probe_reports_bounded_scaling(self) -> None:
        mem = self.probe.run_linear_memory_probe(sizes=(80, 160, 320), chunk_size=16)
        self.assertEqual(len(mem.points), 3)
        self.assertTrue(mem.is_linear)
        self.assertGreater(mem.peak_kb_max, 0.0)

    def test_synthetic_telemetry_generator_is_deterministic(self) -> None:
        a = self.probe.generate_guideway_telemetry(10, seed=123, cutoff_ts_ms=self.cutoff)
        b = self.probe.generate_guideway_telemetry(10, seed=123, cutoff_ts_ms=self.cutoff)
        self.assertEqual(a, b)

    def test_parity_handles_empty_input_gracefully(self) -> None:
        report = self.probe.run_parity_suite([], cutoff_ts_ms=self.cutoff)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.scenarios[0].active_count, 0)

    def test_pipeline_fault_replay_passes_all_checks(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        try:
            replay = pipe.run_fault_replay(sample_count=20)
            self.assertTrue(replay["all_fault_checks_passed"])
            self.assertTrue(replay["fault_checks"]["stale_version_rejected"])
            self.assertTrue(replay["fault_checks"]["revoked_version_blocked_by_fence"])
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
