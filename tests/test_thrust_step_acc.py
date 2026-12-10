"""Tests for thrust_step_acc micro-batch gradient accumulation and version fencing."""

from __future__ import annotations

import random
import unittest

from maglev_stator_thrust.airgap_flux_norm import AirgapFluxNormalizer
from maglev_stator_thrust.guideway_slices import StatorReading
from maglev_stator_thrust.thrust_step_acc import (
    StaleControlVersionError,
    StepConfig,
    ThrustGradientAccumulator,
)


def _build_readings(n: int = 8) -> list[StatorReading]:
    return [
        StatorReading(
            reading_id=f"T-{i:02d}",
            sector_id="SEC-T1",
            substation_id=f"SUB-{(i % 2) + 1}",
            event_ts_ms=1_000_000 + i * 100,
            airgap_mm=9.7 + i * 0.08,
            id_current_a=405.0 + i * 2.5,
            iq_current_a=675.0 + i * 4.5,
            stator_temp_c=60.0 + i * 0.9,
            speed_mps=92.0 + i * 1.1,
            measured_thrust_n=47_200.0 + i * 420.0,
        )
        for i in range(n)
    ]


class TestThrustStepAcc(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = AirgapFluxNormalizer()
        self.readings = _build_readings(8)
        self.profile = self.norm.normalize_readings("SEC-T1", self.readings)

    def test_micro_batch_matches_full_batch_gradient_step(self) -> None:
        full_acc = ThrustGradientAccumulator(initial_version=1)
        full_buf = full_acc.compute_micro_buffer(
            self.profile.standardized_features,
            self.readings,
            control_version=1,
        )
        full_state, full_audit = full_acc.apply_buffer(full_buf, mean_speed_mps=96.0)

        micro_acc = ThrustGradientAccumulator(initial_version=1)
        parts = [
            micro_acc.compute_micro_buffer(
                self.profile.standardized_features[i : i + 2],
                self.readings[i : i + 2],
                control_version=1,
            )
            for i in range(0, len(self.readings), 2)
        ]
        merged_buf = micro_acc.merge_buffers(parts)
        micro_state, micro_audit = micro_acc.apply_buffer(merged_buf, mean_speed_mps=96.0)

        self.assertEqual(full_state.weights, micro_state.weights)
        self.assertEqual(full_state.bias, micro_state.bias)
        self.assertEqual(full_audit.raw_grad_norm, micro_audit.raw_grad_norm)

    def test_shuffled_micro_buffers_produce_identical_weights(self) -> None:
        pairs = list(zip(self.profile.standardized_features, self.readings))
        random.Random(41).shuffle(pairs)
        shuf_feats = [p[0] for p in pairs]
        shuf_reads = [p[1] for p in pairs]

        t_ref = ThrustGradientAccumulator(initial_version=1)
        buf_ref = t_ref.compute_micro_buffer(self.profile.standardized_features, self.readings, control_version=1)
        s_ref, _ = t_ref.apply_buffer(buf_ref, mean_speed_mps=90.0)

        t_shuf = ThrustGradientAccumulator(initial_version=1)
        single_bufs = [
            t_shuf.compute_micro_buffer([f], [r], control_version=1)
            for f, r in zip(shuf_feats, shuf_reads)
        ]
        s_shuf, _ = t_shuf.apply_buffer(t_shuf.merge_buffers(single_bufs), mean_speed_mps=90.0)
        self.assertEqual(s_ref.weights, s_shuf.weights)
        self.assertEqual(s_ref.bias, s_shuf.bias)

    def test_l2_norm_cap_clips_exploding_gradient(self) -> None:
        cfg = StepConfig(base_lr=0.05, l2_norm_cap=1.5)
        trainer = ThrustGradientAccumulator(config=cfg, initial_version=1)
        extreme_readings = [
            StatorReading(
                reading_id="EXT-1",
                sector_id="SEC-X",
                substation_id="SUB-1",
                event_ts_ms=1_000_000,
                airgap_mm=10.0,
                id_current_a=410.0,
                iq_current_a=680.0,
                stator_temp_c=60.0,
                speed_mps=90.0,
                measured_thrust_n=300_000.0,
            )
        ]
        buf = trainer.compute_micro_buffer([(2.0, -1.5, 3.0, 1.0)], extreme_readings, control_version=1)
        _, audit = trainer.apply_buffer(buf, mean_speed_mps=90.0)
        self.assertTrue(audit.was_clipped)
        self.assertGreater(audit.raw_grad_norm, 1.5)
        self.assertAlmostEqual(audit.clipped_grad_norm, 1.5, places=9)

    def test_speed_band_decay_reduces_high_speed_lr(self) -> None:
        cfg = StepConfig(base_lr=0.04, speed_band_decay=0.8, high_speed_band_mps=80.0)
        trainer = ThrustGradientAccumulator(config=cfg)
        lr_low = trainer.compute_speed_band_lr(40.0)
        lr_mid = trainer.compute_speed_band_lr(100.0)
        lr_high = trainer.compute_speed_band_lr(180.0)
        self.assertAlmostEqual(lr_low, 0.04, places=12)
        self.assertAlmostEqual(lr_mid, 0.032, places=12)
        self.assertAlmostEqual(lr_high, 0.0256, places=12)

    def test_stale_control_version_rejected_by_accumulator(self) -> None:
        trainer = ThrustGradientAccumulator(initial_version=3)
        with self.assertRaises(StaleControlVersionError):
            trainer.compute_micro_buffer(
                self.profile.standardized_features,
                self.readings,
                control_version=2,
            )
        stale_buf = trainer.empty_buffer(control_version=1)
        with self.assertRaises(StaleControlVersionError):
            trainer.apply_buffer(stale_buf)

    def test_reset_to_checkpoint_discards_pending_gradients(self) -> None:
        trainer = ThrustGradientAccumulator(initial_version=1)
        trainer.accumulate_profile(self.profile, self.readings, attenuation_weight=1.0, control_version=1)
        self.assertEqual(trainer.pending_buffer.sample_count, 8)
        trainer.reset_to_checkpoint(control_version=1, weights=(0.1, 0.2, 0.3, 0.4), bias=47.0)
        self.assertEqual(trainer.pending_buffer.sample_count, 0)
        self.assertEqual(trainer.state.weights, (0.1, 0.2, 0.3, 0.4))
        self.assertEqual(trainer.state.bias, 47.0)


if __name__ == "__main__":
    unittest.main()
