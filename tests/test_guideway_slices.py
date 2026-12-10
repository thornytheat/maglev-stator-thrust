"""Tests for guideway_slices causal cutoff, masking, and canonical ordering."""

from __future__ import annotations

import math
import random
import unittest

from maglev_stator_thrust.guideway_slices import (
    GuidewaySliceEngine,
    SlicePolicy,
    StatorReading,
)


def _make_reading(
    rid: str,
    sector: str = "SEC-A",
    sub: str = "SUB-01",
    ts: int = 1_000_000,
    airgap: float = 9.9,
    thrust: float = 48_000.0,
    coasting: bool = False,
    padding: bool = False,
    valid: bool = True,
) -> StatorReading:
    return StatorReading(
        reading_id=rid,
        sector_id=sector,
        substation_id=sub,
        event_ts_ms=ts,
        airgap_mm=airgap,
        id_current_a=410.0,
        iq_current_a=685.0,
        stator_temp_c=62.0,
        speed_mps=94.0,
        measured_thrust_n=thrust,
        coasting_flag=coasting,
        is_padding=padding,
        sensor_valid=valid,
        control_epoch=1,
    )


class TestGuidewaySlices(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = GuidewaySliceEngine()
        self.cutoff = 1_000_000
        self.policy = SlicePolicy(cutoff_ts_ms=self.cutoff, window_span_ms=60_000)

    def test_causal_headway_rejects_future_timestamps(self) -> None:
        readings = [
            _make_reading("R1", ts=self.cutoff - 5_000),
            _make_reading("R2", ts=self.cutoff),
            _make_reading("R3_FUTURE", ts=self.cutoff + 1),
            _make_reading("R4_FUTURE", ts=self.cutoff + 10_000),
        ]
        active, diag = self.engine.filter_active_readings(readings, self.policy)
        self.assertEqual([r.reading_id for r in active], ["R1", "R2"])
        self.assertEqual(diag.dropped_future, 2)
        self.assertEqual(diag.active_count, 2)

    def test_padding_and_coasting_mask_zero_contribution(self) -> None:
        readings = [
            _make_reading("R_OK", ts=self.cutoff - 1_000, thrust=47_500.0),
            _make_reading("R_PAD", ts=self.cutoff - 900, thrust=99_999.0, padding=True),
            _make_reading("R_COAST", ts=self.cutoff - 800, thrust=120.0, coasting=True),
            _make_reading("R_BAD", ts=self.cutoff - 700, thrust=88_000.0, valid=False),
        ]
        active, diag = self.engine.filter_active_readings(readings, self.policy)
        self.assertEqual([r.reading_id for r in active], ["R_OK"])
        self.assertEqual(diag.dropped_padding, 1)
        self.assertEqual(diag.dropped_coasting, 1)
        self.assertEqual(diag.dropped_invalid, 1)

    def test_stale_window_and_physical_bounds_filtering(self) -> None:
        readings = [
            _make_reading("R_OLD", ts=self.cutoff - 60_001),
            _make_reading("R_NAN", ts=self.cutoff - 1_000, airgap=math.nan),
            _make_reading("R_GAP_LOW", ts=self.cutoff - 1_000, airgap=0.5),
            _make_reading("R_GOOD", ts=self.cutoff - 500, airgap=10.1),
        ]
        active, diag = self.engine.filter_active_readings(readings, self.policy)
        self.assertEqual([r.reading_id for r in active], ["R_GOOD"])
        self.assertEqual(diag.dropped_stale_window, 1)
        self.assertEqual(diag.dropped_invalid, 2)

    def test_canonical_ordering_and_digest_order_invariance(self) -> None:
        base = [
            _make_reading("R1", sector="SEC-B", sub="SUB-02", ts=self.cutoff - 400),
            _make_reading("R2", sector="SEC-A", sub="SUB-01", ts=self.cutoff - 200),
            _make_reading("R3", sector="SEC-A", sub="SUB-02", ts=self.cutoff - 300),
            _make_reading("R4", sector="SEC-B", sub="SUB-01", ts=self.cutoff - 500),
        ]
        shuffled = list(base)
        random.Random(13).shuffle(shuffled)
        segs_a = self.engine.slice_by_sector(base, self.policy)
        segs_b = self.engine.slice_by_sector(shuffled, self.policy)
        self.assertEqual([s.sector_id for s in segs_a], ["SEC-A", "SEC-B"])
        self.assertEqual([s.canonical_digest for s in segs_a], [s.canonical_digest for s in segs_b])
        self.assertEqual(
            self.engine.compute_canonical_digest(base),
            self.engine.compute_canonical_digest(shuffled),
        )

    def test_duplicate_reading_ids_deduplicated_deterministically(self) -> None:
        r1 = _make_reading("DUP-1", ts=self.cutoff - 100)
        readings = [r1, r1, _make_reading("UNIQ-2", ts=self.cutoff - 50)]
        active, diag = self.engine.filter_active_readings(readings, self.policy)
        self.assertEqual(len(active), 2)
        self.assertEqual(diag.dropped_duplicate_id, 1)

    def test_partition_plan_and_masked_slot_injection(self) -> None:
        base = [_make_reading(f"R-{idx}", ts=self.cutoff - 1000 - idx) for idx in range(5)]
        plan = self.engine.partition_readings(base, batch_size=2)
        self.assertEqual([len(p) for p in plan.partitions], [2, 2, 1])

        injected = self.engine.inject_masked_slots(
            base,
            cutoff_ts_ms=self.cutoff,
            padding_count=2,
            coasting_count=1,
            future_count=1,
        )
        active, diag = self.engine.filter_active_readings(injected, self.policy)
        self.assertEqual(len(active), 5)
        self.assertEqual(diag.dropped_padding, 2)
        self.assertEqual(diag.dropped_coasting, 1)
        self.assertEqual(diag.dropped_future, 1)


if __name__ == "__main__":
    unittest.main()
