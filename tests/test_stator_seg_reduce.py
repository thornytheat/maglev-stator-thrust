"""Tests for stator_seg_reduce exact micro-newton reduction and retraction."""

from __future__ import annotations

import random
import unittest

from maglev_stator_thrust.guideway_slices import StatorReading
from maglev_stator_thrust.stator_seg_reduce import ExactSegmentReducer


def _make_sample(
    rid: str,
    sector: str,
    thrust: float,
    airgap: float = 9.95,
    temp: float = 62.0,
    padding: bool = False,
    coasting: bool = False,
) -> StatorReading:
    return StatorReading(
        reading_id=rid,
        sector_id=sector,
        substation_id="SUB-01",
        event_ts_ms=1_000_000,
        airgap_mm=airgap,
        id_current_a=412.0,
        iq_current_a=688.0,
        stator_temp_c=temp,
        speed_mps=95.0,
        measured_thrust_n=thrust,
        coasting_flag=coasting,
        is_padding=padding,
        sensor_valid=True,
    )


class TestStatorSegReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = ExactSegmentReducer()
        self.samples = [
            _make_sample(f"S-{i:02d}", f"SEC-{(i % 3) + 1}", 47_500.123456 + i * 137.654321, 9.7 + (i % 5) * 0.12)
            for i in range(12)
        ]

    def test_single_micro_full_shuffled_exact_invariance(self) -> None:
        full_res = self.reducer.finalize(self.reducer.reduce_readings(self.samples))

        single_acc = self.reducer.merge_many(
            (self.reducer.reduce_single(item, sector_id="ALL") for item in self.samples),
            sector_id="ALL",
        )
        single_res = self.reducer.finalize(single_acc)

        shuffled = list(self.samples)
        random.Random(99).shuffle(shuffled)
        micro_accs = [
            self.reducer.reduce_readings(shuffled[i : i + 3], sector_id="ALL")
            for i in range(0, len(shuffled), 3)
        ]
        micro_res = self.reducer.finalize(self.reducer.merge_many(micro_accs, sector_id="ALL"))

        self.assertEqual(full_res.exact_thrust_ratio, single_res.exact_thrust_ratio)
        self.assertEqual(full_res.exact_thrust_ratio, micro_res.exact_thrust_ratio)
        self.assertEqual(full_res.exact_weighted_ratio, single_res.exact_weighted_ratio)
        self.assertEqual(full_res.exact_weighted_ratio, micro_res.exact_weighted_ratio)
        self.assertEqual(full_res.total_thrust_n, micro_res.total_thrust_n)

    def test_padding_and_coasting_slots_contribute_zero(self) -> None:
        clean_res = self.reducer.finalize(self.reducer.reduce_readings(self.samples))
        noisy = list(self.samples) + [
            _make_sample("PAD-X", "SEC-1", 999_999.0, padding=True),
            _make_sample("COAST-X", "SEC-2", 55_555.0, coasting=True),
        ]
        noisy_res = self.reducer.finalize(self.reducer.reduce_readings(noisy))
        self.assertEqual(clean_res.active_count, noisy_res.active_count)
        self.assertEqual(clean_res.exact_thrust_ratio, noisy_res.exact_thrust_ratio)
        self.assertEqual(clean_res.exact_weighted_ratio, noisy_res.exact_weighted_ratio)

    def test_multi_sector_partition_merge_exact_parity(self) -> None:
        by_sector: dict[str, list[StatorReading]] = {}
        for item in self.samples:
            by_sector.setdefault(item.sector_id, []).append(item)
        sec_accs = [
            self.reducer.reduce_readings(items, sector_id=sec)
            for sec, items in sorted(by_sector.items())
        ]
        merged = self.reducer.finalize(self.reducer.merge_many(sec_accs, sector_id="ALL"))
        direct = self.reducer.finalize(self.reducer.reduce_readings(self.samples, sector_id="ALL"))
        self.assertEqual(merged.exact_thrust_ratio, direct.exact_thrust_ratio)
        self.assertEqual(merged.exact_weighted_ratio, direct.exact_weighted_ratio)

    def test_exact_late_segment_retraction_restores_clean_state(self) -> None:
        keep = self.samples[:8]
        late_faulty = self.samples[8:]
        full_acc = self.reducer.reduce_readings(self.samples, sector_id="ALL")
        retracted_acc, delta = self.reducer.retract_readings(
            full_acc,
            late_faulty,
            remaining_peak_temp_c=max(r.stator_temp_c for r in keep),
        )
        expected_acc = self.reducer.reduce_readings(keep, sector_id="ALL")
        self.assertEqual(delta.removed_count, 4)
        self.assertEqual(retracted_acc.thrust_sum_un, expected_acc.thrust_sum_un)
        self.assertEqual(
            self.reducer.finalize(retracted_acc).exact_weighted_ratio,
            self.reducer.finalize(expected_acc).exact_weighted_ratio,
        )

    def test_duplicate_reading_id_across_merge_rejected(self) -> None:
        acc1 = self.reducer.reduce_single(self.samples[0], sector_id="ALL")
        acc2 = self.reducer.reduce_single(self.samples[0], sector_id="ALL")
        with self.assertRaises(ValueError):
            self.reducer.merge_two(acc1, acc2, sector_id="ALL")

    def test_empty_accumulator_finalizes_cleanly(self) -> None:
        empty = self.reducer.empty_accumulator("SEC-ZERO")
        res = self.reducer.finalize(empty)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.total_thrust_n, 0.0)
        self.assertEqual(res.exact_thrust_ratio, "0")


if __name__ == "__main__":
    unittest.main()
