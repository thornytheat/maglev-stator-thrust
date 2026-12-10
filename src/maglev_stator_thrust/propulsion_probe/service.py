"""Execution-topology parity verifier and tracemalloc linear-memory probe."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from ..airgap_flux_norm.service import AirgapFluxNormalizer
from ..eddy_drift_fence.service import EddyDriftFence
from ..guideway_slices.contracts import SlicePolicy, StatorReading
from ..guideway_slices.service import GuidewaySliceEngine
from ..stator_seg_reduce.service import ExactSegmentReducer
from ..thrust_step_acc.service import ThrustGradientAccumulator
from .contracts import LinearMemoryReport, MemoryProbePoint, ParityScenarioResult, ParitySuiteReport


class PropulsionParityProbe:
    """Verifies exact numerical invariance across batching layouts and O(N) memory scaling."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tolerance = tolerance
        self._slicer = GuidewaySliceEngine()
        self._normalizer = AirgapFluxNormalizer()
        self._reducer = ExactSegmentReducer()

    def generate_guideway_telemetry(
        self,
        count: int,
        seed: int = 42,
        cutoff_ts_ms: int = 1_733_740_860_000,
        sector_count: int = 4,
    ) -> tuple[StatorReading, ...]:
        """Generate deterministic synthetic long-stator guideway substation readings."""
        rng = random.Random(seed)
        readings: list[StatorReading] = []
        for idx in range(count):
            sec_idx = (idx % sector_count) + 1
            sub_idx = (idx % 6) + 1
            airgap = round(9.6 + rng.uniform(0.0, 0.8), 4)
            id_c = round(405.0 + rng.uniform(-12.0, 15.0), 3)
            iq_c = round(675.0 + rng.uniform(-20.0, 28.0), 3)
            temp_c = round(59.0 + rng.uniform(0.0, 7.5), 3)
            speed = round(88.0 + rng.uniform(0.0, 14.0), 3)
            thrust = round(46_500.0 + (iq_c - 675.0) * 42.0 - abs(airgap - 10.0) * 850.0 + rng.uniform(-45.0, 45.0), 4)
            readings.append(
                StatorReading(
                    f"SYN-{idx:05d}", f"SEC-GUIDE-{sec_idx:02d}", f"SUB-G{sub_idx:02d}",
                    cutoff_ts_ms - 55_000 + (idx * 37) % 50_000,
                    airgap, id_c, iq_c, temp_c, speed, thrust, False, False, True, 1,
                )
            )
        return tuple(readings)

    def _merge_shared_moments(self, chunks: Sequence[Sequence[StatorReading]]) -> tuple:
        channels = (
            ("airgap_mm", lambda r: r.airgap_mm),
            ("id_current_a", lambda r: r.id_current_a),
            ("iq_current_a", lambda r: r.iq_current_a),
            ("stator_temp_c", lambda r: r.stator_temp_c),
        )
        return tuple(
            self._normalizer.merge_many_moments(
                (self._normalizer.compute_channel_moments(name, [fn(r) for r in c]) for c in chunks), name
            )
            for name, fn in channels
        )

    def _run_topology(
        self,
        raw_readings: Sequence[StatorReading],
        policy: SlicePolicy,
        chunk_size: int,
        split_by_sector: bool = False,
    ) -> tuple[int, float, str, tuple[float, float, float, float], float]:
        active_all, _ = self._slicer.filter_active_readings(raw_readings, policy)
        if not active_all:
            return 0, 0.0, "0", (0.15, 0.35, 0.95, -0.10), 48.0

        if split_by_sector:
            chunks = tuple(seg.active_readings for seg in self._slicer.slice_by_sector(raw_readings, policy) if seg.active_readings)
        else:
            chunks = self._slicer.partition_readings(active_all, batch_size=chunk_size).partitions

        shared_moments = self._merge_shared_moments(chunks)
        reduced_all = self._reducer.finalize(
            self._reducer.merge_many((self._reducer.reduce_readings(c, sector_id="ALL") for c in chunks), sector_id="ALL")
        )
        sector_reduced = [
            self._reducer.finalize(self._reducer.reduce_segment(seg))
            for seg in self._slicer.slice_by_sector(raw_readings, policy)
        ]
        drift = EddyDriftFence(active_version=1).evaluate_sectors(sector_reduced, control_version=1)

        trainer = ThrustGradientAccumulator(initial_version=1)
        buffers = []
        for chunk in chunks:
            ordered = sorted(chunk, key=lambda r: r.canonical_key())
            profile = self._normalizer.normalize_readings("CHUNK", ordered, shared_moments=shared_moments)
            sample_w = [drift.attenuation_map.get(r.sector_id, 1.0) for r in ordered]
            buffers.append(trainer.compute_micro_buffer(profile.standardized_features, ordered, sample_w, control_version=1))
        state, _ = trainer.apply_buffer(trainer.merge_buffers(buffers), mean_speed_mps=reduced_all.mean_speed_mps)
        return reduced_all.active_count, reduced_all.total_thrust_n, reduced_all.exact_thrust_ratio, state.weights, state.bias

    def run_parity_suite(
        self,
        readings: Sequence[StatorReading],
        cutoff_ts_ms: int,
        micro_batch_size: int = 3,
        shuffle_seed: int = 19,
    ) -> ParitySuiteReport:
        """Verify invariance across single, micro, full, shuffled, multi-sector, and padded runs."""
        policy = SlicePolicy(cutoff_ts_ms=cutoff_ts_ms, window_span_ms=60_000)
        base = list(readings)
        shuffled = list(base)
        random.Random(shuffle_seed).shuffle(shuffled)
        padded = list(self._slicer.inject_masked_slots(shuffled, cutoff_ts_ms, padding_count=3, coasting_count=2, future_count=2))

        ref_cnt, ref_thrust, ref_ratio, ref_w, ref_b = self._run_topology(base, policy, max(1, len(base)), False)
        specs = (
            ("full_batch", base, max(1, len(base)), False),
            ("single_item", base, 1, False),
            ("micro_batch", base, micro_batch_size, False),
            ("shuffled", shuffled, micro_batch_size, False),
            ("multi_sector", shuffled, max(1, len(shuffled)), True),
            ("padded_coasting", padded, micro_batch_size, False),
        )

        results: list[ParityScenarioResult] = []
        worst = 0.0
        for name, data, chunk_sz, by_sec in specs:
            cnt, thrust, ratio, weights, bias = self._run_topology(data, policy, chunk_sz, by_sec)
            max_diff = max([abs(thrust - ref_thrust), abs(bias - ref_b), *(abs(w - rw) for w, rw in zip(weights, ref_w))])
            worst = max(worst, max_diff)
            ratio_match = ratio == ref_ratio and cnt == ref_cnt
            results.append(
                ParityScenarioResult(name, cnt, thrust, ratio, weights, bias, max_diff, ratio_match, ratio_match and max_diff <= self._tolerance)
            )
        return ParitySuiteReport("full_batch", self._tolerance, all(r.passed for r in results), worst, tuple(results))

    def run_linear_memory_probe(
        self,
        sizes: Sequence[int] = (120, 360, 1080),
        chunk_size: int = 32,
    ) -> LinearMemoryReport:
        """Measure peak tracemalloc footprint across ascending volumes to guard O(N) scaling."""
        points: list[MemoryProbePoint] = []
        cutoff = 1_733_740_860_000
        policy = SlicePolicy(cutoff_ts_ms=cutoff, window_span_ms=60_000)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            for size in sizes:
                dataset = self.generate_guideway_telemetry(size, seed=77, cutoff_ts_ms=cutoff)
                tracemalloc.reset_peak()
                start_ns = time.perf_counter_ns()
                acc = self._reducer.empty_accumulator("ALL")
                for off in range(0, len(dataset), chunk_size):
                    active, _ = self._slicer.filter_active_readings(dataset[off : off + chunk_size], policy)
                    acc = self._reducer.merge_two(acc, self._reducer.reduce_readings(active, sector_id="ALL"), sector_id="ALL")
                _ = self._reducer.finalize(acc)
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                _, peak_bytes = tracemalloc.get_traced_memory()
                points.append(MemoryProbePoint(size, peak_bytes / 1024.0, elapsed_ms, peak_bytes / max(1, size)))
        finally:
            if not was_tracing:
                tracemalloc.stop()

        peak_max = max((p.peak_kb for p in points), default=0.0)
        if len(points) >= 2 and points[0].peak_kb > 0.0:
            scale_factor = points[-1].item_count / max(1, points[0].item_count)
            mem_factor = points[-1].peak_kb / max(1e-6, points[0].peak_kb)
            growth_ratio = mem_factor / max(1.0, scale_factor)
            is_linear = growth_ratio <= 2.2
        else:
            growth_ratio, is_linear = 1.0, True
        return LinearMemoryReport(tuple(points), peak_max, growth_ratio, is_linear)
