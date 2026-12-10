"""Causal headway slicing, mask exclusion, and canonical sector ordering."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from .contracts import (
    SegmentPartitionPlan,
    SliceDiagnostics,
    SlicePolicy,
    SlicedSegment,
    StatorReading,
)


class GuidewaySliceEngine:
    """Slices raw substation telemetry into causal, mask-free canonical segments."""

    def __init__(self, default_window_span_ms: int = 60_000) -> None:
        if default_window_span_ms < 0:
            raise ValueError("default_window_span_ms must be non-negative")
        self._default_window_span_ms = default_window_span_ms

    def is_finite_physical(self, reading: StatorReading, policy: SlicePolicy) -> bool:
        """Check finite floating-point bounds and physical stator telemetry envelope."""
        vals = (
            reading.airgap_mm, reading.id_current_a, reading.iq_current_a,
            reading.stator_temp_c, reading.speed_mps, reading.measured_thrust_n,
        )
        if not all(math.isfinite(val) for val in vals):
            return False
        if not (policy.min_airgap_mm <= reading.airgap_mm <= policy.max_airgap_mm):
            return False
        if abs(reading.id_current_a) > policy.max_abs_current_a or abs(reading.iq_current_a) > policy.max_abs_current_a:
            return False
        if not (policy.min_temp_c <= reading.stator_temp_c <= policy.max_temp_c):
            return False
        if reading.speed_mps < -5.0 or reading.speed_mps > 250.0 or abs(reading.measured_thrust_n) > 500_000.0:
            return False
        return True

    def classify_slot(self, reading: StatorReading, policy: SlicePolicy) -> str:
        """Return 'active' or the specific exclusion reason for a reading slot."""
        if reading.is_padding:
            return "padding"
        if not reading.sensor_valid:
            return "invalid"
        if reading.event_ts_ms > policy.cutoff_ts_ms:
            return "future"
        if policy.window_span_ms > 0 and reading.event_ts_ms < policy.cutoff_ts_ms - policy.window_span_ms:
            return "stale_window"
        if policy.exclude_coasting and reading.coasting_flag:
            return "coasting"
        return "active" if self.is_finite_physical(reading, policy) else "invalid"

    def compute_canonical_digest(self, readings: Sequence[StatorReading]) -> str:
        """Compute an order-invariant SHA-256 digest over canonicalized readings."""
        ordered = sorted(readings, key=lambda item: item.canonical_key())
        rows = [
            [
                r.sector_id, r.substation_id, r.event_ts_ms, r.reading_id,
                round(r.airgap_mm, 6), round(r.id_current_a, 6), round(r.iq_current_a, 6),
                round(r.stator_temp_c, 6), round(r.speed_mps, 6), round(r.measured_thrust_n, 6),
                r.control_epoch,
            ]
            for r in ordered
        ]
        encoded = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def filter_active_readings(
        self,
        readings: Iterable[StatorReading],
        policy: SlicePolicy,
    ) -> tuple[tuple[StatorReading, ...], SliceDiagnostics]:
        """Filter readings by causal headway, masks, and deduplicate by reading_id."""
        raw_list = list(readings)
        candidates: list[StatorReading] = []
        counts = {"future": 0, "stale_window": 0, "padding": 0, "coasting": 0, "invalid": 0}
        for item in raw_list:
            verdict = self.classify_slot(item, policy)
            if verdict == "active":
                candidates.append(item)
            else:
                counts[verdict] += 1

        candidates.sort(key=lambda item: item.canonical_key())
        deduped: list[StatorReading] = []
        seen_ids: set[str] = set()
        dropped_dup = 0
        for item in candidates:
            if item.reading_id in seen_ids:
                dropped_dup += 1
            else:
                seen_ids.add(item.reading_id)
                deduped.append(item)

        diagnostics = SliceDiagnostics(
            input_count=len(raw_list),
            active_count=len(deduped),
            dropped_future=counts["future"],
            dropped_stale_window=counts["stale_window"],
            dropped_padding=counts["padding"],
            dropped_coasting=counts["coasting"],
            dropped_invalid=counts["invalid"],
            dropped_duplicate_id=dropped_dup,
        )
        return tuple(deduped), diagnostics

    def slice_by_sector(
        self,
        readings: Iterable[StatorReading],
        policy: SlicePolicy,
    ) -> tuple[SlicedSegment, ...]:
        """Group and slice readings into deterministic per-sector segments."""
        grouped: dict[str, list[StatorReading]] = {}
        for item in readings:
            grouped.setdefault(item.sector_id, []).append(item)

        segments: list[SlicedSegment] = []
        for sector_id in sorted(grouped):
            active, diag = self.filter_active_readings(grouped[sector_id], policy)
            segments.append(
                SlicedSegment(
                    sector_id=sector_id,
                    cutoff_ts_ms=policy.cutoff_ts_ms,
                    active_readings=active,
                    diagnostics=diag,
                    canonical_digest=self.compute_canonical_digest(active),
                )
            )
        return tuple(segments)

    def partition_readings(
        self,
        readings: Sequence[StatorReading],
        batch_size: int,
        mode: str = "micro_slice",
    ) -> SegmentPartitionPlan:
        """Partition readings into fixed-size micro-slices without altering contents."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        items = tuple(readings)
        chunks = tuple(items[i : i + batch_size] for i in range(0, len(items), batch_size)) if items else ()
        return SegmentPartitionPlan(mode=mode, batch_size=batch_size, partitions=chunks)

    def inject_masked_slots(
        self,
        readings: Sequence[StatorReading],
        cutoff_ts_ms: int,
        padding_count: int = 2,
        coasting_count: int = 1,
        future_count: int = 1,
    ) -> tuple[StatorReading, ...]:
        """Construct a masked stream with padding, coasting, and future slots for parity tests."""
        sector = readings[0].sector_id if readings else "SEC-DEFAULT-01"
        sub = readings[0].substation_id if readings else "SUB-00"
        epoch = readings[0].control_epoch if readings else 1
        augmented = list(readings)

        for idx in range(padding_count):
            augmented.append(
                StatorReading(
                    f"PAD-SLOT-{idx:03d}", sector, sub, cutoff_ts_ms - 500 - idx,
                    0.0, 0.0, 0.0, 0.0, 0.0, 125_000.0, False, True, True, epoch,
                )
            )
        for idx in range(coasting_count):
            augmented.append(
                StatorReading(
                    f"COAST-SLOT-{idx:03d}", sector, sub, cutoff_ts_ms - 300 - idx,
                    10.4, 15.0, 8.0, 55.0, 88.0, 320.0, True, False, True, epoch,
                )
            )
        for idx in range(future_count):
            augmented.append(
                StatorReading(
                    f"FUTURE-SLOT-{idx:03d}", sector, sub, cutoff_ts_ms + 1_000 + idx * 250,
                    9.8, 420.0, 700.0, 64.0, 99.0, 52_000.0, False, False, True, epoch,
                )
            )
        return tuple(augmented)

    def build_default_policy(self, cutoff_ts_ms: int) -> SlicePolicy:
        return SlicePolicy(cutoff_ts_ms=cutoff_ts_ms, window_span_ms=self._default_window_span_ms)
