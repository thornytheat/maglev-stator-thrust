"""End-to-end stator propulsion pipeline coordinating slicing, reduction, and checkpoints."""

from __future__ import annotations

import json
import threading
from typing import Any, Sequence

from .airgap_flux_norm.service import AirgapFluxNormalizer
from .eddy_drift_fence.contracts import DriftFenceConfig, VersionFenceViolation
from .eddy_drift_fence.service import EddyDriftFence
from .guideway_slices.contracts import SlicePolicy, StatorReading
from .guideway_slices.service import GuidewaySliceEngine
from .levitation_ckpt.contracts import CommitResult, IdempotencyDigestMismatch, OptimisticLockConflict, RollbackResult
from .levitation_ckpt.service import LevitationCheckpointStore
from .propulsion_probe.service import PropulsionParityProbe
from .stator_seg_reduce.contracts import SegmentAccumulator
from .stator_seg_reduce.service import ExactSegmentReducer
from .thrust_step_acc.contracts import StaleControlVersionError, StepConfig
from .thrust_step_acc.service import ThrustGradientAccumulator


class StatorPropulsionPipeline:
    """Thread-safe coordinator across slicing, normalization, reduction, stepping, and SQLite WAL."""

    def __init__(
        self,
        db_path: str = ":memory:",
        step_config: StepConfig | None = None,
        drift_config: DriftFenceConfig | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._slicer = GuidewaySliceEngine()
        self._normalizer = AirgapFluxNormalizer()
        self._reducer = ExactSegmentReducer()
        self._store = LevitationCheckpointStore(db_path=db_path)
        tip = self._store.get_active_checkpoint()
        self._trainer = ThrustGradientAccumulator(step_config, tip.weights, tip.bias, tip.version)
        revoked = {c.version for c in self._store.list_checkpoints() if c.status == "rolled_back"}
        self._fence = EddyDriftFence(config=drift_config, active_version=tip.version, revoked_versions=revoked)
        self._probe = PropulsionParityProbe()
        self._global_acc, self._ledger_reading_ids = self._rebuild_active_accumulator()

    def close(self) -> None:
        with self._lock:
            self._store.close()

    @property
    def store(self) -> LevitationCheckpointStore:
        return self._store

    @property
    def trainer(self) -> ThrustGradientAccumulator:
        return self._trainer

    @property
    def fence(self) -> EddyDriftFence:
        return self._fence

    @property
    def reducer(self) -> ExactSegmentReducer:
        return self._reducer

    def _parse_readings(self, raw_readings: Sequence[StatorReading | dict[str, Any]]) -> list[StatorReading]:
        parsed: list[StatorReading] = []
        for item in raw_readings:
            if isinstance(item, StatorReading):
                parsed.append(item)
            elif isinstance(item, dict):
                parsed.append(StatorReading.from_dict(item))
            else:
                raise TypeError(f"unsupported reading type: {type(item).__name__}")
        return parsed

    def _rebuild_active_accumulator(self) -> tuple[SegmentAccumulator, set[str]]:
        """Rebuild the global accumulator from active segment claims.

        Each reading_id is accounted exactly once: segments are replayed in
        (version, sector_id) order and the first claim wins, so ledgers containing
        cross-sector duplicate frames heal deterministically instead of crashing.
        Returns the accumulator plus the set of accounted reading_ids.
        """
        acc = self._reducer.empty_accumulator("ALL")
        accounted: set[str] = set()
        for seg_rec in self._store.list_segment_batches(include_retracted=False):
            readings = [StatorReading.from_dict(r) for r in json.loads(seg_rec.payload_json)]
            fresh = [r for r in readings if r.reading_id not in accounted]
            if not fresh:
                continue
            accounted.update(r.reading_id for r in fresh)
            acc = self._reducer.merge_two(acc, self._reducer.reduce_readings(fresh, sector_id="ALL"), sector_id="ALL")
        return acc, accounted

    def _merge_chunk_moments(self, chunks: Sequence[Sequence[StatorReading]]) -> tuple:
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

    def _compute_batch_step(
        self,
        accounted_readings: Sequence[StatorReading],
        control_version: int,
        batch_size: int,
        base_weights: tuple[float, float, float, float],
        base_bias: float,
        fence: EddyDriftFence,
    ) -> tuple:
        """Deterministic commit step over the accounted (deduplicated) reading set.

        Chunking is result-invariant (shared moments + per-sample quantization), so the
        same helper reproduces a commit's exact outcome during live commits and during
        post-retraction history replay.
        """
        chunks = self._slicer.partition_readings(accounted_readings, batch_size=max(1, batch_size)).partitions
        shared_moments = self._merge_chunk_moments(chunks) if chunks else None
        batch_acc = (
            self._reducer.merge_many((self._reducer.reduce_readings(c, sector_id="ALL") for c in chunks), sector_id="ALL")
            if chunks else self._reducer.empty_accumulator("ALL")
        )
        batch_reduced = self._reducer.finalize(batch_acc)

        grouped: dict[str, list[StatorReading]] = {}
        for reading in accounted_readings:
            grouped.setdefault(reading.sector_id, []).append(reading)
        sector_reduced = [
            self._reducer.finalize(self._reducer.reduce_readings(grouped[sid], sector_id=sid))
            for sid in sorted(grouped)
        ]
        drift = fence.evaluate_sectors(sector_reduced, control_version=control_version)

        staged = ThrustGradientAccumulator(self._trainer.config, base_weights, base_bias, control_version)
        buffers = []
        for chunk in chunks:
            ordered = sorted(chunk, key=lambda r: r.canonical_key())
            profile = self._normalizer.normalize_readings("CHUNK", ordered, shared_moments=shared_moments)
            sample_w = [drift.attenuation_map.get(r.sector_id, 1.0) for r in ordered]
            buffers.append(staged.compute_micro_buffer(profile.standardized_features, ordered, sample_w, control_version))
        cand_state, step_audit = staged.apply_buffer(staged.merge_buffers(buffers), batch_reduced.mean_speed_mps)
        return cand_state, step_audit, batch_reduced, drift, sector_reduced, batch_acc

    def _replay_committed_steps(self) -> tuple:
        """Replay gradient steps over currently accounted claims, in commit order.

        Returns (weights, bias, accumulated_samples, effective_lr, last_grad_norm,
        clipped_steps, version_states, segment_states) exactly as if only the
        non-retracted reports had been received. version_states/segment_states carry
        the corrected per-version and per-segment accounted views for republishing.
        """
        genesis = self._store.get_checkpoint(1)
        if genesis is None:
            raise RuntimeError("levitation_versions is missing the genesis checkpoint")
        weights, bias = genesis.weights, genesis.bias
        applied = 0
        eff_lr = self._trainer.config.base_lr
        last_norm = 0.0
        clipped = 0
        version_states: list[tuple] = []
        segment_states: list[tuple] = []

        segs_by_version: dict[int, list] = {}
        for rec in self._store.list_segment_batches(include_retracted=False):
            segs_by_version.setdefault(rec.version, []).append(rec)

        seen: set[str] = set()
        for ckpt in self._store.list_checkpoints():
            if ckpt.status != "committed" or ckpt.version == 1:
                continue
            version_readings: list[StatorReading] = []
            for rec in sorted(segs_by_version.get(ckpt.version, ()), key=lambda r: r.sector_id):
                for raw in json.loads(rec.payload_json):
                    reading = StatorReading.from_dict(raw)
                    if reading.reading_id in seen:
                        continue
                    seen.add(reading.reading_id)
                    version_readings.append(reading)
            version_readings.sort(key=lambda r: r.canonical_key())
            scratch_fence = EddyDriftFence(config=self._fence.config, active_version=ckpt.parent_version)
            cand_state, step_audit, batch_reduced, _, sector_reduced, _ = self._compute_batch_step(
                version_readings, ckpt.parent_version, 4, weights, bias, scratch_fence
            )
            weights, bias = cand_state.weights, cand_state.bias
            applied += step_audit.applied_samples
            if step_audit.applied_samples:
                eff_lr = step_audit.effective_lr
                last_norm = step_audit.clipped_grad_norm
                clipped += 1 if step_audit.was_clipped else 0
            version_states.append(
                (ckpt.version, weights, bias, batch_reduced.total_thrust_n, batch_reduced.active_count)
            )
            accounted_by_sector = {sec.sector_id: sec for sec in sector_reduced}
            for rec in segs_by_version.get(ckpt.version, ()):
                sec = accounted_by_sector.get(rec.sector_id)
                segment_states.append(
                    (
                        rec.batch_key,
                        rec.sector_id,
                        sec.active_count if sec is not None else 0,
                        sec.exact_thrust_ratio if sec is not None else "0",
                    )
                )
        return weights, bias, applied, eff_lr, last_norm, clipped, version_states, segment_states

    def _rebuild_trainer_from_ledger(self) -> None:
        """Reset the trainer to the exact replay of non-retracted committed history.

        The corrected per-version weights and accounted thrust views are republished
        into the ledger so restarts and rollbacks observe the same authoritative
        state as if only the valid reports had been received.
        """
        tip = self._store.get_active_checkpoint()
        weights, bias, applied, eff_lr, last_norm, clipped, version_states, segment_states = (
            self._replay_committed_steps()
        )
        self._store.republish_committed_states(version_states, segment_states)
        self._trainer.reset_to_checkpoint(
            tip.version, weights, bias, applied,
            effective_lr=eff_lr, last_grad_norm=last_norm, clipped_steps=clipped,
        )

    def commit_batch(
        self,
        batch_key: str,
        expected_version: int,
        cutoff_ts_ms: int,
        raw_readings: Sequence[StatorReading | dict[str, Any]],
        window_span_ms: int = 60_000,
        batch_size: int = 4,
    ) -> dict[str, Any]:
        """Slice, normalize, reduce, drift-gate, step model, and commit atomically.

        A reading_id is accounted exactly once across the whole ledger. Frames already
        accounted by a previously published segment (late re-reports, possibly claiming
        a different sector) are excluded from this batch's accounting but kept in the
        sector's stored claim payload; the commit itself still succeeds for normal
        frames, and the service adjudicates which published claims remain in effect.
        """
        with self._lock:
            readings = self._parse_readings(raw_readings)
            policy = SlicePolicy(cutoff_ts_ms=cutoff_ts_ms, window_span_ms=window_span_ms)
            active_all, diag = self._slicer.filter_active_readings(readings, policy)
            digest = self._slicer.compute_canonical_digest(active_all)

            existing = self._store.get_checkpoint_by_key(batch_key)
            if existing is not None:
                if existing.digest != digest:
                    raise IdempotencyDigestMismatch(f"batch_key={batch_key} replayed with mismatched canonical digest")
                replay = CommitResult(True, True, existing.version, batch_key, "idempotent replay matched existing checkpoint")
                return {
                    "commit": replay.to_dict(),
                    "active_version": self._store.get_active_checkpoint().version,
                    "slice_active_count": diag.active_count,
                    "canonical_digest": digest,
                }

            active_tip = self._store.get_active_checkpoint()
            if expected_version != active_tip.version:
                raise OptimisticLockConflict(f"expected_version={expected_version} != active={active_tip.version}")
            self._fence.verify_version(expected_version)

            fresh_active = [r for r in active_all if r.reading_id not in self._ledger_reading_ids]
            late_duplicates = [r for r in active_all if r.reading_id in self._ledger_reading_ids]

            # Per-sector claim payloads preserve the as-reported active slices (including
            # frames adjudicated to another sector), so a later retraction of the winning
            # segment resurrects the surviving claims exactly.
            claim_segments = self._slicer.slice_by_sector(readings, policy)
            sector_payloads = {
                seg.sector_id: json.dumps([r.to_dict() for r in seg.active_readings], separators=(",", ":"))
                for seg in claim_segments
            }

            cand_state, step_audit, batch_reduced, drift, sector_reduced, batch_acc = self._compute_batch_step(
                fresh_active, expected_version, batch_size,
                self._trainer.state.weights, self._trainer.state.bias, self._fence,
            )

            commit_res = self._store.commit_checkpoint(
                batch_key, expected_version, digest, cand_state, sector_reduced, sector_payloads, drift.decisions
            )
            self._trainer.reset_to_checkpoint(
                commit_res.version, cand_state.weights, cand_state.bias,
                self._trainer.state.accumulated_samples + step_audit.applied_samples,
                effective_lr=step_audit.effective_lr,
                last_grad_norm=step_audit.clipped_grad_norm,
                clipped_steps=self._trainer.state.clipped_steps + (1 if step_audit.was_clipped else 0),
            )
            self._fence.advance_version(commit_res.version)
            self._ledger_reading_ids.update(r.reading_id for r in fresh_active)
            self._global_acc = self._reducer.merge_two(self._global_acc, batch_acc, sector_id="ALL")

            return {
                "commit": commit_res.to_dict(),
                "active_version": commit_res.version,
                "canonical_digest": digest,
                "slice_active_count": diag.active_count,
                "slice_dropped_future": diag.dropped_future,
                "slice_dropped_padding": diag.dropped_padding,
                "slice_dropped_coasting": diag.dropped_coasting,
                "slice_dropped_duplicate_id": diag.dropped_duplicate_id,
                "late_duplicate_ids": sorted({r.reading_id for r in late_duplicates}),
                "attribution_disputes": [
                    {
                        "reading_id": r.reading_id,
                        "claimed_sector_id": r.sector_id,
                        "resolution": "already_accounted_published_segment_retained",
                    }
                    for r in late_duplicates
                ],
                "reduced_batch": batch_reduced.to_dict(),
                "drift_fence": drift.to_dict(),
                "step_audit": step_audit.to_dict(),
                "model_state": self._trainer.state.to_dict(),
            }

    def retract_sector(self, batch_key: str, sector_id: str) -> dict[str, Any]:
        """Retract a late/faulty committed sector and update exact global thrust state.

        The retraction removes the sector's eddy holds, rebuilds the global thrust
        accumulator from surviving claims (frames also claimed by other active segments
        stay accounted), and replays committed history so thrust, model weights, and
        alarms match the state as if only the valid reports had been received.
        """
        with self._lock:
            seg_rec = self._store.mark_segment_retracted(batch_key, sector_id)
            retracted = [StatorReading.from_dict(r) for r in json.loads(seg_rec.payload_json)]
            rebuilt_acc, rebuilt_ids = self._rebuild_active_accumulator()
            disappeared = self._ledger_reading_ids - rebuilt_ids
            gone = [r for r in retracted if r.reading_id in disappeared]
            after_acc, delta = self._reducer.retract_readings(self._global_acc, gone)
            self._global_acc = rebuilt_acc
            self._ledger_reading_ids = rebuilt_ids
            self._rebuild_trainer_from_ledger()
            return {
                "batch_key": batch_key,
                "sector_id": sector_id,
                "retracted_ids": list(delta.retracted_ids),
                "removed_count": delta.removed_count,
                "thrust_delta_n": delta.thrust_delta_n,
                "exact_match_after_rebuild": after_acc.thrust_sum_un == rebuilt_acc.thrust_sum_un,
                "remaining_global_thrust": self._reducer.finalize(self._global_acc).to_dict(),
                "model_state": self._trainer.state.to_dict(),
            }

    def rollback(self, target_version: int) -> dict[str, Any]:
        """Roll back ledger tip and isolate stale downstream trainer, fence, and reducer."""
        with self._lock:
            rb: RollbackResult = self._store.rollback_to_version(target_version)
            self._trainer.reset_to_checkpoint(rb.restored_version, rb.restored_weights, rb.restored_bias, rb.restored_active_count)
            self._fence.apply_rollback_fence(rb.restored_version, rb.invalidated_versions)
            self._global_acc, self._ledger_reading_ids = self._rebuild_active_accumulator()
            return {
                "rollback": rb.to_dict(),
                "active_version": rb.restored_version,
                "revoked_versions": sorted(self._fence.revoked_versions),
                "model_state": self._trainer.state.to_dict(),
                "global_thrust": self._reducer.finalize(self._global_acc).to_dict(),
            }

    def get_versions_state(self) -> dict[str, Any]:
        with self._lock:
            tip = self._store.get_active_checkpoint()
            return {
                "active_version": tip.version,
                "model_state": self._trainer.state.to_dict(),
                "global_thrust": self._reducer.finalize(self._global_acc).to_dict(),
                "revoked_versions": sorted(self._fence.revoked_versions),
                "checkpoints": [c.to_dict() for c in self._store.list_checkpoints()],
                "segment_batches": [s.to_dict() for s in self._store.list_segment_batches()],
                "eddy_holds": [h.to_dict() for h in self._store.list_eddy_holds()],
            }

    def run_fault_replay(self, sample_count: int = 24) -> dict[str, Any]:
        """Run full topology parity, stale-version conflict, retraction, and rollback replay."""
        cutoff = 1_733_740_860_000
        readings = self._probe.generate_guideway_telemetry(sample_count, seed=31, cutoff_ts_ms=cutoff)
        parity = self._probe.run_parity_suite(readings, cutoff_ts_ms=cutoff, micro_batch_size=3)

        replay_pipe = StatorPropulsionPipeline(db_path=":memory:")
        try:
            c1 = replay_pipe.commit_batch("replay_cycle_01", 1, cutoff, readings[:12], batch_size=3)
            c2 = replay_pipe.commit_batch("replay_cycle_02", c1["active_version"], cutoff, readings[12:], batch_size=4)
            stale_rejected = False
            try:
                replay_pipe.commit_batch("replay_stale_03", 1, cutoff, readings[:4])
            except (OptimisticLockConflict, VersionFenceViolation, StaleControlVersionError):
                stale_rejected = True

            # Late re-report of an already-accounted frame under a different sector:
            # the commit is accepted, normal frames are accounted, the duplicate is not.
            dup_frame = readings[0].to_dict() | {"sector_id": "SEC-GUIDE-09"}
            fresh_frame = readings[5].to_dict() | {"reading_id": "SYN-LATE-00001", "sector_id": "SEC-GUIDE-09"}
            c_dup = replay_pipe.commit_batch("replay_cycle_dup", c2["active_version"], cutoff, [dup_frame, fresh_frame])
            dup_state = replay_pipe.get_versions_state()
            dup_ckpt = next(c for c in dup_state["checkpoints"] if c["batch_key"] == "replay_cycle_dup")
            late_dup_adjudicated = (
                c_dup["commit"]["accepted"]
                and c_dup["late_duplicate_ids"] == [readings[0].reading_id]
                and dup_ckpt["active_count"] == 1
            )

            retract_res = replay_pipe.retract_sector("replay_cycle_02", "SEC-GUIDE-01")
            rb_res = replay_pipe.rollback(target_version=c1["active_version"])
            fence_blocked = False
            try:
                replay_pipe.fence.verify_version(c2["active_version"])
            except VersionFenceViolation:
                fence_blocked = True

            return {
                "parity_suite": parity.to_dict(),
                "fault_checks": {
                    "stale_version_rejected": stale_rejected,
                    "late_duplicate_adjudicated": late_dup_adjudicated,
                    "retraction_removed_count": retract_res["removed_count"],
                    "retraction_exact_match": retract_res["exact_match_after_rebuild"],
                    "rollback_restored_version": rb_res["active_version"],
                    "rollback_invalidated_versions": rb_res["rollback"]["invalidated_versions"],
                    "revoked_version_blocked_by_fence": fence_blocked,
                },
                "all_fault_checks_passed": (
                    parity.all_passed and stale_rejected and late_dup_adjudicated
                    and retract_res["exact_match_after_rebuild"] and fence_blocked
                ),
            }
        finally:
            replay_pipe.close()
