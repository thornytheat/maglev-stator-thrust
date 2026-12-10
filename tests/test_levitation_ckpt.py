"""Tests for levitation_ckpt SQLite WAL concurrency, idempotency, retraction, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from maglev_stator_thrust.eddy_drift_fence import SectorDriftDecision, VersionFenceViolation
from maglev_stator_thrust.levitation_ckpt import (
    IdempotencyDigestMismatch,
    LevitationCheckpointStore,
    OptimisticLockConflict,
)
from maglev_stator_thrust.pipeline import StatorPropulsionPipeline
from maglev_stator_thrust.propulsion_probe import PropulsionParityProbe
from maglev_stator_thrust.stator_seg_reduce import ReducedSectorThrust
from maglev_stator_thrust.thrust_step_acc import ThrustModelState


def _dummy_state(ver: int, bias: float = 48.2) -> ThrustModelState:
    return ThrustModelState(
        control_version=ver,
        weights=(0.16, 0.34, 0.94, -0.11),
        bias=bias,
        accumulated_samples=4,
        effective_lr=0.017,
        last_grad_norm=0.42,
        clipped_steps=0,
    )


def _dummy_sector(sid: str = "SEC-01", thrust: float = 96_000.0) -> ReducedSectorThrust:
    return ReducedSectorThrust(
        sector_id=sid,
        active_count=2,
        total_thrust_n=thrust,
        mean_thrust_n=thrust / 2.0,
        weighted_thrust_n=thrust / 2.0,
        mean_airgap_mm=10.0,
        mean_speed_mps=94.0,
        peak_stator_temp_c=62.5,
        flux_energy_j=88.0,
        exact_thrust_ratio=str(int(thrust)),
        exact_weighted_ratio=str(int(thrust / 2)),
    )


class TestLevitationCkpt(unittest.TestCase):
    def test_optimistic_concurrency_and_idempotent_commit(self) -> None:
        store = LevitationCheckpointStore(":memory:")
        try:
            res1 = store.commit_checkpoint(
                batch_key="cycle_alpha_01",
                expected_version=1,
                digest="digest-aaa",
                model_state=_dummy_state(2),
                reduced_sectors=[_dummy_sector("SEC-01")],
                sector_payloads={"SEC-01": "[]"},
                drift_decisions=(),
            )
            self.assertTrue(res1.accepted)
            self.assertFalse(res1.idempotent_replay)
            self.assertEqual(res1.version, 2)

            replay = store.commit_checkpoint(
                batch_key="cycle_alpha_01",
                expected_version=1,
                digest="digest-aaa",
                model_state=_dummy_state(2),
                reduced_sectors=[_dummy_sector("SEC-01")],
                sector_payloads={"SEC-01": "[]"},
                drift_decisions=(),
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version, 2)

            with self.assertRaises(OptimisticLockConflict):
                store.commit_checkpoint(
                    batch_key="cycle_beta_02",
                    expected_version=1,
                    digest="digest-bbb",
                    model_state=_dummy_state(3),
                    reduced_sectors=[_dummy_sector("SEC-02")],
                    sector_payloads={"SEC-02": "[]"},
                    drift_decisions=(),
                )
        finally:
            store.close()

    def test_idempotency_divergent_digest_rejected(self) -> None:
        store = LevitationCheckpointStore(":memory:")
        try:
            store.commit_checkpoint(
                batch_key="cycle_same_key",
                expected_version=1,
                digest="digest-v1",
                model_state=_dummy_state(2),
                reduced_sectors=[_dummy_sector()],
                sector_payloads={"SEC-01": "[]"},
                drift_decisions=(),
            )
            with self.assertRaises(IdempotencyDigestMismatch):
                store.commit_checkpoint(
                    batch_key="cycle_same_key",
                    expected_version=1,
                    digest="digest-v2-mutated",
                    model_state=_dummy_state(2),
                    reduced_sectors=[_dummy_sector()],
                    sector_payloads={"SEC-01": "[]"},
                    drift_decisions=(),
                )
        finally:
            store.close()

    def test_wal_file_persistence_and_eddy_holds_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "levitation.sqlite3")
            store = LevitationCheckpointStore(db_file)
            try:
                hold = SectorDriftDecision(
                    sector_id="SEC-HOT",
                    control_version=1,
                    anomaly_score=6.2,
                    normalized_risk=0.92,
                    attenuation_weight=0.0,
                    action="quarantine",
                    reason="stator_thermal_excursion",
                )
                store.commit_checkpoint(
                    batch_key="cycle_wal_01",
                    expected_version=1,
                    digest="digest-wal",
                    model_state=_dummy_state(2),
                    reduced_sectors=[_dummy_sector("SEC-HOT")],
                    sector_payloads={"SEC-HOT": "[]"},
                    drift_decisions=[hold],
                )
            finally:
                store.close()

            reopened = LevitationCheckpointStore(db_file)
            try:
                self.assertEqual(reopened.get_active_checkpoint().version, 2)
                holds = reopened.list_eddy_holds()
                self.assertEqual(len(holds), 1)
                self.assertEqual(holds[0].sector_id, "SEC-HOT")
                self.assertEqual(holds[0].action, "quarantine")
            finally:
                reopened.close()

    def test_segment_retraction_marks_row_and_updates_active_list(self) -> None:
        store = LevitationCheckpointStore(":memory:")
        try:
            store.commit_checkpoint(
                batch_key="cycle_ret_01",
                expected_version=1,
                digest="digest-ret",
                model_state=_dummy_state(2),
                reduced_sectors=[_dummy_sector("SEC-01"), _dummy_sector("SEC-02")],
                sector_payloads={"SEC-01": "[]", "SEC-02": "[]"},
                drift_decisions=(),
            )
            self.assertEqual(len(store.list_segment_batches(include_retracted=False)), 2)
            rec = store.mark_segment_retracted("cycle_ret_01", "SEC-02")
            self.assertTrue(rec.retracted)
            remaining = store.list_segment_batches(include_retracted=False)
            self.assertEqual([s.sector_id for s in remaining], ["SEC-01"])
        finally:
            store.close()

    def test_rollback_and_retraction_isolate_downstream_state(self) -> None:
        cutoff = 1_733_740_860_000
        probe = PropulsionParityProbe()
        readings = probe.generate_guideway_telemetry(16, seed=17, cutoff_ts_ms=cutoff)
        pipe = StatorPropulsionPipeline(":memory:")
        try:
            c1 = pipe.commit_batch("cycle_iso_01", 1, cutoff, readings[:8], batch_size=2)
            w_after_c1 = tuple(c1["model_state"]["weights"])
            c2 = pipe.commit_batch("cycle_iso_02", c1["active_version"], cutoff, readings[8:], batch_size=2)

            retract = pipe.retract_sector("cycle_iso_02", "SEC-GUIDE-01")
            self.assertTrue(retract["exact_match_after_rebuild"])
            self.assertGreater(retract["removed_count"], 0)

            rb = pipe.rollback(target_version=c1["active_version"])
            self.assertEqual(rb["active_version"], c1["active_version"])
            self.assertEqual(tuple(rb["model_state"]["weights"]), w_after_c1)
            self.assertIn(c2["active_version"], rb["revoked_versions"])

            with self.assertRaises(VersionFenceViolation):
                pipe.fence.verify_version(c2["active_version"])
            self.assertEqual(pipe.trainer.state.control_version, c1["active_version"])
            self.assertEqual(pipe.trainer.pending_buffer.sample_count, 0)
        finally:
            pipe.close()

    def test_invalid_rollback_target_raises_value_error(self) -> None:
        store = LevitationCheckpointStore(":memory:")
        try:
            with self.assertRaises(ValueError):
                store.rollback_to_version(99)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
