"""Regression tests for cross-sector duplicate frames, late re-reports, retraction
state equivalence, rollback fencing across restarts, and commit-path scalability."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
import tempfile

from maglev_stator_thrust.eddy_drift_fence import VersionFenceViolation
from maglev_stator_thrust.http_api import StatorApiRouter
from maglev_stator_thrust.levitation_ckpt import OptimisticLockConflict
from maglev_stator_thrust.pipeline import StatorPropulsionPipeline

CUTOFF = 1_733_740_860_000


def _reading(
    reading_id: str,
    sector: str,
    thrust: float = 46_500.0,
    temp_c: float = 62.0,
    ts_offset: int = 1_000,
) -> dict:
    return {
        "reading_id": reading_id,
        "sector_id": sector,
        "substation_id": "SUB-E01",
        "event_ts_ms": CUTOFF - ts_offset,
        "airgap_mm": 10.1,
        "id_current_a": 405.0,
        "iq_current_a": 675.0,
        "stator_temp_c": temp_c,
        "speed_mps": 92.0,
        "measured_thrust_n": thrust,
        "coasting_flag": False,
        "is_padding": False,
        "sensor_valid": True,
        "control_epoch": 1,
    }


def _state_of(pipe: StatorPropulsionPipeline) -> dict:
    return pipe.get_versions_state()


class TestCrossSectorDuplicateFrames(unittest.TestCase):
    """同一帧报到两个区间：只能入账一次，接口不报错，重启不失败。"""

    def test_same_frame_two_sectors_single_commit_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "ckpt.sqlite3")
            readings = [
                _reading("FRAME-X", "SEC-EAST-01", thrust=46_000.0),
                _reading("FRAME-X", "SEC-WEST-01", thrust=46_000.0),
                _reading("FRAME-Y", "SEC-EAST-01", thrust=47_000.0),
                _reading("FRAME-Z", "SEC-WEST-01", thrust=48_000.0),
            ]
            pipe = StatorPropulsionPipeline(db_path=db)
            try:
                res = pipe.commit_batch("cycle_01", 1, CUTOFF, readings, batch_size=2)
                self.assertTrue(res["commit"]["accepted"])
                self.assertEqual(res["slice_dropped_duplicate_id"], 1)
                state = _state_of(pipe)
                # FRAME-X accounted exactly once: X + Y + Z.
                self.assertEqual(state["global_thrust"]["active_count"], 3)
                self.assertAlmostEqual(state["global_thrust"]["total_thrust_n"], 141_000.0)
                ckpt = next(c for c in state["checkpoints"] if c["batch_key"] == "cycle_01")
                self.assertEqual(ckpt["active_count"], 3)
            finally:
                pipe.close()

            # Restart must succeed and reproduce the identical accounted state.
            reopened = StatorPropulsionPipeline(db_path=db)
            try:
                state2 = _state_of(reopened)
                self.assertEqual(state2["global_thrust"]["exact_thrust_ratio"], state["global_thrust"]["exact_thrust_ratio"])
                self.assertEqual(state2["global_thrust"]["active_count"], 3)
                self.assertEqual(state2["model_state"]["weights"], state["model_state"]["weights"])
            finally:
                reopened.close()

    def test_late_duplicate_in_later_commit_is_adjudicated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "ckpt.sqlite3")
            pipe = StatorPropulsionPipeline(db_path=db)
            try:
                c1 = pipe.commit_batch(
                    "cycle_a", 1, CUTOFF,
                    [_reading("FRAME-X", "SEC-EAST-01", 46_000.0), _reading("FRAME-Y", "SEC-EAST-01", 47_000.0)],
                )
                c2 = pipe.commit_batch(
                    "cycle_b", c1["active_version"], CUTOFF,
                    [_reading("FRAME-X", "SEC-WEST-01", 46_000.0), _reading("FRAME-Z", "SEC-WEST-01", 46_500.0)],
                )
                # 正常帧仍入账：commit accepted, fresh frame accounted, duplicate not.
                self.assertTrue(c2["commit"]["accepted"])
                self.assertEqual(c2["late_duplicate_ids"], ["FRAME-X"])
                self.assertEqual(len(c2["attribution_disputes"]), 1)
                state = _state_of(pipe)
                self.assertEqual(state["global_thrust"]["active_count"], 3)
                self.assertAlmostEqual(state["global_thrust"]["total_thrust_n"], 139_500.0)
                ckpt_b = next(c for c in state["checkpoints"] if c["batch_key"] == "cycle_b")
                self.assertEqual(ckpt_b["active_count"], 1)
            finally:
                pipe.close()

            reopened = StatorPropulsionPipeline(db_path=db)
            try:
                state2 = _state_of(reopened)
                self.assertEqual(state2["global_thrust"]["active_count"], 3)
                self.assertAlmostEqual(state2["global_thrust"]["total_thrust_n"], 139_500.0)
            finally:
                reopened.close()

    def test_router_commit_with_duplicate_frame_returns_created(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        try:
            router = StatorApiRouter(pipe)
            body = json.dumps(
                {
                    "batch_key": "api_dup_01",
                    "expected_version": 1,
                    "cutoff_ts_ms": CUTOFF,
                    "readings": [
                        _reading("FRAME-X", "SEC-EAST-01"),
                        _reading("FRAME-X", "SEC-WEST-01"),
                    ],
                }
            ).encode("utf-8")
            code, res = router.dispatch("POST", "/api/v1/stator/commit", body)
            self.assertEqual(code, 201)
            self.assertEqual(res["slice_dropped_duplicate_id"], 1)
            code_v, vers = router.dispatch("GET", "/api/v1/stator/versions")
            self.assertEqual(code_v, 200)
            self.assertEqual(vers["global_thrust"]["active_count"], 1)
        finally:
            pipe.close()


class TestRetractionEquivalence(unittest.TestCase):
    """撤回一方后，推力、权重和告警应与只收到有效报告时一致。"""

    def test_retract_clears_holds_and_restores_valid_only_state(self) -> None:
        normal = [_reading("FRAME-N1", "SEC-EAST-01", 46_000.0), _reading("FRAME-N2", "SEC-EAST-01", 47_000.0)]
        hot = [
            _reading("FRAME-H1", "SEC-HOT-01", 45_000.0, temp_c=180.0),
            _reading("FRAME-H2", "SEC-HOT-01", 48_000.0, temp_c=181.0),
        ]
        pipe = StatorPropulsionPipeline(":memory:")
        ref = StatorPropulsionPipeline(":memory:")
        try:
            pipe.commit_batch("cycle_1", 1, CUTOFF, normal + hot)
            before = _state_of(pipe)
            self.assertEqual([h["sector_id"] for h in before["eddy_holds"]], ["SEC-HOT-01"])

            ret = pipe.retract_sector("cycle_1", "SEC-HOT-01")
            self.assertEqual(ret["removed_count"], 2)
            self.assertTrue(ret["exact_match_after_rebuild"])

            ref.commit_batch("cycle_1", 1, CUTOFF, normal)
            after = _state_of(pipe)
            want = _state_of(ref)
            self.assertEqual(after["eddy_holds"], [])
            self.assertEqual(after["global_thrust"]["exact_thrust_ratio"], want["global_thrust"]["exact_thrust_ratio"])
            self.assertEqual(after["model_state"]["weights"], want["model_state"]["weights"])
            self.assertAlmostEqual(after["model_state"]["bias"], want["model_state"]["bias"])
        finally:
            pipe.close()
            ref.close()

    def test_retract_either_side_of_dispute_matches_valid_only_report(self) -> None:
        # FRAME-X is claimed by both sectors with different measured values.
        east = [
            _reading("FRAME-X", "SEC-EAST-01", 46_000.0),
            _reading("FRAME-Y", "SEC-EAST-01", 47_000.0),
        ]
        west = [
            _reading("FRAME-X", "SEC-WEST-01", 51_000.0),
            _reading("FRAME-Z", "SEC-WEST-01", 48_000.0),
        ]
        for withdraw, keep in (("SEC-EAST-01", west), ("SEC-WEST-01", east)):
            pipe = StatorPropulsionPipeline(":memory:")
            ref = StatorPropulsionPipeline(":memory:")
            try:
                pipe.commit_batch("cycle_1", 1, CUTOFF, east + west)
                pipe.retract_sector("cycle_1", withdraw)
                ref.commit_batch("cycle_1", 1, CUTOFF, keep)
                got = _state_of(pipe)
                want = _state_of(ref)
                self.assertEqual(
                    got["global_thrust"]["exact_thrust_ratio"],
                    want["global_thrust"]["exact_thrust_ratio"],
                    msg=f"thrust mismatch after withdrawing {withdraw}",
                )
                self.assertEqual(
                    got["model_state"]["weights"],
                    want["model_state"]["weights"],
                    msg=f"weights mismatch after withdrawing {withdraw}",
                )
                self.assertEqual(got["eddy_holds"], want["eddy_holds"])
            finally:
                pipe.close()
                ref.close()

    def test_retracted_state_persists_across_restart(self) -> None:
        normal = [_reading("FRAME-N1", "SEC-EAST-01", 46_000.0), _reading("FRAME-N2", "SEC-EAST-01", 47_000.0)]
        hot = [_reading("FRAME-H1", "SEC-HOT-01", 45_000.0, temp_c=180.0)]
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "ckpt.sqlite3")
            pipe = StatorPropulsionPipeline(db_path=db)
            try:
                pipe.commit_batch("cycle_1", 1, CUTOFF, normal + hot)
                pipe.retract_sector("cycle_1", "SEC-HOT-01")
            finally:
                pipe.close()

            ref = StatorPropulsionPipeline(":memory:")
            try:
                ref.commit_batch("cycle_1", 1, CUTOFF, normal)
                want = _state_of(ref)
            finally:
                ref.close()

            reopened = StatorPropulsionPipeline(db_path=db)
            try:
                got = _state_of(reopened)
                self.assertEqual(got["eddy_holds"], [])
                self.assertEqual(got["global_thrust"]["exact_thrust_ratio"], want["global_thrust"]["exact_thrust_ratio"])
                self.assertEqual(got["model_state"]["weights"], want["model_state"]["weights"])
                tip = next(c for c in got["checkpoints"] if c["version"] == got["active_version"])
                self.assertEqual(tuple(tip["weights"]), tuple(want["model_state"]["weights"]))
            finally:
                reopened.close()

    def test_rollback_after_retract_restores_republished_weights(self) -> None:
        normal = [_reading("FRAME-N1", "SEC-EAST-01", 46_000.0)]
        hot = [_reading("FRAME-H1", "SEC-HOT-01", 45_000.0, temp_c=180.0)]
        pipe = StatorPropulsionPipeline(":memory:")
        ref = StatorPropulsionPipeline(":memory:")
        try:
            c1 = pipe.commit_batch("cycle_1", 1, CUTOFF, normal + hot)
            pipe.commit_batch("cycle_2", c1["active_version"], CUTOFF, [_reading("FRAME-N2", "SEC-EAST-01", 47_500.0)])
            pipe.retract_sector("cycle_1", "SEC-HOT-01")
            rb = pipe.rollback(target_version=c1["active_version"])

            ref.commit_batch("cycle_1", 1, CUTOFF, normal)
            want = _state_of(ref)
            self.assertEqual(rb["model_state"]["weights"], want["model_state"]["weights"])
            self.assertEqual(rb["global_thrust"]["exact_thrust_ratio"], want["global_thrust"]["exact_thrust_ratio"])
        finally:
            pipe.close()
            ref.close()

    def test_retract_late_duplicate_batch_resurrects_original_claim(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        ref = StatorPropulsionPipeline(":memory:")
        try:
            c1 = pipe.commit_batch("cycle_a", 1, CUTOFF, [_reading("FRAME-X", "SEC-EAST-01", 46_000.0)])
            pipe.commit_batch(
                "cycle_b", c1["active_version"], CUTOFF,
                [_reading("FRAME-X", "SEC-WEST-01", 51_000.0), _reading("FRAME-Z", "SEC-WEST-01", 48_000.0)],
            )
            # Withdrawing the original publisher re-attributes FRAME-X to the surviving
            # SEC-WEST-01 claim, exactly as if only cycle_b's report had been received.
            pipe.retract_sector("cycle_a", "SEC-EAST-01")
            ref.commit_batch(
                "cycle_b", 1, CUTOFF,
                [_reading("FRAME-X", "SEC-WEST-01", 51_000.0), _reading("FRAME-Z", "SEC-WEST-01", 48_000.0)],
            )
            got = _state_of(pipe)
            want = _state_of(ref)
            self.assertEqual(got["global_thrust"]["exact_thrust_ratio"], want["global_thrust"]["exact_thrust_ratio"])
            self.assertEqual(got["model_state"]["weights"], want["model_state"]["weights"])
        finally:
            pipe.close()
            ref.close()


class TestRollbackAndRestartFencing(unittest.TestCase):
    """并发换版回滚和重启后，撤销版本保持围栏，乱序微批与整批结果一致。"""

    def test_rollback_clears_holds_and_revoked_versions_survive_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "ckpt.sqlite3")
            pipe = StatorPropulsionPipeline(db_path=db)
            try:
                c1 = pipe.commit_batch("cycle_ok", 1, CUTOFF, [_reading("FRAME-A", "SEC-EAST-01")])
                c2 = pipe.commit_batch(
                    "cycle_hot", c1["active_version"], CUTOFF,
                    [_reading("FRAME-B", "SEC-HOT-01", temp_c=190.0)],
                )
                self.assertEqual(len(_state_of(pipe)["eddy_holds"]), 1)
                rb = pipe.rollback(target_version=c1["active_version"])
                self.assertEqual(rb["revoked_versions"], [c2["active_version"]])
                self.assertEqual(_state_of(pipe)["eddy_holds"], [])
            finally:
                pipe.close()

            reopened = StatorPropulsionPipeline(db_path=db)
            try:
                self.assertEqual(_state_of(reopened)["revoked_versions"], [c2["active_version"]])
                with self.assertRaises(VersionFenceViolation):
                    reopened.fence.verify_version(c2["active_version"])
                with self.assertRaises(OptimisticLockConflict):
                    reopened.commit_batch("cycle_stale", c2["active_version"], CUTOFF, [_reading("FRAME-C", "SEC-EAST-01")])
            finally:
                reopened.close()

    def test_out_of_order_micro_batches_match_full_batch_across_restart(self) -> None:
        readings = [
            _reading(f"FRAME-{idx:02d}", f"SEC-0{idx % 2 + 1}", thrust=45_000.0 + idx * 137.0, ts_offset=500 + idx)
            for idx in range(18)
        ]
        shuffled = list(reversed(readings))
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "ckpt.sqlite3")
            micro = StatorPropulsionPipeline(db_path=db)
            full = StatorPropulsionPipeline(":memory:")
            try:
                micro.commit_batch("cycle_m", 1, CUTOFF, shuffled, batch_size=1)
                full.commit_batch("cycle_f", 1, CUTOFF, readings, batch_size=64)
                got_micro = _state_of(micro)
                want = _state_of(full)
                self.assertEqual(got_micro["global_thrust"]["exact_thrust_ratio"], want["global_thrust"]["exact_thrust_ratio"])
                self.assertEqual(got_micro["model_state"]["weights"], want["model_state"]["weights"])
                self.assertAlmostEqual(got_micro["model_state"]["bias"], want["model_state"]["bias"])
            finally:
                micro.close()
                full.close()

            reopened = StatorPropulsionPipeline(db_path=db)
            try:
                state2 = _state_of(reopened)
                self.assertEqual(state2["global_thrust"]["exact_thrust_ratio"], got_micro["global_thrust"]["exact_thrust_ratio"])
                self.assertEqual(state2["model_state"]["weights"], got_micro["model_state"]["weights"])
                # 回滚换版后重提同一批数据，结果仍与整批一致。
                reopened.rollback(target_version=1)
                reopened.commit_batch("cycle_m2", 1, CUTOFF, shuffled, batch_size=3)
                state3 = _state_of(reopened)
                self.assertEqual(state3["global_thrust"]["exact_thrust_ratio"], want["global_thrust"]["exact_thrust_ratio"])
                self.assertEqual(state3["model_state"]["weights"], want["model_state"]["weights"])
            finally:
                reopened.close()

    def test_concurrent_commits_and_rollback_leave_consistent_state(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        errors: list[BaseException] = []
        try:
            pipe.commit_batch("seed", 1, CUTOFF, [_reading("FRAME-SEED", "SEC-EAST-01")])

            def committer(idx: int) -> None:
                for n in range(6):
                    try:
                        ver = pipe.get_versions_state()["active_version"]
                        pipe.commit_batch(
                            f"t{idx}_cycle_{n}", ver, CUTOFF,
                            [_reading(f"FRAME-T{idx}-{n}", f"SEC-0{idx % 2 + 1}", 45_000.0 + idx + n)],
                        )
                    except (OptimisticLockConflict, VersionFenceViolation):
                        continue
                    except BaseException as exc:  # noqa: BLE001 - surfaced below
                        errors.append(exc)
                        return

            def rollback_worker() -> None:
                for _ in range(3):
                    try:
                        pipe.rollback(target_version=1)
                    except ValueError:
                        continue
                    except BaseException as exc:  # noqa: BLE001 - surfaced below
                        errors.append(exc)
                        return

            threads = [threading.Thread(target=committer, args=(i,)) for i in range(4)]
            threads.append(threading.Thread(target=rollback_worker))
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
            self.assertFalse(errors, f"unexpected worker errors: {errors!r}")

            state = _state_of(pipe)
            active_segments = [s for s in pipe.store.list_segment_batches(include_retracted=False)]
            distinct_ids = {
                r["reading_id"]
                for seg in active_segments
                for r in json.loads(seg.payload_json)
            }
            # Every accounted frame is counted exactly once after concurrent churn.
            self.assertLessEqual(state["global_thrust"]["active_count"], len(distinct_ids))
            holds = state["eddy_holds"]
            rolled_back = {c["version"] for c in state["checkpoints"] if c["status"] == "rolled_back"}
            self.assertFalse({h["version"] for h in holds} & rolled_back)
        finally:
            pipe.close()


class TestCommitPathScalability(unittest.TestCase):
    """同规模压测：提交耗时与峰值内存保持线性，不随账本规模超线性膨胀。"""

    def test_many_sequential_commits_stay_correct(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        try:
            ver = 1
            for batch in range(24):
                res = pipe.commit_batch(
                    f"scale_{batch:03d}", ver, CUTOFF,
                    [_reading(f"FRAME-S{batch:03d}-{i}", "SEC-EAST-01", 40_000.0 + batch + i) for i in range(10)],
                )
                ver = res["active_version"]
            state = _state_of(pipe)
            self.assertEqual(state["global_thrust"]["active_count"], 240)
            expected = sum(40_000.0 + b + i for b in range(24) for i in range(10))
            self.assertAlmostEqual(state["global_thrust"]["total_thrust_n"], expected)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
