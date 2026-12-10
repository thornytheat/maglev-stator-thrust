"""Tests for HTTP API router, ephemeral-port smoke server, and CLI subcommands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import Request, urlopen

from maglev_stator_thrust.cli import main as cli_main
from maglev_stator_thrust.http_api import StatorApiRouter, create_http_server
from maglev_stator_thrust.pipeline import StatorPropulsionPipeline
from maglev_stator_thrust.propulsion_probe import PropulsionParityProbe


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.cutoff = 1_733_740_860_000
        self.probe = PropulsionParityProbe()
        self.sample_dicts = [
            r.to_dict()
            for r in self.probe.generate_guideway_telemetry(12, seed=21, cutoff_ts_ms=self.cutoff)
        ]

    def test_router_healthz_and_routes_inventory(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        try:
            router = StatorApiRouter(pipe)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_version"], 1)

            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/stator/commit", paths)
            self.assertIn("/api/v1/stator/versions", paths)
            self.assertIn("/api/v1/stator/rollback", paths)
            self.assertIn("/api/v1/stator/retract", paths)
        finally:
            pipe.close()

    def test_router_commit_versions_retract_rollback_lifecycle(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        try:
            router = StatorApiRouter(pipe)
            body_1 = json.dumps(
                {
                    "batch_key": "api_cycle_01",
                    "expected_version": 1,
                    "cutoff_ts_ms": self.cutoff,
                    "readings": self.sample_dicts[:6],
                }
            ).encode("utf-8")
            code1, res1 = router.dispatch("POST", "/api/v1/stator/commit", body_1)
            self.assertEqual(code1, 201)
            self.assertEqual(res1["active_version"], 2)

            code_rep, rep = router.dispatch("POST", "/api/v1/stator/commit", body_1)
            self.assertEqual(code_rep, 200)
            self.assertTrue(rep["commit"]["idempotent_replay"])

            body_2 = json.dumps(
                {
                    "batch_key": "api_cycle_02",
                    "expected_version": 2,
                    "cutoff_ts_ms": self.cutoff,
                    "readings": self.sample_dicts[6:],
                }
            ).encode("utf-8")
            code2, res2 = router.dispatch("POST", "/api/v1/stator/commit", body_2)
            self.assertEqual(code2, 201)
            self.assertEqual(res2["active_version"], 3)

            ret_body = json.dumps(
                {"batch_key": "api_cycle_02", "sector_id": "SEC-GUIDE-01"}
            ).encode("utf-8")
            code_ret, ret_res = router.dispatch("POST", "/api/v1/stator/retract", ret_body)
            self.assertEqual(code_ret, 200)
            self.assertTrue(ret_res["exact_match_after_rebuild"])

            rb_body = json.dumps({"target_version": 2}).encode("utf-8")
            code_rb, rb_res = router.dispatch("POST", "/api/v1/stator/rollback", rb_body)
            self.assertEqual(code_rb, 200)
            self.assertEqual(rb_res["active_version"], 2)

            code_v, vers = router.dispatch("GET", "/api/v1/stator/versions")
            self.assertEqual(code_v, 200)
            self.assertEqual(vers["active_version"], 2)
            self.assertIn(3, vers["revoked_versions"])
        finally:
            pipe.close()

    def test_router_conflict_and_validation_errors(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        try:
            router = StatorApiRouter(pipe)
            bad_code, _ = router.dispatch("POST", "/api/v1/stator/commit", b"{}")
            self.assertEqual(bad_code, 400)

            stale_body = json.dumps(
                {
                    "batch_key": "api_stale_01",
                    "expected_version": 99,
                    "cutoff_ts_ms": self.cutoff,
                    "readings": self.sample_dicts[:2],
                }
            ).encode("utf-8")
            conflict_code, _ = router.dispatch("POST", "/api/v1/stator/commit", stale_body)
            self.assertEqual(conflict_code, 409)

            miss_code, _ = router.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(miss_code, 404)
        finally:
            pipe.close()

    def test_ephemeral_port_http_smoke_roundtrip(self) -> None:
        pipe = StatorPropulsionPipeline(":memory:")
        server = create_http_server(pipe, host="127.0.0.1", port=0)
        port = server.server_address[1]
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/api/v1/stator/commit",
                data=json.dumps(
                    {
                        "batch_key": "smoke_cycle_01",
                        "expected_version": 1,
                        "cutoff_ts_ms": self.cutoff,
                        "readings": self.sample_dicts[:4],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=2.0) as resp:
                self.assertEqual(resp.status, 201)
                committed = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(committed["active_version"], 2)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2.0)
            pipe.close()

    def test_cli_demo_returns_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertGreaterEqual(payload["active_version"], 3)
        self.assertTrue(payload["idempotent_replay"]["idempotent_replay"])

    def test_cli_bench_reports_throughput_and_memory(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertGreater(payload["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(payload["p95_ms"], 0.0)
        self.assertGreater(payload["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_exits_zero_with_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--items", "16"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "fault-replay")
        self.assertTrue(payload["all_passed"])
        self.assertTrue(payload["parity_suite"]["all_passed"])


if __name__ == "__main__":
    unittest.main()
