"""Command-line entrypoint for demo, bench, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Sequence

from .http_api import create_http_server
from .pipeline import StatorPropulsionPipeline
from .propulsion_probe.service import PropulsionParityProbe


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def _load_sample_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_demo(sample_dir: Path | None = None) -> dict[str, Any]:
    """Run an end-to-end diagnostic demo over east/west sample guideway payloads."""
    sdir = sample_dir or _default_sample_dir()
    east_path = sdir / "guideway_sec_east.json"
    west_path = sdir / "guideway_sec_west.json"

    pipeline = StatorPropulsionPipeline(db_path=":memory:")
    probe = PropulsionParityProbe()
    try:
        if east_path.is_file() and west_path.is_file():
            east_data = _load_sample_payload(east_path)
            west_data = _load_sample_payload(west_path)
            source = "sample_data"
        else:
            cutoff = 1_733_740_860_000
            syn = probe.generate_guideway_telemetry(12, seed=11, cutoff_ts_ms=cutoff)
            east_data = {
                "run_key": "synthetic_east_01",
                "cutoff_ts_ms": cutoff,
                "window_span_ms": 60_000,
                "readings": [r.to_dict() for r in syn[:6]],
            }
            west_data = {
                "run_key": "synthetic_west_02",
                "cutoff_ts_ms": cutoff + 60_000,
                "window_span_ms": 60_000,
                "readings": [r.to_dict() for r in syn[6:]],
            }
            source = "synthetic_fallback"

        c1 = pipeline.commit_batch(
            batch_key=east_data["run_key"],
            expected_version=1,
            cutoff_ts_ms=int(east_data["cutoff_ts_ms"]),
            raw_readings=east_data["readings"],
            window_span_ms=int(east_data.get("window_span_ms", 60_000)),
            batch_size=2,
        )
        c2 = pipeline.commit_batch(
            batch_key=west_data["run_key"],
            expected_version=c1["active_version"],
            cutoff_ts_ms=int(west_data["cutoff_ts_ms"]),
            raw_readings=west_data["readings"],
            window_span_ms=int(west_data.get("window_span_ms", 60_000)),
            batch_size=2,
        )
        replay = pipeline.commit_batch(
            batch_key=east_data["run_key"],
            expected_version=1,
            cutoff_ts_ms=int(east_data["cutoff_ts_ms"]),
            raw_readings=east_data["readings"],
            window_span_ms=int(east_data.get("window_span_ms", 60_000)),
            batch_size=2,
        )
        state = pipeline.get_versions_state()
        return {
            "command": "demo",
            "data_source": source,
            "east_commit": c1,
            "west_commit": c2,
            "idempotent_replay": replay["commit"],
            "active_version": state["active_version"],
            "eddy_holds": state["eddy_holds"],
            "global_thrust": state["global_thrust"],
        }
    finally:
        pipeline.close()


def run_bench(items: int = 240, batches: int = 6) -> dict[str, Any]:
    """Benchmark micro-batch commit throughput, p95 latency, and tracemalloc peak memory."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive")
    probe = PropulsionParityProbe()
    per_batch = max(1, items // batches)
    cutoff = 1_733_740_860_000
    all_readings = probe.generate_guideway_telemetry(per_batch * batches, seed=55, cutoff_ts_ms=cutoff)

    pipeline = StatorPropulsionPipeline(db_path=":memory:")
    latencies_ms: list[float] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        total_start = time.perf_counter_ns()
        active_ver = 1
        for idx in range(batches):
            chunk = all_readings[idx * per_batch : (idx + 1) * per_batch]
            t0 = time.perf_counter_ns()
            res = pipeline.commit_batch(
                batch_key=f"bench_cycle_{idx + 1:03d}",
                expected_version=active_ver,
                cutoff_ts_ms=cutoff,
                raw_readings=chunk,
                batch_size=max(1, per_batch // 4),
            )
            latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            active_ver = res["active_version"]
        total_sec = max(1e-9, (time.perf_counter_ns() - total_start) / 1_000_000_000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
        pipeline.close()

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, max(0, int(round(0.95 * (len(sorted_lat) - 1)))))
    processed = per_batch * batches
    return {
        "command": "bench",
        "items": processed,
        "batches": batches,
        "total_elapsed_ms": round(total_sec * 1_000.0, 3),
        "throughput_items_per_sec": round(processed / total_sec, 2),
        "p95_ms": round(sorted_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 3),
    }


def run_fault_replay_cli(items: int = 24) -> dict[str, Any]:
    """Execute parity + stale-version + retraction + rollback fault replay."""
    pipeline = StatorPropulsionPipeline(db_path=":memory:")
    probe = PropulsionParityProbe()
    try:
        fault_report = pipeline.run_fault_replay(sample_count=items)
        mem_report = probe.run_linear_memory_probe(sizes=(80, 160, 320), chunk_size=16)
        return {
            "command": "fault-replay",
            "parity_suite": fault_report["parity_suite"],
            "fault_checks": fault_report["fault_checks"],
            "linear_memory_probe": mem_report.to_dict(),
            "all_passed": fault_report["all_fault_checks_passed"] and mem_report.is_linear,
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="maglev_stator_thrust",
        description="Long-stator maglev thrust micro-batch alignment CLI and HTTP service",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("demo", help="Run sample east/west guideway alignment demo and print JSON")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    bench_p.add_argument("--items", type=int, default=240, help="Total synthetic telemetry items")
    bench_p.add_argument("--batches", type=int, default=6, help="Number of committed batches")

    fault_p = sub.add_parser("fault-replay", help="Run parity and fault-isolation replay")
    fault_p.add_argument("--items", type=int, default=24, help="Synthetic telemetry sample count")

    serve_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve_p.add_argument("--db", default=":memory:", help="SQLite checkpoint database path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand == "demo":
        payload = run_demo()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.subcommand == "bench":
        payload = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.subcommand == "fault-replay":
        payload = run_fault_replay_cli(items=args.items)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["all_passed"] else 1

    if args.subcommand == "serve":
        pipeline = StatorPropulsionPipeline(db_path=args.db)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
