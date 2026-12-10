> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Maglev Stator Thrust Alignment Service

A pure Python 3.11 standard-library engine for order-invariant, partition-invariant micro-batch aggregation and electromagnetic airgap thrust alignment across long-stator maglev guideway sectors.

## Quickstart

Run the full local unit test suite and CLI diagnostic commands directly with Python 3.11 (no third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

Run the three built-in CLI diagnostics:

```bash
PYTHONPATH=src python3 -m maglev_stator_thrust.cli demo
PYTHONPATH=src python3 -m maglev_stator_thrust.cli bench --items 240 --batches 6
PYTHONPATH=src python3 -m maglev_stator_thrust.cli fault-replay --items 24
```

Start the local HTTP API server without containers:

```bash
PYTHONPATH=src python3 -m maglev_stator_thrust.cli serve --host 127.0.0.1 --port 8080
```

## Architecture and Subpackages

The package `src/maglev_stator_thrust/` is organized as a strict directed acyclic graph of seven independent domain subpackages plus an orchestration layer (`pipeline.py`, `http_api.py`, `cli.py`):

- `guideway_slices`: Causal headway window enforcement, padding/coasting/invalid mask exclusion, and canonical `(sector_id, substation_id, event_ts_ms, reading_id)` ordering.
- `airgap_flux_norm`: Shift-anchored centered moment alignment for levitation airgap, d/q-axis currents, and stator temperature, with zero-variance protection, empty-sector guards, and max-shifted flux-ripple confidence weights.
- `stator_seg_reduce`: Exact rational micro-newton quantized reducer guaranteeing identical thrust ratios across single-item, micro-slice, full, shuffled, multi-sector, and padded executions, plus exact late-segment retraction.
- `thrust_step_acc`: Quantized micro-batch electromagnetic thrust gradient accumulation with L2 norm capping, speed-band learning-rate decay, and control-version fencing.
- `eddy_drift_fence`: Robust per-sector eddy-current braking anomaly scoring, outlier attenuation/quarantine gating, overflow-safe score normalization, and revoked-epoch enforcement.
- `levitation_ckpt`: SQLite WAL checkpoint ledger (`levitation_versions`, `segment_batches`, `eddy_holds`) using `BEGIN IMMEDIATE` optimistic concurrency, idempotent commit keys, first-win cross-sector duplicate adjudication, late-sector retraction with exact history replay and hold cleanup, and rollback isolation with restart-persistent epoch revocation.
- `propulsion_probe`: Six-topology equivalence verifier and `tracemalloc` linear-memory probe.

## HTTP API Reference

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness status and active control version |
| `GET` | `/routes` | JSON route inventory |
| `POST` | `/api/v1/stator/commit` | Commit a causal stator telemetry slice with optimistic version check |
| `GET` | `/api/v1/stator/versions` | Inspect checkpoint history, active thrust totals, segments, and eddy holds |
| `POST` | `/api/v1/stator/retract` | Retract a late or corrupted sector commit and recompute exact thrust |
| `POST` | `/api/v1/stator/rollback` | Roll back to a prior committed version and revoke invalidated epochs |

## Phase-2 Roadmap

1. **Multi-corridor federated checkpoint compaction**: Periodic snapshot compaction of historical `segment_batches` payloads while preserving exact rational thrust baselines across long maintenance runs.
2. **Adaptive substation headway jitter calibration**: Per-substation clock skew estimation to tighten causal cutoff windows dynamically during high-speed sector handoffs.
3. **Harmonic airgap ripple spectral estimator**: Optional frequency-domain stator slot-harmonic features integrated into `airgap_flux_norm` for cross-wind levitation disturbance rejection.

## Optional Docker Deployment

Container deployment is optional and maps host port `18433` to container port `8080`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18433/healthz
docker compose down
```
