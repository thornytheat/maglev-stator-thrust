# Engineering Design: Maglev Stator Thrust Alignment

## 1. System Objectives

Long-stator linear synchronous motors power high-speed maglev vehicles across segmented guideway substations. Substation telemetry arrives in varying micro-slice sizes, out-of-order network packets, padded frames, and occasional coasting or eddy-current braking anomalies. This service ensures that electromagnetic thrust aggregation, feature standardization, and thrust-model parameter updates remain mathematically invariant to arrival ordering, partition granularity, and masked slots while preserving transactional version consistency in SQLite WAL.

## 2. Subpackage Dependency DAG

Every domain subpackage owns its own `contracts.py` (immutable dataclasses and domain exceptions), `service.py` (pure domain logic), and `__init__.py` (public facade). Cross-subpackage imports only touch public facades (`contracts`, `service`, or `__init__`) and form a strict DAG:

```text
guideway_slices
  ├── airgap_flux_norm
  │     └── thrust_step_acc ──┐
  ├── stator_seg_reduce ──────┼── levitation_ckpt
  │     ├── thrust_step_acc ──┤
  │     └── eddy_drift_fence ─┘
  └── propulsion_probe (verifies end-to-end equivalence across the five core stages)
```

Top-level `pipeline.py` coordinates these subpackages under a re-entrant lock, `http_api.py` exposes the stdlib `ThreadingHTTPServer` JSON interface, and `cli.py` provides `demo`, `bench`, `fault-replay`, and `serve`.

## 3. Numerical Invariance Mechanisms

1. **Causal Headway Cutoff and Mask Isolation (`guideway_slices`)**:
   Every reading is evaluated against `[cutoff_ts_ms - window_span_ms, cutoff_ts_ms]`. Future timestamps beyond `cutoff_ts_ms` are rejected so future guideway telemetry cannot leak into the current control slice. Padding frames (`is_padding=True`), coasting slots (`coasting_flag=True`), invalid sensors, and non-finite or out-of-envelope values are excluded before any statistics are formed. Active readings are sorted canonically by `(sector_id, substation_id, event_ts_ms, reading_id)` and deduplicated by `reading_id`.

2. **Shift-Anchored Exact Centered Moments (`airgap_flux_norm`)**:
   To avoid catastrophic precision loss when sensor channels sit atop large baseline offsets (for instance `1e9 + delta`), each channel shifts observations relative to the deterministic minimum sample value and computes centered sums in exact rational arithmetic (`fractions.Fraction`). Merging partial partition summaries combines exact means and squared deviations via exact parallel moment composition, guaranteeing identical variance across full, micro-sliced, and single-item partitions. Zero-variance and empty-sector guards return finite zero-valued z-scores with explicit flags. Flux-ripple confidence weights apply max-shifted exponential normalization to prevent overflow and underflow across extreme score scales.

3. **Micro-Newton Quantized Exact Reduction (`stator_seg_reduce`)**:
   Thrust, propulsion alignment weights, airgap, speed, and electromagnetic flux energy are quantized onto an integer micro-unit grid (`10^-6`) and summed via `fractions.Fraction`. Because rational addition is strictly associative and commutative, single-item merges, micro-slice merges, multi-sector merges, shuffled permutations, and padded inputs produce identical `exact_thrust_ratio` and `exact_weighted_ratio` values. Late or corrupted segments are retracted via exact rational subtraction, leaving the accumulator bit-identical to a clean run without those readings.

4. **Claim/Accounting Split and First-Win Adjudication (`pipeline` + `levitation_ckpt`)**:
   Each `segment_batches` payload stores the sector's as-reported active claims, while global accounting attributes every `reading_id` exactly once: canonically first sector within a batch, then first claim in `(version, sector_id)` order across the ledger. Late re-reports (including frames re-claimed by a different sector) are dropped from the new batch's accounting, surfaced as `attribution_disputes`, and the commit still succeeds for normal frames. Ledger rebuilds replay claims with the same first-win rule, so ledgers containing cross-sector duplicates heal deterministically on restart instead of failing, and retracting one report resurrects surviving claims exactly. Commits merge the fresh batch accumulator incrementally (O(batch) per commit); full rebuilds happen only on retraction, rollback, and startup.

5. **Version-Fenced Micro-Batch Stepping (`thrust_step_acc`)**:
   Per-sample thrust prediction gradients are quantized onto a fixed integer scale inside `MicroGradBuffer`. Merging arbitrary micro-buffers before calling `apply_buffer` produces the exact same average gradient as full-batch evaluation. Updates apply uniform L2 norm capping and deterministic speed-band learning-rate decay while enforcing strict `control_version` matching.

6. **Outlier Quarantine and Rollback Fencing (`eddy_drift_fence` & `levitation_ckpt`)**:
   Sector anomalies (reverse eddy-current braking thrust, stator thermal excursions, or robust MAD deviations) receive max-shifted risk scores and are smoothly attenuated or quarantined (`weight = 0.0`). Checkpoints persist in SQLite WAL using `BEGIN IMMEDIATE` transactions with optimistic version checks and idempotent commit keys. Retracting a segment deletes its eddy holds, replays committed history over surviving claims, and republishes the corrected per-version weights and accounted thrust views, so thrust, weights, and alarms match a valid-only run. Rolling back to a prior version marks newer versions rolled back, retracts their segment rows, deletes their eddy holds, resets the gradient accumulator, rebuilds the active thrust accumulator, and permanently registers invalidated versions in the drift fence — a registration restored from the ledger on restart so stale updates cannot re-enter.

## 4. Phase-2 Extension Points

1. **Streaming Checkpoint Compaction**: Periodically fold older committed `segment_batches` rows into compacted baseline records while keeping exact rational accumulators auditable.
2. **Multi-Frequency Flux Ripple Filtering**: Extend `airgap_flux_norm` to normalize harmonic current components alongside DC d/q-axis currents.
3. **Read-Replica Telemetry Export**: Add read-only checkpoint snapshot streaming for offline guideway diagnostics without blocking `BEGIN IMMEDIATE` writers.
