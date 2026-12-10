"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic concurrency."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Sequence

from ..eddy_drift_fence.contracts import SectorDriftDecision
from ..stator_seg_reduce.contracts import ReducedSectorThrust
from ..thrust_step_acc.contracts import ThrustModelState
from .contracts import (
    CheckpointRecord,
    CommitResult,
    EddyHoldRecord,
    IdempotencyDigestMismatch,
    OptimisticLockConflict,
    RollbackResult,
    SegmentBatchRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS levitation_versions ("
    "version INTEGER PRIMARY KEY, batch_key TEXT NOT NULL UNIQUE, parent_version INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, total_thrust_n REAL NOT NULL, "
    "active_count INTEGER NOT NULL, status TEXT NOT NULL, digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS segment_batches ("
    "batch_key TEXT NOT NULL, sector_id TEXT NOT NULL, version INTEGER NOT NULL, "
    "reading_count INTEGER NOT NULL, exact_thrust_ratio TEXT NOT NULL, "
    "retracted INTEGER NOT NULL DEFAULT 0, payload_json TEXT NOT NULL, PRIMARY KEY (batch_key, sector_id));"
    "CREATE TABLE IF NOT EXISTS eddy_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, version INTEGER NOT NULL, sector_id TEXT NOT NULL, "
    "action TEXT NOT NULL, anomaly_score REAL NOT NULL, reason TEXT NOT NULL);"
)


class LevitationCheckpointStore:
    """Durable SQLite WAL ledger for stator checkpoints, segments, and eddy holds."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_weights: tuple[float, float, float, float] = (0.15, 0.35, 0.95, -0.10),
        initial_bias: float = 48.0,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=3000;")
        self._conn.executescript(SCHEMA_SQL)
        self._seed_genesis(initial_weights, initial_bias)

    def _seed_genesis(self, weights: tuple[float, float, float, float], bias: float) -> None:
        with self._lock:
            if self._conn.execute("SELECT 1 FROM levitation_versions WHERE version = 1").fetchone() is None:
                self._conn.execute(
                    "INSERT INTO levitation_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (1, "genesis_epoch_01", 0, json.dumps(list(weights)), float(bias), 0.0, 0, "committed", "genesis", int(time.time() * 1000)),
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointRecord:
        w = json.loads(row["weights_json"])
        return CheckpointRecord(
            int(row["version"]), str(row["batch_key"]), int(row["parent_version"]),
            (float(w[0]), float(w[1]), float(w[2]), float(w[3])), float(row["bias"]),
            float(row["total_thrust_n"]), int(row["active_count"]),
            str(row["status"]), str(row["digest"]), int(row["created_at_ms"]),
        )

    def get_active_checkpoint(self) -> CheckpointRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM levitation_versions WHERE status = 'committed' ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("levitation_versions has no committed checkpoint")
            return self._row_to_checkpoint(row)

    def get_checkpoint(self, version: int) -> CheckpointRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM levitation_versions WHERE version = ?", (version,)).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def get_checkpoint_by_key(self, batch_key: str) -> CheckpointRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM levitation_versions WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self) -> tuple[CheckpointRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM levitation_versions ORDER BY version ASC").fetchall()
            return tuple(self._row_to_checkpoint(r) for r in rows)

    def list_segment_batches(self, include_retracted: bool = True) -> tuple[SegmentBatchRecord, ...]:
        with self._lock:
            sql = "SELECT * FROM segment_batches ORDER BY version ASC, sector_id ASC" if include_retracted else (
                "SELECT * FROM segment_batches WHERE retracted = 0 ORDER BY version ASC, sector_id ASC"
            )
            rows = self._conn.execute(sql).fetchall()
            return tuple(
                SegmentBatchRecord(
                    str(r["batch_key"]), int(r["version"]), str(r["sector_id"]),
                    int(r["reading_count"]), str(r["exact_thrust_ratio"]),
                    bool(r["retracted"]), str(r["payload_json"]),
                )
                for r in rows
            )

    def list_eddy_holds(self) -> tuple[EddyHoldRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM eddy_holds ORDER BY hold_id ASC").fetchall()
            return tuple(
                EddyHoldRecord(int(r["hold_id"]), int(r["version"]), str(r["sector_id"]), str(r["action"]), float(r["anomaly_score"]), str(r["reason"]))
                for r in rows
            )

    def commit_checkpoint(
        self,
        batch_key: str,
        expected_version: int,
        digest: str,
        model_state: ThrustModelState,
        reduced_sectors: Sequence[ReducedSectorThrust],
        sector_payloads: dict[str, str],
        drift_decisions: Sequence[SectorDriftDecision],
    ) -> CommitResult:
        """Atomically commit a new version using BEGIN IMMEDIATE optimistic concurrency."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM levitation_versions WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    self._conn.execute("ROLLBACK")
                    if str(existing["digest"]) != digest:
                        raise IdempotencyDigestMismatch(f"batch_key={batch_key} already exists with different digest")
                    return CommitResult(True, True, int(existing["version"]), batch_key, "idempotent replay matched existing checkpoint")

                tip = self._conn.execute(
                    "SELECT version FROM levitation_versions WHERE status = 'committed' ORDER BY version DESC LIMIT 1"
                ).fetchone()
                active_ver = int(tip["version"]) if tip is not None else 0
                if expected_version != active_ver:
                    self._conn.execute("ROLLBACK")
                    raise OptimisticLockConflict(f"expected_version={expected_version} conflicts with active={active_ver}")

                max_row = self._conn.execute("SELECT COALESCE(MAX(version), 0) AS m FROM levitation_versions").fetchone()
                next_ver = int(max_row["m"]) + 1
                total_thrust = sum(sec.total_thrust_n for sec in reduced_sectors)
                active_count = sum(sec.active_count for sec in reduced_sectors)

                self._conn.execute(
                    "INSERT INTO levitation_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        next_ver, batch_key, active_ver, json.dumps(list(model_state.weights)),
                        float(model_state.bias), float(total_thrust), int(active_count),
                        "committed", digest, int(time.time() * 1000),
                    ),
                )
                # Segment rows cover the union of accounted sectors and as-reported claim
                # payloads. Claim-only sectors (every reading already accounted elsewhere)
                # persist with zero accounted count so a later retraction can resurrect
                # their claims deterministically.
                reduced_by_sector = {sec.sector_id: sec for sec in reduced_sectors}
                for sector_id in sorted(set(reduced_by_sector) | set(sector_payloads)):
                    sec = reduced_by_sector.get(sector_id)
                    self._conn.execute(
                        "INSERT INTO segment_batches VALUES (?, ?, ?, ?, ?, 0, ?)",
                        (
                            batch_key,
                            sector_id,
                            next_ver,
                            sec.active_count if sec is not None else 0,
                            sec.exact_thrust_ratio if sec is not None else "0",
                            sector_payloads.get(sector_id, "[]"),
                        ),
                    )
                for dec in drift_decisions:
                    if dec.action in {"quarantine", "attenuate"}:
                        self._conn.execute(
                            "INSERT INTO eddy_holds (version, sector_id, action, anomaly_score, reason) VALUES (?, ?, ?, ?, ?)",
                            (next_ver, dec.sector_id, dec.action, float(dec.anomaly_score), dec.reason),
                        )
                self._conn.execute("COMMIT")
                return CommitResult(True, False, next_ver, batch_key, f"committed version {next_ver}")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def mark_segment_retracted(self, batch_key: str, sector_id: str) -> SegmentBatchRecord:
        """Flag a previously committed sector batch as retracted inside BEGIN IMMEDIATE.

        Eddy holds published for the retracted sector at its commit version are removed
        in the same transaction so queries no longer report alarms for withdrawn reports.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM segment_batches WHERE batch_key = ? AND sector_id = ?", (batch_key, sector_id)
                ).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK")
                    raise KeyError(f"segment batch not found: {batch_key}/{sector_id}")
                self._conn.execute(
                    "UPDATE segment_batches SET retracted = 1 WHERE batch_key = ? AND sector_id = ?",
                    (batch_key, sector_id),
                )
                self._conn.execute(
                    "DELETE FROM eddy_holds WHERE version = ? AND sector_id = ?",
                    (int(row["version"]), sector_id),
                )
                self._conn.execute("COMMIT")
                return SegmentBatchRecord(
                    str(row["batch_key"]), int(row["version"]), str(row["sector_id"]),
                    int(row["reading_count"]), str(row["exact_thrust_ratio"]), True, str(row["payload_json"]),
                )
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def republish_committed_states(
        self,
        version_states: Sequence[tuple],
        segment_states: Sequence[tuple],
    ) -> None:
        """Republish corrected committed views after a retraction replay.

        version_states: (version, weights, bias, total_thrust_n, active_count) rows.
        segment_states: (batch_key, sector_id, reading_count, exact_thrust_ratio) rows.
        Only committed versions and non-retracted segments are updated, so the ledger
        reflects the authoritative state as if only the surviving reports existed.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for version, weights, bias, total_thrust, active_count in version_states:
                    self._conn.execute(
                        "UPDATE levitation_versions SET weights_json = ?, bias = ?, "
                        "total_thrust_n = ?, active_count = ? "
                        "WHERE version = ? AND status = 'committed'",
                        (
                            json.dumps([float(w) for w in weights]), float(bias),
                            float(total_thrust), int(active_count), int(version),
                        ),
                    )
                for batch_key, sector_id, reading_count, exact_ratio in segment_states:
                    self._conn.execute(
                        "UPDATE segment_batches SET reading_count = ?, exact_thrust_ratio = ? "
                        "WHERE batch_key = ? AND sector_id = ? AND retracted = 0",
                        (int(reading_count), str(exact_ratio), batch_key, sector_id),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int) -> RollbackResult:
        """Roll back committed versions newer than target_version and isolate stale tips."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute(
                    "SELECT * FROM levitation_versions WHERE version = ? AND status = 'committed'", (target_version,)
                ).fetchone()
                if target_row is None:
                    self._conn.execute("ROLLBACK")
                    raise ValueError(f"target_version={target_version} is not an active committed version")

                tip_row = self._conn.execute(
                    "SELECT version FROM levitation_versions WHERE status = 'committed' ORDER BY version DESC LIMIT 1"
                ).fetchone()
                current_tip = int(tip_row["version"])
                if target_version > current_tip:
                    self._conn.execute("ROLLBACK")
                    raise ValueError(f"target_version={target_version} exceeds active tip {current_tip}")

                inv_rows = self._conn.execute(
                    "SELECT version FROM levitation_versions WHERE version > ? AND status = 'committed' ORDER BY version ASC",
                    (target_version,),
                ).fetchall()
                invalidated = tuple(int(r["version"]) for r in inv_rows)
                if invalidated:
                    self._conn.execute(
                        "UPDATE levitation_versions SET status = 'rolled_back' WHERE version > ? AND status = 'committed'",
                        (target_version,),
                    )
                    self._conn.execute("UPDATE segment_batches SET retracted = 1 WHERE version > ?", (target_version,))
                    self._conn.execute("DELETE FROM eddy_holds WHERE version > ?", (target_version,))

                self._conn.execute("COMMIT")
                ckpt = self._row_to_checkpoint(target_row)
                return RollbackResult(current_tip, ckpt.version, invalidated, ckpt.weights, ckpt.bias, ckpt.active_count)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
