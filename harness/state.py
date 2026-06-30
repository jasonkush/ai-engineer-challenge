"""The state-machine spine: a WorkflowEngine over SQLite.

Every step is persisted with status / attempts / artifact / audit pointers, so
the three highest-scoring requirements fall out for free:
  * task tracking — the steps table IS the live task graph
  * resume       — kill the process; on restart we continue from the exact step
  * re-runs      — a failed/needs-revision step is re-dispatched, attempts bump

The interface is deliberately Temporal-shaped (idempotent transitions, a signal
queue, retry-policy-as-data) so the same orchestration could later run on
Temporal workflows/activities/signals without reshaping the agents (PLAN §1/§6).

Status values:  pending | running | passed | failed | needs_revision | blocked
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .logging_setup import get_logger

TERMINAL_OK = {"passed"}
# A step needs work if it is not yet passed.
NEEDS_WORK = {"pending", "running", "failed", "needs_revision"}


@dataclass
class Step:
    step_id: str
    role: str
    order_idx: int
    status: str
    attempts: int
    artifact_path: str | None
    last_audit_path: str | None
    note: str


class WorkflowEngine:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._log = get_logger("state")
        self._init_schema()

    # -- schema ------------------------------------------------------------ #
    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS run (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                task TEXT,
                status TEXT,
                created_at REAL
            );
            CREATE TABLE IF NOT EXISTS steps (
                step_id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                order_idx INTEGER NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                artifact_path TEXT,
                last_audit_path TEXT,
                note TEXT DEFAULT '',
                updated_at REAL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                step_id TEXT,
                kind TEXT,
                detail TEXT,
                ts REAL
            );
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT,
                payload TEXT,
                consumed INTEGER DEFAULT 0,
                ts REAL
            );
            """
        )
        self._conn.commit()

    # -- run metadata ------------------------------------------------------ #
    def start_run(self, task: str) -> bool:
        """Return True if this is a fresh run, False if resuming an existing one."""

        row = self._conn.execute("SELECT task FROM run WHERE id = 1").fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO run (id, task, status, created_at) VALUES (1, ?, 'running', ?)",
                (task, time.time()),
            )
            self._conn.commit()
            return True
        return False

    def run_task(self) -> str | None:
        row = self._conn.execute("SELECT task FROM run WHERE id = 1").fetchone()
        return row["task"] if row else None

    def set_run_status(self, status: str) -> None:
        self._conn.execute("UPDATE run SET status = ? WHERE id = 1", (status,))
        self._conn.commit()

    # -- pipeline definition ----------------------------------------------- #
    def define_pipeline(self, steps: list[tuple[str, str]]) -> None:
        """Idempotently create step rows. `steps` is [(step_id, role), ...] in order.

        Existing rows are left untouched — this is what makes resume work: a
        second run with the same pipeline picks up the persisted statuses.
        """

        for idx, (step_id, role) in enumerate(steps):
            exists = self._conn.execute(
                "SELECT 1 FROM steps WHERE step_id = ?", (step_id,)
            ).fetchone()
            if exists:
                continue
            self._conn.execute(
                "INSERT INTO steps (step_id, role, order_idx, status, attempts, updated_at) "
                "VALUES (?, ?, ?, 'pending', 0, ?)",
                (step_id, role, idx, time.time()),
            )
        self._conn.commit()

    # -- step accessors ---------------------------------------------------- #
    def _row_to_step(self, row: sqlite3.Row) -> Step:
        return Step(
            step_id=row["step_id"],
            role=row["role"],
            order_idx=row["order_idx"],
            status=row["status"],
            attempts=row["attempts"],
            artifact_path=row["artifact_path"],
            last_audit_path=row["last_audit_path"],
            note=row["note"] or "",
        )

    def get_step(self, step_id: str) -> Step | None:
        row = self._conn.execute(
            "SELECT * FROM steps WHERE step_id = ?", (step_id,)
        ).fetchone()
        return self._row_to_step(row) if row else None

    def all_steps(self) -> list[Step]:
        rows = self._conn.execute(
            "SELECT * FROM steps ORDER BY order_idx"
        ).fetchall()
        return [self._row_to_step(r) for r in rows]

    def next_runnable(self) -> Step | None:
        """First step (in order) that is not yet `passed`. None == pipeline done."""

        for step in self.all_steps():
            if step.status not in TERMINAL_OK:
                return step
        return None

    # -- transitions (idempotent) ------------------------------------------ #
    def set_status(self, step_id: str, status: str, note: str = "") -> None:
        self._conn.execute(
            "UPDATE steps SET status = ?, note = ?, updated_at = ? WHERE step_id = ?",
            (status, note, time.time(), step_id),
        )
        self._record("status", step_id, f"{status}: {note}".strip(": "))
        self._conn.commit()

    def increment_attempt(self, step_id: str) -> int:
        self._conn.execute(
            "UPDATE steps SET attempts = attempts + 1, updated_at = ? WHERE step_id = ?",
            (time.time(), step_id),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT attempts FROM steps WHERE step_id = ?", (step_id,)
        ).fetchone()
        return row["attempts"]

    def set_artifact(self, step_id: str, path: str) -> None:
        self._conn.execute(
            "UPDATE steps SET artifact_path = ? WHERE step_id = ?", (path, step_id)
        )
        self._conn.commit()

    def set_audit(self, step_id: str, path: str) -> None:
        self._conn.execute(
            "UPDATE steps SET last_audit_path = ? WHERE step_id = ?", (path, step_id)
        )
        self._conn.commit()

    # -- events (audit trail of transitions) ------------------------------- #
    def _record(self, kind: str, step_id: str | None, detail: str) -> None:
        self._conn.execute(
            "INSERT INTO events (step_id, kind, detail, ts) VALUES (?, ?, ?, ?)",
            (step_id, kind, detail, time.time()),
        )

    def events(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT step_id, kind, detail, ts FROM events ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    # -- signal queue (Temporal-shaped; async "ask for changes") ----------- #
    def enqueue_signal(self, kind: str, payload: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO signals (kind, payload, consumed, ts) VALUES (?, ?, 0, ?)",
            (kind, json.dumps(payload), time.time()),
        )
        self._conn.commit()

    def pop_signal(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT id, kind, payload FROM signals WHERE consumed = 0 ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        self._conn.execute("UPDATE signals SET consumed = 1 WHERE id = ?", (row["id"],))
        self._conn.commit()
        return {"kind": row["kind"], "payload": json.loads(row["payload"])}

    def close(self) -> None:
        self._conn.close()
