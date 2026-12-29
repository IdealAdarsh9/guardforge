"""Pending actions, the approval state machine and the audit log (SQLite).

Lifecycle of an action:

    pending --approve--> executing --> executed | failed
    pending --reject---> rejected
    pending --time-----> expired        (checked on every access, never by a timer)

Guarantees:
- Every state change happens inside one BEGIN IMMEDIATE transaction, so claiming
  an action is atomic: two simultaneous approvals cannot both win, and an action
  can run at most once. A crash while "executing" is never retried; on startup
  such rows are marked failed (recover_interrupted).
- The arguments are stored once, as validated canonical JSON plus its hash. There
  is no way to change them after the action was proposed.
- The audit log records who did what to which action, with the argument HASH and
  LENGTH only. It never contains the arguments, document text or secrets.
"""

import os
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (
    id         TEXT PRIMARY KEY,
    requester  TEXT NOT NULL,
    tool       TEXT NOT NULL,
    args_json  TEXT NOT NULL,
    args_hash  TEXT NOT NULL,
    status     TEXT NOT NULL CHECK (status IN
               ('pending','executing','executed','failed','rejected','expired')),
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    decided_by TEXT,
    decided_at REAL,
    result     TEXT
);
CREATE INDEX IF NOT EXISTS actions_requester_status ON actions (requester, status);
CREATE TABLE IF NOT EXISTS audit (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    event     TEXT NOT NULL,
    action_id TEXT,
    actor     TEXT,
    tool      TEXT,
    args_hash TEXT,
    args_len  INTEGER,
    detail    TEXT
);
"""


class ActionNotFound(Exception):
    """No action has that id."""


class ActionNotPending(Exception):
    """The action exists but is no longer waiting for a decision."""

    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


class PendingLimitReached(Exception):
    """The requester already has the maximum number of pending actions."""


@dataclass(frozen=True)
class ActionRecord:
    id: str
    requester: str
    tool: str
    args_json: str
    args_hash: str
    status: str
    created_at: float
    expires_at: float
    decided_by: str | None
    result: str | None


@dataclass(frozen=True)
class AuditEvent:
    id: int
    ts: float
    event: str
    action_id: str | None
    actor: str | None
    tool: str | None
    args_hash: str | None
    args_len: int | None
    detail: str | None


def _record(row: sqlite3.Row) -> ActionRecord:
    return ActionRecord(
        id=row["id"],
        requester=row["requester"],
        tool=row["tool"],
        args_json=row["args_json"],
        args_hash=row["args_hash"],
        status=row["status"],
        created_at=row["created_at"],
        expires_at=row["expires_at"],
        decided_by=row["decided_by"],
        result=row["result"],
    )


def _audit(
    conn: sqlite3.Connection,
    now: float,
    event: str,
    *,
    action_id: str | None = None,
    actor: str | None = None,
    tool: str | None = None,
    args_hash: str | None = None,
    args_len: int | None = None,
    detail: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO audit (ts, event, action_id, actor, tool, args_hash, args_len, detail) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        # tool and detail can originate from model output, so they are length-capped.
        (now, event, action_id, actor, (tool or "")[:64] or None, args_hash, args_len, (detail or "")[:100] or None),
    )


class ApprovalStore:
    def __init__(self, db_path: str | Path, clock: Callable[[], float] = time.time):
        self._path = str(db_path)
        self._clock = clock  # injectable so tests can move time without sleeping
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._path)
        try:
            conn.executescript(SCHEMA)
        finally:
            conn.close()
        try:
            os.chmod(self._path, 0o600)  # the database holds proposed note text
        except OSError:
            pass

    def check(self) -> bool:
        """Readiness probe: can the database be opened and queried? Never raises."""
        try:
            conn = sqlite3.connect(self._path, timeout=2.0)
            try:
                conn.execute("SELECT 1 FROM actions LIMIT 1").fetchall()
            finally:
                conn.close()
            return True
        except (sqlite3.Error, OSError):
            return False

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One write transaction. BEGIN IMMEDIATE makes concurrent writers take turns."""
        conn = sqlite3.connect(self._path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _expire_stale(self, conn: sqlite3.Connection, now: float) -> None:
        rows = conn.execute(
            "SELECT id, tool, args_hash FROM actions WHERE status = 'pending' AND expires_at <= ?",
            (now,),
        ).fetchall()
        for row in rows:
            conn.execute("UPDATE actions SET status = 'expired' WHERE id = ?", (row["id"],))
            _audit(conn, now, "expired", action_id=row["id"], tool=row["tool"], args_hash=row["args_hash"])

    # --- Writing -----------------------------------------------------------------

    def propose(
        self,
        requester: str,
        tool: str,
        args_json: str,
        args_hash: str,
        *,
        ttl_seconds: int,
        max_pending: int,
    ) -> tuple[str, float]:
        """Store a new pending action. Returns (action id, expiry time)."""
        full = False
        action_id, expires_at = "", 0.0
        with self._tx() as conn:
            now = self._clock()
            self._expire_stale(conn, now)
            (pending,) = conn.execute(
                "SELECT COUNT(*) FROM actions WHERE requester = ? AND status = 'pending'", (requester,)
            ).fetchone()
            if pending >= max_pending:
                full = True
            else:
                action_id = secrets.token_urlsafe(16)  # 128 random bits: not guessable
                expires_at = now + ttl_seconds
                conn.execute(
                    "INSERT INTO actions (id, requester, tool, args_json, args_hash, status, "
                    "created_at, expires_at) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)",
                    (action_id, requester, tool, args_json, args_hash, now, expires_at),
                )
                _audit(
                    conn, now, "proposed", action_id=action_id, actor=requester, tool=tool,
                    args_hash=args_hash, args_len=len(args_json),
                )
        if full:
            raise PendingLimitReached
        return action_id, expires_at

    def claim(self, action_id: str, decider: str) -> ActionRecord:
        """Atomically move pending -> executing. Exactly one caller can ever succeed."""
        problem: Exception | None = None
        claimed: ActionRecord | None = None
        with self._tx() as conn:
            now = self._clock()
            self._expire_stale(conn, now)
            row = conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
            if row is None:
                problem = ActionNotFound()
            elif row["status"] != "pending":
                problem = ActionNotPending(row["status"])
            else:
                conn.execute(
                    "UPDATE actions SET status = 'executing', decided_by = ?, decided_at = ? WHERE id = ?",
                    (decider, now, action_id),
                )
                _audit(
                    conn, now, "approved", action_id=action_id, actor=decider, tool=row["tool"],
                    args_hash=row["args_hash"], args_len=len(row["args_json"]),
                )
                claimed = _record(row)
        # Raised after the transaction committed, so expiry bookkeeping is kept.
        if problem is not None:
            raise problem
        assert claimed is not None
        return claimed

    def reject(self, action_id: str, decider: str) -> ActionRecord:
        problem: Exception | None = None
        rejected: ActionRecord | None = None
        with self._tx() as conn:
            now = self._clock()
            self._expire_stale(conn, now)
            row = conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
            if row is None:
                problem = ActionNotFound()
            elif row["status"] != "pending":
                problem = ActionNotPending(row["status"])
            else:
                conn.execute(
                    "UPDATE actions SET status = 'rejected', decided_by = ?, decided_at = ? WHERE id = ?",
                    (decider, now, action_id),
                )
                _audit(
                    conn, now, "rejected", action_id=action_id, actor=decider, tool=row["tool"],
                    args_hash=row["args_hash"], args_len=len(row["args_json"]),
                )
                rejected = _record(row)
        if problem is not None:
            raise problem
        assert rejected is not None
        return rejected

    def finish(self, action_id: str, *, ok: bool, result: str) -> None:
        """Record the outcome of an action that was claimed. `result` is a short code or id."""
        status = "executed" if ok else "failed"
        with self._tx() as conn:
            now = self._clock()
            updated = conn.execute(
                "UPDATE actions SET status = ?, result = ? WHERE id = ? AND status = 'executing'",
                (status, result[:200], action_id),
            ).rowcount
            if updated:
                row = conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
                _audit(
                    conn, now, status, action_id=action_id, actor=row["decided_by"], tool=row["tool"],
                    args_hash=row["args_hash"], args_len=len(row["args_json"]), detail=result,
                )

    def recover_interrupted(self) -> int:
        """At startup: anything left 'executing' was cut off. Mark it failed, never retry it."""
        with self._tx() as conn:
            now = self._clock()
            rows = conn.execute(
                "SELECT id, tool, args_hash FROM actions WHERE status = 'executing'"
            ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE actions SET status = 'failed', result = 'interrupted' WHERE id = ?", (row["id"],)
                )
                _audit(
                    conn, now, "failed", action_id=row["id"], tool=row["tool"],
                    args_hash=row["args_hash"], detail="interrupted",
                )
            return len(rows)

    def audit(self, event: str, **fields: object) -> None:
        """Record an event that did not change any action (a denial, a rejected proposal)."""
        with self._tx() as conn:
            _audit(conn, self._clock(), event, **fields)  # type: ignore[arg-type]

    # --- Reading -----------------------------------------------------------------

    def get(self, action_id: str) -> ActionRecord | None:
        with self._tx() as conn:
            self._expire_stale(conn, self._clock())
            row = conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
            return _record(row) if row else None

    def list_pending(self, requester: str | None = None) -> list[ActionRecord]:
        """Pending actions, oldest first; only `requester`'s own when given."""
        with self._tx() as conn:
            self._expire_stale(conn, self._clock())
            if requester is None:
                rows = conn.execute(
                    "SELECT * FROM actions WHERE status = 'pending' ORDER BY created_at"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM actions WHERE status = 'pending' AND requester = ? ORDER BY created_at",
                    (requester,),
                ).fetchall()
            return [_record(r) for r in rows]

    def events(self, limit: int = 200) -> list[AuditEvent]:
        with self._tx() as conn:
            rows = conn.execute("SELECT * FROM audit ORDER BY id LIMIT ?", (limit,)).fetchall()
            return [AuditEvent(**{key: row[key] for key in row.keys()}) for row in rows]

    # --- Retention ----------------------------------------------------------------

    def prune(self, retention_days: int) -> int:
        """Delete audit rows and finished/abandoned actions older than the retention period.

        Live work is never touched: pending actions are removed only once they expired
        long ago, and 'executing' actions are left alone. 0 days keeps everything.
        """
        if retention_days <= 0:
            return 0
        cutoff = self._clock() - retention_days * 86400
        with self._tx() as conn:
            deleted = conn.execute("DELETE FROM audit WHERE ts < ?", (cutoff,)).rowcount
            deleted += conn.execute(
                "DELETE FROM actions WHERE created_at < ? AND "
                "(status IN ('executed', 'failed', 'rejected', 'expired') "
                "OR (status = 'pending' AND expires_at < ?))",
                (cutoff, cutoff),
            ).rowcount
        return deleted
