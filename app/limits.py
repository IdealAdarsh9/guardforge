"""Rate limits, durable daily budgets and the LLM concurrency gate.

Three separate controls, each failing closed:

* RateLimiter: fixed-window counters (per minute and per hour) held IN MEMORY.
  They are valid for ONE application process only. Running several workers or
  hosts gives every process its own counters; this is not distributed rate
  limiting. Windows use a monotonic clock. The number of tracked identities is
  bounded; when the table is full, NEW identities are refused (never evicting an
  active one, so an attacker cannot reset someone else's counter).
* With LIMITS_BACKEND=redis all three controls live in Redis instead (app/shared_state.py) and
  are shared by every instance; the description below is the single-process default.
* UsageBudget: per-day request and estimated-token budgets in SQLite, reserved
  atomically (BEGIN IMMEDIATE) before the model is called, never refunded.
* LLMGate: a bounded, non-blocking limit on simultaneous model calls.

Identities are the server-verified user id, or the TCP peer address for anonymous
and failed-auth traffic (request.client.host; the app never parses
X-Forwarded-For itself). Stored or logged identities are salted HMAC hashes.
"""

import hashlib
import hmac
import math
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from app.auth import Principal
from app.config import Settings
from app.metrics import Metrics

GLOBAL_IDENTITY = "*"
_MINUTE, _HOUR = 60.0, 3600.0


# --- Storage/backend interfaces (the seam for a future shared implementation) ---------------
#
# Application code (app/middleware.py, app/main.py, app/health.py) talks only to these
# three small interfaces through the `Limits` container. The implementations in this file are
# process-local (memory) or single-host (SQLite); app/shared_state.py provides the Redis ones
# behind the same methods, selected by LIMITS_BACKEND.


class RateLimitBackend(Protocol):
    """Per-identity request counting. Must be atomic per identity and raise RateLimited."""

    def hit(self, kind: str, identity: str) -> None: ...

    def tracked(self) -> int: ...


class BudgetBackend(Protocol):
    """Durable daily budgets and the operational audit. `reserve` must be atomic."""

    limits: "BudgetLimits"
    salt: str

    def reserve(self, identity: str, anonymous: bool, tokens: int) -> None: ...

    def usage(self, identity: str) -> dict[str, Any]: ...

    def global_usage(self) -> dict[str, Any]: ...

    def check(self) -> bool: ...

    def audit_event(self, event: str, identity: str | None, route: str | None, detail: str | None = None) -> None: ...

    def ops_events(self, limit: int = 200) -> list[dict[str, Any]]: ...

    def prune(self, retention_days: int) -> int: ...


class ConcurrencyBackend(Protocol):
    """Bounded, non-blocking admission for model calls."""

    @property
    def in_flight(self) -> int: ...

    def acquire(self) -> "Lease": ...

    def release(self, lease: "Lease") -> None: ...


class Lease:
    """One admitted model call's concurrency slot. The holder releases exactly this lease.

    Ownership is the handle itself, not a position in any shared queue, so requests that finish
    in a different order from which they started each free their own slot. Releasing twice is
    harmless (only the first call has an effect).
    """

    __slots__ = ("token", "_on_release", "_lock", "_released")

    def __init__(self, token: str, on_release: Callable[["Lease"], None]):
        self.token = token
        self._on_release = on_release
        self._lock = threading.Lock()
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True  # marked first: a failing release is never retried twice
        self._on_release(self)

    def __repr__(self) -> str:  # never show the token
        return f"Lease(released={self._released})"


class RateLimited(Exception):
    def __init__(self, retry_after: int):
        super().__init__("rate limited")
        self.retry_after = max(1, int(retry_after))


class BudgetExceeded(Exception):
    def __init__(self, scope: str, retry_after: int):
        super().__init__("budget exceeded")
        self.scope = scope  # "identity" or "global"
        self.retry_after = max(1, int(retry_after))


class BudgetUnavailable(Exception):
    """The budget store cannot be used. Callers must deny the request."""


class LLMBusy(Exception):
    """Too many model calls are already running."""


class BackendUnavailable(Exception):
    """The shared backend (Redis) cannot be used. Callers must DENY the request (fail closed)."""


# --- Identity hashing --------------------------------------------------------------


class Hasher:
    """Salted HMAC of an identity, shortened. Not reversible without the salt."""

    def __init__(self, salt: str):
        self._key = salt.encode()

    def __call__(self, kind: str, value: str) -> str:
        return hmac.new(self._key, f"{kind}:{value}".encode(), hashlib.sha256).hexdigest()[:16]


# --- Rate limiter -----------------------------------------------------------------


class _Entry:
    __slots__ = ("minute_start", "minute_count", "hour_start", "hour_count")

    def __init__(self, now: float):
        self.minute_start = self.hour_start = now
        self.minute_count = self.hour_count = 0


class RateLimiter:
    """Fixed-window limiter. `rules` maps a bucket kind to (per_minute, per_hour)."""

    def __init__(
        self,
        rules: dict[str, tuple[int, int]],
        *,
        max_tracked: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._rules = rules
        self._max = max_tracked
        self._clock = clock
        self._lock = threading.Lock()
        self._tables: dict[str, dict[str, _Entry]] = {kind: {} for kind in rules}

    def _total(self) -> int:
        # The cap is global: user, anonymous and failed-auth identities share it.
        return sum(len(table) for table in self._tables.values())

    def tracked(self) -> int:
        with self._lock:
            return self._total()

    def hit(self, kind: str, identity: str) -> None:
        """Count one request or raise RateLimited. Nothing is counted when refused."""
        per_minute, per_hour = self._rules[kind]
        with self._lock:  # one lock: concurrent requests cannot both pass the last slot
            now = self._clock()
            table = self._tables[kind]
            entry = table.get(identity)
            if entry is None:
                if self._total() >= self._max:
                    for each in self._tables.values():
                        self._purge(each, now)
                if self._total() >= self._max:
                    raise RateLimited(retry_after=_MINUTE)  # full: refuse new identities
                entry = table[identity] = _Entry(now)
            if now - entry.minute_start >= _MINUTE:
                entry.minute_start, entry.minute_count = now, 0
            if now - entry.hour_start >= _HOUR:
                entry.hour_start, entry.hour_count = now, 0
            retry = 0.0
            if entry.minute_count >= per_minute:
                retry = max(retry, entry.minute_start + _MINUTE - now)
            if entry.hour_count >= per_hour:
                retry = max(retry, entry.hour_start + _HOUR - now)
            if retry:
                raise RateLimited(retry_after=math.ceil(retry))
            entry.minute_count += 1
            entry.hour_count += 1

    @staticmethod
    def _purge(table: dict[str, _Entry], now: float) -> None:
        expired = [key for key, e in table.items() if now - e.hour_start >= _HOUR]
        for key in expired:
            del table[key]


# --- Token estimate ---------------------------------------------------------------


def estimate_tokens(prompt_chars: int, max_output_tokens: int) -> int:
    """Prompt characters / 4 (rounded up) plus the most the model may write."""
    return math.ceil(prompt_chars / 4) + max_output_tokens


def prompt_chars(messages: Sequence[dict[str, Any]], tools: Sequence[Any] | None = None) -> int:
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if tools:
        total += len(repr(tools))
    return total


# --- Durable budgets --------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS usage (
    day TEXT NOT NULL,
    identity TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    tokens INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, identity)
);
CREATE TABLE IF NOT EXISTS ops_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event TEXT NOT NULL,
    identity TEXT,
    route TEXT,
    detail TEXT,
    suppressed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ops_audit_ts ON ops_audit (ts);
"""


@dataclass(frozen=True)
class BudgetLimits:
    user_requests: int
    user_tokens: int
    anon_requests: int
    anon_tokens: int
    global_requests: int
    global_tokens: int


# Operational audit throttle: at most one row per (event, identity) per minute, and
# at most this many rows per minute overall, so a denial flood cannot flood the disk.
_AUDIT_PER_KEY_SECONDS = 60.0
_AUDIT_GLOBAL_PER_MINUTE = 120
_AUDIT_MAX_KEYS = 10000


class UsageBudget:
    def __init__(
        self,
        path: str | Path,
        limits: BudgetLimits,
        *,
        clock: Callable[[], float] = time.time,
        salt: str | None = None,
        metrics: Metrics | None = None,
    ):
        self._path = str(path)
        self.limits = limits
        self._clock = clock
        self._metrics = metrics
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._path, timeout=5.0)
        try:
            conn.executescript(_SCHEMA)
            if salt:
                self.salt = salt
            else:
                conn.execute(
                    "INSERT OR IGNORE INTO meta (key, value) VALUES ('hash_salt', ?)",
                    (secrets.token_hex(32),),
                )
                conn.commit()
                (self.salt,) = conn.execute("SELECT value FROM meta WHERE key = 'hash_salt'").fetchone()
        finally:
            conn.close()
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass
        self._audit_lock = threading.Lock()
        self._audit_seen: dict[tuple[str, str], list[float]] = {}  # key -> [last_ts, suppressed]
        self._audit_window = [0.0, 0]  # [window_start, rows_written]

    # -- helpers --------------------------------------------------------------

    @contextmanager
    def _tx(self):
        conn = sqlite3.connect(self._path, timeout=5.0, isolation_level=None)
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

    def _today(self) -> tuple[str, int]:
        now = datetime.fromtimestamp(self._clock(), tz=timezone.utc)
        tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return now.strftime("%Y-%m-%d"), max(1, math.ceil((tomorrow - now).total_seconds()))

    # -- budgets --------------------------------------------------------------

    def reserve(self, identity: str, anonymous: bool, tokens: int) -> None:
        """Atomically reserve one request and `tokens` for `identity` and the global ceiling.

        Raises BudgetExceeded (nothing reserved) or BudgetUnavailable (deny the request).
        """
        lim = self.limits
        max_requests = lim.anon_requests if anonymous else lim.user_requests
        max_tokens = lim.anon_tokens if anonymous else lim.user_tokens
        day, seconds_left = self._today()
        try:
            with self._tx() as conn:
                rows = {
                    r[0]: (r[1], r[2])
                    for r in conn.execute(
                        "SELECT identity, requests, tokens FROM usage WHERE day = ? AND identity IN (?, ?)",
                        (day, identity, GLOBAL_IDENTITY),
                    )
                }
                used_r, used_t = rows.get(identity, (0, 0))
                glob_r, glob_t = rows.get(GLOBAL_IDENTITY, (0, 0))
                if used_r + 1 > max_requests or used_t + tokens > max_tokens:
                    raise BudgetExceeded("identity", seconds_left)
                if glob_r + 1 > lim.global_requests or glob_t + tokens > lim.global_tokens:
                    raise BudgetExceeded("global", seconds_left)
                for key in (identity, GLOBAL_IDENTITY):
                    conn.execute(
                        "INSERT INTO usage (day, identity, requests, tokens) VALUES (?, ?, 1, ?) "
                        "ON CONFLICT (day, identity) DO UPDATE SET "
                        "requests = requests + 1, tokens = tokens + excluded.tokens",
                        (day, key, tokens),
                    )
        except BudgetExceeded:
            raise
        except (sqlite3.Error, OSError):
            raise BudgetUnavailable from None

    def usage(self, identity: str) -> dict[str, Any]:
        day, seconds_left = self._today()
        try:
            with self._tx() as conn:
                row = conn.execute(
                    "SELECT requests, tokens FROM usage WHERE day = ? AND identity = ?", (day, identity)
                ).fetchone()
        except (sqlite3.Error, OSError):
            raise BudgetUnavailable from None
        return {
            "day": day,
            "requests": row[0] if row else 0,
            "estimated_tokens": row[1] if row else 0,
            "resets_in_seconds": seconds_left,
        }

    def check(self) -> bool:
        """Readiness probe: can the database be opened and queried? Never raises."""
        try:
            conn = sqlite3.connect(self._path, timeout=2.0)
            try:
                conn.execute("SELECT 1 FROM usage LIMIT 1").fetchall()
            finally:
                conn.close()
            return True
        except (sqlite3.Error, OSError):
            return False

    def global_usage(self) -> dict[str, Any]:
        return self.usage(GLOBAL_IDENTITY)

    # -- operational audit ----------------------------------------------------

    def audit_event(self, event: str, identity: str | None, route: str | None, detail: str | None = None) -> None:
        """Record a denial (auth failure, rate limit, budget). Throttled; never raises."""
        try:
            now = self._clock()
            key = (event, identity or "")
            with self._audit_lock:
                if len(self._audit_seen) > _AUDIT_MAX_KEYS:
                    self._audit_seen.clear()
                state = self._audit_seen.get(key)
                if state is not None and now - state[0] < _AUDIT_PER_KEY_SECONDS:
                    state[1] += 1
                    suppressed_now = True
                else:
                    if now - self._audit_window[0] >= 60.0:
                        self._audit_window = [now, 0]
                    if self._audit_window[1] >= _AUDIT_GLOBAL_PER_MINUTE:
                        suppressed_now = True
                        if state is not None:
                            state[1] += 1
                    else:
                        suppressed_now = False
                        self._audit_window[1] += 1
                        carried = int(state[1]) if state else 0
                        self._audit_seen[key] = [now, 0]
            if suppressed_now:
                if self._metrics:
                    self._metrics.inc("audit_events_suppressed")
                return
            with self._tx() as conn:
                conn.execute(
                    "INSERT INTO ops_audit (ts, event, identity, route, detail, suppressed) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (now, event, identity, (route or "")[:100] or None, (detail or "")[:100] or None, carried),
                )
        except Exception:  # auditing must never break a request
            pass

    def ops_events(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._tx() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM ops_audit ORDER BY id LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # -- retention --------------------------------------------------------------

    def prune(self, retention_days: int) -> int:
        """Delete operational audit rows and usage days older than the retention period."""
        if retention_days <= 0:
            return 0
        cutoff_ts = self._clock() - retention_days * 86400
        cutoff_day = datetime.fromtimestamp(cutoff_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        with self._tx() as conn:
            a = conn.execute("DELETE FROM ops_audit WHERE ts < ?", (cutoff_ts,)).rowcount
            u = conn.execute("DELETE FROM usage WHERE day < ?", (cutoff_day,)).rowcount
        return a + u


# --- LLM concurrency gate ----------------------------------------------------------


class LLMGate:
    """At most `size` model calls at once. Never waits: a full gate fails fast."""

    def __init__(self, size: int):
        self._size = size
        self._lock = threading.Lock()
        self._in_flight = 0

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def acquire(self) -> Lease:
        with self._lock:
            if self._in_flight >= self._size:
                raise LLMBusy
            self._in_flight += 1
        return Lease(secrets.token_hex(8), self._free)

    def release(self, lease: Lease) -> None:
        lease.release()

    def _free(self, lease: Lease) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)


# --- Container and caller identity --------------------------------------------------


@dataclass
class Limits:
    settings: Settings
    metrics: Metrics
    hasher: Hasher
    gate: ConcurrencyBackend
    rate: RateLimitBackend | None  # None when RATE_LIMIT_ENABLED=false
    budget: BudgetBackend | None  # None when disabled OR when the database failed to open
    budget_enabled: bool
    budget_failed: bool = False
    shared: Any = None  # app.shared_state.SharedRedis when LIMITS_BACKEND=redis, else None


def build_limits(
    settings: Settings,
    *,
    metrics: Metrics | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    wall: Callable[[], float] = time.time,
) -> Limits:
    metrics = metrics or Metrics()
    if settings.limits_backend == "redis":
        return _build_shared_limits(settings, metrics, wall=wall)
    budget: UsageBudget | None = None
    failed = False
    if settings.budgets_enabled:
        try:
            budget = UsageBudget(
                settings.usage_db,
                BudgetLimits(
                    settings.budget_user_daily_requests,
                    settings.budget_user_daily_tokens,
                    settings.budget_anon_daily_requests,
                    settings.budget_anon_daily_tokens,
                    settings.budget_global_daily_requests,
                    settings.budget_global_daily_tokens,
                ),
                clock=wall,
                salt=settings.log_hash_salt,
                metrics=metrics,
            )
        except (sqlite3.Error, OSError):
            failed = True  # fail closed: LLM-bound requests get 503
    salt = settings.log_hash_salt or (budget.salt if budget else secrets.token_hex(32))
    rate = None
    if settings.rate_limit_enabled:
        rate = RateLimiter(
            {
                "user": (settings.rate_limit_user_per_minute, settings.rate_limit_user_per_hour),
                "anon": (settings.rate_limit_anon_per_minute, settings.rate_limit_anon_per_hour),
                "auth_fail": (settings.rate_limit_auth_fail_per_minute, settings.rate_limit_auth_fail_per_hour),
            },
            max_tracked=settings.rate_limit_max_tracked,
            clock=monotonic,
        )
    return Limits(
        settings=settings,
        metrics=metrics,
        hasher=Hasher(salt),
        gate=LLMGate(settings.llm_concurrency),
        rate=rate,
        budget=budget,
        budget_enabled=settings.budgets_enabled,
        budget_failed=failed,
    )


def _build_shared_limits(settings: Settings, metrics: Metrics, *, wall: Callable[[], float]) -> Limits:
    """All three controls in Redis. The connection is lazy: an unreachable Redis does not stop
    the process from starting, it makes every limited request fail closed (503) and /ready
    report not-ready until Redis answers."""
    from app.shared_state import (  # local import: redis is only needed in this mode
        RedisBudget, RedisGate, RedisRateLimiter, SharedRedis, lease_seconds,
    )

    shared = SharedRedis(settings, clock=wall)
    hasher = Hasher(settings.log_hash_salt)  # validate_settings guarantees it is set in this mode
    rate = None
    if settings.rate_limit_enabled:
        rate = RedisRateLimiter(
            shared, hasher,
            {
                "user": (settings.rate_limit_user_per_minute, settings.rate_limit_user_per_hour),
                "anon": (settings.rate_limit_anon_per_minute, settings.rate_limit_anon_per_hour),
                "auth_fail": (settings.rate_limit_auth_fail_per_minute, settings.rate_limit_auth_fail_per_hour),
            },
            max_tracked=settings.rate_limit_max_tracked,
        )
    budget = None
    if settings.budgets_enabled:
        budget = RedisBudget(
            shared,
            BudgetLimits(
                settings.budget_user_daily_requests, settings.budget_user_daily_tokens,
                settings.budget_anon_daily_requests, settings.budget_anon_daily_tokens,
                settings.budget_global_daily_requests, settings.budget_global_daily_tokens,
            ),
            salt=settings.log_hash_salt,
            metrics=metrics,
        )
    return Limits(
        settings=settings,
        metrics=metrics,
        hasher=hasher,
        gate=RedisGate(shared, settings.llm_concurrency, lease_seconds(settings)),
        rate=rate,
        budget=budget,
        budget_enabled=settings.budgets_enabled,
        shared=shared,
    )


@dataclass(frozen=True)
class Caller:
    """Who is calling, as established once per request by the rate-limit middleware."""

    principal: Principal
    auth_failed: bool  # an API key was sent but not recognized
    ip: str
    identity_hash: str  # user hash, or IP hash for anonymous / failed-auth callers

    @property
    def budget_anonymous(self) -> bool:
        return self.principal.is_anonymous
