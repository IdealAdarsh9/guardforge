"""Redis-backed shared state for running several GuardForge instances (LIMITS_BACKEND=redis).

What is shared, and how each operation stays correct under concurrency:

* Rate limits: fixed windows per (kind, identity), check-and-increment in ONE Lua script,
  so two instances can never both take the last slot.
* Daily budgets: identity and global counters checked and incremented in ONE Lua script;
  nothing is reserved unless both ceilings allow it.
* LLM concurrency: a set of expiring LEASES (sorted set scored by expiry). An instance that
  crashes while holding a slot cannot leak it: its lease expires and is reclaimed.
* Operational audit: a capped Redis stream with a shared per-key throttle.

There is NO read-modify-write in Python anywhere in this file: every decision is made inside
Redis, atomically. Redis runs a script to completion before anything else.

Failure behaviour (the security decision): FAIL CLOSED. If Redis cannot be reached or answers
with an error, the call raises BackendUnavailable and the request is refused with 503. There
is deliberately NO silent fallback to per-process counters: that would quietly weaken every
limit by a factor of the number of instances. A small circuit breaker stops every request from
paying a connection timeout during an outage and lets the backend recover by itself.

Keys hold only salted HMAC identity hashes (never raw user ids, IPs, keys or prompts), so all
instances must share LOG_HASH_SALT. Clocks: windows, budget days and lease expiry use the
instance wall clock, so instances must be time-synchronised (NTP); a skew of a few seconds is
harmless, a skew of minutes is not.

Not supported: Redis Cluster (scripts touch keys on different slots). Replication is
asynchronous, so after a failover to a replica a few recent counter updates can be lost; the
effect is a brief, bounded over-admission, never a lockout. Redis persistence is optional for
correctness: after a restart without persistence, counters simply start from zero.
"""

import logging
import math
import secrets
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import redis
from redis.exceptions import RedisError
from redis.retry import Retry
from redis.backoff import NoBackoff

from app import telemetry
from app.config import Settings
from app.limits import (
    GLOBAL_IDENTITY,
    BackendUnavailable,
    BudgetExceeded,
    BudgetLimits,
    BudgetUnavailable,
    Hasher,
    Lease,
    LLMBusy,
    RateLimited,
)
from app.metrics import Metrics

logger = logging.getLogger(__name__)

_MINUTE, _HOUR, _DAY = 60, 3600, 86400

# Circuit breaker: after this many consecutive failures stop calling Redis for a few seconds.
_BREAKER_FAILURES = 3
_BREAKER_OPEN_SECONDS = 5.0
# Audit throttle (same values as the SQLite audit): one row per (event, identity) per minute
# and a global per-minute ceiling, so a denial flood cannot flood Redis memory.
_AUDIT_PER_KEY_SECONDS = 60
_AUDIT_GLOBAL_PER_MINUTE = 120
_AUDIT_STREAM_MAXLEN = 10000

# --- Lua scripts ----------------------------------------------------------------------------

# KEYS: minute key, hour key, tracked-identities counter
# ARGV: per_minute, per_hour, minute_ttl, hour_ttl, max_tracked, minute_retry, hour_retry
# Returns: 0 allowed | >0 refused, retry-after seconds | -1 refused: table of identities full
_RATE_LUA = """
local m = tonumber(redis.call('GET', KEYS[1]) or '0')
local hour_value = redis.call('GET', KEYS[2])
local h = tonumber(hour_value or '0')
local retry = 0
if m >= tonumber(ARGV[1]) then retry = tonumber(ARGV[6]) end
if h >= tonumber(ARGV[2]) and tonumber(ARGV[7]) > retry then retry = tonumber(ARGV[7]) end
if retry > 0 then return retry end
if not hour_value then
  -- first request of this identity in this hour: it takes a place in the bounded table
  local n = tonumber(redis.call('GET', KEYS[3]) or '0')
  if n >= tonumber(ARGV[5]) then return -1 end
  redis.call('INCR', KEYS[3])
  if n == 0 then redis.call('EXPIRE', KEYS[3], tonumber(ARGV[4]) * 2) end
end
redis.call('INCR', KEYS[1])
if m == 0 then redis.call('EXPIRE', KEYS[1], ARGV[3]) end
redis.call('INCR', KEYS[2])
if h == 0 then redis.call('EXPIRE', KEYS[2], ARGV[4]) end
return 0
"""

# KEYS: identity usage hash, global usage hash
# ARGV: max_requests, max_tokens, global_max_requests, global_max_tokens, tokens, ttl
# Returns: 0 reserved | 1 identity budget exceeded | 2 global budget exceeded
_BUDGET_LUA = """
local ir = tonumber(redis.call('HGET', KEYS[1], 'r') or '0')
local it = tonumber(redis.call('HGET', KEYS[1], 't') or '0')
local gr = tonumber(redis.call('HGET', KEYS[2], 'r') or '0')
local gt = tonumber(redis.call('HGET', KEYS[2], 't') or '0')
local tokens = tonumber(ARGV[5])
if ir + 1 > tonumber(ARGV[1]) or it + tokens > tonumber(ARGV[2]) then return 1 end
if gr + 1 > tonumber(ARGV[3]) or gt + tokens > tonumber(ARGV[4]) then return 2 end
for i = 1, 2 do
  redis.call('HINCRBY', KEYS[i], 'r', 1)
  redis.call('HINCRBY', KEYS[i], 't', tokens)
  redis.call('EXPIRE', KEYS[i], ARGV[6])
end
return 0
"""

# KEYS: lease set. ARGV: now, size, lease_ttl, token
# Returns {1|0 acquired, number of expired leases reclaimed}
_ACQUIRE_LUA = """
local reclaimed = redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[2]) then return {0, reclaimed} end
redis.call('ZADD', KEYS[1], tonumber(ARGV[1]) + tonumber(ARGV[3]), ARGV[4])
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]) + 60)
return {1, reclaimed}
"""

# KEYS: per-key throttle, global window counter, suppressed counter, stream
# ARGV: per_key_seconds, global_per_minute, maxlen, ts, event, identity, route, detail
# Returns 1 written | 0 suppressed
_AUDIT_LUA = """
if not redis.call('SET', KEYS[1], '1', 'NX', 'EX', ARGV[1]) then
  redis.call('INCR', KEYS[3]); redis.call('EXPIRE', KEYS[3], 3600)
  return 0
end
local c = redis.call('INCR', KEYS[2])
if c == 1 then redis.call('EXPIRE', KEYS[2], 60) end
if c > tonumber(ARGV[2]) then
  redis.call('INCR', KEYS[3]); redis.call('EXPIRE', KEYS[3], 3600)
  return 0
end
local carried = tonumber(redis.call('GET', KEYS[3]) or '0')
redis.call('DEL', KEYS[3])
redis.call('XADD', KEYS[4], 'MAXLEN', '~', ARGV[3], '*',
  'ts', ARGV[4], 'event', ARGV[5], 'identity', ARGV[6], 'route', ARGV[7], 'detail', ARGV[8], 'suppressed', carried)
return 1
"""


# --- Connection, breaker and health ----------------------------------------------------------


class SharedRedis:
    """One Redis connection pool, a circuit breaker and the state the monitoring reads."""

    blocking = True  # callers in async code must run these methods in a worker thread

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        client: "redis.Redis | None" = None,
    ):
        self.prefix = settings.redis_key_prefix
        self.clock = clock
        self._mono = monotonic
        if client is None:
            # No automatic retries: the scripts are not idempotent (a retry after a timeout
            # could count a request twice). The pool is bounded and never waits long.
            pool = redis.BlockingConnectionPool.from_url(
                settings.redis_url,
                max_connections=settings.redis_max_connections,
                timeout=settings.redis_socket_timeout_seconds,
                socket_timeout=settings.redis_socket_timeout_seconds,
                socket_connect_timeout=settings.redis_connect_timeout_seconds,
                decode_responses=True,
                retry=Retry(NoBackoff(), 0),
            )
            client = redis.Redis(connection_pool=pool)
        self.client = client
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until = 0.0
        self.up: bool | None = None  # None until the first call
        self.recoveries = 0
        self.breaker_opened = 0
        self._scripts: dict[str, Any] = {}

    def key(self, *parts: object) -> str:
        return ":".join([self.prefix, *map(str, parts)])

    def script(self, name: str, source: str):
        script = self._scripts.get(name)
        if script is None:
            script = self._scripts[name] = self.client.register_script(source)
        return script

    @property
    def breaker_open(self) -> bool:
        return self._open_until > self._mono()

    def call(self, operation: str, fn: Callable[[], Any]) -> Any:
        """Run one Redis interaction; any failure becomes BackendUnavailable (fail closed)."""
        if self.breaker_open:
            telemetry.backend_call(operation, 0.0, ok=False)
            raise BackendUnavailable
        start = self._mono()
        try:
            result = fn()
        except (RedisError, OSError, ValueError, TypeError) as exc:
            self._record_failure(operation, exc)
            telemetry.backend_call(operation, self._mono() - start, ok=False)
            raise BackendUnavailable from None
        self._record_success()
        telemetry.backend_call(operation, self._mono() - start, ok=True)
        return result

    def _record_failure(self, operation: str, exc: BaseException) -> None:
        with self._lock:
            self._failures += 1
            was_up = self.up is not False
            self.up = False
            if self._failures >= _BREAKER_FAILURES:
                self._open_until = self._mono() + _BREAKER_OPEN_SECONDS
                self.breaker_opened += 1
                telemetry.backend_breaker_opened()
        if was_up:  # log state CHANGES only, and only the exception TYPE (messages can hold the URL)
            logger.error("Shared backend unavailable: operation=%s error=%s", operation, type(exc).__name__)

    def _record_success(self) -> None:
        with self._lock:
            recovered = self.up is False
            self._failures = 0
            self._open_until = 0.0
            self.up = True
            if recovered:
                self.recoveries += 1
        if recovered:
            logger.warning("Shared backend recovered")
            telemetry.backend_recovered()

    def check(self) -> bool:
        """Readiness probe. Never raises; goes through the breaker like every other call."""
        try:
            return bool(self.call("ping", self.client.ping))
        except BackendUnavailable:
            return False

    def close(self) -> None:
        try:
            self.client.close()
            self.client.connection_pool.disconnect()
        except Exception:
            pass


# --- Rate limiter -------------------------------------------------------------------------------


class RedisRateLimiter:
    """Same behaviour as the in-memory RateLimiter, shared by every instance."""

    blocking = True

    def __init__(self, shared: SharedRedis, hasher: Hasher, rules: dict[str, tuple[int, int]], *, max_tracked: int):
        self._s = shared
        self._hash = hasher
        self._rules = rules
        self._max = max_tracked

    def hit(self, kind: str, identity: str) -> None:
        per_minute, per_hour = self._rules[kind]
        now = int(self._s.clock())
        minute, hour = now // _MINUTE, now // _HOUR
        who = self._hash("rl:" + kind, identity)  # never the raw user id or IP
        keys = [
            self._s.key("rl", kind, who, "m", minute),
            self._s.key("rl", kind, who, "h", hour),
            self._s.key("rl", "tracked", hour),
        ]
        argv = [per_minute, per_hour, _MINUTE + 5, _HOUR + 5, self._max,
                _MINUTE - now % _MINUTE, _HOUR - now % _HOUR]
        script = self._s.script("rate", _RATE_LUA)
        try:
            verdict = int(self._s.call("rate_limit", lambda: script(keys=keys, args=argv)))
        except BackendUnavailable:
            telemetry.backend_decision("rate_limit", "error")
            raise
        if verdict == 0:
            telemetry.backend_decision("rate_limit", "allowed")
            return
        telemetry.backend_decision("rate_limit", "rejected")
        raise RateLimited(retry_after=_MINUTE if verdict < 0 else verdict)

    def tracked(self) -> int:
        """Identities seen this hour (the bounded table). 0 if Redis is unavailable."""
        try:
            hour = int(self._s.clock()) // _HOUR
            return int(self._s.call("rate_limit", lambda: self._s.client.get(self._s.key("rl", "tracked", hour))) or 0)
        except BackendUnavailable:
            return 0


# --- Budgets and operational audit ----------------------------------------------------------------


class RedisBudget:
    """Daily request/token budgets and the operational audit, shared by every instance."""

    blocking = True

    def __init__(self, shared: SharedRedis, limits: BudgetLimits, *, salt: str, metrics: Metrics | None = None):
        self._s = shared
        self.limits = limits
        self.salt = salt
        self._metrics = metrics

    def _today(self) -> tuple[str, int]:
        now = datetime.fromtimestamp(self._s.clock(), tz=timezone.utc)
        tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return now.strftime("%Y-%m-%d"), max(1, math.ceil((tomorrow - now).total_seconds()))

    def reserve(self, identity: str, anonymous: bool, tokens: int) -> None:
        lim = self.limits
        day, seconds_left = self._today()
        keys = [self._s.key("bud", day, identity), self._s.key("bud", day, GLOBAL_IDENTITY)]
        argv = [
            lim.anon_requests if anonymous else lim.user_requests,
            lim.anon_tokens if anonymous else lim.user_tokens,
            lim.global_requests, lim.global_tokens, tokens,
            seconds_left + 2 * _DAY,  # keep two more days, then Redis forgets them by itself
        ]
        script = self._s.script("budget", _BUDGET_LUA)
        try:
            verdict = int(self._s.call("budget", lambda: script(keys=keys, args=argv)))
        except BackendUnavailable:
            telemetry.backend_decision("budget", "error")
            raise BudgetUnavailable from None
        if verdict == 0:
            telemetry.backend_decision("budget", "allowed")
            return
        telemetry.backend_decision("budget", "rejected")
        raise BudgetExceeded("identity" if verdict == 1 else "global", seconds_left)

    def usage(self, identity: str) -> dict[str, Any]:
        day, seconds_left = self._today()
        try:
            requests, tokens = self._s.call(
                "budget", lambda: self._s.client.hmget(self._s.key("bud", day, identity), "r", "t")
            )
        except BackendUnavailable:
            raise BudgetUnavailable from None
        return {
            "day": day,
            "requests": int(requests or 0),
            "estimated_tokens": int(tokens or 0),
            "resets_in_seconds": seconds_left,
        }

    def global_usage(self) -> dict[str, Any]:
        return self.usage(GLOBAL_IDENTITY)

    def check(self) -> bool:
        return self._s.check()

    # -- operational audit (shared, capped, throttled) --------------------------------------------

    def audit_event(self, event: str, identity: str | None, route: str | None, detail: str | None = None) -> None:
        """Record a denial. Throttled; never raises (auditing must not break a request)."""
        try:
            who = identity or ""
            keys = [
                self._s.key("audit", "seen", event, who),
                self._s.key("audit", "window", int(self._s.clock()) // _MINUTE),
                self._s.key("audit", "suppressed", event, who),
                self._s.key("audit", "stream"),
            ]
            argv = [_AUDIT_PER_KEY_SECONDS, _AUDIT_GLOBAL_PER_MINUTE, _AUDIT_STREAM_MAXLEN, self._s.clock(),
                    event, who, (route or "")[:100], (detail or "")[:100]]
            script = self._s.script("audit", _AUDIT_LUA)
            written = self._s.call("audit", lambda: script(keys=keys, args=argv))
            if not int(written) and self._metrics:
                self._metrics.inc("audit_events_suppressed")
        except Exception:
            pass

    def ops_events(self, limit: int = 200) -> list[dict[str, Any]]:
        entries = self._s.call("audit", lambda: self._s.client.xrange(self._s.key("audit", "stream"), count=limit))
        return [
            {
                "id": entry_id,
                "ts": float(fields["ts"]),
                "event": fields["event"],
                "identity": fields["identity"] or None,
                "route": fields["route"] or None,
                "detail": fields["detail"] or None,
                "suppressed": int(fields["suppressed"]),
            }
            for entry_id, fields in entries
        ]

    def prune(self, retention_days: int) -> int:
        """Trim audit entries older than the retention period. Usage keys expire on their own."""
        if retention_days <= 0:
            return 0
        cutoff_ms = int((self._s.clock() - retention_days * _DAY) * 1000)
        try:
            return int(self._s.call("audit", lambda: self._s.client.xtrim(
                self._s.key("audit", "stream"), minid=cutoff_ms)))
        except BackendUnavailable:
            return 0


# --- LLM concurrency ---------------------------------------------------------------------------------


class RedisGate:
    """At most `size` model calls at once ACROSS ALL INSTANCES. Never waits: a full gate fails fast.

    Each admitted call holds a `Lease` handle (its own unique token) that expires after `lease_seconds`. Normal completion
    releases it at once; if an instance dies mid-call, the lease simply expires and the slot
    is reclaimed by the next acquire. `lease_seconds` must exceed the longest possible model
    call, otherwise a slow call could lose its lease and allow brief over-admission.
    """

    blocking = True

    def __init__(self, shared: SharedRedis, size: int, lease_seconds: float):
        self._s = shared
        self._size = size
        self._ttl = max(1, math.ceil(lease_seconds))

    @property
    def in_flight(self) -> int:
        """Live leases across all instances; 0 if Redis is unavailable (monitoring only)."""
        try:
            now = self._s.clock()
            return int(self._s.call("concurrency", lambda: self._s.client.zcount(
                self._s.key("gate"), f"({now}", "+inf")))
        except BackendUnavailable:
            return 0

    def acquire(self) -> Lease:
        """Take a slot and return the handle that owns it. The holder releases that handle."""
        token = secrets.token_hex(8)
        keys = [self._s.key("gate")]
        argv = [self._s.clock(), self._size, self._ttl, token]
        script = self._s.script("acquire", _ACQUIRE_LUA)
        try:
            acquired, reclaimed = self._s.call("concurrency", lambda: script(keys=keys, args=argv))
        except BackendUnavailable:
            telemetry.backend_decision("concurrency", "error")
            # The script may have run even though its reply was lost (timeout): free that
            # token if we can. If Redis really is down this also fails and the lease simply
            # expires after its lifetime, exactly like a crashed instance's.
            self._free_token(token)
            raise
        if int(reclaimed):
            telemetry.backend_leases_expired(int(reclaimed))
        if not int(acquired):
            telemetry.backend_decision("concurrency", "rejected")
            raise LLMBusy
        telemetry.backend_decision("concurrency", "allowed")
        return Lease(token, self._on_release)

    def release(self, lease: Lease) -> None:
        """Release exactly `lease`. Idempotent and best effort: never raises."""
        lease.release()

    def _on_release(self, lease: Lease) -> None:
        self._free_token(lease.token)

    def _free_token(self, token: str) -> None:
        try:  # best effort: if Redis is down the lease expires by itself
            self._s.call("concurrency", lambda: self._s.client.zrem(self._s.key("gate"), token))
        except Exception:  # BackendUnavailable or anything unexpected: never fail a finished request
            pass


def lease_seconds(settings: Settings) -> float:
    """Upper bound of one admitted model call: every attempt, the backoff, plus a margin."""
    return settings.llm_timeout_seconds * (settings.llm_max_retries + 1) + 30.0
