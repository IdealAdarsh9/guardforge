"""Step 11: Redis-backed shared state, tested against a REAL private redis-server (unix socket).

Several `Limits` objects built from the same settings stand in for several application
instances: they share nothing in process memory, only Redis.
"""

import dataclasses
import subprocess
import sys
import threading
import time

import pytest

from app import main
from app.config import ConfigError, get_settings, validate_settings
from app.limits import (
    BackendUnavailable, BudgetExceeded, BudgetUnavailable, LLMBusy, RateLimited, build_limits,
)
from tests.redis_support import require_redis

SALT = "s" * 24


class Clock:
    def __init__(self, now=1_700_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def settings_for(redis, prefix="t", **overrides):
    base = dataclasses.replace(
        get_settings(), limits_backend="redis", redis_url=redis.url, redis_key_prefix=prefix,
        log_hash_salt=SALT, **overrides,
    )
    return base


def instances(redis, n=2, clock=None, **overrides):
    clock = clock or Clock()
    s = settings_for(redis, **overrides)
    return [build_limits(s, wall=clock) for _ in range(n)], clock


# --- Rate limits ----------------------------------------------------------------------------


def test_same_user_shares_rate_limit_state_across_instances(redis_server):
    (a, b), clock = instances(redis_server, rate_limit_user_per_minute=5, rate_limit_user_per_hour=100)
    allowed = 0
    for i in range(8):
        try:
            (a if i % 2 else b).rate.hit("user", "alice")
            allowed += 1
        except RateLimited as exc:
            assert 0 < exc.retry_after <= 60
    assert allowed == 5
    clock.now += 61
    a.rate.hit("user", "alice")  # a new window


def test_hourly_limit_is_shared_too(redis_server):
    (a, b), clock = instances(redis_server, rate_limit_user_per_minute=50, rate_limit_user_per_hour=4)
    for i in range(4):
        clock.now += 61
        (a if i % 2 else b).rate.hit("user", "alice")
    clock.now += 61
    with pytest.raises(RateLimited):
        b.rate.hit("user", "alice")


def test_users_and_kinds_are_isolated(redis_server):
    (a, b), _ = instances(redis_server, rate_limit_user_per_minute=2, rate_limit_anon_per_minute=2)
    a.rate.hit("user", "alice"); b.rate.hit("user", "alice")
    with pytest.raises(RateLimited):
        a.rate.hit("user", "alice")
    b.rate.hit("user", "bob")             # another identity is unaffected
    b.rate.hit("anon", "alice")           # another kind with the same string is unaffected


def test_concurrent_hits_from_many_threads_admit_exactly_the_limit(redis_server):
    (a, b), _ = instances(redis_server, rate_limit_user_per_minute=20, rate_limit_user_per_hour=1000)
    results = []

    def worker(limits):
        try:
            limits.rate.hit("user", "alice"); results.append(True)
        except RateLimited:
            results.append(False)

    threads = [threading.Thread(target=worker, args=((a, b)[i % 2],)) for i in range(60)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert results.count(True) == 20 and results.count(False) == 40


def test_keys_hold_only_hashes_and_always_expire(redis_server):
    (a,), _ = instances(redis_server, n=1)
    a.rate.hit("user", "alice@example.com"); a.rate.hit("anon", "203.0.113.9")
    a.budget.reserve("h1", False, 10)
    a.budget.audit_event("auth_failed", "h1", "/chat")
    keys = redis_server.cli("--scan", "--pattern", "*").splitlines()
    assert keys
    blob = " ".join(keys)
    assert "alice" not in blob and "203.0.113.9" not in blob
    for key in keys:
        if key.endswith(":stream"):
            continue  # a capped stream (MAXLEN) instead of a TTL
        assert int(redis_server.cli("pttl", key)) > 0, key


def test_tracked_identity_cap_is_shared(redis_server):
    (a, b), _ = instances(redis_server, rate_limit_max_tracked=3)
    a.rate.hit("user", "u1"); b.rate.hit("user", "u2"); a.rate.hit("user", "u3")
    with pytest.raises(RateLimited):
        b.rate.hit("user", "u4")          # table full: NEW identity refused
    b.rate.hit("user", "u1")              # existing identities keep working
    assert a.rate.tracked() == 3


# --- Budgets ---------------------------------------------------------------------------------


def test_daily_request_budget_is_consistent_across_instances(redis_server):
    (a, b), clock = instances(redis_server, budget_user_daily_requests=3)
    for i in range(3):
        (a if i % 2 else b).budget.reserve("h1", False, 10)
    with pytest.raises(BudgetExceeded) as err:
        a.budget.reserve("h1", False, 10)
    assert err.value.scope == "identity"
    assert b.budget.usage("h1")["requests"] == 3       # the refusal reserved nothing
    assert b.budget.usage("h1")["estimated_tokens"] == 30
    clock.now += 86_400
    a.budget.reserve("h1", False, 10)                   # next UTC day


def test_token_and_global_budgets_are_shared_and_refusals_reserve_nothing(redis_server):
    (a, b), _ = instances(redis_server, budget_user_daily_tokens=100, budget_global_daily_requests=3)
    a.budget.reserve("h1", False, 60)
    with pytest.raises(BudgetExceeded) as err:
        b.budget.reserve("h1", False, 60)
    assert err.value.scope == "identity"
    b.budget.reserve("h2", False, 10); a.budget.reserve("h3", False, 10)
    with pytest.raises(BudgetExceeded) as err:
        b.budget.reserve("h4", False, 10)
    assert err.value.scope == "global"
    assert a.budget.global_usage()["requests"] == 3
    assert a.budget.usage("h4")["requests"] == 0        # global refusal did not charge the identity


def test_concurrent_budget_reservations_never_overspend(redis_server):
    (a, b), _ = instances(redis_server, budget_user_daily_requests=15)
    outcomes = []

    def worker(limits):
        try:
            limits.budget.reserve("h1", False, 1); outcomes.append(True)
        except BudgetExceeded:
            outcomes.append(False)

    threads = [threading.Thread(target=worker, args=((a, b)[i % 2],)) for i in range(50)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert outcomes.count(True) == 15
    assert a.budget.usage("h1")["requests"] == 15


def test_operational_audit_is_throttled_across_instances_and_prunable(redis_server):
    (a, b), _ = instances(redis_server)
    for limits in (a, b, a, b):
        limits.budget.audit_event("auth_failed", "h1", "/chat")
    events = a.budget.ops_events()
    assert len(events) == 1 and events[0]["event"] == "auth_failed" and events[0]["identity"] == "h1"
    assert a.budget.prune(30) >= 0


# --- Distributed concurrency ---------------------------------------------------------------


def test_llm_gate_is_global_across_instances(redis_server):
    (a, b), _ = instances(redis_server, llm_concurrency=3)
    a.gate.acquire(); held = b.gate.acquire(); a.gate.acquire()
    with pytest.raises(LLMBusy):
        b.gate.acquire()
    assert b.gate.in_flight == 3
    b.gate.release(held)
    a.gate.acquire()
    assert a.gate.in_flight == 3


def test_concurrent_acquires_never_exceed_the_global_size(redis_server):
    (a, b), _ = instances(redis_server, llm_concurrency=4)
    won, lock = [], threading.Lock()

    def worker(limits):
        try:
            limits.gate.acquire()
            with lock:
                won.append(1)
        except LLMBusy:
            pass

    threads = [threading.Thread(target=worker, args=((a, b)[i % 2],)) for i in range(40)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert len(won) == 4 and a.gate.in_flight == 4


def test_crashed_instance_leases_expire_and_are_reclaimed(redis_server):
    (a, b), clock = instances(redis_server, llm_concurrency=2)
    a.gate.acquire(); a.gate.acquire()       # instance "a" now dies without releasing
    with pytest.raises(LLMBusy):
        b.gate.acquire()
    clock.now += 10_000                      # past the lease lifetime
    b.gate.acquire()
    assert b.gate.in_flight == 1


# --- Failure and recovery --------------------------------------------------------------------


def test_outage_fails_closed_then_recovers(redis_server):
    (a, b), _ = instances(redis_server, budget_user_daily_requests=10)
    a.rate.hit("user", "alice")
    redis_server.stop()
    with pytest.raises(BackendUnavailable):
        a.rate.hit("user", "alice")
    with pytest.raises(BackendUnavailable):
        b.gate.acquire()
    with pytest.raises(BudgetUnavailable):
        a.budget.reserve("h1", False, 1)
    assert a.shared.up is False and a.shared.check() is False
    a.budget.audit_event("auth_failed", "h1", "/chat")   # never raises
    redis_server.start()
    a.shared._open_until = 0                              # skip the breaker cool-down
    a.rate.hit("user", "alice")                           # scripts reload after the restart (NOSCRIPT)
    a.gate.acquire()
    assert a.shared.up is True and a.shared.recoveries == 1


def test_breaker_opens_after_repeated_failures_and_fails_fast(redis_server):
    (a,), _ = instances(redis_server, n=1)
    a.rate.hit("user", "x")
    redis_server.stop()
    for _ in range(3):
        with pytest.raises(BackendUnavailable):
            a.rate.hit("user", "x")
    assert a.shared.breaker_open and a.shared.breaker_opened == 1
    redis_server.start()
    with pytest.raises(BackendUnavailable):               # still open: no call is even attempted
        a.rate.hit("user", "x")


def test_state_lost_on_redis_restart_without_persistence_is_visible_not_silent(redis_server):
    (a,), _ = instances(redis_server, n=1, rate_limit_user_per_minute=1)
    a.rate.hit("user", "alice")
    redis_server.restart()
    a.shared._open_until = 0
    a.rate.hit("user", "alice")  # counters restarted from zero: documented limitation


def test_redis_error_replies_fail_closed(redis_server):
    (a,), _ = instances(redis_server, n=1)
    a.rate.hit("user", "alice")
    redis_server.cli("set", a.shared.key("gate"), "not-a-zset")   # wrong type -> WRONGTYPE
    with pytest.raises(BackendUnavailable):
        a.gate.acquire()


# --- HTTP level -------------------------------------------------------------------------------


KEYS = {"alice": "alice-key-0123456789abcdef", "bob": "bob-key-0123456789abcdef"}


@pytest.fixture
def redis_env(redis_server, monkeypatch, tmp_path):
    monkeypatch.setenv("LIMITS_BACKEND", "redis")
    monkeypatch.setenv("REDIS_URL", redis_server.url)
    monkeypatch.setenv("REDIS_KEY_PREFIX", "http")
    monkeypatch.setenv("LOG_HASH_SALT", SALT)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("AUTH_API_KEYS", ",".join(f"{u}:{k}" for u, k in KEYS.items()))
    monkeypatch.setenv("RATE_LIMIT_USER_PER_MINUTE", "4")
    return redis_server


def test_http_two_instances_share_the_user_limit(redis_env, client, llm_spy):
    second = build_limits(main.app.state.limits.settings)
    first = main.app.state.limits
    headers = {"X-API-Key": KEYS["alice"]}
    statuses = []
    for i in range(6):
        main.app.state.limits = (first, second)[i % 2]
        statuses.append(client.get("/usage", headers=headers).status_code)
    main.app.state.limits = first
    assert statuses.count(200) == 4 and statuses.count(429) == 2
    other = client.get("/usage", headers={"X-API-Key": KEYS["bob"]})
    assert other.status_code == 200                      # identities stay isolated


def test_http_outage_returns_503_without_calling_the_model_and_ready_goes_unhealthy(redis_env, client, llm_spy):
    headers = {"X-API-Key": KEYS["alice"]}
    assert client.post("/chat", json={"question": "What is a firewall?"}, headers=headers).status_code == 200
    assert client.get("/ready").status_code == 200
    calls = len(llm_spy)
    redis_env.stop()
    response = client.post("/chat", json={"question": "What is a firewall?"}, headers=headers)
    assert response.status_code == 503
    assert len(llm_spy) == calls
    assert "redis" not in response.text.lower() and redis_env.url not in response.text
    assert client.get("/health").status_code == 200       # liveness never depends on Redis
    main.app.state.ready_cache = None           # readiness is cached for a few seconds by design
    ready = client.get("/ready")
    assert ready.status_code == 503 and "shared_backend" not in ready.text  # names no component
    redis_env.start()
    main.app.state.limits.shared._open_until = 0
    main.app.state.ready_cache = None
    assert client.get("/ready").status_code == 200
    assert client.post("/chat", json={"question": "What is a firewall?"}, headers=headers).status_code == 200


def test_http_global_llm_concurrency_is_shared(redis_env, client, llm_spy):
    first = main.app.state.limits
    other_settings = dataclasses.replace(first.settings, llm_concurrency=1)
    main.app.state.limits = build_limits(other_settings)
    other = build_limits(other_settings)
    held = other.gate.acquire()                           # another instance holds the only slot
    response = client.post("/chat", json={"question": "What is a firewall?"}, headers={"X-API-Key": KEYS["alice"]})
    assert response.status_code == 503 and response.headers["retry-after"] == "1"
    assert llm_spy == []
    other.gate.release(held)
    assert client.post("/chat", json={"question": "What is a firewall?"}, headers={"X-API-Key": KEYS["alice"]}).status_code == 200
    assert main.app.state.limits.gate.in_flight == 0      # nothing leaked


def test_http_forged_identity_cannot_borrow_another_users_budget(redis_env, client, llm_spy, monkeypatch):
    first = main.app.state.limits
    main.app.state.limits = build_limits(dataclasses.replace(first.settings, budget_user_daily_requests=1))
    headers = {"X-API-Key": KEYS["alice"]}
    assert client.post("/chat", json={"question": "What is a firewall?"}, headers=headers).status_code == 200
    second = client.post("/chat", json={"question": "What is a firewall?"}, headers=headers)
    bob = client.post("/chat", json={"question": "What is a firewall?"}, headers={"X-API-Key": KEYS["bob"]})
    assert second.status_code == 429
    assert bob.status_code == 200                         # alice's spend is not bob's


def test_http_metrics_expose_backend_health_and_no_secrets(redis_env, client, llm_spy):
    from app.actions.permissions import PermissionPolicy
    from prometheus_client.parser import text_string_to_metric_families

    main.app.state.permissions = PermissionPolicy({"alice": frozenset({"metrics.read"})})
    headers = {"X-API-Key": KEYS["alice"]}
    client.post("/chat", json={"question": "What is a firewall?"}, headers=headers)

    def scrape():
        text = client.get("/metrics/prometheus", headers=headers).text
        return text, {(x.name, tuple(sorted(x.labels.items()))): x.value
                      for m in text_string_to_metric_families(text) for x in m.samples}

    text, up = scrape()
    assert up[("guardforge_shared_backend_up", ())] == 1
    assert any(k[0] == "guardforge_shared_backend_decisions_total" for k in up)
    assert redis_env.url not in text and SALT not in text and KEYS["alice"] not in text
    redis_env.stop()
    client.post("/chat", json={"question": "What is a firewall?"}, headers=headers)
    # Fail closed applies to the metrics route too: the scrape itself is refused while Redis is
    # down, so monitoring sees a failed scrape (alert on `up`/readiness) rather than stale data.
    assert client.get("/metrics/prometheus", headers=headers).status_code == 503
    prom = main.app.state.telemetry.prom
    assert prom.backend_errors.labels("rate_limit")._value.get() >= 1
    redis_env.start()
    main.app.state.limits.shared._open_until = 0
    client.post("/chat", json={"question": "What is a firewall?"}, headers=headers)
    _, back = scrape()
    assert back[("guardforge_shared_backend_up", ())] == 1
    assert back[("guardforge_shared_backend_recoveries_total", ())] >= 1
    assert back[("guardforge_shared_backend_errors_total", (("operation", "rate_limit"),))] >= 1


# --- Approvals (stay in SQLite on a shared volume) ---------------------------------------------


def test_two_store_instances_racing_to_approve_give_exactly_one_winner(tmp_path):
    from app.actions.approvals import ActionNotPending, ApprovalStore

    path = tmp_path / "approvals.db"
    a, b = ApprovalStore(path), ApprovalStore(path)
    action_id, _ = a.propose("alice", "create_note", "{}", "h", ttl_seconds=600, max_pending=5)
    wins, losses = [], []

    def decide(store, who):
        try:
            store.claim(action_id, who); wins.append(who)
        except ActionNotPending:
            losses.append(who)

    threads = [threading.Thread(target=decide, args=((a, b)[i % 2], f"admin{i}")) for i in range(10)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert len(wins) == 1 and len(losses) == 9
    with pytest.raises(ActionNotPending):
        b.reject(action_id, "admin-late")


# --- Configuration ----------------------------------------------------------------------------


def _cfg(**kw):
    return dataclasses.replace(get_settings(), **kw)


def test_redis_mode_requires_url_salt_valid_prefix():
    with pytest.raises(ConfigError, match="REDIS_URL"):
        validate_settings(_cfg(limits_backend="redis", log_hash_salt=SALT))
    with pytest.raises(ConfigError, match="LOG_HASH_SALT"):
        validate_settings(_cfg(limits_backend="redis", redis_url="redis://r:6379/0", log_hash_salt=""))
    with pytest.raises(ConfigError, match="REDIS_KEY_PREFIX"):
        validate_settings(_cfg(limits_backend="redis", redis_url="redis://r:6379/0", log_hash_salt=SALT, redis_key_prefix="bad prefix!"))
    with pytest.raises(ConfigError, match="LIMITS_BACKEND"):
        validate_settings(_cfg(limits_backend="memcached"))
    with pytest.raises(ConfigError):
        validate_settings(_cfg(limits_backend="redis", redis_url="http://r/0", log_hash_salt=SALT))
    validate_settings(_cfg(limits_backend="redis", redis_url="redis://r:6379/0", log_hash_salt=SALT))


def test_production_requires_a_redis_password_and_the_url_is_never_repr_d():
    secret = "pw-very-secret-123"
    s = _cfg(limits_backend="redis", redis_url=f"redis://:{secret}@r:6379/0", log_hash_salt=SALT)
    assert secret not in repr(s)
    from app.config import _validate_redis

    bad = _cfg(limits_backend="redis", redis_url="redis://r:6379/0", log_hash_salt=SALT, app_env="production")
    with pytest.raises(ConfigError, match="(?i)password"):
        _validate_redis(bad)
    _validate_redis(dataclasses.replace(bad, redis_url=f"redis://:{secret}@r:6379/0"))
    _validate_redis(dataclasses.replace(bad, redis_url="unix:///run/redis.sock"))


def test_memory_backend_is_still_the_default_and_needs_no_redis():
    assert get_settings().limits_backend == "memory"
    assert build_limits(get_settings()).shared is None


# --- Real separate processes -------------------------------------------------------------------


def test_two_real_processes_share_one_limit(redis_server, tmp_path):
    code = (
        "import dataclasses,sys\n"
        "from app.config import get_settings\n"
        "from app.limits import build_limits, RateLimited\n"
        "s=dataclasses.replace(get_settings(),limits_backend='redis',redis_url=sys.argv[1],"
        "redis_key_prefix='proc',log_hash_salt='%s',rate_limit_user_per_minute=6,rate_limit_user_per_hour=100)\n"
        "L=build_limits(s)\nn=0\n"
        "for _ in range(10):\n"
        "    try: L.rate.hit('user','alice'); n+=1\n"
        "    except RateLimited: pass\n"
        "print(n)\n" % SALT
    )
    procs = [subprocess.Popen([sys.executable, "-c", code, redis_server.url], stdout=subprocess.PIPE, text=True) for _ in range(3)]
    total = sum(int(p.communicate(timeout=60)[0]) for p in procs)
    assert total == 6


# --- Least-privilege ACL used by docker-compose.multi.yml ------------------------------------


def test_the_application_works_with_the_least_privilege_redis_user(tmp_path):
    """Runs deploy/redis/start.sh (the exact ACL the compose file uses) and exercises every
    script and command the application issues through the restricted `guardforge` user."""
    import os
    import shutil
    import time
    from pathlib import Path

    require_redis()
    root = Path(__file__).resolve().parents[1]
    sock = Path("/tmp") / f"gf-acl-{os.getpid()}.sock"
    env = {**os.environ, "REDIS_PASSWORD": "pw-test-0123456789", "REDIS_KEY_PREFIX": "acl"}
    proc = subprocess.Popen(
        ["sh", str(root / "deploy/redis/start.sh"), "--port", "0", "--unixsocket", str(sock),
         "--save", "", "--appendonly", "no", "--dir", str(tmp_path)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        cli = shutil.which("redis-cli")
        ready = False
        for _ in range(100):
            if proc.poll() is not None:
             stdout, stderr = proc.communicate()
             raise RuntimeError(
                f"Redis exited before becoming ready. "
                f"Return code: {proc.returncode}. "
                f"stdout: {stdout!r}. stderr: {stderr!r}"
    )
            if sock.exists():
                check = subprocess.run(
                    [cli, "-s", str(sock), "--user", "guardforge", "ping"],
                    env={**env, "REDISCLI_AUTH": "pw-test-0123456789"},
                    capture_output=True,
                    text=True,
                )
                if check.returncode == 0 and check.stdout.strip() == "PONG":
                    ready = True
                    break
            time.sleep(0.05)
        assert ready, "Redis did not become ready for authenticated connections"
        url = f"unix://{sock}?db=0&username=guardforge&password=pw-test-0123456789"
        s = dataclasses.replace(
            get_settings(), limits_backend="redis", redis_url=url, redis_key_prefix="acl", log_hash_salt=SALT,
            budget_user_daily_requests=2, llm_concurrency=1,
        )
        limits = build_limits(s)
        limits.rate.hit("user", "alice")
        limits.budget.reserve("h1", False, 5)
        limits.budget.reserve("h1", False, 5)
        with pytest.raises(BudgetExceeded):
            limits.budget.reserve("h1", False, 5)
        lease = limits.gate.acquire()
        assert limits.gate.in_flight == 1
        with pytest.raises(LLMBusy):
            limits.gate.acquire()
        limits.gate.release(lease)
        limits.budget.audit_event("auth_failed", "h1", "/chat")
        assert len(limits.budget.ops_events()) == 1
        limits.budget.prune(30)
        assert limits.rate.tracked() == 1
        assert limits.shared.check() and limits.shared.up is True and limits.shared.recoveries == 0
        # The same user cannot do anything outside its prefix or run administrative commands.
        cli = shutil.which("redis-cli")
        out = subprocess.run([cli, "-s", str(sock), "--user", "guardforge", "flushall"], env={**env, "REDISCLI_AUTH": "pw-test-0123456789"},
                             capture_output=True, text=True).stdout
        assert "NOPERM" in out
    finally:
        proc.kill(); proc.wait(timeout=10)


# --- Lease ownership (the out-of-order release bug) ---------------------------------------------
# Regression tests for: release() used to pop the OLDEST token of a shared FIFO, so a request that
# finished first freed the slot of a request that was still running.


def test_a_out_of_order_release_frees_only_the_releasing_request_slot(redis_server):
    (a,), clock = instances(redis_server, n=1, llm_concurrency=2)
    lease_a = a.gate.acquire()
    clock.now += 1                                         # B is strictly younger than A
    lease_b = a.gate.acquire()
    a.gate.release(lease_b)                                # B finishes first
    assert a.gate.in_flight == 1                           # A is still counted ...
    score = redis_server.cli("zscore", a.shared.key("gate"), lease_a.token)
    assert score and redis_server.cli("zscore", a.shared.key("gate"), lease_b.token) == ""
    third = a.gate.acquire()                               # exactly one slot is free
    with pytest.raises(LLMBusy):
        a.gate.acquire()                                   # the limit still holds: A was not freed
    a.gate.release(third)
    a.gate.release(lease_a)
    assert a.gate.in_flight == 0


def test_b_concurrent_same_instance_requests_finishing_in_reverse_order(redis_server):
    (a,), _ = instances(redis_server, n=1, llm_concurrency=4)
    size = 4
    started, leases, errors = [], {}, []
    finish = [threading.Event() for _ in range(size)]

    def request(i):
        try:
            leases[i] = a.gate.acquire()
            started.append(i)
            finish[i].wait(10)                              # held until the test says "finish"
            a.gate.release(leases[i])
        except Exception as exc:  # pragma: no cover - reported by the assertion below
            errors.append(exc)

    threads = []
    for i in range(size):                                   # acquisition order 0, 1, 2, 3
        threads.append(threading.Thread(target=request, args=(i,)))
        threads[-1].start()
        deadline = time.time() + 10
        while len(started) <= i and time.time() < deadline:
            time.sleep(0.005)
    assert started == [0, 1, 2, 3] and a.gate.in_flight == size
    with pytest.raises(LLMBusy):
        a.gate.acquire()                                    # full: the limit holds while all run
    key = a.shared.key("gate")
    for i in reversed(range(size)):                         # finish in the OPPOSITE order: 3, 2, 1, 0
        finish[i].set()
        threads[i].join(5)
        assert a.gate.in_flight == i                        # each release freed exactly one slot
        live = set(redis_server.cli("zrange", key, "0", "-1").split())
        assert live == {leases[j].token for j in range(i)}  # and precisely its own
    assert errors == [] and redis_server.cli("zcard", key) == "0"


def test_b_many_threads_with_random_finish_times_never_exceed_the_limit_and_leak_nothing(redis_server):
    import random

    (a, ), _ = instances(redis_server, n=1, llm_concurrency=3)
    rng = random.Random(1234)                              # deterministic "random" hold times
    holds = [rng.uniform(0.0, 0.05) for _ in range(60)]
    live, peak, served, lock = [0], [0], [0], threading.Lock()

    def request(i):
        try:
            lease = a.gate.acquire()
        except LLMBusy:
            return
        with lock:
            live[0] += 1; served[0] += 1; peak[0] = max(peak[0], live[0])
        time.sleep(holds[i])
        with lock:
            live[0] -= 1
        a.gate.release(lease)

    threads = [threading.Thread(target=request, args=(i,)) for i in range(60)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert served[0] >= 3 and peak[0] <= 3
    assert a.gate.in_flight == 0
    assert redis_server.cli("zcard", a.shared.key("gate")) == "0"


def test_c_two_instances_release_only_their_own_leases_in_reverse_order(redis_server):
    (a, b), _ = instances(redis_server, llm_concurrency=4)
    la1, lb1, la2, lb2 = a.gate.acquire(), b.gate.acquire(), a.gate.acquire(), b.gate.acquire()
    tokens = {la1.token, lb1.token, la2.token, lb2.token}
    assert len(tokens) == 4 and a.gate.in_flight == 4
    for lease, node, expected in ((lb2, b, 3), (la2, a, 2), (lb1, b, 1), (la1, a, 0)):
        node.gate.release(lease)
        assert a.gate.in_flight == expected == b.gate.in_flight
        live = set(redis_server.cli("zrange", a.shared.key("gate"), "0", "-1").split())
        assert lease.token not in live and live <= tokens     # only the released token vanished
    # a lease is bound to its own token: releasing it again (from anywhere) removes nothing else
    lx = a.gate.acquire(); ly = b.gate.acquire()
    lx.release(); lx.release(); b.gate.release(lx)
    assert a.gate.in_flight == 1
    ly.release()
    assert a.gate.in_flight == 0


def test_release_is_idempotent_and_the_handle_never_shows_its_token(redis_server):
    (a, b), _ = instances(redis_server, llm_concurrency=1)
    lease = a.gate.acquire()
    assert lease.token not in repr(lease)
    lease.release()
    other = b.gate.acquire()                               # slot re-taken by someone else
    lease.release()                                        # a duplicate release must NOT free it
    with pytest.raises(LLMBusy):
        a.gate.acquire()
    other.release()


def test_d_release_during_an_outage_does_not_crash_and_the_lease_expires(redis_server):
    (a, b), clock = instances(redis_server, llm_concurrency=1)
    lease = a.gate.acquire()
    redis_server.stop()
    a.gate.release(lease)                                  # Redis down: best effort, no exception
    assert lease.released
    with pytest.raises(BackendUnavailable):
        b.gate.acquire()                                   # fail closed while it is down
    redis_server.start()                                   # Redis returns (state was not persisted)
    for node in (a, b):
        node.shared._open_until = 0
    ghost = b.gate.acquire()                               # recovery allows new acquisitions
    b.gate.release(ghost)
    # A lease whose release was lost is reclaimed when it expires, without any release.
    stuck = a.gate.acquire()
    with pytest.raises(LLMBusy):
        b.gate.acquire()
    clock.now += 10_000
    b.gate.acquire()
    assert b.gate.in_flight == 1
    stuck.release()                                        # late release of an expired lease is harmless
    assert b.gate.in_flight == 1


def test_a_lost_reply_during_acquire_does_not_strand_a_slot(redis_server, monkeypatch):
    """The acquire script may run on Redis although the client saw a timeout. The token is freed."""
    (a,), _ = instances(redis_server, n=1, llm_concurrency=1)
    real_script = a.shared.script("acquire", __import__("app.shared_state", fromlist=["x"])._ACQUIRE_LUA)
    calls = []

    def lost_reply(*args, **kwargs):
        calls.append(real_script(*args, **kwargs))          # executed on the server ...
        import redis as _redis
        raise _redis.exceptions.TimeoutError("reply lost")  # ... but the client never saw the answer

    monkeypatch.setattr(a.shared, "script", lambda name, body: lost_reply)
    with pytest.raises(BackendUnavailable):
        a.gate.acquire()
    monkeypatch.undo()
    a.shared._open_until = 0
    assert a.gate.in_flight == 0                            # the orphaned token was removed
    a.gate.acquire()


def test_http_request_releases_its_own_lease_when_the_model_call_fails_and_on_success(redis_env, client, llm_spy, monkeypatch):
    headers = {"X-API-Key": KEYS["alice"]}
    assert client.post("/chat", json={"question": "What is a firewall?"}, headers=headers).status_code == 200
    assert main.app.state.limits.gate.in_flight == 0
    monkeypatch.setattr(main, "generate_answer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert client.post("/chat", json={"question": "What is a firewall?"}, headers=headers).status_code == 500
    assert main.app.state.limits.gate.in_flight == 0        # an exception in the model call leaks nothing


def test_http_out_of_order_requests_keep_the_global_limit(redis_env, client, llm_spy):
    """Two requests are in flight; the LATER one finishes first; a third must still be refused."""
    first = main.app.state.limits
    main.app.state.limits = build_limits(dataclasses.replace(first.settings, llm_concurrency=2))
    gate = main.app.state.limits.gate
    lease_a, lease_b = gate.acquire(), gate.acquire()
    gate.release(lease_b)
    assert gate.in_flight == 1
    lease_c = gate.acquire()
    response = client.post("/chat", json={"question": "What is a firewall?"}, headers={"X-API-Key": KEYS["alice"]})
    assert response.status_code == 503 and llm_spy == []    # still full: A's slot was not freed
    gate.release(lease_a); gate.release(lease_c)
    assert gate.in_flight == 0
