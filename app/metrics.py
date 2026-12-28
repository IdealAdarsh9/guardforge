"""Bounded, privacy-safe operational metrics.

Only a fixed set of counter names exists, and a request can never create a new
one: there are no labels built from user ids, IPs, API keys, questions or
document text. Everything here is held in memory for one application process.
"""

import threading

# Fixed vocabulary. `Metrics.inc` refuses anything else, so metric cardinality is
# bounded by construction.
COUNTERS: tuple[str, ...] = (
    "requests_total",
    "requests_successful",
    "requests_blocked",  # input guardrail BLOCK
    "auth_failures",
    "validation_failures",
    "rate_limited",
    "budget_exceeded",
    "llm_failures",  # provider errors, unusable provider output, busy LLM gate
    "internal_errors",
    "body_too_large",
    "service_unavailable",  # limiter/budget/database failures (fail closed)
    "audit_events_suppressed",
)

# Upper bounds in milliseconds; the last bucket (+Inf) catches everything else.
LATENCY_BUCKETS_MS: tuple[int, ...] = (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters = {name: 0 for name in COUNTERS}
        self._buckets = [0] * (len(LATENCY_BUCKETS_MS) + 1)
        self._latency_sum_ms = 0.0
        self._latency_count = 0

    def inc(self, name: str, amount: int = 1) -> None:
        if name not in self._counters:
            raise ValueError(f"unknown metric: {name}")
        with self._lock:
            self._counters[name] += amount

    def observe_latency(self, seconds: float) -> None:
        millis = max(0.0, seconds * 1000.0)
        index = len(LATENCY_BUCKETS_MS)
        for i, upper in enumerate(LATENCY_BUCKETS_MS):
            if millis <= upper:
                index = i
                break
        with self._lock:
            self._buckets[index] += 1
            self._latency_sum_ms += millis
            self._latency_count += 1

    def snapshot(self) -> dict:
        with self._lock:
            labels = [f"le_{upper}" for upper in LATENCY_BUCKETS_MS] + ["le_inf"]
            return {
                "counters": dict(self._counters),
                "latency_ms": {
                    "buckets": dict(zip(labels, self._buckets)),
                    "count": self._latency_count,
                    "sum": round(self._latency_sum_ms, 3),
                },
            }
