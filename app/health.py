"""Liveness and readiness.

/health says only that the process is up and answering: no dependencies, no secrets.
/ready checks exactly what is needed to serve a request and answers 200 or 503 with a
fixed body. It never calls the model and never returns paths, exception text or
which component failed (that goes to the server log, as fixed component names).
"""

import logging
import time
from collections.abc import Callable

from fastapi import FastAPI

from app.config import get_settings

logger = logging.getLogger(__name__)

_clock: Callable[[], float] = time.monotonic  # patched in tests
_CACHE_SECONDS = 2.0  # /ready is exempt from rate limits, so cap how often it touches SQLite
_last_logged: tuple[str, ...] = ()


def failing_components(app: FastAPI) -> list[str]:
    state = app.state
    failures: list[str] = []
    if getattr(state, "shutting_down", False):
        return ["shutting_down"]
    limits = getattr(state, "limits", None)
    settings = get_settings()
    if limits is None:
        failures.append("limits")
    elif limits.shared is not None:
        # Rate limits, budgets and the concurrency gate all live in Redis in this mode.
        if not limits.shared.check():
            failures.append("shared_backend")
    elif settings.budgets_enabled and (limits.budget is None or not limits.budget.check()):
        failures.append("usage_db")
    if getattr(state, "rag", None) is None:
        failures.append("rag")
    if not settings.groq_api_key:
        failures.append("llm_credentials")  # configured, not called: readiness never invokes the model
    if settings.metrics_enabled and getattr(state, "permissions", None) is None:
        failures.append("permissions")
    actions = getattr(state, "actions", None)
    if settings.actions_enabled and (actions is None or not actions.store.check()):
        failures.append("approvals_db")
    return failures


def readiness(app: FastAPI) -> bool:
    global _last_logged
    now = _clock()
    cached = getattr(app.state, "ready_cache", None)
    if cached is not None and now - cached[0] < _CACHE_SECONDS:
        return not cached[1]
    failures = failing_components(app)
    app.state.ready_cache = (now, failures)
    key = tuple(failures)
    if key != _last_logged:  # log changes only, so probes cannot flood the log
        _last_logged = key
        if failures:
            logger.warning("Not ready: %s", ",".join(failures))
        else:
            logger.info("Ready")
    return not failures
