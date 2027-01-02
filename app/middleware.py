"""Pure-ASGI middleware: observability, rate limiting and the request-body limit.

Order, outermost first:  Observability -> RateLimit -> BodyLimit -> application.

* Observability gives every request a server-generated id, measures it, updates the
  metrics and writes ONE structured log line (route template, status, outcome,
  guardrail decision, duration, hashed identity). It never logs paths with ids,
  query strings, headers, IP addresses, user ids, questions or answers.
* RateLimit identifies the caller (verified API key -> user, otherwise the TCP peer
  address) and charges exactly one bucket before the body is read or parsed, so a
  limited request never reaches validation, retrieval or the model.
* BodyLimit refuses oversized bodies (413) before any JSON parsing.
"""

import asyncio
import json
import logging
import time
import uuid

import anyio.to_thread
from fastapi import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.auth import ANONYMOUS, AuthError, authenticate
from app.config import get_settings
from app import telemetry
from app.limits import Caller, Limits, RateLimited
from app.schemas import ChatResponse

access_logger = logging.getLogger("app.access")


def error_body(path: str, message: str) -> dict:
    """Same shapes the application already uses: /chat errors carry `sources`."""
    if path == "/chat":
        return ChatResponse(answer=message, status="error").model_dump(exclude_none=True)
    return {"answer": message, "status": "error"}


async def _respond(scope: Scope, receive: Receive, send: Send, status: int, message: str, headers=None) -> None:
    response = JSONResponse(error_body(scope.get("path", ""), message), status_code=status, headers=headers)
    await response(scope, receive, send)


def _state(scope: Scope) -> dict:
    return scope.setdefault("state", {})


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key == name:
            return value.decode("latin-1")
    return None


def caller_of(request) -> Caller:
    """The caller the rate-limit middleware established for this request."""
    caller = getattr(request.state, "caller", None)
    if caller is None:  # the middleware always sets it; never guess an identity
        raise HTTPException(status_code=503, detail="Service unavailable")
    return caller


class BodyTooLarge(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=413, detail="Request body too large")


BODY_TOO_LARGE_MESSAGE = "The request body is too large."


class BodyReadTimeout(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=408, detail="Request body timed out")


BODY_TIMEOUT_MESSAGE = "The request body was not received in time."
UNSUPPORTED_MEDIA_MESSAGE = "Content-Type must be application/json."

# Methods whose body we parse as JSON. A body on another content type is refused (415)
# rather than guessed at, so a form/text post from a web page cannot reach the handlers.
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})


def _has_body(scope: Scope) -> bool:
    length = _header(scope, b"content-length")
    if length is not None:
        return length.strip() not in ("", "0")
    return _header(scope, b"transfer-encoding") is not None


def _is_json(scope: Scope) -> bool:
    content_type = _header(scope, b"content-type") or ""
    return content_type.split(";", 1)[0].strip().lower() == "application/json"


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = get_settings().max_body_bytes
        declared = _header(scope, b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > limit
            except ValueError:
                too_big = False  # malformed length: the server/ASGI layer rejects it
            if too_big:
                _state(scope)["outcome"] = "body_too_large"
                return await _respond(scope, receive, send, 413, BODY_TOO_LARGE_MESSAGE)

        if scope.get("method") in _BODY_METHODS and _has_body(scope) and not _is_json(scope):
            _state(scope)["outcome"] = "unsupported_media_type"
            return await _respond(scope, receive, send, 415, UNSUPPORTED_MEDIA_MESSAGE)

        received = 0
        # ONE deadline for the whole body, not one per chunk: otherwise a client that sends
        # a byte every few seconds holds the connection (and a worker slot) for hours.
        deadline: float | None = None
        body_done = False
        timeout = get_settings().body_read_timeout_seconds

        async def limited_receive() -> Message:
            nonlocal received, deadline, body_done
            if body_done:
                return await receive()  # waiting for a disconnect is not body reading
            loop = asyncio.get_running_loop()
            if deadline is None:
                deadline = loop.time() + timeout
            try:
                message = await asyncio.wait_for(receive(), max(0.0, deadline - loop.time()))
            except asyncio.TimeoutError:
                raise BodyReadTimeout from None
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:  # chunked bodies, or a lying Content-Length
                    raise BodyTooLarge
                body_done = not message.get("more_body", False)
            return message

        await self.app(scope, limited_receive, send)


# Liveness/readiness probes come from the orchestrator (often the same IP as real
# proxied traffic). They return fixed bodies and touch nothing sensitive, so they are
# not charged to any rate-limit bucket (/ready caches its result instead).
PROBE_PATHS = frozenset({"/health", "/ready"})


class RateLimitMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope.get("path") in PROBE_PATHS and scope.get("method") in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        state = _state(scope)
        limits: Limits | None = getattr(scope["app"].state, "limits", None)
        try:
            if limits is None:
                raise RuntimeError("limits not initialised")  # fail closed
            with telemetry.stage("auth"):
                try:
                    principal, failed = authenticate(_header(scope, b"x-api-key")), False
                except AuthError:
                    principal, failed = ANONYMOUS, True
            # request.client.host only: uvicorn replaces it from X-Forwarded-For
            # only for peers listed in FORWARDED_ALLOW_IPS. We never parse the header.
            client = scope.get("client")
            ip = client[0] if client else "unknown"
            if failed:
                bucket, identity = "auth_fail", ip
            elif principal.is_anonymous:
                bucket, identity = "anon", ip
            else:
                bucket, identity = "user", principal.user_id or ""
            hashed = limits.hasher("user" if bucket == "user" else "ip", identity)
            state["caller"] = Caller(principal=principal, auth_failed=failed, ip=ip, identity_hash=hashed)
            state["identity"] = hashed
            if failed and limits.budget:
                await _maybe_threaded(limits, limits.budget.audit_event, "auth_failed", hashed, _route_label(scope))
            if limits.rate is not None:
                try:
                    await _maybe_threaded(limits, limits.rate.hit, bucket, identity)
                except RateLimited as exc:
                    state["outcome"] = "rate_limited"
                    telemetry.rate_limited(bucket)
                    if limits.budget:
                        await _maybe_threaded(
                            limits, limits.budget.audit_event, "rate_limited", hashed, _route_label(scope), bucket)
                    return await _respond(
                        scope, receive, send, 429,
                        "Too many requests. Please slow down and try again later.",
                        headers={"Retry-After": str(exc.retry_after)},
                    )
        except Exception:
            state["outcome"] = "unavailable"
            return await _respond(
                scope, receive, send, 503, "The service is temporarily unavailable. Please try again later."
            )
        await self.app(scope, receive, send)


async def _maybe_threaded(limits: Limits, fn, *args):
    """Run a limit check. The in-memory backend is a few microseconds and runs inline; the
    Redis backend does network I/O, so it runs in a worker thread instead of blocking the
    event loop for every other request. Contextvars (telemetry, request id) are copied."""
    if limits.shared is not None:
        return await anyio.to_thread.run_sync(fn, *args)
    return fn(*args)


def _route_label(scope: Scope) -> str:
    # Only the fixed route prefix, never ids: "/approvals/<id>/approve" -> "/approvals/*".
    path = scope.get("path", "")
    return "/approvals/*" if path.startswith("/approvals/") else path[:40]


_OUTCOME_COUNTERS = {
    "ok": "requests_successful",
    "blocked": "requests_blocked",
    "auth_failure": "auth_failures",
    "validation_failure": "validation_failures",
    "rate_limited": "rate_limited",
    "budget_exceeded": "budget_exceeded",
    "llm_failure": "llm_failures",
    "internal_error": "internal_errors",
    "body_too_large": "body_too_large",
    "unavailable": "service_unavailable",
}


def _classify(status: int) -> str:
    if status < 400:
        return "ok"
    return {
        401: "auth_failure",
        413: "body_too_large",
        422: "validation_failure",
        429: "rate_limited",
        502: "llm_failure",
        500: "internal_error",
        503: "unavailable",
    }.get(status, "other")


def _incoming_context(scope: Scope, tele: "telemetry.Telemetry"):
    """Parent context from a client's `traceparent`, ONLY when explicitly trusted.

    By default a client cannot choose or join our trace ids (it could otherwise forge
    correlation or flood one trace). When trusted, the W3C propagator validates the
    header format; a malformed header yields no context (a fresh root trace).
    """
    if not tele.tracing.trust_incoming:
        return None
    try:
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        carrier = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])
                   if k in (b"traceparent", b"tracestate")}
        return TraceContextTextMapPropagator().extract(carrier)
    except Exception:
        return None


class ObservabilityMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = time.monotonic()
        request_id = uuid.uuid4().hex  # never taken from the client
        state = _state(scope)
        state["request_id"] = request_id
        status = 500
        is_probe = scope.get("path") in PROBE_PATHS and scope.get("method") in ("GET", "HEAD")

        tele = getattr(scope["app"].state, "telemetry", None)
        token = telemetry.activate(tele)
        id_token = telemetry.request_id_var.set(request_id)
        if not is_probe:
            telemetry.http_started()
        span_cm = None
        span = None
        if tele is not None and tele.tracing.enabled and not is_probe:
            try:
                from opentelemetry import trace

                span = tele.tracing.tracer.start_span(
                    f"{scope.get('method', '')} request",
                    context=_incoming_context(scope, tele),
                    kind=trace.SpanKind.SERVER,
                )
                span_cm = trace.use_span(span, end_on_exit=False)
                span_cm.__enter__()
                span.set_attribute("guardforge.request_id", request_id)
                span.set_attribute("http.request.method", scope.get("method", "")[:10])
            except Exception:
                tele.obs_error("tracing")
                span_cm = span = None

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            duration = time.monotonic() - started
            self._record(scope, state, request_id, status, duration, is_probe, span)
            if span_cm is not None:
                try:
                    span_cm.__exit__(None, None, None)
                    span.end()
                except Exception:
                    tele.obs_error("tracing")  # type: ignore[union-attr]
            telemetry.request_id_var.reset(id_token)
            telemetry.deactivate(token)

    @staticmethod
    def _record(scope: Scope, state: dict, request_id: str, status: int, duration: float,
                is_probe: bool, span: object) -> None:
        try:
            outcome = state.get("outcome") or _classify(status)
            route_obj = scope.get("route")
            route = getattr(route_obj, "path", None) or "unmatched"
            if not is_probe:  # probes are not counted (and never incremented in-progress)
                telemetry.http_finished(scope.get("method", ""), route, status, duration)
            if span is not None:
                try:
                    span.update_name(f"{scope.get('method', '')} {route}")  # type: ignore[attr-defined]
                    span.set_attribute("http.route", route)  # type: ignore[attr-defined]
                    span.set_attribute("http.response.status_code", status)  # type: ignore[attr-defined]
                    span.set_attribute("guardforge.outcome", outcome)  # type: ignore[attr-defined]
                    span.add_event("response.sent", {"status": status})  # type: ignore[attr-defined]
                except Exception:
                    pass
            if is_probe and status < 400:
                return  # successful probes are neither traffic nor log noise
            limits = getattr(scope["app"].state, "limits", None)
            if limits is not None:
                metrics = limits.metrics
                metrics.inc("requests_total")
                counter = _OUTCOME_COUNTERS.get(outcome)
                if counter:
                    metrics.inc(counter)
                metrics.observe_latency(duration)
            fields = {
                "event": "request",
                "request_id": request_id,
                "method": scope.get("method", ""),
                "route": route,
                "status": status,
                "outcome": outcome,
                "decision": state.get("decision"),
                "duration_ms": round(duration * 1000, 2),
                "identity": state.get("identity"),
            }
            extra = {"structured": dict(fields)}
            if outcome in ("blocked", "rate_limited", "budget_exceeded", "auth_failure"):
                extra["security_event"] = outcome
            access_logger.info(json.dumps(fields), extra=extra)
        except Exception:  # observability must never break a request
            try:
                tele = getattr(scope["app"].state, "telemetry", None)
                if tele is not None:
                    tele.obs_error("logging")
            except Exception:
                pass


# --- Security headers -----------------------------------------------------------------

# This is a JSON API, not a web page: nothing it returns should be rendered, framed,
# cached or sniffed. Added outside every other middleware so that even 413/429/5xx
# responses carry them.
_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"cache-control", b"no-store"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
)
_CSP = (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'")
_HSTS = (b"strict-transport-security", b"max-age=31536000; includeSubDomains")
_DOC_PATHS = frozenset({"/docs", "/redoc", "/docs/oauth2-redirect"})


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        settings = get_settings()
        extra = list(_SECURITY_HEADERS)
        # The interactive docs (development only) need to load scripts, so no CSP there.
        if scope.get("path") not in _DOC_PATHS:
            extra.append(_CSP)
        # HSTS only when the operator says TLS terminates in front of us: sent over plain
        # HTTP it is ignored by browsers, and on a mistaken host it can lock people out.
        if settings.hsts_enabled:
            extra.append(_HSTS)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                names = {name for name, _ in extra}
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in names]
                headers.extend(extra)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
