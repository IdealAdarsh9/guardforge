"""Prometheus metrics and OpenTelemetry tracing, behind one small, failure-proof API.

Design rules (security and reliability):

* Every label value comes from a FIXED vocabulary (``_bounded``); anything else becomes
  "other". User ids, IPs, API keys, document ids, prompts and free text are never labels
  or span attributes, so cardinality is bounded by this file.
* Instrumentation can never break a request: every public function swallows its own
  errors (counting them in ``guardforge_observability_errors_total``). Security
  decisions never depend on anything in here.
* No external service is needed to start. Tracing exporters are optional, run in a
  bounded background queue with a timeout, and are never retried without limit.
* Deep code (llm_service, pii, rag, ...) calls the module-level helpers below; the
  active telemetry object is found through a ContextVar set per request, so tests and
  replaced app state stay isolated and no globals leak between requests.
"""

import contextlib
import contextvars
import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from app.config import Settings

logger = logging.getLogger(__name__)

# --- Bounded vocabularies -----------------------------------------------------------------
_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
_DECISIONS = frozenset({"allow", "review", "block"})
_INPUT_CATEGORIES = frozenset(
    {"instruction_override", "prompt_extraction", "safety_override", "secret_extraction",
     "tool_misuse", "unauthorized_data", "malformed_input", "encoded_instruction"}
)
INJECTION_SOURCES = frozenset({"input", "rag_document"})
_LLM_OUTCOMES = frozenset({"success", "failure", "timeout"})
_OUTPUT_REASONS = frozenset({"not_string", "too_long", "schema", "no_content", "other"})
_BUCKETS = frozenset({"user", "anon", "auth_fail", "capacity"})
_BUDGET_SCOPES = frozenset({"identity", "global", "unavailable"})
_APPROVAL_DECISIONS = frozenset({"approved", "rejected", "denied"})
_STAGES = frozenset(
    {"auth", "input_security", "rag_retrieve", "rag_acl", "llm_request", "output_validation", "action"}
)
_BACKEND_OPERATIONS = frozenset({"rate_limit", "budget", "concurrency", "audit", "ping", "approvals"})
_BACKEND_COMPONENTS = frozenset({"rate_limit", "budget", "concurrency"})
_BACKEND_OUTCOMES = frozenset({"allowed", "rejected", "error"})
_OBS_COMPONENTS = frozenset({"metrics", "tracing", "logging", "exporter"})
_PII_ENTITIES = frozenset(
    {"EMAIL_ADDRESS", "PHONE_NUMBER", "PERSON", "CREDIT_CARD", "US_SSN", "IP_ADDRESS", "IBAN_CODE"}
)
_TOOL_NAMES = frozenset({"create_note"})


def _bounded(value: object, allowed: frozenset[str], default: str = "other") -> str:
    text = str(value)
    return text if text in allowed else default


_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class PromMetrics:
    """All Prometheus instruments, on a private registry (one per application instance)."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._started = clock()
        self.registry = CollectorRegistry()
        r = self.registry
        ns = "guardforge_"
        self.http_requests = Counter(ns + "http_requests_total", "HTTP requests.", ["method", "route", "status"], registry=r)
        self.http_latency = Histogram(ns + "http_request_duration_seconds", "HTTP request latency.", ["method", "route"], buckets=_LATENCY_BUCKETS, registry=r)
        self.http_in_progress = Gauge(ns + "http_requests_in_progress", "Requests currently being processed.", registry=r)
        self.guardrail_decisions = Counter(ns + "guardrail_decisions_total", "Input guardrail decisions.", ["decision"], registry=r)
        self.input_blocks = Counter(ns + "input_blocks_total", "Requests blocked by the input guardrail.", ["category"], registry=r)
        self.injection = Counter(ns + "prompt_injection_detections_total", "Prompt-injection detections.", ["source"], registry=r)
        self.pii = Counter(ns + "pii_detections_total", "PII entities detected (and redacted).", ["entity_type"], registry=r)
        self.output_failures = Counter(ns + "output_validation_failures_total", "Model outputs rejected by validation.", ["reason"], registry=r)
        self.rag_denials = Counter(ns + "rag_access_denials_total", "Document chunks withheld by access control.", registry=r)
        self.approval_required = Counter(ns + "actions_approval_required_total", "Actions that now await human approval.", ["tool"], registry=r)
        self.approval_decisions = Counter(ns + "approval_decisions_total", "Approval decisions.", ["decision"], registry=r)
        self.llm_requests = Counter(ns + "llm_requests_total", "Model API calls.", ["outcome"], registry=r)
        self.llm_retries = Counter(ns + "llm_retries_total", "Model API retries.", registry=r)
        self.llm_latency = Histogram(ns + "llm_request_duration_seconds", "Model API call latency.", buckets=_LATENCY_BUCKETS, registry=r)
        self.llm_tokens = Counter(ns + "llm_estimated_tokens_total", "Estimated tokens (characters / 4), not provider-billed counts.", ["direction"], registry=r)
        self.stage_latency = Histogram(ns + "stage_duration_seconds", "Time spent in each application stage.", ["stage"], buckets=_LATENCY_BUCKETS, registry=r)
        self.rate_limited = Counter(ns + "rate_limit_rejections_total", "Requests refused by a rate limit.", ["bucket"], registry=r)
        self.budget_rejected = Counter(ns + "budget_rejections_total", "Requests refused by a daily budget.", ["scope"], registry=r)
        self.llm_in_flight = Gauge(ns + "llm_in_flight", "Model calls running now.", registry=r)
        self.tracked = Gauge(ns + "rate_limit_tracked_identities", "Identities held by the in-memory rate limiter.", registry=r)
        self.uptime = Gauge(ns + "uptime_seconds", "Seconds since the application started.", registry=r)
        self.up = Gauge(ns + "up", "1 while the process is serving (liveness).", registry=r)
        self.ready = Gauge(ns + "ready", "1 when readiness checks pass, else 0.", registry=r)
        # Shared backend (Redis) health and decisions. Bounded labels only.
        self.backend_up = Gauge(ns + "shared_backend_up", "1 if the shared backend answered its last call, 0 if not (only with LIMITS_BACKEND=redis).", registry=r)
        self.backend_breaker_open = Gauge(ns + "shared_backend_breaker_open", "1 while the circuit breaker is refusing to call the shared backend.", registry=r)
        self.backend_errors = Counter(ns + "shared_backend_errors_total", "Failed shared-backend calls.", ["operation"], registry=r)
        self.backend_duration = Histogram(ns + "shared_backend_duration_seconds", "Shared-backend call latency.", ["operation"], buckets=_LATENCY_BUCKETS, registry=r)
        self.backend_decisions = Counter(ns + "shared_backend_decisions_total", "Limit decisions made in the shared backend.", ["component", "outcome"], registry=r)
        self.backend_recoveries = Counter(ns + "shared_backend_recoveries_total", "Times the shared backend came back after a failure.", registry=r)
        self.backend_breaker_opened = Counter(ns + "shared_backend_breaker_opened_total", "Times the circuit breaker opened.", registry=r)
        self.backend_leases_expired = Counter(ns + "shared_backend_leases_expired_total", "Concurrency leases reclaimed after expiring (an instance died or a call overran).", registry=r)
        self.obs_errors = Counter(ns + "observability_errors_total", "Instrumentation failures that were contained.", ["component"], registry=r)

    def render(self, refresh: Callable[["PromMetrics"], None] | None = None) -> tuple[bytes, str]:
        """Prometheus text. `refresh` fills the scrape-time gauges; failure leaves them stale."""
        self.uptime.set(max(0.0, self._clock() - self._started))
        self.up.set(1)
        if refresh is not None:
            try:
                refresh(self)
            except Exception:
                self.obs_errors.labels("metrics").inc()
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


# --- Tracing --------------------------------------------------------------------------------


class Tracing:
    """OpenTelemetry tracer owned by this application instance (no global provider)."""

    def __init__(self, settings: Settings, on_error: Callable[[], None]):
        self.enabled = False
        self.provider: Any = None
        self.tracer: Any = None
        self.trust_incoming = settings.tracing_trust_incoming_context
        self._on_error = on_error
        if not settings.tracing_enabled:
            return
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
            from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

            provider = TracerProvider(
                resource=Resource.create({"service.name": settings.tracing_service_name}),
                sampler=ParentBased(TraceIdRatioBased(settings.tracing_sample_ratio)),
            )
            exporter = self._make_exporter(settings, ConsoleSpanExporter)
            if exporter is not None:
                # Bounded queue and batch size, explicit export timeout: a slow or dead
                # collector can delay only the background thread, and spans beyond the
                # queue are dropped (never buffered without limit, never retried forever).
                provider.add_span_processor(
                    BatchSpanProcessor(
                        exporter,
                        max_queue_size=512,
                        max_export_batch_size=64,
                        schedule_delay_millis=5000,
                        export_timeout_millis=int(settings.tracing_export_timeout_seconds * 1000),
                    )
                )
            self.provider = provider
            self.tracer = provider.get_tracer("guardforge")
            self.enabled = True
        except Exception as exc:  # tracing must never stop the application from starting
            logger.error("Tracing disabled: setup failed (%s)", type(exc).__name__)
            self.enabled = False

    @staticmethod
    def _make_exporter(settings: Settings, console_cls: Any) -> Any:
        if settings.tracing_exporter == "console":
            return console_cls()
        if settings.tracing_exporter == "otlp":
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            return OTLPSpanExporter(
                endpoint=settings.tracing_otlp_endpoint,
                timeout=max(1, int(settings.tracing_export_timeout_seconds)),
            )
        return None

    def shutdown(self) -> None:
        """Flush and stop the exporter thread; bounded by the export timeout. Never raises."""
        if self.provider is not None:
            try:
                self.provider.shutdown()
            except Exception:
                self._on_error()
            self.provider = None
        self.enabled = False


class Telemetry:
    """What the application holds: metrics + tracing + safe helpers."""

    def __init__(self, settings: Settings, prom: PromMetrics | None = None):
        self.prom = prom or PromMetrics()
        self.tracing = Tracing(settings, on_error=lambda: self.obs_error("exporter"))

    def obs_error(self, component: str) -> None:
        with contextlib.suppress(Exception):
            self.prom.obs_errors.labels(_bounded(component, _OBS_COMPONENTS)).inc()

    def shutdown(self) -> None:
        self.tracing.shutdown()


_current: contextvars.ContextVar[Telemetry | None] = contextvars.ContextVar("guardforge_telemetry", default=None)
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("guardforge_request_id", default="-")


def activate(telemetry: Telemetry | None) -> contextvars.Token:
    return _current.set(telemetry)


def deactivate(token: contextvars.Token) -> None:
    with contextlib.suppress(Exception):
        _current.reset(token)


def current() -> Telemetry | None:
    return _current.get()


def _safely(component: str, fn: Callable[[PromMetrics], None]) -> None:
    telemetry = _current.get()
    if telemetry is None:
        return
    try:
        fn(telemetry.prom)
    except Exception:
        telemetry.obs_error(component)


# --- Event helpers used by the rest of the application (all bounded, all failure-proof) -------


def guardrail_result(decision: str, categories: list[str]) -> None:
    def record(p: PromMetrics) -> None:
        d = _bounded(decision, _DECISIONS)
        p.guardrail_decisions.labels(d).inc()
        if d == "block":
            for category in set(categories) or {"other"}:
                p.input_blocks.labels(_bounded(category, _INPUT_CATEGORIES)).inc()
        if categories and d != "allow":
            p.injection.labels("input").inc()

    _safely("metrics", record)


def injection_detected(source: str, count: int = 1) -> None:
    _safely("metrics", lambda p: p.injection.labels(_bounded(source, INJECTION_SOURCES)).inc(count))


def pii_detected(entity_types: list[str]) -> None:
    def record(p: PromMetrics) -> None:
        for entity in entity_types:
            p.pii.labels(_bounded(entity, _PII_ENTITIES)).inc()

    _safely("metrics", record)


def output_validation_failed(reason: str) -> None:
    _safely("metrics", lambda p: p.output_failures.labels(_bounded(reason, _OUTPUT_REASONS)).inc())


def rag_denied(count: int) -> None:
    if count > 0:
        _safely("metrics", lambda p: p.rag_denials.inc(count))


def approval_required(tool: str) -> None:
    _safely("metrics", lambda p: p.approval_required.labels(_bounded(tool, _TOOL_NAMES)).inc())


def approval_decision(decision: str) -> None:
    _safely("metrics", lambda p: p.approval_decisions.labels(_bounded(decision, _APPROVAL_DECISIONS)).inc())


def rate_limited(bucket: str) -> None:
    _safely("metrics", lambda p: p.rate_limited.labels(_bounded(bucket, _BUCKETS)).inc())


def backend_call(operation: str, seconds: float, *, ok: bool) -> None:
    def record(p: PromMetrics) -> None:
        op = _bounded(operation, _BACKEND_OPERATIONS)
        if ok:
            p.backend_duration.labels(op).observe(max(0.0, seconds))
        else:
            p.backend_errors.labels(op).inc()

    _safely("metrics", record)


def backend_decision(component: str, outcome: str) -> None:
    _safely("metrics", lambda p: p.backend_decisions.labels(
        _bounded(component, _BACKEND_COMPONENTS), _bounded(outcome, _BACKEND_OUTCOMES)).inc())


def backend_recovered() -> None:
    _safely("metrics", lambda p: p.backend_recoveries.inc())


def backend_breaker_opened() -> None:
    _safely("metrics", lambda p: p.backend_breaker_opened.inc())


def backend_leases_expired(count: int) -> None:
    _safely("metrics", lambda p: p.backend_leases_expired.inc(max(0, int(count))))


def budget_rejected(scope: str) -> None:
    _safely("metrics", lambda p: p.budget_rejected.labels(_bounded(scope, _BUDGET_SCOPES)).inc())


def llm_call_finished(outcome: str, seconds: float, output_chars: int = 0) -> None:
    def record(p: PromMetrics) -> None:
        p.llm_requests.labels(_bounded(outcome, _LLM_OUTCOMES)).inc()
        p.llm_latency.observe(max(0.0, seconds))
        if output_chars > 0:
            p.llm_tokens.labels("output").inc(output_chars / 4)

    _safely("metrics", record)


def llm_retry() -> None:
    _safely("metrics", lambda p: p.llm_retries.inc())


def llm_input_tokens(tokens: int) -> None:
    _safely("metrics", lambda p: p.llm_tokens.labels("input").inc(max(0, tokens)))


def http_started() -> None:
    _safely("metrics", lambda p: p.http_in_progress.inc())


def http_finished(method: str, route: str, status: int, seconds: float) -> None:
    def record(p: PromMetrics) -> None:
        m = _bounded(method.upper(), _METHODS)
        r = route if route in _known_routes else "unmatched"
        p.http_in_progress.dec()
        p.http_requests.labels(m, r, str(status) if 100 <= status <= 599 else "other").inc()
        p.http_latency.labels(m, r).observe(max(0.0, seconds))

    _safely("metrics", record)


# Route templates the application defines; anything else is reported as "unmatched" so a
# scanner probing random paths cannot create new label values. Filled by main at startup.
_known_routes: set[str] = set()


def register_routes(paths: set[str]) -> None:
    _known_routes.clear()
    _known_routes.update(paths)


@contextlib.contextmanager
def stage(name: str, **attributes: str | int | bool) -> Iterator[None]:
    """Time one application stage and wrap it in a span. Never raises on its own account.

    Attribute values must be small, fixed-vocabulary data (never user text).
    """
    telemetry = _current.get()
    started = time.perf_counter()
    span_cm: Any = None
    span: Any = None
    if telemetry is not None and telemetry.tracing.enabled:
        try:
            span_cm = telemetry.tracing.tracer.start_as_current_span(f"guardforge.{name}")
            span = span_cm.__enter__()
            for key, value in attributes.items():
                span.set_attribute(f"guardforge.{key}", value)
        except Exception:
            telemetry.obs_error("tracing")
            span_cm = None
    try:
        yield
    except BaseException as exc:
        if span is not None:
            with contextlib.suppress(Exception):
                span.set_attribute("guardforge.error_type", type(exc).__name__)  # type only, never the message
        raise
    finally:
        if span_cm is not None:
            try:
                span_cm.__exit__(None, None, None)
            except Exception:
                telemetry.obs_error("tracing")  # type: ignore[union-attr]
        if telemetry is not None:
            with contextlib.suppress(Exception):
                telemetry.prom.stage_latency.labels(_bounded(name, _STAGES)).observe(time.perf_counter() - started)


def span_event(name: str, **attributes: str | int | bool) -> None:
    """Add a small event to the current span (used for the pre-handler validation result)."""
    with contextlib.suppress(Exception):
        from opentelemetry import trace

        span = trace.get_current_span()
        if span.is_recording():
            span.add_event(name, {k: v for k, v in attributes.items()})


def current_ids() -> tuple[str | None, str | None]:
    """(trace_id, span_id) of the active span as hex, or (None, None)."""
    try:
        from opentelemetry import trace

        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
    except Exception:
        pass
    return None, None
