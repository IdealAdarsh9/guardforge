"""FastAPI application: exposes POST /chat."""

import logging
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.actions.registry import tool_schema
from app.actions.routes import router as approvals_router
from app.actions.service import (
    ActionsRuntime,
    get_actions,
    load_runtime,
    offered_tools,
    propose_from_tool_calls,
)
from app.actions.permissions import PermissionPolicy, load_permissions
from app.config import get_settings, validate_settings
from app.guardrails import Decision, check_input
from app.limits import (
    BackendUnavailable,
    BudgetExceeded,
    BudgetUnavailable,
    LLMBusy,
    Lease,
    Limits,
    build_limits,
    estimate_tokens,
    prompt_chars,
)
from app import telemetry
from app.health import readiness
from app.logging_config import configure_logging, register_secrets
from app.telemetry import Telemetry
from app.llm_service import LLMError, close_client, generate_answer, generate_answer_with_actions
from app.middleware import (
    BODY_TIMEOUT_MESSAGE,
    BODY_TOO_LARGE_MESSAGE,
    UNSUPPORTED_MEDIA_MESSAGE,
    BodyLimitMiddleware,
    BodyReadTimeout,
    BodyTooLarge,
    ObservabilityMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    caller_of,
    error_body,
)
from app.pii import warm_up
from app.rag.prompt import build_messages
from app.rag.pipeline import RagPipeline, build_pipeline, empty_pipeline
from app.schemas import ChatRequest, ChatResponse, Source
from app.validation import InvalidOutputError, build_response

try:
    configure_logging(get_settings())
except Exception:  # bad logging settings are reported properly by validate_settings at startup
    logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

NO_INFORMATION_ANSWER = (
    "The available documents do not contain enough information to answer that question."
)
# Used only when the model proposed an action but wrote no text of its own.
ACTION_ONLY_ANSWER = (
    "I prepared an action for you. It has not run: it needs approval from an approver first."
)
ACTION_FAILED_ANSWER = "I could not prepare that action."


def _load_pipeline() -> RagPipeline:
    settings = get_settings()
    try:
        return build_pipeline(
            settings.docs_dir,
            chunk_size=settings.chunk_size_chars,
            max_doc_bytes=settings.max_doc_bytes,
        )
    except Exception as exc:
        # Fail closed: an empty index answers "no information" instead of crashing
        # the app or serving documents without their access rules.
        logger.error("Could not build the document index: %s", type(exc).__name__)
        return empty_pipeline()


def _load_actions() -> ActionsRuntime | None:
    if not get_settings().actions_enabled:
        return None
    try:
        return load_runtime()
    except Exception as exc:
        # Fail closed: without a working approval store, no action can be proposed.
        logger.error("Could not start controlled actions; they stay disabled: %s", type(exc).__name__)
        return None


def _load_permissions() -> PermissionPolicy:
    # Loaded independently of ACTIONS_ENABLED: /metrics uses the same policy file.
    return load_permissions(Path(get_settings().permissions_file))


def _prune_old_records(limits: Limits, actions: ActionsRuntime | None) -> None:
    days = limits.settings.audit_retention_days
    try:
        if limits.budget:
            limits.budget.prune(days)
        if actions is not None:
            actions.store.prune(days)
    except Exception as exc:  # retention must never stop the app from starting
        logger.error("Retention pruning failed: %s", type(exc).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Invalid operational settings stop the application from starting.
    settings = validate_settings()
    configure_logging(settings)
    register_secrets(settings)  # exact secret values are redacted from every log line
    app.state.telemetry = Telemetry(settings)
    telemetry.register_routes({r.path for r in app.routes if hasattr(r, "path")})
    token = telemetry.activate(app.state.telemetry)  # startup events (index build) are counted too
    try:
        warm_up()
        app.state.shutting_down = False
        app.state.ready_cache = None
        app.state.limits = build_limits(settings)
        if app.state.limits.budget_failed:
            logger.error("Could not open the usage database: LLM requests will be refused (fail closed)")
        if app.state.limits.shared is not None:
            # Not fatal on purpose: the limits fail closed (503) and /ready stays 503 until Redis
            # answers, so an orchestrator can start instances and Redis in any order.
            logger.info("Shared backend is %s", "reachable" if app.state.limits.shared.check() else "NOT reachable yet")
        app.state.rag = _load_pipeline()
    except BaseException:
        app.state.telemetry.shutdown()  # do not leave an exporter thread behind a failed start
        raise
    finally:
        telemetry.deactivate(token)
    app.state.actions = _load_actions()
    app.state.permissions = _load_permissions()
    _prune_old_records(app.state.limits, app.state.actions)
    try:
        yield
    finally:
        # Uvicorn has stopped accepting connections and waited for in-flight requests
        # (--timeout-graceful-shutdown) before this runs. Budget reservations are single
        # SQLite transactions on short-lived connections, so nothing is left half-written.
        app.state.shutting_down = True
        close_client()
        shared = getattr(getattr(app.state, "limits", None), "shared", None)
        if shared is not None:
            shared.close()
        app.state.telemetry.shutdown()  # flushes the bounded span queue, stops the exporter thread
        logger.info("Shut down cleanly")


def _docs_kwargs() -> dict[str, None]:
    """The interactive docs and the OpenAPI schema describe every route to an attacker.
    They are for development: in production they are not served at all."""
    if get_settings().app_env == "production":
        return {"docs_url": None, "redoc_url": None, "openapi_url": None}
    return {}


app = FastAPI(title="Guardrail Agent", lifespan=lifespan, **_docs_kwargs())
app.include_router(approvals_router)
# add_middleware puts the last one added outermost:
# SecurityHeaders -> Observability -> RateLimit -> BodyLimit.
app.add_middleware(BodyLimitMiddleware)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(ObservabilityMiddleware)
# Outermost of all, so even rejected and failed requests carry the security headers.
app.add_middleware(SecurityHeadersMiddleware)


def get_rag(request: Request) -> RagPipeline:
    return request.app.state.rag


def _error(
    status_code: int, message: str, status: str = "error", headers: dict[str, str] | None = None
) -> JSONResponse:
    body = ChatResponse(answer=message, status=status)
    # exclude_none keeps optional fields (pending_actions) out of error bodies.
    return JSONResponse(status_code=status_code, content=body.model_dump(exclude_none=True), headers=headers)


@app.get("/health")
def health():
    """Liveness: the process is up. No dependency checks, nothing sensitive."""
    return {"status": "ok"}


@app.get("/ready")
def ready(http_request: Request):
    """Readiness: what is needed to serve requests. Fixed bodies, no details."""
    if readiness(http_request.app):
        return {"status": "ready"}
    return JSONResponse(status_code=503, content={"status": "not_ready"}, headers={"Retry-After": "5"})


@app.exception_handler(BodyTooLarge)
async def handle_body_too_large(request: Request, _exc: BodyTooLarge):
    request.state.outcome = "body_too_large"
    return JSONResponse(status_code=413, content=error_body(request.url.path, BODY_TOO_LARGE_MESSAGE))


@app.exception_handler(BodyReadTimeout)
async def handle_body_timeout(request: Request, _exc: BodyReadTimeout):
    request.state.outcome = "body_timeout"
    return JSONResponse(
        status_code=408,
        content=error_body(request.url.path, BODY_TIMEOUT_MESSAGE),
        headers={"Connection": "close"},
    )


_HTTP_MESSAGES = {
    404: "Not found.",
    405: "Method not allowed.",
    408: "The request timed out.",
    413: BODY_TOO_LARGE_MESSAGE,
    415: UNSUPPORTED_MEDIA_MESSAGE,
}


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(request: Request, exc: StarletteHTTPException):
    # Framework errors (404, 405, ...) otherwise use FastAPI's {"detail": ...} shape. Every
    # error from this API has the same shape and never echoes anything the client sent.
    message = _HTTP_MESSAGES.get(exc.status_code) or (
        "The service is temporarily unavailable." if exc.status_code >= 500 else "The request could not be processed."
    )
    headers = {k: v for k, v in (exc.headers or {}).items() if k.lower() in ("allow", "retry-after")}
    return JSONResponse(status_code=exc.status_code, content=error_body(request.url.path, message), headers=headers)


@app.exception_handler(sqlite3.Error)
async def handle_database_error(request: Request, exc: sqlite3.Error):
    # A locked or failing database is a temporary, generic 503 on every route.
    logger.error("Database error: %s", type(exc).__name__)
    request.state.outcome = "unavailable"
    return JSONResponse(
        status_code=503,
        content=error_body(request.url.path, "The service is temporarily unavailable. Please try again later."),
        headers={"Retry-After": "5"},
    )


@app.exception_handler(RequestValidationError)
async def handle_invalid_request(_request: Request, _exc: RequestValidationError):
    telemetry.span_event("input_validation", result="failed")
    # The default handler echoes the user's input back; we return a fixed message.
    return _error(
        422,
        f"Invalid request: 'question' must be a non-empty string "
        f"of at most {get_settings().max_question_chars} characters.",
    )


# A plain `def` (not `async def`) makes FastAPI run this in a worker thread,
# so the blocking LLM and Presidio calls don't freeze the whole server.
@app.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
def chat(
    request: ChatRequest,
    http_request: Request,
    rag: Annotated[RagPipeline, Depends(get_rag)],
    actions: Annotated[ActionsRuntime | None, Depends(get_actions)],
):
    caller = caller_of(http_request)  # established (and rate-limited) by the middleware
    # 1. Input guardrail: after Pydantic validation, BEFORE retrieval or any LLM
    #    call. Only the decision, rule ids and length are logged, never the text.
    telemetry.span_event("input_validation", result="ok")  # schema validation ran before this handler
    with telemetry.stage("input_security"):
        verdict = check_input(request.question)
    http_request.state.decision = verdict.decision.value
    telemetry.guardrail_result(verdict.decision.value, [f.category for f in verdict.findings])
    if verdict.decision is not Decision.ALLOW:
        logger.warning(
            "Input guardrail: decision=%s rules=%s length=%d",
            verdict.decision.value,
            ",".join(verdict.rule_ids),
            len(request.question),
        )
    if verdict.decision is Decision.BLOCK:
        http_request.state.outcome = "blocked"
        # Generic message on purpose: naming the rule would help an attacker
        # tune the next attempt.
        return _error(
            400,
            "This request can't be processed because it appears to ask the "
            "assistant to ignore its rules or reveal protected information. "
            "Please rephrase your question.",
            status="blocked",
        )

    # 2. Identity comes only from a server-verified API key (see app/auth.py). The
    #    guardrail above still runs first, so request order cannot bypass it.
    if caller.auth_failed:
        return _error(401, "Invalid or unrecognized API key.")
    principal = caller.principal

    try:
        # 3. Retrieve only what this principal may read. Unauthorized or
        #    quarantined text never reaches the model.
        settings = get_settings()
        with telemetry.stage("rag_retrieve"):
            chunks = rag.retrieve(
                request.question,
                principal,
                top_k=settings.retrieval_top_k,
                max_chars=settings.max_context_chars,
            )
        logger.info(
            "Retrieval: authenticated=%s chunks=%s",
            not principal.is_anonymous,
            ",".join(c.chunk_id for c in chunks) or "none",
        )
        if not chunks:
            # Deterministic answer, no LLM call: nothing to be injected, nothing
            # to hallucinate. Identical for "no such document" and "not allowed",
            # so it does not reveal that a private document exists.
            return ChatResponse(answer=NO_INFORMATION_ANSWER, status="ok")

        # 4-5. Untrusted evidence goes to the model in a separate, delimited
        #      message; the answer then passes output validation and PII redaction.
        sources = [Source(doc_id=c.doc_id, doc_name=c.doc_name, chunk_id=c.chunk_id) for c in chunks]
        tools = offered_tools(actions, principal, verdict.decision, chunks)
        tool_schemas = [tool_schema(tool) for tool in tools]

        # Operational controls, only now that a model call is certain: a free
        # concurrency slot, then an atomic budget reservation (never refunded).
        estimate = estimate_tokens(
            prompt_chars(build_messages(request.question, chunks, allow_actions=bool(tools)), tool_schemas),
            settings.llm_max_output_tokens,
        )
        denied, lease = _admit_llm_call(http_request, caller, estimate)
        if denied is not None:
            return denied
        try:  # everything after admission is inside the try: the lease is always released
            telemetry.llm_input_tokens(estimate - settings.llm_max_output_tokens)
            with telemetry.stage("llm_request"):
                if not tools:
                    # The normal path (and the only one when actions are disabled).
                    raw_answer = generate_answer(request.question, chunks)
                else:
                    # Tools path: the model may PROPOSE an action. A proposal is only
                    # recorded as "pending"; nothing runs until an approver approves it.
                    result = generate_answer_with_actions(request.question, chunks, tool_schemas)
        finally:
            lease.release()  # exactly this request's slot, whatever order requests finish in
        if not tools:
            return build_response(raw_answer, sources)
        has_text = bool(result.text and result.text.strip())
        if not has_text and not result.tool_calls:
            telemetry.output_validation_failed("no_content")
            raise InvalidOutputError("model returned neither text nor a tool call")
        # Validate and redact the answer FIRST, so a bad answer cannot leave an
        # orphaned pending action behind.
        response = build_response(result.text if has_text else ACTION_ONLY_ANSWER, sources)
        pending = propose_from_tool_calls(actions, principal, result.tool_calls)
        if pending:
            response.pending_actions = pending
        elif not has_text:
            response = build_response(ACTION_FAILED_ANSWER, sources)
        return response
    except LLMError as exc:
        logger.warning("LLM call failed: %s", exc)
        return _error(502, "The assistant is temporarily unavailable. Please try again later.")
    except InvalidOutputError as exc:
        logger.warning("LLM output rejected: %s", exc)
        return _error(502, "The assistant returned an unusable response. Please try again.")
    except Exception as exc:
        # Log only the exception type: no traceback, no user text, no model output.
        # (Exception messages and tracebacks can contain either.)
        logger.error("Unexpected error: %s", type(exc).__name__)
        return _error(500, "Something went wrong. Please try again later.")


def _admit_llm_call(http_request: Request, caller, estimate: int) -> tuple[JSONResponse | None, Lease | None]:
    """Take a concurrency slot and reserve budget.

    Returns (None, lease) to go ahead (the caller must release `lease`), or (response, None).

    Every failure path denies the request and leaves no slot held.
    """
    limits: Limits = http_request.app.state.limits
    state = http_request.state
    try:
        lease = limits.gate.acquire()
    except LLMBusy:
        state.outcome = "llm_failure"
        return _error(
            503, "The assistant is busy. Please try again shortly.", headers={"Retry-After": "1"}
        ), None
    except BackendUnavailable:  # shared concurrency state unreachable: deny (fail closed)
        state.outcome = "unavailable"
        return _error(503, "The service is temporarily unavailable. Please try again later.", headers={"Retry-After": "5"}), None
    if not limits.budget_enabled:
        return None, lease
    try:
        if limits.budget is None:
            raise BudgetUnavailable
        limits.budget.reserve(caller.identity_hash, caller.budget_anonymous, estimate)
    except BudgetExceeded as exc:
        lease.release()
        state.outcome = "budget_exceeded"
        telemetry.budget_rejected(exc.scope)
        limits.budget.audit_event("budget_exceeded", caller.identity_hash, "/chat", exc.scope)
        return _error(
            429,
            "The daily usage limit has been reached. Please try again later.",
            headers={"Retry-After": str(exc.retry_after)},
        ), None
    except Exception:  # BudgetUnavailable, or anything unexpected: deny (fail closed)
        telemetry.budget_rejected("unavailable")
        lease.release()
        state.outcome = "unavailable"
        return _error(503, "The service is temporarily unavailable. Please try again later."), None
    return None, lease


@app.get("/usage")
def usage(http_request: Request):
    """The caller's own usage today (authenticated users only)."""
    caller = caller_of(http_request)
    if caller.auth_failed:
        return JSONResponse(status_code=401, content=error_body("/usage", "Invalid or unrecognized API key."))
    if caller.principal.is_anonymous:
        return JSONResponse(status_code=401, content=error_body("/usage", "Authentication required."))
    limits: Limits = http_request.app.state.limits
    settings = limits.settings
    if limits.budget is None:
        return JSONResponse(status_code=503, content=error_body("/usage", "Usage data is unavailable."))
    today = limits.budget.usage(caller.identity_hash)
    return {
        "status": "ok",
        **today,
        "daily_request_limit": settings.budget_user_daily_requests,
        "daily_token_limit": settings.budget_user_daily_tokens,
    }


def _metrics_access_denied(http_request: Request, *, prometheus: bool) -> JSONResponse | None:
    """Shared gate for both metrics endpoints: disabled -> 404, no/bad key -> 401, no permission -> 403."""
    settings = get_settings()
    path = "/metrics/prometheus" if prometheus else "/metrics"
    if not settings.metrics_enabled or (prometheus and not settings.prometheus_enabled):
        return JSONResponse(status_code=404, content=error_body(path, "Not found."))
    caller = caller_of(http_request)
    if caller.auth_failed:
        return JSONResponse(status_code=401, content=error_body(path, "Invalid or unrecognized API key."))
    if caller.principal.is_anonymous:
        return JSONResponse(status_code=401, content=error_body(path, "Authentication required."))
    policy: PermissionPolicy = http_request.app.state.permissions
    if not policy.has(caller.principal, settings.metrics_permission):
        return JSONResponse(status_code=403, content=error_body(path, "You are not allowed to view metrics."))
    return None


@app.get("/metrics")
def metrics(http_request: Request):
    """Aggregate, privacy-safe counters (JSON). 404 when disabled; needs METRICS_PERMISSION."""
    denied = _metrics_access_denied(http_request, prometheus=False)
    if denied is not None:
        return denied
    settings = get_settings()
    limits: Limits = http_request.app.state.limits
    snapshot = limits.metrics.snapshot()
    snapshot["gauges"] = {
        "llm_in_flight": limits.gate.in_flight,
        "rate_limit_tracked_identities": limits.rate.tracked() if limits.rate else 0,
    }
    snapshot["shared_backend"] = (
        None if limits.shared is None
        else {"backend": "redis", "up": bool(limits.shared.up), "breaker_open": limits.shared.breaker_open,
              "recoveries": limits.shared.recoveries}
    )
    snapshot["budget_today"] = None
    if limits.budget is not None:
        try:
            snapshot["budget_today"] = {
                **limits.budget.global_usage(),
                "global_request_limit": settings.budget_global_daily_requests,
                "global_token_limit": settings.budget_global_daily_tokens,
            }
        except BudgetUnavailable:
            pass
    snapshot["status"] = "ok"
    return snapshot


@app.get("/metrics/prometheus")
def metrics_prometheus(http_request: Request):
    """The same data plus HTTP/security/LLM/stage metrics in Prometheus text format.

    Same authentication and permission as /metrics. Labels come from fixed vocabularies
    only (app/telemetry.py); no user, IP, key, document or prompt value is ever a label.
    """
    denied = _metrics_access_denied(http_request, prometheus=True)
    if denied is not None:
        return denied
    tele: Telemetry | None = getattr(http_request.app.state, "telemetry", None)
    if tele is None:
        return JSONResponse(status_code=503, content=error_body("/metrics/prometheus", "Metrics are unavailable."))
    limits: Limits = http_request.app.state.limits

    def refresh(prom) -> None:
        prom.llm_in_flight.set(limits.gate.in_flight)
        prom.tracked.set(limits.rate.tracked() if limits.rate else 0)
        if limits.shared is not None:
            prom.backend_up.set(1 if limits.shared.up else 0)
            prom.backend_breaker_open.set(1 if limits.shared.breaker_open else 0)
        prom.ready.set(1 if readiness(http_request.app) else 0)

    body, content_type = tele.prom.render(refresh)
    return Response(content=body, media_type=content_type)
