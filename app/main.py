"""FastAPI application: exposes POST /chat."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.actions.registry import tool_schema
from app.actions.routes import router as approvals_router
from app.actions.service import (
    ActionsRuntime,
    get_actions,
    load_runtime,
    offered_tools,
    propose_from_tool_calls,
)
from app.auth import AuthError, authenticate
from app.config import get_settings
from app.guardrails import Decision, check_input
from app.llm_service import LLMError, generate_answer, generate_answer_with_actions
from app.pii import warm_up
from app.rag.pipeline import RagPipeline, build_pipeline, empty_pipeline
from app.schemas import ChatRequest, ChatResponse, Source
from app.validation import InvalidOutputError, build_response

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    warm_up()
    app.state.rag = _load_pipeline()
    app.state.actions = _load_actions()
    yield


app = FastAPI(title="Guardrail Agent", lifespan=lifespan)
app.include_router(approvals_router)


def get_rag(request: Request) -> RagPipeline:
    return request.app.state.rag


def _error(status_code: int, message: str, status: str = "error") -> JSONResponse:
    body = ChatResponse(answer=message, status=status)
    # exclude_none keeps optional fields (pending_actions) out of error bodies.
    return JSONResponse(status_code=status_code, content=body.model_dump(exclude_none=True))


@app.exception_handler(RequestValidationError)
async def handle_invalid_request(_request: Request, _exc: RequestValidationError):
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
    rag: Annotated[RagPipeline, Depends(get_rag)],
    actions: Annotated[ActionsRuntime | None, Depends(get_actions)],
    x_api_key: Annotated[str | None, Header()] = None,
):
    # 1. Input guardrail: after Pydantic validation, BEFORE retrieval or any LLM
    #    call. Only the decision, rule ids and length are logged, never the text.
    verdict = check_input(request.question)
    if verdict.decision is not Decision.ALLOW:
        logger.warning(
            "Input guardrail: decision=%s rules=%s length=%d",
            verdict.decision.value,
            ",".join(verdict.rule_ids),
            len(request.question),
        )
    if verdict.decision is Decision.BLOCK:
        # Generic message on purpose: naming the rule would help an attacker
        # tune the next attempt.
        return _error(
            400,
            "This request can't be processed because it appears to ask the "
            "assistant to ignore its rules or reveal protected information. "
            "Please rephrase your question.",
            status="blocked",
        )

    # 2. Identity comes only from a server-verified API key (see app/auth.py).
    try:
        principal = authenticate(x_api_key)
    except AuthError:
        return _error(401, "Invalid or unrecognized API key.")

    try:
        # 3. Retrieve only what this principal may read. Unauthorized or
        #    quarantined text never reaches the model.
        settings = get_settings()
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
        if not tools:
            # The normal path (and the only one when actions are disabled).
            raw_answer = generate_answer(request.question, chunks)
            return build_response(raw_answer, sources)

        # Tools path: the model may PROPOSE an action. A proposal is only recorded
        # as "pending"; nothing runs until an approver approves it (app/actions/).
        result = generate_answer_with_actions(
            request.question, chunks, [tool_schema(tool) for tool in tools]
        )
        has_text = bool(result.text and result.text.strip())
        if not has_text and not result.tool_calls:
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
