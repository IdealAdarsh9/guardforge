"""Thin wrapper around the Groq chat API (OpenAI-compatible, via the OpenAI SDK).

Any failure is converted into LLMError with a short, internal-only message,
so API details (keys, headers, stack traces) can never reach the user.

The model is given no secrets: the request contains only the rules, the
retrieved reference text and the question. By default it is given no tools
(generate_answer). generate_answer_with_actions offers only the tools the
caller may use, and whatever the model returns is a PROPOSAL: nothing here
executes anything (see app/actions/).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import time

from app import telemetry
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, OpenAIError, Timeout

from app.config import get_settings
from app.rag.ingestion import Chunk
from app.rag.prompt import build_messages


class LLMError(Exception):
    """The LLM could not produce an answer. The message is for logs only."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: str  # raw JSON text written by the model: untrusted until validated


@dataclass(frozen=True)
class LLMResult:
    text: str | None
    tool_calls: tuple[ToolCall, ...] = ()


@lru_cache(maxsize=1)
def _get_client() -> OpenAI:
    settings = get_settings()
    if not settings.groq_api_key:
        raise LLMError("GROQ_API_KEY is not configured")
    # Explicit per-phase HTTP timeouts. These bound each phase of ONE attempt; they
    # are not a total deadline (a slow server that keeps sending data can exceed
    # the read timeout in sum). The SDK's own retries are off: we retry below, only
    # for quick failures, so retries cannot multiply the waiting time.
    return OpenAI(
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
        timeout=Timeout(
            connect=settings.llm_connect_timeout_seconds,
            read=settings.llm_timeout_seconds,
            write=settings.llm_write_timeout_seconds,
            pool=settings.llm_pool_timeout_seconds,
        ),
        max_retries=0,
    )


def close_client() -> None:
    """Close the HTTP client if one was created (application shutdown). Never raises."""
    try:
        if _get_client.cache_info().currsize:
            _get_client().close()
            _get_client.cache_clear()
    except Exception:  # shutdown must complete even if the client misbehaves (or is a test stub)
        pass


_RETRY_BACKOFF_SECONDS = 0.5  # patched to 0 in tests


def _complete(messages: list[dict[str, str]], tools: Sequence[dict[str, Any]] | None = None) -> Any:
    """One chat completion; returns the first choice's message."""
    settings = get_settings()
    request: dict[str, Any] = {
        "model": settings.openai_model,
        "messages": messages,
        "max_tokens": settings.llm_max_output_tokens,
    }
    if tools:
        request["tools"] = list(tools)
        request["tool_choice"] = "auto"
    client = _get_client()
    attempt = 0
    started = time.perf_counter()
    while True:
        try:
            response = client.chat.completions.create(**request)
            break
        except OpenAIError as exc:
            # Retry only quick, transient failures. Never a timeout (it already waited
            # the full time) and never a 429 (retrying would amplify throttling).
            is_timeout = isinstance(exc, APITimeoutError)
            retryable = isinstance(exc, (APIConnectionError, InternalServerError)) and not is_timeout
            if retryable and attempt < settings.llm_max_retries:
                attempt += 1
                telemetry.llm_retry()
                time.sleep(_RETRY_BACKOFF_SECONDS)
                continue
            telemetry.llm_call_finished("timeout" if is_timeout else "failure", time.perf_counter() - started)
            # Only the exception class name is kept (e.g. "APITimeoutError").
            raise LLMError(type(exc).__name__) from None

    if not response.choices:
        telemetry.llm_call_finished("failure", time.perf_counter() - started)
        raise LLMError("LLM returned no choices")
    message = response.choices[0].message
    # Output tokens are ESTIMATED from the text length (characters / 4), like the budget.
    telemetry.llm_call_finished("success", time.perf_counter() - started, len(getattr(message, "content", None) or ""))
    return message


def generate_answer(question: str, context: Sequence[Chunk] = ()) -> str | None:
    """Send the question and reference chunks to the LLM; return the raw text."""
    return _complete(build_messages(question, context)).content


def generate_answer_with_actions(
    question: str, context: Sequence[Chunk], tools: Sequence[dict[str, Any]]
) -> LLMResult:
    """Like generate_answer, but the model may also propose tool calls.

    The returned tool calls are untrusted text from the model. The caller must
    validate and authorize them; this function never runs them.
    """
    message = _complete(build_messages(question, context, allow_actions=True), tools)
    calls: list[ToolCall] = []
    for call in getattr(message, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        name = getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)
        if isinstance(name, str) and isinstance(arguments, str):
            calls.append(ToolCall(name=name, arguments=arguments))
    return LLMResult(text=message.content, tool_calls=tuple(calls))
