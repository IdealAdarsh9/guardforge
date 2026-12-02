"""Pydantic models that define the shape of API input and output."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import get_settings

MAX_ANSWER_CHARS = 8000


class ChatRequest(BaseModel):
    # Strip surrounding whitespace *before* length checks, so "   " is rejected.
    # extra="forbid" rejects unexpected fields instead of silently ignoring them.
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def question_within_limit(cls, value: str) -> str:
        # The limit is read at validation time so it is configurable via
        # MAX_QUESTION_CHARS (and can be changed in tests).
        if len(value) > get_settings().max_question_chars:
            raise ValueError("question is too long")
        return value


class Source(BaseModel):
    """Which document chunk was given to the model as evidence.

    This lists the evidence supplied, not what the model actually used; later
    steps will verify citations against it. It never contains document text.
    """

    doc_id: str
    doc_name: str
    chunk_id: str


class PendingAction(BaseModel):
    """An action the assistant proposed. It has NOT run: a human must approve it."""

    action_id: str
    tool: str
    summary: str
    expires_at: str  # ISO 8601, UTC


class ChatResponse(BaseModel):
    answer: str = Field(max_length=MAX_ANSWER_CHARS)
    status: Literal["ok", "blocked", "error"]
    sources: list[Source] = Field(default_factory=list)
    # Left out of the JSON entirely unless the assistant proposed something
    # (the endpoint serializes with exclude_none), so existing clients and
    # tests see exactly the same responses as before.
    pending_actions: list[PendingAction] | None = None

    @model_validator(mode="after")
    def successful_answer_must_not_be_blank(self) -> "ChatResponse":
        if self.status == "ok" and not self.answer.strip():
            raise ValueError("an 'ok' response must contain an answer")
        return self
