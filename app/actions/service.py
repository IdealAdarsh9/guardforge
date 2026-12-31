"""Glue between /chat, the tool registry, permissions and the approval store.

Everything the model produces is treated as untrusted text. A tool call becomes a
PENDING action only after it passes, in order: the tool exists, the requesting
user holds the tool's permission, the arguments are small valid JSON, and they
pass the tool's own validation and sanitization. Nothing runs at this point.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Request

from app import telemetry
from app.actions.approvals import ActionRecord, ApprovalStore, PendingLimitReached
from app.actions.permissions import PermissionPolicy, load_permissions
from app.actions.registry import TOOLS, ToolSpec, arguments_hash, canonical_json
from app.auth import Principal
from app.config import get_settings
from app.guardrails import Decision
from app.llm_service import ToolCall
from app.rag.ingestion import Chunk
from app.schemas import PendingAction

logger = logging.getLogger(__name__)

MAX_PROPOSALS_PER_REQUEST = 1
MAX_ARGUMENT_CHARS = 20_000


@dataclass(frozen=True)
class ActionsRuntime:
    store: ApprovalStore
    policy: PermissionPolicy


class ActionExecutionError(Exception):
    """An approved action could not run. `code` is a short, safe reason."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def get_actions(request: Request) -> ActionsRuntime | None:
    """FastAPI dependency: None when actions are disabled."""
    return getattr(request.app.state, "actions", None)


def load_runtime() -> ActionsRuntime:
    settings = get_settings()
    store = ApprovalStore(settings.approvals_db)
    interrupted = store.recover_interrupted()
    if interrupted:
        logger.warning("%d action(s) were interrupted by a restart and marked failed", interrupted)
    return ActionsRuntime(store=store, policy=load_permissions(Path(settings.permissions_file)))


def iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="seconds")


def offered_tools(
    runtime: ActionsRuntime | None,
    principal: Principal,
    decision: Decision,
    chunks: Sequence[Chunk],
) -> list[ToolSpec]:
    """The tools this request may even be shown. Empty means: answer without tools.

    Tools are withheld (the model cannot propose anything) when actions are off,
    the caller is anonymous, the question looked suspicious, or any retrieved
    excerpt looked suspicious. They are also withheld per tool when the caller
    lacks the tool's permission.
    """
    if runtime is None or principal.is_anonymous:
        return []
    if decision is not Decision.ALLOW or any(chunk.suspicious for chunk in chunks):
        return []
    return [spec for spec in TOOLS.values() if runtime.policy.has(principal, spec.permission)]


def propose_from_tool_calls(
    runtime: ActionsRuntime, principal: Principal, calls: Sequence[ToolCall]
) -> list[PendingAction]:
    """Turn the model's tool calls into pending actions. Never raises, never executes."""
    pending: list[PendingAction] = []
    for index, call in enumerate(calls):
        if index >= MAX_PROPOSALS_PER_REQUEST:
            runtime.store.audit(
                "proposal_rejected", actor=principal.user_id, tool=call.name, detail="too_many_calls"
            )
            continue
        try:
            proposed = _propose_one(runtime, principal, call)
        except Exception as exc:  # fail closed: a bad proposal must not break the answer
            logger.error("Could not record a proposed action: %s", type(exc).__name__)
            proposed = None
        if proposed is not None:
            pending.append(proposed)
    return pending


def _propose_one(runtime: ActionsRuntime, principal: Principal, call: ToolCall) -> PendingAction | None:
    def reject(reason: str) -> None:
        runtime.store.audit(
            "proposal_rejected",
            actor=principal.user_id,
            tool=call.name,
            args_len=len(call.arguments),
            detail=reason,
        )

    spec = TOOLS.get(call.name)
    if spec is None:
        reject("unknown_tool")
        return None
    if not runtime.policy.has(principal, spec.permission):
        reject("permission_denied")
        return None
    if len(call.arguments) > MAX_ARGUMENT_CHARS:
        reject("arguments_too_large")
        return None
    try:
        raw = json.loads(call.arguments)
    except ValueError:
        reject("bad_json")
        return None
    try:
        prepared = spec.prepare(raw)  # pydantic.ValidationError is a ValueError
    except ValueError:
        reject("invalid_arguments")
        return None

    canonical = canonical_json(prepared)
    settings = get_settings()
    try:
        action_id, expires_at = runtime.store.propose(
            principal.user_id or "",
            spec.name,
            canonical,
            arguments_hash(canonical),
            ttl_seconds=settings.approval_ttl_seconds,
            max_pending=settings.max_pending_per_user,
        )
    except PendingLimitReached:
        reject("pending_limit")
        return None
    logger.info("Action %s proposed: tool=%s user=%s", action_id, spec.name, principal.user_id)
    telemetry.approval_required(spec.name)
    return PendingAction(
        action_id=action_id, tool=spec.name, summary=spec.summarize(prepared), expires_at=iso(expires_at)
    )


def run_approved(runtime: ActionsRuntime, record: ActionRecord) -> str:
    """Execute a claimed action after re-checking everything. Returns a short result.

    Nothing from proposal time is trusted: the tool must still exist, the
    requester must STILL hold its permission, the stored arguments must still
    match their hash, and they must still validate.
    """
    spec = TOOLS.get(record.tool)
    if spec is None:
        raise ActionExecutionError("unknown_tool")
    requester = Principal(user_id=record.requester)
    if not runtime.policy.has(requester, spec.permission):
        raise ActionExecutionError("permission_revoked")
    if arguments_hash(record.args_json) != record.args_hash:
        raise ActionExecutionError("arguments_changed")
    try:
        arguments = spec.args_model.model_validate_json(record.args_json)
    except ValueError:
        raise ActionExecutionError("invalid_arguments") from None
    with telemetry.stage("action"):
        return spec.execute(record.requester, arguments, Path(get_settings().notes_dir))
