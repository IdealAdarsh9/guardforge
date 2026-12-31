"""Human-approval endpoints: list, approve and reject proposed actions.

All three require a valid X-API-Key (anonymous is refused). When actions are
disabled they answer 404, as if they did not exist.

  GET  /approvals                     pending actions you may see
  POST /approvals/{id}/approve        needs the approvals.decide permission
  POST /approvals/{id}/reject         approvers, or the person who requested it

Approving takes NO arguments: what runs is exactly what was stored and shown.
"""

import json
import logging
import re
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app import telemetry
from app.actions.approvals import ActionNotFound, ActionNotPending, ActionRecord
from app.actions.permissions import DECIDE_APPROVALS
from app.actions.registry import TOOLS
from app.actions.service import ActionExecutionError, ActionsRuntime, get_actions, iso, run_approved
from app.auth import Principal
from app.config import get_settings
from app.limits import Caller
from app.middleware import caller_of

logger = logging.getLogger(__name__)
router = APIRouter()

_ACTION_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")


class ActionView(BaseModel):
    action_id: str
    tool: str
    summary: str
    requester: str
    status: str
    created_at: str
    expires_at: str
    arguments: dict[str, Any]  # exactly what will run if approved


class ActionListResponse(BaseModel):
    status: Literal["ok"] = "ok"
    actions: list[ActionView]


class ActionResultResponse(BaseModel):
    answer: str
    status: Literal["ok", "error"]
    action: ActionView | None = None


def _error(code: int, message: str) -> JSONResponse:
    body = ActionResultResponse(answer=message, status="error")
    return JSONResponse(status_code=code, content=body.model_dump(exclude_none=True))


def _identify(caller: Caller) -> Principal | JSONResponse:
    # The caller was verified (and rate-limited) once, by the middleware.
    if caller.auth_failed:
        return _error(401, "Invalid or unrecognized API key.")
    if caller.principal.is_anonymous:
        return _error(401, "Authentication required.")
    return caller.principal


def _view(record: ActionRecord) -> ActionView:
    arguments: dict[str, Any] = json.loads(record.args_json)
    spec = TOOLS.get(record.tool)
    try:
        summary = spec.summarize(spec.args_model.model_validate(arguments)) if spec else "Unknown action"
    except ValueError:
        summary = "Unreadable action"
    return ActionView(
        action_id=record.id,
        tool=record.tool,
        summary=summary,
        requester=record.requester,
        status=record.status,
        created_at=iso(record.created_at),
        expires_at=iso(record.expires_at),
        arguments=arguments,
    )


def _not_pending(exc: ActionNotPending) -> JSONResponse:
    if exc.status == "expired":
        return _error(410, "This action has expired.")
    return _error(409, f"This action was already decided (status: {exc.status}).")


Runtime = Annotated[ActionsRuntime | None, Depends(get_actions)]


@router.get("/approvals")
def list_approvals(request: Request, runtime: Runtime):
    if runtime is None:
        return _error(404, "Not found.")
    who = _identify(caller_of(request))
    if isinstance(who, JSONResponse):
        return who
    # Approvers see every pending action; everyone else only their own.
    can_decide = runtime.policy.has(who, DECIDE_APPROVALS)
    records = runtime.store.list_pending(None if can_decide else who.user_id)
    return ActionListResponse(actions=[_view(record) for record in records])


@router.post("/approvals/{action_id}/approve")
def approve(action_id: str, request: Request, runtime: Runtime):
    if runtime is None:
        return _error(404, "Not found.")
    who = _identify(caller_of(request))
    if isinstance(who, JSONResponse):
        return who
    if not runtime.policy.has(who, DECIDE_APPROVALS):
        runtime.store.audit("approval_denied", actor=who.user_id, detail="no_permission")
        telemetry.approval_decision("denied")
        return _error(403, "You are not allowed to approve actions.")
    if not _ACTION_ID.fullmatch(action_id):
        return _error(404, "No such action.")

    record = runtime.store.get(action_id)
    if record is None:
        return _error(404, "No such action.")
    if record.requester == who.user_id and not get_settings().allow_self_approval:
        runtime.store.audit(
            "approval_denied", action_id=action_id, actor=who.user_id, tool=record.tool, detail="self_approval"
        )
        telemetry.approval_decision("denied")
        return _error(403, "You cannot approve an action you requested yourself.")

    try:
        claimed = runtime.store.claim(action_id, who.user_id or "")
    except ActionNotFound:
        return _error(404, "No such action.")
    except ActionNotPending as exc:
        return _not_pending(exc)

    try:
        result = run_approved(runtime, claimed)
    except ActionExecutionError as exc:
        runtime.store.finish(action_id, ok=False, result=exc.code)
        if exc.code == "permission_revoked":
            return _error(403, "The requester no longer has permission for this action.")
        return _error(500, "The action could not be completed.")
    except Exception as exc:  # never show internals; the audit log has the outcome
        logger.error("Approved action failed: %s", type(exc).__name__)
        runtime.store.finish(action_id, ok=False, result="execution_error")
        return _error(500, "The action could not be completed.")

    runtime.store.finish(action_id, ok=True, result=result)
    telemetry.approval_decision("approved")
    final = runtime.store.get(action_id)
    return ActionResultResponse(
        answer="Action approved and executed.", status="ok", action=_view(final) if final else None
    )


@router.post("/approvals/{action_id}/reject")
def reject(action_id: str, request: Request, runtime: Runtime):
    if runtime is None:
        return _error(404, "Not found.")
    who = _identify(caller_of(request))
    if isinstance(who, JSONResponse):
        return who
    if not _ACTION_ID.fullmatch(action_id):
        return _error(404, "No such action.")

    record = runtime.store.get(action_id)
    if record is None:
        return _error(404, "No such action.")
    # Rejecting is always safe, so the requester may withdraw their own proposal.
    if not (runtime.policy.has(who, DECIDE_APPROVALS) or record.requester == who.user_id):
        runtime.store.audit(
            "approval_denied", action_id=action_id, actor=who.user_id, tool=record.tool, detail="no_permission"
        )
        telemetry.approval_decision("denied")
        return _error(403, "You are not allowed to reject this action.")
    try:
        rejected = runtime.store.reject(action_id, who.user_id or "")
    except ActionNotFound:
        return _error(404, "No such action.")
    except ActionNotPending as exc:
        return _not_pending(exc)
    telemetry.approval_decision("rejected")
    final = runtime.store.get(rejected.id)
    return ActionResultResponse(
        answer="Action rejected.", status="ok", action=_view(final) if final else None
    )
