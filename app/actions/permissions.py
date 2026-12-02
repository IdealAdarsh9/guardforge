"""Who may do what. Default deny.

Grants come from an operator-controlled file (policy/permissions.json), never
from user input, model output or document text:

    {"users": {"alice": ["notes.create"], "carol": ["approvals.decide"]}}

Anonymous callers have no permissions. A missing, unreadable or malformed file
means nobody has any permission. A malformed entry removes only that user.
User ids are the ones produced by app/auth.py (from AUTH_API_KEYS).
"""

import json
import logging
from collections.abc import Mapping
from pathlib import Path

from app.auth import Principal

logger = logging.getLogger(__name__)

DECIDE_APPROVALS = "approvals.decide"


class PermissionPolicy:
    def __init__(self, grants: Mapping[str, frozenset[str]]):
        self._grants = dict(grants)

    def has(self, principal: Principal, permission: str) -> bool:
        if principal.user_id is None:
            return False  # anonymous callers can do nothing here
        return permission in self._grants.get(principal.user_id, frozenset())


def load_permissions(path: Path) -> PermissionPolicy:
    """Read the grants file. Anything wrong means "no permission"."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("No permissions file at %s: nobody may perform actions", path)
        return PermissionPolicy({})
    except (OSError, ValueError):
        logger.error("Permissions file %s is unreadable: nobody may perform actions", path)
        return PermissionPolicy({})

    users = raw.get("users") if isinstance(raw, dict) else None
    if not isinstance(users, dict):
        logger.error("Permissions file %s is malformed: nobody may perform actions", path)
        return PermissionPolicy({})

    grants: dict[str, frozenset[str]] = {}
    for user, permissions in users.items():
        if isinstance(permissions, list) and all(isinstance(p, str) for p in permissions):
            grants[user] = frozenset(permissions)
        else:
            logger.error("Bad permissions entry for user %s: that user gets none", user)
    return PermissionPolicy(grants)
