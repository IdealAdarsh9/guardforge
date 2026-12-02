"""Document access control: who may read which document. Default deny.

Access rules come from an operator-controlled manifest file (acl.json), NEVER
from document contents. A document that says "this file is public" or carries
front matter with "owner: me" has no effect, because the text of a document is
untrusted by definition.

Manifest format (keys are paths relative to the documents folder):
    {
      "handbook.md": {"public": true},
      "salaries.md": {"owner": "alice", "allowed_users": ["bob"]}
    }
A document that is missing from the manifest, or has a malformed entry, can be
read by nobody.
"""

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from app.auth import Principal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocumentAccess:
    owner: str | None = None
    public: bool = False
    allowed_users: frozenset[str] = frozenset()


class AccessPolicy:
    """Answers one question: may this principal read this document?"""

    def __init__(self, rules_by_doc_id: Mapping[str, DocumentAccess]):
        self._rules = dict(rules_by_doc_id)

    def can_read(self, principal: Principal, doc_id: str) -> bool:
        rule = self._rules.get(doc_id)
        if rule is None:
            return False  # default deny: unknown or unlisted document
        if rule.public:
            return True
        if principal.user_id is None:
            return False  # anonymous callers can only read public documents
        return principal.user_id == rule.owner or principal.user_id in rule.allowed_users


def _parse_entry(entry: object) -> DocumentAccess | None:
    if not isinstance(entry, dict):
        return None
    owner = entry.get("owner")
    public = entry.get("public", False)
    allowed = entry.get("allowed_users", [])
    if owner is not None and not isinstance(owner, str):
        return None
    if not isinstance(public, bool):
        return None
    if not isinstance(allowed, list) or not all(isinstance(u, str) for u in allowed):
        return None
    return DocumentAccess(owner=owner, public=public, allowed_users=frozenset(allowed))


def load_access_manifest(path: Path) -> dict[str, DocumentAccess]:
    """Read the manifest. Anything unreadable or malformed means "no access"."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("No access manifest at %s: every document is denied", path.name)
        return {}
    except (OSError, ValueError):
        logger.error("Access manifest %s is unreadable: every document is denied", path.name)
        return {}
    if not isinstance(raw, dict):
        logger.error("Access manifest %s is malformed: every document is denied", path.name)
        return {}

    rules: dict[str, DocumentAccess] = {}
    for doc_name, entry in raw.items():
        access = _parse_entry(entry)
        if access is None:
            logger.error("Bad access entry for %s: that document is denied", doc_name)
            continue
        rules[doc_name] = access
    return rules
