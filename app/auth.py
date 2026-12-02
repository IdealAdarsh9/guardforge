"""Minimal identity boundary: API key -> Principal.

This is deliberately small. The trust rule is: identity comes ONLY from a
secret the server can verify (an API key configured in AUTH_API_KEYS). A
user id sent by the client in the body, a header or a query string is never
trusted, because anyone can type any value there.

No key means ANONYMOUS, which can read only documents marked public. A key
that is present but unknown is rejected (a wrong credential is never silently
downgraded). Send keys over HTTPS only. For real deployments replace this
with your identity provider (OAuth/OIDC, sessions); the rest of the app only
depends on `Principal`.
"""

import hmac
from dataclasses import dataclass

from app.config import get_settings


@dataclass(frozen=True)
class Principal:
    user_id: str | None  # None means anonymous

    @property
    def is_anonymous(self) -> bool:
        return self.user_id is None


ANONYMOUS = Principal(user_id=None)


class AuthError(Exception):
    """An API key was supplied but is not recognized."""


def authenticate(api_key: str | None) -> Principal:
    if api_key is None:
        return ANONYMOUS
    matched: str | None = None
    # Compare against every configured key without stopping early, using a
    # constant-time comparison, so response timing does not reveal which
    # characters of a guess were right.
    for known_key, user_id in get_settings().api_keys.items():
        if hmac.compare_digest(known_key.encode(), api_key.encode()):
            matched = user_id
    if matched is None:
        raise AuthError("unrecognized API key")
    return Principal(user_id=matched)
