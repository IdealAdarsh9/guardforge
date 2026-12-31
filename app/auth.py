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

import hashlib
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


# Longest key we will even hash. Real keys are short; this only stops a megabyte-long
# header from being hashed once per request and cannot reject a legitimate key.
MAX_KEY_CHARS = 256


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()


def authenticate(api_key: str | None) -> Principal:
    if api_key is None:
        return ANONYMOUS
    if not api_key or len(api_key) > MAX_KEY_CHARS or not api_key.isprintable():
        raise AuthError("unrecognized API key")
    settings = get_settings()
    presented = _digest(api_key)
    # Every comparison is between two 32-byte digests, so the time taken depends on
    # neither the length of the guess nor on how many leading characters were right.
    # We never stop early, so timing does not reveal which entry (if any) matched.
    matched: str | None = None
    for known_key, user_id in settings.api_keys.items():
        if hmac.compare_digest(_digest(known_key), presented):
            matched = user_id
    for known_hex, user_id in settings.api_key_digests.items():
        if hmac.compare_digest(bytes.fromhex(known_hex), presented):
            matched = user_id
    # Revocation wins over everything and answers exactly like an unknown key.
    revoked = False
    for revoked_hex in settings.revoked_key_digests:
        if hmac.compare_digest(bytes.fromhex(revoked_hex), presented):
            revoked = True
    if matched is None or revoked:
        raise AuthError("unrecognized API key")
    return Principal(user_id=matched)
