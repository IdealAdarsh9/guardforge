"""Central place for configuration read from environment variables / .env."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Reads a local .env file (if present) into os.environ. Real environment
# variables win over .env values, which is what you want in production.
load_dotenv()

GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(frozen=True)
class Settings:
    # The model id to request. The name OPENAI_MODEL is kept so existing .env
    # files keep working; with Groq it holds a Groq model id.
    openai_model: str
    llm_timeout_seconds: float
    spacy_model: str
    max_question_chars: int
    docs_dir: str
    chunk_size_chars: int
    max_doc_bytes: int
    retrieval_top_k: int
    max_context_chars: int
    groq_base_url: str
    # Controlled actions (Step 4). Off by default: with ACTIONS_ENABLED=false the
    # model is never offered tools and the /approvals endpoints do not exist.
    actions_enabled: bool
    permissions_file: str
    approvals_db: str
    notes_dir: str
    approval_ttl_seconds: int
    max_pending_per_user: int
    allow_self_approval: bool
    groq_api_key: str | None = None
    # Maps client API key -> user id. Never log or return this.
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)


def _parse_api_keys(raw: str) -> dict[str, str]:
    """Parse AUTH_API_KEYS="alice:key1,bob:key2" into {"key1": "alice", "key2": "bob"}."""
    keys: dict[str, str] = {}
    for entry in raw.split(","):
        user, _, key = entry.strip().partition(":")
        if user and key:
            keys[key] = user
    return keys


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_settings() -> Settings:
    """Read settings at call time so tests can change environment variables."""
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_base_url=os.getenv("GROQ_BASE_URL", GROQ_DEFAULT_BASE_URL),
        openai_model=os.getenv("OPENAI_MODEL", "openai/gpt-oss-20b"),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "20")),
        spacy_model=os.getenv("SPACY_MODEL", "en_core_web_lg"),
        max_question_chars=int(os.getenv("MAX_QUESTION_CHARS", "2000")),
        docs_dir=os.getenv("DOCS_DIR", "docs"),
        chunk_size_chars=int(os.getenv("CHUNK_SIZE_CHARS", "800")),
        max_doc_bytes=int(os.getenv("MAX_DOC_BYTES", "1000000")),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "4")),
        max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "6000")),
        api_keys=_parse_api_keys(os.getenv("AUTH_API_KEYS", "")),
        actions_enabled=_env_bool("ACTIONS_ENABLED", False),
        permissions_file=os.getenv("PERMISSIONS_FILE", "policy/permissions.json"),
        approvals_db=os.getenv("APPROVALS_DB", "data/approvals.db"),
        notes_dir=os.getenv("NOTES_DIR", "data/notes"),
        approval_ttl_seconds=int(os.getenv("APPROVAL_TTL_SECONDS", "900")),
        max_pending_per_user=int(os.getenv("MAX_PENDING_PER_USER", "5")),
        allow_self_approval=_env_bool("ALLOW_SELF_APPROVAL", False),
    )
