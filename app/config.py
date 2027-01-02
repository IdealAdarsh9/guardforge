"""Central place for configuration read from environment variables / .env."""

import os
import re
from urllib.parse import urlparse
from dataclasses import dataclass, field
from pathlib import Path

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
    # "development" (default) or "production". Production refuses to start unless the
    # settings listed in validate_settings() are present and safe.
    app_env: str = "development"
    # Names (from _TRACKED_FOR_PRODUCTION) that were set explicitly in the environment,
    # so production never silently falls back to a development default.
    explicit: frozenset[str] = frozenset()
    groq_api_key: str | None = field(default=None, repr=False)
    # Maps client API key -> user id. Never log or return this.
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    # SHA-256 digests (hex) of keys, so the configuration need not hold the key itself:
    # AUTH_API_KEYS="alice:sha256:<hex>". Same trust as api_keys; digest -> user.
    api_key_digests: dict[str, str] = field(default_factory=dict, repr=False)
    # Digests of keys that must stop working NOW even if they are still configured
    # (AUTH_REVOKED_KEY_SHA256="<hex>,<hex>"). Revoking needs no secret and no key list edit.
    revoked_key_digests: frozenset[str] = field(default_factory=frozenset, repr=False)

    # --- Operational controls (Step 7). Everything here is on by default. ---
    # In-memory rate limits: valid for ONE application process only.
    rate_limit_enabled: bool = True
    rate_limit_user_per_minute: int = 60
    rate_limit_user_per_hour: int = 600
    rate_limit_anon_per_minute: int = 20
    rate_limit_anon_per_hour: int = 200
    rate_limit_auth_fail_per_minute: int = 10
    rate_limit_auth_fail_per_hour: int = 50
    rate_limit_max_tracked: int = 10000
    # Where operational controls keep their state. Only "memory" exists (rate limits and
    # the concurrency gate are per process; budgets are SQLite on one host).
    limits_backend: str = "memory"
    # Shared backend (LIMITS_BACKEND=redis). The URL can contain the password: never logged.
    redis_url: str = field(default="", repr=False)
    redis_key_prefix: str = "guardforge"
    redis_socket_timeout_seconds: float = 0.25
    redis_connect_timeout_seconds: float = 1.0
    redis_max_connections: int = 32
    # Step 10 API hardening.
    body_read_timeout_seconds: float = 10.0  # whole request body, anti slow-loris
    hsts_enabled: bool = False  # set true only when TLS terminates in front of the app
    # Durable (SQLite) daily budgets, counted per UTC calendar day.
    budgets_enabled: bool = True
    usage_db: str = "data/usage.db"
    budget_user_daily_requests: int = 500
    budget_user_daily_tokens: int = 500000
    budget_anon_daily_requests: int = 50
    budget_anon_daily_tokens: int = 50000
    budget_global_daily_requests: int = 5000
    budget_global_daily_tokens: int = 5000000
    # LLM call limits.
    llm_max_output_tokens: int = 500
    llm_concurrency: int = 8
    llm_connect_timeout_seconds: float = 5.0
    llm_write_timeout_seconds: float = 10.0
    llm_pool_timeout_seconds: float = 5.0
    llm_max_retries: int = 1
    max_body_bytes: int = 65536
    # Metrics and audit.
    metrics_enabled: bool = True
    metrics_permission: str = "metrics.read"
    audit_retention_days: int = 90
    # Observability (Step 9). Nothing here needs an external service to start.
    log_format: str = "auto"  # auto = json in production, readable text otherwise
    log_level: str = "INFO"
    prometheus_enabled: bool = True  # GET /metrics/prometheus (still needs METRICS_ENABLED)
    tracing_enabled: bool = True
    tracing_exporter: str = "none"  # none | console | otlp
    tracing_otlp_endpoint: str = ""
    tracing_export_timeout_seconds: float = 5.0
    tracing_sample_ratio: float = 1.0
    tracing_trust_incoming_context: bool = False
    tracing_service_name: str = "guardforge"
    # Optional secret salt for identity hashes in logs/metrics/audit (else a random
    # per-database salt is generated and stored).
    log_hash_salt: str | None = field(default=None, repr=False)


def _parse_api_keys(raw: str) -> dict[str, str]:
    """Parse AUTH_API_KEYS="alice:key1,bob:key2" into {"key1": "alice", "key2": "bob"}.

    Entries of the form user:sha256:<64 hex> are digests, see _parse_api_key_digests.
    """
    keys: dict[str, str] = {}
    for entry in raw.split(","):
        user, _, key = entry.strip().partition(":")
        if user and key and not _DIGEST_ENTRY.fullmatch(key):
            keys[key] = user
    return keys


_DIGEST_ENTRY = re.compile(r"sha256:[0-9a-fA-F]{64}")


def _parse_api_key_digests(raw: str) -> dict[str, str]:
    """Parse the user:sha256:<hex> entries of AUTH_API_KEYS into {"<hex>": "user"}."""
    digests: dict[str, str] = {}
    for entry in raw.split(","):
        user, _, key = entry.strip().partition(":")
        if user and _DIGEST_ENTRY.fullmatch(key):
            digests[key[len("sha256:"):].lower()] = user
    return digests


def _parse_revoked_digests(raw: str) -> frozenset[str]:
    return frozenset(
        item.strip().lower() for item in raw.split(",") if re.fullmatch(r"[0-9a-fA-F]{64}", item.strip())
    )


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class ConfigError(ValueError):
    """A setting has an invalid value. The message names the variable, never a secret."""


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        raise ConfigError(f"{name} must be an integer") from None


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        raise ConfigError(f"{name} must be a number") from None
    if value != value or value in (float("inf"), float("-inf")):
        raise ConfigError(f"{name} must be a finite number")
    return value


_TRACKED_FOR_PRODUCTION = ("USAGE_DB", "APPROVALS_DB", "NOTES_DIR", "PERMISSIONS_FILE", "DOCS_DIR")
_PLACEHOLDER_PREFIXES = ("your-", "your_", "changeme", "change-me", "example")
_MIN_SECRET_LENGTH = 16


def get_settings() -> Settings:
    """Read settings at call time so tests can change environment variables."""
    return Settings(
        app_env=os.getenv("APP_ENV", "development").strip().lower(),
        explicit=frozenset(n for n in _TRACKED_FOR_PRODUCTION if (os.getenv(n) or "").strip()),
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_base_url=os.getenv("GROQ_BASE_URL", GROQ_DEFAULT_BASE_URL),
        openai_model=os.getenv("OPENAI_MODEL", "openai/gpt-oss-20b"),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 20.0),
        spacy_model=os.getenv("SPACY_MODEL", "en_core_web_lg"),
        max_question_chars=int(os.getenv("MAX_QUESTION_CHARS", "2000")),
        docs_dir=os.getenv("DOCS_DIR", "docs"),
        chunk_size_chars=int(os.getenv("CHUNK_SIZE_CHARS", "800")),
        max_doc_bytes=int(os.getenv("MAX_DOC_BYTES", "1000000")),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "4")),
        max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "6000")),
        redis_url=os.getenv("REDIS_URL", "").strip(),
        redis_key_prefix=os.getenv("REDIS_KEY_PREFIX", "guardforge").strip(),
        redis_socket_timeout_seconds=_env_float("REDIS_SOCKET_TIMEOUT_SECONDS", 0.25),
        redis_connect_timeout_seconds=_env_float("REDIS_CONNECT_TIMEOUT_SECONDS", 1.0),
        redis_max_connections=_env_int("REDIS_MAX_CONNECTIONS", 32),
        body_read_timeout_seconds=_env_float("BODY_READ_TIMEOUT_SECONDS", 10.0),
        hsts_enabled=_env_bool("HSTS_ENABLED", False),
        api_keys=_parse_api_keys(os.getenv("AUTH_API_KEYS", "")),
        api_key_digests=_parse_api_key_digests(os.getenv("AUTH_API_KEYS", "")),
        revoked_key_digests=_parse_revoked_digests(os.getenv("AUTH_REVOKED_KEY_SHA256", "")),
        actions_enabled=_env_bool("ACTIONS_ENABLED", False),
        permissions_file=os.getenv("PERMISSIONS_FILE", "policy/permissions.json"),
        approvals_db=os.getenv("APPROVALS_DB", "data/approvals.db"),
        notes_dir=os.getenv("NOTES_DIR", "data/notes"),
        approval_ttl_seconds=int(os.getenv("APPROVAL_TTL_SECONDS", "900")),
        max_pending_per_user=int(os.getenv("MAX_PENDING_PER_USER", "5")),
        allow_self_approval=_env_bool("ALLOW_SELF_APPROVAL", False),
        rate_limit_enabled=_env_bool("RATE_LIMIT_ENABLED", True),
        rate_limit_user_per_minute=_env_int("RATE_LIMIT_USER_PER_MINUTE", 60),
        rate_limit_user_per_hour=_env_int("RATE_LIMIT_USER_PER_HOUR", 600),
        rate_limit_anon_per_minute=_env_int("RATE_LIMIT_ANON_PER_MINUTE", 20),
        rate_limit_anon_per_hour=_env_int("RATE_LIMIT_ANON_PER_HOUR", 200),
        rate_limit_auth_fail_per_minute=_env_int("RATE_LIMIT_AUTH_FAIL_PER_MINUTE", 10),
        rate_limit_auth_fail_per_hour=_env_int("RATE_LIMIT_AUTH_FAIL_PER_HOUR", 50),
        rate_limit_max_tracked=_env_int("RATE_LIMIT_MAX_TRACKED", 10000),
        limits_backend=os.getenv("LIMITS_BACKEND", "memory").strip().lower(),
        budgets_enabled=_env_bool("BUDGETS_ENABLED", True),
        usage_db=os.getenv("USAGE_DB", "data/usage.db"),
        budget_user_daily_requests=_env_int("BUDGET_USER_DAILY_REQUESTS", 500),
        budget_user_daily_tokens=_env_int("BUDGET_USER_DAILY_TOKENS", 500000),
        budget_anon_daily_requests=_env_int("BUDGET_ANON_DAILY_REQUESTS", 50),
        budget_anon_daily_tokens=_env_int("BUDGET_ANON_DAILY_TOKENS", 50000),
        budget_global_daily_requests=_env_int("BUDGET_GLOBAL_DAILY_REQUESTS", 5000),
        budget_global_daily_tokens=_env_int("BUDGET_GLOBAL_DAILY_TOKENS", 5000000),
        llm_max_output_tokens=_env_int("LLM_MAX_OUTPUT_TOKENS", 500),
        llm_concurrency=_env_int("LLM_CONCURRENCY", 8),
        llm_connect_timeout_seconds=_env_float("LLM_CONNECT_TIMEOUT_SECONDS", 5.0),
        llm_write_timeout_seconds=_env_float("LLM_WRITE_TIMEOUT_SECONDS", 10.0),
        llm_pool_timeout_seconds=_env_float("LLM_POOL_TIMEOUT_SECONDS", 5.0),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", 1),
        max_body_bytes=_env_int("MAX_BODY_BYTES", 65536),
        metrics_enabled=_env_bool("METRICS_ENABLED", True),
        metrics_permission=os.getenv("METRICS_PERMISSION", "metrics.read").strip(),
        audit_retention_days=_env_int("AUDIT_RETENTION_DAYS", 90),
        log_hash_salt=os.getenv("LOG_HASH_SALT") or None,
        log_format=os.getenv("LOG_FORMAT", "auto").strip().lower(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        prometheus_enabled=_env_bool("PROMETHEUS_ENABLED", True),
        tracing_enabled=_env_bool("TRACING_ENABLED", True),
        tracing_exporter=os.getenv("TRACING_EXPORTER", "none").strip().lower(),
        tracing_otlp_endpoint=os.getenv("TRACING_OTLP_ENDPOINT", "").strip(),
        tracing_export_timeout_seconds=_env_float("TRACING_EXPORT_TIMEOUT_SECONDS", 5.0),
        tracing_sample_ratio=_env_float("TRACING_SAMPLE_RATIO", 1.0),
        tracing_trust_incoming_context=_env_bool("TRACING_TRUST_INCOMING_CONTEXT", False),
        tracing_service_name=os.getenv("TRACING_SERVICE_NAME", "guardforge").strip(),
    )


# (field, minimum, maximum) for numeric operational settings. Checked at startup so a
# typo cannot silently turn a control off (for example a limit of 0 or -1).
_RANGES: tuple[tuple[str, float, float], ...] = (
    ("rate_limit_user_per_minute", 1, 100000),
    ("rate_limit_user_per_hour", 1, 10000000),
    ("rate_limit_anon_per_minute", 1, 100000),
    ("rate_limit_anon_per_hour", 1, 10000000),
    ("rate_limit_auth_fail_per_minute", 1, 100000),
    ("rate_limit_auth_fail_per_hour", 1, 10000000),
    ("rate_limit_max_tracked", 100, 1000000),
    ("body_read_timeout_seconds", 1, 120),
    ("redis_socket_timeout_seconds", 0.05, 5),
    ("redis_connect_timeout_seconds", 0.1, 10),
    ("redis_max_connections", 2, 512),
    ("budget_user_daily_requests", 1, 100000000),
    ("budget_user_daily_tokens", 1, 10**12),
    ("budget_anon_daily_requests", 1, 100000000),
    ("budget_anon_daily_tokens", 1, 10**12),
    ("budget_global_daily_requests", 1, 1000000000),
    ("budget_global_daily_tokens", 1, 10**13),
    ("llm_max_output_tokens", 1, 32768),
    ("llm_concurrency", 1, 32),
    ("llm_connect_timeout_seconds", 0.1, 120),
    ("llm_write_timeout_seconds", 0.1, 120),
    ("llm_pool_timeout_seconds", 0.1, 120),
    ("llm_timeout_seconds", 0.1, 300),
    ("llm_max_retries", 0, 3),
    ("max_body_bytes", 1024, 10485760),
    ("audit_retention_days", 0, 36500),
    ("tracing_export_timeout_seconds", 0.1, 30),
    ("tracing_sample_ratio", 0.0, 1.0),
)


def validate_settings(settings: Settings | None = None) -> Settings:
    """Raise ConfigError for any out-of-range operational setting; called at startup."""
    settings = settings or get_settings()
    for name, low, high in _RANGES:
        value = getattr(settings, name)
        if not (low <= value <= high):
            raise ConfigError(f"{name.upper()} must be between {low} and {high}")
    # A per-minute limit above the per-hour limit could never be reached.
    for kind in ("user", "anon", "auth_fail"):
        if getattr(settings, f"rate_limit_{kind}_per_minute") > getattr(settings, f"rate_limit_{kind}_per_hour"):
            raise ConfigError(f"RATE_LIMIT_{kind.upper()}_PER_MINUTE must not exceed the per-hour limit")
    if settings.max_body_bytes < settings.max_question_chars:
        raise ConfigError("MAX_BODY_BYTES must be at least MAX_QUESTION_CHARS")
    if not settings.metrics_permission:
        raise ConfigError("METRICS_PERMISSION must not be empty")
    if settings.limits_backend not in ("memory", "redis"):
        raise ConfigError("LIMITS_BACKEND must be 'memory' or 'redis'")
    if settings.limits_backend == "redis":
        _validate_redis(settings)
    if settings.log_format not in ("auto", "json", "text"):
        raise ConfigError("LOG_FORMAT must be auto, json or text")
    if settings.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ConfigError("LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
    if settings.tracing_exporter not in ("none", "console", "otlp"):
        raise ConfigError("TRACING_EXPORTER must be none, console or otlp")
    if settings.tracing_enabled and settings.tracing_exporter == "otlp":
        if not settings.tracing_otlp_endpoint.lower().startswith(("http://", "https://")):
            raise ConfigError("TRACING_OTLP_ENDPOINT must be an http(s) URL when TRACING_EXPORTER=otlp")
    if not settings.tracing_service_name or len(settings.tracing_service_name) > 64:
        raise ConfigError("TRACING_SERVICE_NAME must be 1-64 characters")
    if settings.app_env not in ("development", "production"):
        raise ConfigError("APP_ENV must be 'development' or 'production'")
    if settings.app_env == "production":
        _validate_production(settings)
    return settings


def _validate_redis(settings: Settings) -> None:
    """Shared-backend settings. Messages name the variable only, never a value (the URL may
    contain the password)."""
    url = settings.redis_url
    if not url:
        raise ConfigError("REDIS_URL is required when LIMITS_BACKEND=redis")
    if not url.lower().startswith(("redis://", "rediss://", "unix://")):
        raise ConfigError("REDIS_URL must start with redis://, rediss:// or unix://")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", settings.redis_key_prefix):
        raise ConfigError("REDIS_KEY_PREFIX must be 1-32 characters of letters, digits, _ or -")
    # Every instance must derive the SAME identity hashes, so the salt must be configured
    # (the SQLite-stored random salt of the single-process mode cannot be shared).
    if not settings.log_hash_salt or len(settings.log_hash_salt) < _MIN_SECRET_LENGTH:
        raise ConfigError(
            f"LOG_HASH_SALT is required when LIMITS_BACKEND=redis (at least {_MIN_SECRET_LENGTH} characters, "
            "identical on every instance)"
        )
    if settings.app_env == "production" and not url.lower().startswith("unix://"):
        if not urlparse(url).password:
            raise ConfigError("REDIS_URL must include a password when APP_ENV=production")


def _is_placeholder(value: str) -> bool:
    return value.strip().lower().startswith(_PLACEHOLDER_PREFIXES)


def _validate_production(settings: Settings) -> None:
    """Refuse to start in production with missing, placeholder or unsafe settings.

    Messages name the variable only, never a value.
    """
    # Credentials.
    if not settings.groq_api_key:
        raise ConfigError("GROQ_API_KEY is required when APP_ENV=production")
    if _is_placeholder(settings.groq_api_key):
        raise ConfigError("GROQ_API_KEY still holds a placeholder value")
    if not settings.groq_base_url.lower().startswith("https://"):
        raise ConfigError("GROQ_BASE_URL must use https:// when APP_ENV=production")
    # Authentication: at least one key, and none that is short or a placeholder.
    if not settings.api_keys and not settings.api_key_digests:
        raise ConfigError("AUTH_API_KEYS is required when APP_ENV=production")
    for api_key in settings.api_keys:
        if len(api_key) < _MIN_SECRET_LENGTH or _is_placeholder(api_key):
            raise ConfigError(f"AUTH_API_KEYS: every key must be at least {_MIN_SECRET_LENGTH} characters and not a placeholder")
    # Identity hashes must be stable and secret (not regenerated per database).
    if not settings.log_hash_salt or len(settings.log_hash_salt) < _MIN_SECRET_LENGTH or _is_placeholder(settings.log_hash_salt):
        raise ConfigError(f"LOG_HASH_SALT is required when APP_ENV=production (at least {_MIN_SECRET_LENGTH} characters)")
    # The protective controls may not be switched off in production.
    if not settings.rate_limit_enabled:
        raise ConfigError("RATE_LIMIT_ENABLED must be true when APP_ENV=production")
    if not settings.budgets_enabled:
        raise ConfigError("BUDGETS_ENABLED must be true when APP_ENV=production")
    # Durable state must be placed deliberately, not in a relative development default.
    required = ["PERMISSIONS_FILE"]
    if settings.limits_backend == "memory":
        required.append("USAGE_DB")  # budgets live in Redis otherwise
    if settings.actions_enabled:
        required += ["APPROVALS_DB", "NOTES_DIR"]
    for name in required:
        if name not in settings.explicit:
            raise ConfigError(f"{name} must be set explicitly when APP_ENV=production")
    if settings.metrics_enabled and not Path(settings.permissions_file).is_file():
        raise ConfigError("PERMISSIONS_FILE does not exist (it decides who may read /metrics)")
