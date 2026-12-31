"""Structured, redacting logging.

* Production (and LOG_FORMAT=json): one JSON object per line.
* Development (LOG_FORMAT=auto/text outside production): readable single lines.
* Every message is redacted and sanitized when the log record is CREATED (a record
  factory), so every handler (ours, a test's, a library's) only ever sees clean text.
* Request id, trace id and span id are added from the request context.
* Exceptions are logged by type only; tracebacks and messages (which can carry
  credentials or user text) are never written by this formatter.
"""

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

from app.config import Settings
from app.telemetry import current_ids, request_id_var

_MAX_FIELD_CHARS = 500
_REDACTED = "[REDACTED]"

# Pattern-based redaction: provider-style keys and header-like secrets, whatever their value.
_PATTERNS = (
    re.compile(r"\bgsk_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=\-]{8,}"),
    re.compile(r"(?i)\b(authorization|x-api-key|api[_-]?key|proxy-authorization|cookie|set-cookie)\b(\s*[:=]\s*)[^\s,;'\"}]+"),
)
# Control characters (incl. CR/LF, NEL, line/paragraph separators) that enable log injection.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

_secrets: list[str] = []  # exact configured secret values (API keys, salt)


def register_secrets(settings: Settings) -> None:
    """Remember the configured secrets so they are redacted even if they appear verbatim."""
    values = [settings.groq_api_key or "", settings.log_hash_salt or "", *settings.api_keys.keys()]
    _secrets[:] = sorted({v for v in values if len(v) >= 8}, key=len, reverse=True)


def redact(text: str) -> str:
    for secret in _secrets:
        if secret in text:
            text = text.replace(secret, _REDACTED)
    for pattern in _PATTERNS:
        if pattern.groups >= 2:
            text = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}{_REDACTED}", text)
        elif pattern.groups == 1:
            text = pattern.sub(lambda m: f"{m.group(1)} {_REDACTED}", text)
        else:
            text = pattern.sub(_REDACTED, text)
    return text


def sanitize(value: object, limit: int = _MAX_FIELD_CHARS) -> str:
    """Make user-influenced text safe for one log line: redact, escape control characters, truncate."""
    text = redact(str(value))
    text = _CONTROL.sub(lambda m: _ESCAPES.get(m.group(0), f"\\x{ord(m.group(0)):02x}"), text)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


_original_factory = logging.getLogRecordFactory()


def _safe_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
    record = _original_factory(*args, **kwargs)
    try:
        message = record.getMessage()
    except Exception:  # a bad format string must not break logging
        message = str(record.msg)
    # 2000 chars: the access-log JSON message must never be truncated mid-document.
    record.msg = sanitize(message, 2000)
    record.args = None
    # Capture correlation ids NOW: a handler that formats later (queue/caplog) is outside the request context.
    record.gf_request_id = request_id_var.get()
    record.gf_ids = current_ids()
    if record.exc_info:
        # Keep only the exception TYPE. The message/traceback may hold credentials or user text.
        record.exc_text = f"exception_type={record.exc_info[0].__name__ if record.exc_info[0] else 'unknown'}"
        record.exc_info = None
    return record


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        try:
            structured = getattr(record, "structured", None)
            trace_id, span_id = getattr(record, "gf_ids", None) or current_ids()
            data: dict[str, Any] = {
                "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
                "level": record.levelname,
                "logger": record.name,
                "message": "request" if structured else record.getMessage(),
                "request_id": getattr(record, "gf_request_id", None) or request_id_var.get(),
            }
            if trace_id:
                data["trace_id"], data["span_id"] = trace_id, span_id
            if structured:
                for key, value in structured.items():
                    data.setdefault(key, sanitize(value) if isinstance(value, str) else value)
            event = getattr(record, "security_event", None)
            if event:
                data["security_event"] = sanitize(event, 64)
            if record.exc_text:
                data["error_category"] = sanitize(record.exc_text, 100)
            return json.dumps(data, ensure_ascii=True, default=str)
        except Exception:
            return json.dumps({"level": "ERROR", "message": "log formatting failed"})


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        record.request_id = getattr(record, "gf_request_id", None) or request_id_var.get()
        line = super().format(record)
        return line if not record.exc_text else f"{line} ({record.exc_text})"


def configure_logging(settings: Settings) -> None:
    """Install one stderr handler on the root logger (idempotent)."""
    use_json = settings.log_format == "json" or (settings.log_format == "auto" and settings.app_env == "production")
    root = logging.getLogger()
    root.setLevel(settings.log_level)
    for handler in list(root.handlers):
        if getattr(handler, "_guardforge", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if use_json else TextFormatter())
    handler._guardforge = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    logging.setLogRecordFactory(_safe_factory)
    # Third-party loggers that can echo request details stay quiet.
    for name in ("httpx", "httpx2", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
