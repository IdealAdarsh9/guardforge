# GuardForge: single-process FastAPI service. See README "Deployment".
# One stage on purpose: every dependency installs from a wheel, so a builder stage
# would add complexity without making the image meaningfully smaller.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_ENV=production \
    USAGE_DB=/data/usage.db \
    APPROVALS_DB=/data/approvals.db \
    NOTES_DIR=/data/notes \
    PERMISSIONS_FILE=/app/policy/permissions.json \
    DOCS_DIR=/app/docs

WORKDIR /app

# Pinned runtime dependencies (pytest is a test tool, so it is left out), then the
# spaCy model at the exact version the project is tested with.
COPY requirements.txt .
RUN sed '/^pytest==/d' requirements.txt > /tmp/requirements-runtime.txt \
    && python -m pip install --default-timeout=300 --retries 10 -r /tmp/requirements-runtime.txt \
    && python -m pip install --default-timeout=300 --retries 10 "https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl" \
    && rm /tmp/requirements-runtime.txt

# Unprivileged user. /data is the only writable location (SQLite files, notes).
RUN groupadd --system --gid 10001 guardforge \
    && useradd --system --uid 10001 --gid guardforge --no-create-home --shell /usr/sbin/nologin guardforge \
    && mkdir /data && chown guardforge:guardforge /data && chmod 700 /data

# Application code is root-owned and read-only to the app user.
COPY app ./app
COPY docs ./docs
# Default-deny policy: nobody may read /metrics or approve actions until the operator
# mounts a real permissions file and points PERMISSIONS_FILE at it. The development
# sample (policy/permissions.json, users alice/bob/carol) is deliberately NOT shipped.
RUN mkdir policy && echo '{"users": {}}' > policy/permissions.json

USER guardforge
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# Exactly one worker: rate limits and the LLM gate live in this process's memory.
# No --reload. Access logs are off (they contain client IPs); the app writes its own
# privacy-safe request log. Uvicorn waits up to 25 s for in-flight requests on SIGTERM.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--no-access-log", "--timeout-graceful-shutdown", "25", \
     "--no-server-header", "--timeout-keep-alive", "5"]
