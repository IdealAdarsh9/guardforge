"""Step 8: health/readiness, production configuration, secret redaction, shutdown,
and static checks of the container files. No real Groq calls."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import health, llm_service, main
from app.config import ConfigError, Settings, get_settings, validate_settings

ROOT = Path(__file__).resolve().parents[1]
GOOD_KEY = "gsk_fake_but_long_enough_0123456789"
PROD = {
    "APP_ENV": "production",
    "GROQ_API_KEY": GOOD_KEY,
    "AUTH_API_KEYS": "carol:carol-key-0123456789abcdef",
    "LOG_HASH_SALT": "salt-0123456789abcdefghij",
    "USAGE_DB": "usage.db",  # replaced by tmp_path below
    "PERMISSIONS_FILE": str(ROOT / "policy" / "permissions.json"),
}


@pytest.fixture
def prod_env(monkeypatch, tmp_path):
    for name in ("GROQ_API_KEY", "AUTH_API_KEYS", "LOG_HASH_SALT", "USAGE_DB", "APP_ENV", "GROQ_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    env = {**PROD, "USAGE_DB": str(tmp_path / "usage.db")}

    def apply(**overrides):
        for name, value in {**env, **overrides}.items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)

    apply()
    return apply


# --- /health and /ready --------------------------------------------------------------


def test_health_is_a_plain_liveness_check(client, llm_spy):
    response = client.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}
    assert llm_spy == []


def test_probes_are_not_charged_to_any_rate_limit_bucket(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_ANON_PER_MINUTE", "1")
    from app.limits import build_limits

    main.app.state.limits = build_limits(get_settings())
    assert [client.get("/health").status_code for _ in range(5)] == [200] * 5
    assert [client.get("/ready").status_code for _ in range(5)][0] in (200, 503)  # never 429
    assert client.post("/chat", json={"question": "What is a firewall?"}).status_code != 429  # quota untouched


def test_ready_is_200_when_everything_required_is_available(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    main.app.state.ready_cache = None
    response = client.get("/ready")
    assert response.status_code == 200 and response.json() == {"status": "ready"}


def test_ready_never_calls_the_model(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    main.app.state.ready_cache = None

    def forbidden(*_a, **_k):
        raise AssertionError("readiness must not create an LLM client or call the model")

    llm_service._get_client.cache_clear()
    monkeypatch.setattr(llm_service, "OpenAI", forbidden)
    assert client.get("/ready").status_code == 200


def test_ready_is_503_without_llm_credentials_and_leaks_nothing(client, monkeypatch, caplog):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    main.app.state.ready_cache = None
    response = client.get("/ready")
    assert response.status_code == 503 and response.json() == {"status": "not_ready"}
    assert "llm_credentials" not in response.text and "GROQ" not in response.text


def test_ready_is_503_when_the_usage_database_is_unusable(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    main.app.state.limits.budget._path = "/nonexistent-dir/usage.db"
    main.app.state.ready_cache = None
    response = client.get("/ready")
    assert response.status_code == 503 and response.json() == {"status": "not_ready"}
    assert "usage" not in response.text and "/" not in response.text


def test_ready_is_503_when_the_budget_store_never_opened(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    main.app.state.limits.budget = None
    main.app.state.ready_cache = None
    assert client.get("/ready").status_code == 503


def test_readiness_result_is_cached_briefly(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    now = [100.0]
    monkeypatch.setattr(health, "_clock", lambda: now[0])
    main.app.state.ready_cache = None
    calls = []
    budget = main.app.state.limits.budget
    original = budget.check
    monkeypatch.setattr(budget, "check", lambda: calls.append(1) or original())
    for _ in range(10):
        client.get("/ready")
    assert len(calls) == 1
    now[0] += 3
    client.get("/ready")
    assert len(calls) == 2


def test_readiness_failures_are_logged_once_by_component_name_only(client, monkeypatch, caplog):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(health, "_last_logged", ())
    now = [1.0]
    monkeypatch.setattr(health, "_clock", lambda: now[0])
    main.app.state.ready_cache = None
    with caplog.at_level("INFO"):
        for _ in range(5):
            client.get("/ready")
            now[0] += 5
    lines = [r.getMessage() for r in caplog.records if r.name == "app.health"]
    assert lines == ["Not ready: llm_credentials"]


def test_health_and_ready_do_not_appear_in_request_metrics(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    for _ in range(3):
        client.get("/health")
        client.get("/ready")
    assert main.app.state.limits.metrics.snapshot()["counters"]["requests_total"] == 0


def test_metrics_and_usage_still_require_authentication(client):
    assert client.get("/metrics").status_code == 401
    assert client.get("/usage").status_code == 401


# --- Production configuration -------------------------------------------------------


def test_a_complete_production_configuration_is_accepted(prod_env):
    assert validate_settings(get_settings()).app_env == "production"


@pytest.mark.parametrize(
    "name",
    ["GROQ_API_KEY", "AUTH_API_KEYS", "LOG_HASH_SALT", "USAGE_DB", "PERMISSIONS_FILE"],
)
def test_production_refuses_to_start_when_a_required_setting_is_missing(prod_env, name):
    prod_env(**{name: None})
    with pytest.raises(ConfigError) as exc:
        validate_settings(get_settings())
    assert name in str(exc.value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"GROQ_API_KEY": "your-groq-api-key-here"},
        {"GROQ_BASE_URL": "http://api.groq.com/openai/v1"},
        {"AUTH_API_KEYS": "carol:short"},
        {"AUTH_API_KEYS": "carol:changeme-changeme-changeme"},
        {"LOG_HASH_SALT": "tooshort"},
        {"LOG_HASH_SALT": "your-salt-your-salt-your-salt"},
        {"RATE_LIMIT_ENABLED": "false"},
        {"BUDGETS_ENABLED": "false"},
        {"PERMISSIONS_FILE": "/no/such/permissions.json"},
        {"APP_ENV": "staging"},
    ],
)
def test_production_refuses_weak_or_unsafe_values(prod_env, overrides):
    prod_env(**overrides)
    with pytest.raises(ConfigError):
        validate_settings(get_settings())


def test_production_with_actions_requires_explicit_action_storage(prod_env, tmp_path):
    prod_env(ACTIONS_ENABLED="true", APPROVALS_DB=None, NOTES_DIR=None)
    with pytest.raises(ConfigError) as exc:
        validate_settings(get_settings())
    assert "APPROVALS_DB" in str(exc.value)
    prod_env(ACTIONS_ENABLED="true", APPROVALS_DB=str(tmp_path / "a.db"), NOTES_DIR=str(tmp_path / "n"))
    validate_settings(get_settings())


def test_development_stays_usable_with_defaults(monkeypatch):
    for name in ("APP_ENV", "GROQ_API_KEY", "AUTH_API_KEYS", "LOG_HASH_SALT"):
        monkeypatch.delenv(name, raising=False)
    settings = validate_settings(get_settings())
    assert settings.app_env == "development"
    assert settings.rate_limit_enabled and settings.budgets_enabled  # still on by default


def test_the_application_refuses_to_start_in_production_without_secrets(prod_env):
    prod_env(GROQ_API_KEY=None)
    with pytest.raises(ConfigError):
        with TestClient(main.app):
            pass


# --- Secret redaction -----------------------------------------------------------------


def test_settings_repr_never_shows_secrets(prod_env):
    text = repr(get_settings()) + str(get_settings())
    for secret in (GOOD_KEY, PROD["AUTH_API_KEYS"].split(":")[1], PROD["LOG_HASH_SALT"]):
        assert secret not in text


def test_configuration_errors_never_echo_values(prod_env):
    prod_env(GROQ_API_KEY="your-secret-VALUE-12345", LLM_TIMEOUT_SECONDS=None)
    with pytest.raises(ConfigError) as exc:
        validate_settings(get_settings())
    assert "VALUE-12345" not in str(exc.value)
    prod_env(LLM_TIMEOUT_SECONDS="sekrit-value")
    with pytest.raises(ConfigError) as exc:
        get_settings()
    assert "sekrit" not in str(exc.value) and "LLM_TIMEOUT_SECONDS" in str(exc.value)
    prod_env(LLM_TIMEOUT_SECONDS=None, AUTH_API_KEYS="carol:short-secret")
    with pytest.raises(ConfigError) as exc:
        validate_settings(get_settings())
    assert "short-secret" not in str(exc.value)


def test_startup_failure_output_contains_no_secret(prod_env, caplog):
    prod_env(AUTH_API_KEYS="carol:tiny-secret-key", GROQ_API_KEY=GOOD_KEY, LOG_HASH_SALT=PROD["LOG_HASH_SALT"])
    with caplog.at_level("DEBUG"):
        with pytest.raises(ConfigError) as exc:
            with TestClient(main.app):
                pass
    combined = caplog.text + str(exc.value)
    assert "tiny-secret-key" not in combined and GOOD_KEY not in combined


def test_error_responses_do_not_leak_environment_details(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    main.app.state.limits.budget._path = "/nonexistent-dir/secret-path.db"
    response = client.post("/chat", json={"question": "What is a firewall?"})
    assert response.status_code == 503
    for forbidden in (GOOD_KEY, "secret-path", "nonexistent", "sqlite", "Traceback"):
        assert forbidden not in response.text


# --- Shutdown -----------------------------------------------------------------------


def test_shutdown_closes_the_llm_client_and_marks_the_app_not_ready(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", GOOD_KEY)
    monkeypatch.setenv("USAGE_DB", str(tmp_path / "usage.db"))
    llm_service._get_client.cache_clear()
    closed = []
    with TestClient(main.app) as client:
        llm_client = llm_service._get_client()  # created lazily, like the first real request
        monkeypatch.setattr(llm_client, "close", lambda: closed.append(True))
        assert client.get("/ready").status_code == 200
    assert closed == [True]
    assert llm_service._get_client.cache_info().currsize == 0
    assert main.app.state.shutting_down is True
    main.app.state.ready_cache = None
    assert health.failing_components(main.app) == ["shutting_down"]


def test_shutdown_without_an_llm_client_is_harmless(monkeypatch, tmp_path):
    monkeypatch.setenv("USAGE_DB", str(tmp_path / "usage.db"))
    llm_service._get_client.cache_clear()
    with TestClient(main.app):
        pass
    llm_service.close_client()  # idempotent


def test_budget_accounting_is_intact_after_a_restart(monkeypatch, tmp_path, llm_spy):
    monkeypatch.setenv("USAGE_DB", str(tmp_path / "usage.db"))
    monkeypatch.setenv("AUTH_API_KEYS", "alice:key-alice-123456")
    with TestClient(main.app) as first:
        first.post("/chat", json={"question": "What is a firewall?"}, headers={"X-API-Key": "key-alice-123456"})
    with TestClient(main.app) as second:
        usage = second.get("/usage", headers={"X-API-Key": "key-alice-123456"}).json()
    assert usage["requests"] == 1


# --- Container files (static; the real build/run test is in test_docker.py) -----------------


def dockerfile() -> str:
    return (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_the_image_runs_as_a_non_root_user():
    users = re.findall(r"^USER\s+(\S+)", dockerfile(), re.M)
    assert users and users[-1] not in ("root", "0")
    assert "useradd" in dockerfile() and "nologin" in dockerfile()


def test_the_dockerfile_embeds_no_secrets_and_copies_no_env_files():
    text = dockerfile()
    assert not re.search(r"^\s*(COPY|ADD)\b.*\.env", text, re.M)
    for name in ("GROQ_API_KEY", "AUTH_API_KEYS", "LOG_HASH_SALT"):
        assert not re.search(rf"^\s*(ENV|ARG)\s+{name}\b", text, re.M), name
        assert not re.search(rf"\b{name}=", text), name
    assert not re.search(r"gsk_[A-Za-z0-9]{10,}", text)


def test_the_dockerfile_starts_one_production_worker_without_reload():
    text = dockerfile()
    cmd = text[text.rindex("CMD"):]
    assert "uvicorn" in cmd and "--reload" not in cmd and "--workers" in cmd and '"1"' in cmd
    assert "--no-access-log" in cmd and "--timeout-graceful-shutdown" in cmd
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    assert "APP_ENV=production" in code and "--reload" not in code


def test_only_the_application_port_is_exposed():
    assert re.findall(r"^EXPOSE\s+(.+)$", dockerfile(), re.M) == ["8000"]



def test_the_image_pins_the_spacy_model_and_leaves_test_tools_out():
    text = dockerfile()
    assert re.search(
        r"explosion/spacy-models/releases/download/"
        r"en_core_web_lg-(\d+\.\d+\.\d+)/"
        r"en_core_web_lg-\1-py3-none-any\.whl",
        text,
    )
    assert "pytest" in text and "sed '/^pytest==/d'" in text



def test_the_image_does_not_ship_the_development_permissions_sample():
    text = dockerfile()
    assert "COPY policy" not in text and "echo '{\"users\": {}}'" in text


def test_dockerignore_keeps_secrets_history_and_caches_out_of_the_build_context():
    lines = {l.strip() for l in (ROOT / ".dockerignore").read_text().splitlines()}
    for entry in (".git", ".env", ".env.*", ".venv", "__pycache__", "reports", "data", "tests", "evals"):
        assert entry in lines, entry


def test_compose_file_is_hardened_and_binds_to_loopback():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "privileged" not in text.replace("no-new-privileges", "")
    for needle in ("read_only: true", "cap_drop", "- ALL", "no-new-privileges:true", '"127.0.0.1:8000:8000"',
                   "APP_ENV: production"):
        assert needle in text, needle
    assert "GROQ_API_KEY" not in text and "AUTH_API_KEYS" not in text


def test_env_example_contains_no_real_secrets():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "your-groq-api-key-here" in text and not re.search(r"gsk_[A-Za-z0-9]{10,}", text)
    values = dict(
        l.split("=", 1) for l in text.splitlines() if l and not l.startswith("#") and "=" in l
    )
    assert values["AUTH_API_KEYS"].strip() == "" and values["LOG_HASH_SALT"].strip() == ""
    assert values["APP_ENV"].strip() == "development"
