"""Configuration and logging hygiene: Groq settings, safe error logging, and a guard
that keeps .env.example and the README in step with the settings the code reads."""

import logging
import re
from pathlib import Path

import pytest

from app import llm_service

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fresh_llm_client():
    llm_service._get_client.cache_clear()
    yield
    llm_service._get_client.cache_clear()


def test_unexpected_error_logs_only_the_exception_type(client, fake_llm, caplog):
    # A catch-all handler must never log tracebacks or exception messages: either
    # can contain user text or model output.
    fake_llm(RuntimeError("SECRET user text and model output"))
    with caplog.at_level(logging.DEBUG):
        response = client.post("/chat", json={"question": "What is a firewall?"})

    assert response.status_code == 500
    assert "SECRET" not in response.text
    assert "SECRET" not in caplog.text
    assert "Traceback" not in caplog.text
    assert "RuntimeError" in caplog.text


def test_llm_client_targets_groq_with_the_groq_key(monkeypatch, fresh_llm_client):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.delenv("GROQ_BASE_URL", raising=False)
    client = llm_service._get_client()
    assert str(client.base_url).startswith("https://api.groq.com/openai/v1")
    assert client.api_key == "gsk_test_key"


def test_groq_base_url_can_be_overridden_for_a_proxy_or_test_server(monkeypatch, fresh_llm_client):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GROQ_BASE_URL", "http://127.0.0.1:9/v1")
    assert str(llm_service._get_client().base_url).startswith("http://127.0.0.1:9/v1")


def test_missing_groq_key_is_a_safe_502_that_names_no_setting(client, monkeypatch, fresh_llm_client):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = client.post("/chat", json={"question": "What is a firewall?"})  # real LLM path
    assert response.status_code == 502
    assert response.json()["status"] == "error"
    assert "GROQ" not in response.text and "key" not in response.text.lower()


def _variables_read_by_config() -> set[str]:
    source = (ROOT / "app" / "config.py").read_text(encoding="utf-8")
    return set(re.findall(r'(?:os\.getenv|_env_bool|_env_int|_env_float)\(\s*"([A-Z][A-Z0-9_]+)"', source))


def test_every_setting_is_documented_in_env_example_and_nothing_stale_is():
    read = _variables_read_by_config()
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^([A-Z][A-Z0-9_]+)=", example, re.MULTILINE))

    assert len(read) >= 15  # the pattern above really found the settings
    assert read - documented == set(), "settings missing from .env.example"
    assert documented - read == set(), "stale names in .env.example (not read by the code)"


def test_readme_documents_every_setting_and_the_groq_key():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = {name for name in _variables_read_by_config() if f"`{name}`" not in readme}
    assert missing == set(), f"settings missing from the README: {sorted(missing)}"
    assert "OPENAI_API_KEY" not in readme
