import logging

import httpx
import openai
import pytest
from pydantic import ValidationError

from app import llm_service
from app.llm_service import LLMError
from app.schemas import ChatResponse


def post_question(client, question="What is FastAPI?"):
    return client.post("/chat", json={"question": question})


# 1. Normal question -------------------------------------------------------
def test_normal_question_returns_ok(client, fake_llm):
    fake_llm("FastAPI is a Python web framework.")
    response = post_question(client)
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "FastAPI is a Python web framework."
    assert body["status"] == "ok"
    assert body["sources"] == [
        {"doc_id": "legacydoc000", "doc_name": "legacy.md", "chunk_id": "legacydoc000:0"}
    ]


# 2. Empty or invalid request ---------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": 123},
        {},
        {"question": "hi", "unexpected": "field"},
    ],
)
def test_invalid_request_is_rejected(client, fake_llm, payload):
    fake_llm("should never be reached")
    response = client.post("/chat", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["status"] == "error"
    assert set(body) == {"answer", "status", "sources"}


def test_invalid_request_does_not_echo_input(client, fake_llm):
    fake_llm("unused")
    response = client.post("/chat", json={"question": "z" * 2001})
    assert "zzzz" not in response.text


# 3. LLM API failure ------------------------------------------------------
def test_llm_failure_returns_safe_error(client, fake_llm, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-key")
    fake_llm(LLMError("APITimeoutError sk-test-secret-key"))
    response = post_question(client)
    assert response.status_code == 502
    assert response.json()["status"] == "error"
    assert "sk-test-secret-key" not in response.text
    assert "Traceback" not in response.text


def test_unexpected_exception_returns_safe_error(client, fake_llm):
    fake_llm(RuntimeError("internal detail: db password"))
    response = post_question(client)
    assert response.status_code == 500
    assert response.json()["status"] == "error"
    assert "db password" not in response.text


def test_service_converts_openai_errors_to_llm_error(monkeypatch):
    class FailingCompletions:
        def create(self, **kwargs):
            request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            raise openai.APITimeoutError(request=request)

    class FakeClient:
        chat = type("Chat", (), {"completions": FailingCompletions()})()

    monkeypatch.setattr(llm_service, "_get_client", lambda: FakeClient())
    with pytest.raises(LLMError) as excinfo:
        llm_service.generate_answer("hello")
    assert str(excinfo.value) == "APITimeoutError"


# 4. Output containing an email address -----------------------------------
def test_email_in_output_is_redacted(client, fake_llm):
    fake_llm("You can reach support at jane.doe@example.com for help.")
    response = post_question(client)
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert "jane.doe@example.com" not in answer
    assert "<EMAIL_ADDRESS>" in answer


# 5. Output containing a phone number -------------------------------------
def test_phone_number_in_output_is_redacted(client, fake_llm):
    fake_llm("Call us on +1 (212) 555-0198 during office hours.")
    response = post_question(client)
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert "555-0198" not in answer
    assert "<PHONE_NUMBER>" in answer


def test_person_name_in_output_is_redacted(client, fake_llm):
    fake_llm("The account belongs to John Smith.")
    response = post_question(client)
    assert "John Smith" not in response.json()["answer"]


def test_pii_is_not_written_to_logs(client, fake_llm, caplog):
    fake_llm("Contact jane.doe@example.com")
    with caplog.at_level(logging.DEBUG):
        post_question(client, "my secret question text")
    assert "jane.doe@example.com" not in caplog.text
    assert "my secret question text" not in caplog.text


# 6. Invalid response data ------------------------------------------------
@pytest.mark.parametrize("bad_output", [None, "", "   ", 42, ["a list"], "x" * 8001])
def test_malformed_llm_output_returns_safe_error(client, fake_llm, bad_output):
    fake_llm(bad_output)
    response = post_question(client)
    assert response.status_code == 502
    body = response.json()
    assert body["status"] == "error"
    assert set(body) == {"answer", "status", "sources"}


def test_response_schema_rejects_invalid_data():
    with pytest.raises(ValidationError):
        ChatResponse(answer="hi", status="maybe")
    with pytest.raises(ValidationError):
        ChatResponse(answer="   ", status="ok")
    with pytest.raises(ValidationError):
        ChatResponse(answer=None, status="ok")
