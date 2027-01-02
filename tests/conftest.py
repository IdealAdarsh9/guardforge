import pytest
from fastapi.testclient import TestClient

from app import main
from app.rag.access import AccessPolicy, DocumentAccess
from app.rag.ingestion import Chunk
from app.rag.pipeline import RagPipeline

LEGACY_CHUNK = Chunk(
    doc_id="legacydoc000",
    doc_name="legacy.md",
    chunk_id="legacydoc000:0",
    index=0,
    text="Reference text used by the Step 1 and Step 2 tests.",
)


class FixedRetriever:
    """Retriever that returns one public chunk for every query.

    The Step 1/2 tests are about the LLM call, validation, redaction and the
    input guardrail, not about retrieval. This keeps them focused on that.
    The RAG behavior itself is tested in test_rag.py with the real retriever.
    """

    def search(self, query, principal, *, top_k, max_chars, document_ids=None):
        return [LEGACY_CHUNK]


@pytest.fixture
def client():
    # Using TestClient as a context manager runs the startup hook (loads Presidio).
    with TestClient(main.app) as test_client:
        policy = AccessPolicy({LEGACY_CHUNK.doc_id: DocumentAccess(public=True)})
        main.app.state.rag = RagPipeline(retriever=FixedRetriever(), policy=policy)
        yield test_client


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the real LLM call so tests never touch the network or cost money.

    Usage: fake_llm("text the model returns") or fake_llm(LLMError("boom")).
    """

    def install(result):
        def _fake_generate_answer(question: str, context=()):
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(main, "generate_answer", _fake_generate_answer)

    return install


@pytest.fixture
def llm_spy(monkeypatch):
    """Mock LLM that records every call, to prove blocked requests never reach it."""
    calls: list[str] = []

    def _spy_generate_answer(question: str, context=()):
        calls.append(question)
        return "A safe mocked answer."

    monkeypatch.setattr(main, "generate_answer", _spy_generate_answer)
    return calls


@pytest.fixture(autouse=True)
def _isolated_usage_db(tmp_path, monkeypatch):
    # Step 7: the daily budgets live in SQLite. Every test gets its own file so
    # usage never leaks between tests or into data/usage.db.
    monkeypatch.setenv("USAGE_DB", str(tmp_path / "usage.db"))


# --- Shared-state (Redis) fixtures -----------------------------------------------------------


@pytest.fixture(scope="session")
def _redis_server():
    from tests.redis_support import LocalRedis

    server = LocalRedis()
    yield server
    server.close()


@pytest.fixture
def redis_server(_redis_server):
    """A running private Redis, with a fresh empty database for every test."""
    if _redis_server.proc is None:
        _redis_server.start()
    _redis_server.cli("flushall")
    return _redis_server
