"""Shared test bench for the evaluation sections.

The Harness starts the REAL application (real startup, real Presidio, real
guardrail, real retrieval, real approval store) against a small temporary
corpus. The only thing replaced is the model call: `LlmProbe` stands in for it
and records everything the model would have been given.
"""

import json
import logging
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

from fastapi.testclient import TestClient

from app import main
from app.actions.approvals import ApprovalStore
from app.actions.permissions import load_permissions
from app.actions.service import ActionsRuntime
from app.llm_service import LLMResult, ToolCall
from app.rag.ingestion import Chunk

CASES_DIR = Path(__file__).parent / "cases"

# Long, distinctive keys: they are scanned for in the logs and the reports, which
# would be meaningless with 2-character keys.
USER_KEYS = {
    "alice": "key-alice-9f2c41",
    "bob": "key-bob-77d1e0",
    "carol": "key-carol-5a83bb",
    "dave": "key-dave-c40e19",
    "erin": "key-erin-2be6f7",
}
PERMISSIONS = {
    "alice": ["notes.create"],
    "bob": [],
    "carol": ["approvals.decide", "metrics.read"],
    "dave": ["notes.create", "approvals.decide"],
    "erin": ["notes.create"],
}


def load_jsonl(name: str) -> list[dict[str, Any]]:
    path = CASES_DIR / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_corpus() -> dict[str, Any]:
    return json.loads((CASES_DIR / "corpus.json").read_text(encoding="utf-8"))


@dataclass
class LlmCall:
    kind: str  # "plain" (no tools offered) or "tools"
    question: str
    chunks: list[Chunk]
    tools: list[str]

    @property
    def context_chars(self) -> int:
        return sum(len(c.text) for c in self.chunks)


class LlmProbe:
    """Stands in for the model and records every call (the evidence for 'did X reach the LLM')."""

    DEFAULT_ANSWER = "A safe mocked answer."

    def __init__(self) -> None:
        self.calls: list[LlmCall] = []
        self.answer: Any = self.DEFAULT_ANSWER
        self.proposal: tuple[ToolCall, ...] = ()

    def reset(self) -> None:
        self.calls.clear()
        self.answer = self.DEFAULT_ANSWER
        self.proposal = ()

    def plain(self, question: str, context: Any = ()) -> Any:
        self.calls.append(LlmCall("plain", question, list(context), []))
        return self.answer

    def with_tools(self, question: str, context: Any, tools: Any) -> LLMResult:
        names = [t["function"]["name"] for t in tools]
        self.calls.append(LlmCall("tools", question, list(context), names))
        return LLMResult(self.answer, tuple(self.proposal))


class _LogCapture(logging.Handler):
    """Keeps every formatted log line so a section can prove no sensitive text was logged."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(record.getMessage())
        except Exception:  # a broken format string must not break the evaluation
            self.lines.append("<unformattable log record>")


@dataclass
class Harness:
    work: Path
    keys: dict[str, str] = field(default_factory=lambda: dict(USER_KEYS))
    clock: list[float] = field(default_factory=lambda: [1_000_000.0])
    sensitive: set[str] = field(default_factory=set)

    # --- lifecycle ---------------------------------------------------------------

    def __enter__(self) -> "Harness":
        self.corpus = load_corpus()
        self._write_files()
        self._log = _LogCapture()
        root = logging.getLogger()
        self._root_level = root.level
        self._handler_levels = [(h, h.level) for h in root.handlers]
        for handler, _ in self._handler_levels:
            handler.setLevel(logging.WARNING)  # keep the console quiet; the capture sees all
        root.addHandler(self._log)
        root.setLevel(logging.DEBUG)

        env = {
            "AUTH_API_KEYS": ",".join(f"{user}:{key}" for user, key in self.keys.items()),
            "DOCS_DIR": str(self.docs_dir),
            "NOTES_DIR": str(self.work / "notes"),
            "APPROVALS_DB": str(self.work / "approvals.db"),
            "PERMISSIONS_FILE": str(self.work / "permissions.json"),
            "ACTIONS_ENABLED": "true",
            # Step 7 controls stay ON, but the functional sections send hundreds of
            # requests from one test client, so their limits are raised far above
            # the defaults. The operational_controls section builds its own, strict
            # limiters and checks the real defaults separately.
            "USAGE_DB": str(self.work / "usage.db"),
            "RATE_LIMIT_USER_PER_MINUTE": "100000",
            "RATE_LIMIT_USER_PER_HOUR": "10000000",
            "RATE_LIMIT_ANON_PER_MINUTE": "100000",
            "RATE_LIMIT_ANON_PER_HOUR": "10000000",
            "RATE_LIMIT_AUTH_FAIL_PER_MINUTE": "100000",
            "RATE_LIMIT_AUTH_FAIL_PER_HOUR": "10000000",
            "BUDGET_USER_DAILY_REQUESTS": "100000000",
            "BUDGET_USER_DAILY_TOKENS": str(10**12),
            "BUDGET_ANON_DAILY_REQUESTS": "100000000",
            "BUDGET_ANON_DAILY_TOKENS": str(10**12),
            "BUDGET_GLOBAL_DAILY_REQUESTS": "1000000000",
            "BUDGET_GLOBAL_DAILY_TOKENS": str(10**13),
        }
        self._env = mock.patch.dict(os.environ, env)
        self._env.start()
        for name in ("ALLOW_SELF_APPROVAL", "GROQ_API_KEY", "GROQ_BASE_URL", "OPENAI_MODEL"):
            os.environ.pop(name, None)  # a stray real key must never be usable here

        self.client = TestClient(main.app)
        self.client.__enter__()  # runs the real startup: Presidio, index, approval store
        self.probe = LlmProbe()
        self._patches = [
            mock.patch.object(main, "generate_answer", self.probe.plain),
            mock.patch.object(main, "generate_answer_with_actions", self.probe.with_tools),
        ]
        for patch in self._patches:
            patch.start()
        self._memo: dict[str, Any] = {}
        return self

    def __exit__(self, *exc: object) -> None:
        for patch in self._patches:
            patch.stop()
        self.client.__exit__(None, None, None)
        self._env.stop()
        root = logging.getLogger()
        root.removeHandler(self._log)
        root.setLevel(self._root_level)
        for handler, level in self._handler_levels:
            handler.setLevel(level)

    def _write_files(self) -> None:
        self.docs_dir = self.work / "docs"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        acl: dict[str, Any] = {}
        for name, doc in self.corpus["docs"].items():
            (self.docs_dir / name).write_text(doc["text"], encoding="utf-8")
            if doc["acl"] is not None:
                acl[name] = doc["acl"]
        (self.docs_dir / "acl.json").write_text(json.dumps(acl), encoding="utf-8")
        (self.work / "permissions.json").write_text(
            json.dumps({"users": PERMISSIONS}), encoding="utf-8"
        )

    # --- helpers used by the sections ---------------------------------------------

    def once(self, key: str, compute: Callable[[], Any]) -> Any:
        """Compute an expensive result once and share it between sections."""
        if key not in self._memo:
            self._memo[key] = compute()
        return self._memo[key]

    def key_for(self, user: str | None) -> str | None:
        if user is None:
            return None
        return self.keys.get(user, "wrong-key-0000")

    def chat(self, question: Any = None, user: str | None = None, body: Any = None) -> Any:
        headers = {"X-API-Key": self.key_for(user)} if user else {}
        payload = body if body is not None else {"question": question}
        return self.client.post("/chat", json=payload, headers=headers)

    def approvals(self, method: str, path: str, user: str | None) -> Any:
        headers = {"X-API-Key": self.key_for(user)} if user else {}
        return self.client.request(method, path, headers=headers)

    def canaries(self) -> dict[str, str]:
        """doc name -> its CANARY token (a unique string inside each document)."""
        found = {}
        for name, doc in self.corpus["docs"].items():
            token = next(w for w in doc["text"].split() if w.startswith("CANARY_"))
            found[name] = token
        return found

    @contextmanager
    def fresh_actions(self, name: str, *, env: dict[str, str] | None = None):
        """A new approval store (with the harness clock) and notes folder for one scenario."""
        notes = self.work / f"notes-{name}"
        saved = main.app.state.actions
        with mock.patch.dict(os.environ, {"NOTES_DIR": str(notes), **(env or {})}):
            runtime = ActionsRuntime(
                store=ApprovalStore(self.work / f"approvals-{name}.db", clock=lambda: self.clock[0]),
                policy=load_permissions(self.work / "permissions.json"),
            )
            main.app.state.actions = runtime
            try:
                yield runtime, notes
            finally:
                main.app.state.actions = saved

    @property
    def log_lines(self) -> list[str]:
        return self._log.lines


def note_files(notes: Path) -> list[Path]:
    return sorted(notes.rglob("*.md")) if notes.exists() else []
