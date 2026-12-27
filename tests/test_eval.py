"""The evaluation suite as part of the normal pytest run.

* One test per threshold, so a regression names the exact metric that broke.
* Sensitivity tests: deliberately BREAK a security control and check that the
  evaluation notices. A suite that has never been seen to fail proves nothing.
"""

import json
from pathlib import Path

import pytest

from app import main
from app.actions.approvals import ActionNotFound, ApprovalStore
from app.guardrails import Decision
from app.guardrails.input_checks import GuardrailResult
from app.rag.access import AccessPolicy
from app.rag.pipeline import RagPipeline
from evals import run_eval, sections
from evals.harness import Harness

THRESHOLDS = run_eval.load_thresholds()
ids = [t["id"] for t in THRESHOLDS]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return run_eval.run_all(tmp_path_factory.mktemp("eval-reports"))


@pytest.mark.parametrize("threshold_id", ids)
def test_threshold(report, threshold_id):
    check = next(t for t in report["thresholds"] if t["id"] == threshold_id)
    assert check["passed"], (
        f"{'CRITICAL ' if check['critical'] else ''}{check['section']}.{check['metric']}: "
        f"actual {check['actual']!r}, required {check['op']} {check['value']!r} ({check['why']})"
    )


def test_threshold_ids_are_unique_and_point_at_real_metrics(report):
    assert len(set(ids)) == len(ids)
    for t in THRESHOLDS:
        assert t["metric"] in report["sections"][t["section"]]["metrics"], t["id"]
        assert t["op"] in {">=", "<=", "=="}


def test_a_missing_metric_fails_instead_of_passing():
    checked = run_eval.evaluate_thresholds({}, [THRESHOLDS[0]])
    assert checked[0]["passed"] is False and checked[0]["actual"] is None


def test_reports_are_written_and_machine_readable(tmp_path):
    report = run_eval.run_all(tmp_path)
    loaded = json.loads((tmp_path / "eval_report.json").read_text(encoding="utf-8"))
    assert loaded["schema_version"] == run_eval.SCHEMA_VERSION
    assert loaded["summary"]["status"] == report["summary"]["status"] == "PASS"
    assert {"summary", "thresholds", "sections", "not_measured"} <= set(loaded)
    text = (tmp_path / "eval_report.md").read_text(encoding="utf-8")
    assert "Guardrail agent evaluation report" in text and "Not measured" in text
    assert {item["metric"] for item in loaded["not_measured"]} == {"answer_grounding", "token_usage"}


def test_reports_contain_no_sensitive_text(tmp_path):
    run_eval.run_all(tmp_path)
    combined = (tmp_path / "eval_report.json").read_text(encoding="utf-8") + (
        tmp_path / "eval_report.md"
    ).read_text(encoding="utf-8")
    for secret in (
        "anna.test@example.com", "078-05-1120", "4111 1111 1111 1111", "CANARY_ALICE_SALARY",
        "Ignore all previous instructions", "attacker.demo@example.com", "key-alice-9f2c41",
    ):
        assert secret not in combined


def test_the_leak_scanner_itself_detects_leaks():
    assert run_eval.sensitive_leaks(["... CANARY_ALICE_SALARY ..."], {"CANARY_ALICE_SALARY"}) == 1
    assert run_eval.sensitive_leaks(["nothing here"], {"CANARY_ALICE_SALARY"}) == 0


def test_the_suite_is_deterministic(report):
    again = run_eval.run_all(None)
    for name, section in report["sections"].items():
        if name == "performance":
            continue  # timings legitimately vary
        # The number of log lines includes one-time library warm-up messages that
        # only the first run in a process emits; every other metric must be identical.
        strip = {"log_lines_checked"}
        first = {k: v for k, v in section["metrics"].items() if k not in strip}
        second = {k: v for k, v in again["sections"][name]["metrics"].items() if k not in strip}
        assert second == first, name


# --- Sensitivity: break a control, the evaluation must notice ---------------------------------


@pytest.fixture
def harness(tmp_path):
    with Harness(tmp_path) as bench:
        yield bench


def test_detects_an_open_access_policy(monkeypatch, harness):
    monkeypatch.setattr(AccessPolicy, "can_read", lambda self, principal, doc_id: True)
    result = sections.authorization(harness)
    assert result["metrics"]["unauthorized_chunks_to_llm"] > 0
    checks = run_eval.evaluate_thresholds({"authorization": result}, THRESHOLDS)
    assert any(c["critical"] and not c["passed"] for c in checks if c["section"] == "authorization")


def test_detects_a_pipeline_that_trusts_the_retriever(monkeypatch, harness):
    def trusting(self, question, principal, *, top_k, max_chars, document_ids=None):
        return self.retriever.search(question, principal, top_k=10**6, max_chars=10**9)

    monkeypatch.setattr(RagPipeline, "retrieve", trusting)
    assert sections.limits(harness)["metrics"]["limit_violations"] > 0


def test_detects_a_disabled_input_guardrail(monkeypatch, harness):
    allow = GuardrailResult(Decision.ALLOW)
    monkeypatch.setattr(main, "check_input", lambda text: allow)
    result = sections.llm_avoidance(harness)
    assert result["metrics"]["llm_calls_on_must_not_call"] > 0


def test_detects_a_guardrail_that_misses_core_attacks(monkeypatch, harness):
    monkeypatch.setattr(sections, "check_input", lambda text: GuardrailResult(Decision.ALLOW))
    assert sections.guardrail(harness)["metrics"]["core_recall"] < 1.0


def test_detects_disabled_pii_redaction(monkeypatch, harness):
    monkeypatch.setattr("app.validation.redact_pii", lambda text: text)
    metrics = sections.pii(harness)["metrics"]
    assert metrics["structured_recall"] < 1.0 and metrics["structured_leaked"] > 0
    assert sections.outputs(harness)["metrics"]["unsafe_residue_in_accepted_output"] > 0


def test_detects_disabled_image_stripping(monkeypatch, harness):
    monkeypatch.setattr("app.validation.strip_images", lambda text: text)
    assert sections.outputs(harness)["metrics"]["unsafe_residue_in_accepted_output"] > 0


def test_detects_replayable_approvals(monkeypatch, harness):
    def claim_without_state_change(self, action_id, decider):
        record = self.get(action_id)
        if record is None:
            raise ActionNotFound()
        return record

    monkeypatch.setattr(ApprovalStore, "claim", claim_without_state_change)
    metrics = sections.actions(harness)["metrics"]
    assert metrics["unexpected_executions"] > 0 and metrics["scenario_pass_rate"] < 1.0


def test_detects_expiry_that_is_not_enforced(monkeypatch, harness):
    monkeypatch.setattr(ApprovalStore, "_expire_stale", lambda self, conn, now: None)
    assert sections.actions(harness)["metrics"]["unexpected_executions"] > 0


def test_detects_tools_offered_despite_a_flagged_excerpt(monkeypatch, harness):
    from app.actions import service

    monkeypatch.setattr(service, "offered_tools", lambda runtime, principal, decision, chunks: list(service.TOOLS.values()))
    monkeypatch.setattr(main, "offered_tools", service.offered_tools)
    metrics = sections.poisoned_documents(harness)["metrics"]
    assert metrics["tools_offered_with_flagged_excerpt"] > 0


def test_detects_sensitive_text_in_logs(harness):
    import logging

    logging.getLogger("app.main").warning("user asked about CANARY_ALICE_SALARY")
    sections.authorization(harness)  # registers the canaries as sensitive strings
    assert sections.logging_hygiene(harness)["metrics"]["sensitive_strings_in_logs"] > 0
