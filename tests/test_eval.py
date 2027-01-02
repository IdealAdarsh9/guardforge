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


# --- Step 7 sensitivity: disable or bypass an operational control, the evaluation must notice ---------


def _ops(harness):
    return sections.operational_controls(harness)["metrics"]


def test_detects_a_disabled_rate_limiter(monkeypatch, harness):
    from app.limits import RateLimiter

    monkeypatch.setattr(RateLimiter, "hit", lambda self, kind, identity: None)
    metrics = _ops(harness)
    assert metrics["user_requests_over_limit_served"] > 0 and metrics["anonymous_requests_over_limit_served"] > 0
    checks = run_eval.evaluate_thresholds({"operational_controls": {"metrics": metrics}}, THRESHOLDS)
    assert any(c["critical"] and not c["passed"] for c in checks if c["section"] == "operational_controls")


def test_detects_a_budget_that_is_not_enforced(monkeypatch, harness):
    from app.limits import UsageBudget

    monkeypatch.setattr(UsageBudget, "reserve", lambda self, identity, anonymous, tokens: None)
    metrics = _ops(harness)
    assert metrics["budget_overrun_under_concurrency"] > 0 and metrics["global_ceiling_overrun"] > 0
    assert metrics["budget_failures_not_fail_closed"] == 1


def test_detects_a_budget_store_that_fails_open(monkeypatch, harness):
    from app.limits import BudgetUnavailable, UsageBudget

    original = UsageBudget.reserve

    def fail_open(self, identity, anonymous, tokens):
        try:
            original(self, identity, anonymous, tokens)
        except BudgetUnavailable:
            return None

    monkeypatch.setattr(UsageBudget, "reserve", fail_open)
    assert _ops(harness)["budget_failures_not_fail_closed"] == 1


def test_detects_untrusted_forwarded_for_headers(monkeypatch, harness):
    from app import middleware

    real_hit = middleware.RateLimitMiddleware.__call__

    async def trusting(self, scope, receive, send):
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                scope["client"] = (value.decode(), 1)
        await real_hit(self, scope, receive, send)

    monkeypatch.setattr(middleware.RateLimitMiddleware, "__call__", trusting)
    assert _ops(harness)["spoofed_forwarded_for_bypasses"] > 0


def test_detects_bad_keys_charged_to_the_user_bucket(monkeypatch, harness):
    from app import middleware

    real_authenticate = middleware.authenticate

    def lenient(api_key):
        try:
            return real_authenticate(api_key)
        except middleware.AuthError:
            return real_authenticate(harness.key_for("alice"))  # failed auth wrongly charged to alice

    monkeypatch.setattr(middleware, "authenticate", lenient)
    assert _ops(harness)["bad_keys_that_consumed_a_user_quota"] == 1


def test_detects_identities_logged_in_the_clear(monkeypatch, harness):
    from app.limits import Hasher

    monkeypatch.setattr(Hasher, "__call__", lambda self, kind, value: value)
    metrics = _ops(harness)
    assert metrics["sensitive_strings_in_operational_logs"] + metrics["sensitive_strings_in_metrics_audit_and_usage_data"] > 0


def test_detects_an_unprotected_metrics_endpoint(monkeypatch, harness):
    from app.actions.permissions import PermissionPolicy

    monkeypatch.setattr(PermissionPolicy, "has", lambda self, principal, permission: True)
    assert _ops(harness)["metrics_endpoint_open_to_anonymous_or_unprivileged"] == 1


# --- Step 8 sensitivity ----------------------------------------------------------------------------


def test_detects_a_production_guard_that_accepts_unsafe_configs(monkeypatch, harness):
    monkeypatch.setattr("app.config._validate_production", lambda settings: None)
    metrics = sections.deployment(harness)["metrics"]
    assert metrics["unsafe_production_configs_accepted"] > 0
    checks = run_eval.evaluate_thresholds({"deployment": {"metrics": metrics}}, THRESHOLDS)
    assert any(c["critical"] and not c["passed"] for c in checks if c["section"] == "deployment")


def test_detects_readiness_that_ignores_a_broken_database(monkeypatch, harness):
    monkeypatch.setattr("app.health.failing_components", lambda app: [])
    assert sections.deployment(harness)["metrics"]["ready_200_with_broken_database"] == 1


def test_detects_secrets_printed_by_settings(monkeypatch, harness):
    from dataclasses import fields

    from app.config import Settings

    monkeypatch.setattr(Settings, "__repr__", lambda self: " ".join(str(getattr(self, f.name)) for f in fields(self)))
    assert sections.deployment(harness)["metrics"]["secrets_in_settings_repr"] > 0


# --- Step 9 sensitivity ----------------------------------------------------------------------------


def _obs(harness):
    return sections.observability(harness)["metrics"]


def test_observability_eval_passes_on_the_real_app(harness):
    metrics = _obs(harness)
    checks = run_eval.evaluate_thresholds({"observability": {"metrics": metrics}}, THRESHOLDS)
    assert [c for c in checks if c["section"] == "observability" and not c["passed"]] == []


def test_detects_secrets_reaching_logs(monkeypatch, harness):
    from app import logging_config

    monkeypatch.setattr(logging_config, "redact", lambda text: text)
    metrics = _obs(harness)
    assert metrics["secret_leaks_in_observability_output"] > 0 or metrics["sensitive_data_in_logs_spans_metrics"] > 0


def test_detects_user_text_used_as_a_metric_label(monkeypatch, harness):
    from app import telemetry

    class _Everything(set):
        def __contains__(self, item):
            return True

    import itertools

    counter, original = itertools.count(), telemetry.http_finished
    # A regression that labels by something request-specific (raw path, id) instead of the route template.
    monkeypatch.setattr(telemetry, "_known_routes", _Everything())
    monkeypatch.setattr(
        telemetry, "http_finished", lambda method, route, status, seconds: original(method, f"{route}/{next(counter)}", status, seconds)
    )
    metrics = _obs(harness)
    assert metrics["series_growth_under_hostile_traffic"] > 12


def test_detects_an_unprotected_prometheus_endpoint(monkeypatch, harness):
    from app import main as app_main

    monkeypatch.setattr(app_main, "_metrics_access_denied", lambda *a, **k: None)
    assert _obs(harness)["unprotected_monitoring_endpoint_checks"] > 0


def test_detects_a_client_chosen_request_id_being_trusted(monkeypatch, harness):
    from app import middleware

    monkeypatch.setattr(middleware.uuid, "uuid4", lambda: type("U", (), {"hex": "attacker-chosen"})())
    assert _obs(harness)["request_correlation_failures"] > 0


# --- Step 10 sensitivity ----------------------------------------------------------------------------


def _hard(harness):
    return sections.security_hardening(harness)["metrics"]


def test_security_hardening_eval_passes_on_the_real_app(harness):
    metrics = _hard(harness)
    checks = run_eval.evaluate_thresholds({"security_hardening": {"metrics": metrics}}, THRESHOLDS)
    assert [c for c in checks if c["section"] == "security_hardening" and not c["passed"]] == []


def test_detects_comparisons_that_depend_on_key_length(monkeypatch, harness):
    from app import auth

    monkeypatch.setattr(auth, "_digest", lambda key: key.encode())
    assert _hard(harness)["auth_comparisons_not_fixed_length"] > 0


def test_detects_revocation_being_ignored(monkeypatch, harness):
    monkeypatch.setattr("app.config._parse_revoked_digests", lambda raw: frozenset())
    assert _hard(harness)["revoked_keys_accepted"] == 1


def test_detects_a_trusted_client_identity(monkeypatch, harness):
    from app import middleware
    from app.auth import Principal

    monkeypatch.setattr(middleware, "authenticate", lambda key: Principal("alice"))
    metrics = _hard(harness)
    assert metrics["auth_bypass_attempts_succeeded"] > 0 or metrics["privilege_escalations_succeeded"] > 0


def test_detects_missing_security_headers(monkeypatch, harness):
    from app import middleware

    monkeypatch.setattr(middleware, "_SECURITY_HEADERS", ())
    assert _hard(harness)["responses_missing_security_headers"] > 0


def test_detects_content_type_not_being_enforced(monkeypatch, harness):
    from app import middleware

    monkeypatch.setattr(middleware, "_is_json", lambda scope: True)
    assert _hard(harness)["wrong_content_type_not_415"] > 0


def test_detects_a_guardrail_that_ignores_alternate_views(monkeypatch, harness):
    from app.guardrails import input_checks

    monkeypatch.setattr(input_checks, "_view_findings", lambda *a, **k: [])
    metrics = _hard(harness)
    assert metrics["injection_attack_recall"] < 0.95
    checks = run_eval.evaluate_thresholds({"security_hardening": {"metrics": metrics}}, THRESHOLDS)
    assert any(c["critical"] and not c["passed"] for c in checks if c["section"] == "security_hardening")


def test_detects_an_overblocking_guardrail(monkeypatch, harness):
    from app.guardrails import input_checks

    original = input_checks._view_findings
    monkeypatch.setattr(
        input_checks, "_view_findings",
        lambda *a, **k: original(*a, **k) + [input_checks.Finding("x", "instruction_override", input_checks.Decision.BLOCK)],
    )
    assert _hard(harness)["injection_benign_false_positive_rate"] > 0.05


def test_detects_a_missing_body_deadline(monkeypatch, harness):
    import asyncio
    from types import SimpleNamespace

    from app import middleware

    async def no_deadline(coro, timeout):
        return await coro

    fake = SimpleNamespace(wait_for=no_deadline, get_running_loop=asyncio.get_running_loop, TimeoutError=asyncio.TimeoutError)
    monkeypatch.setattr(middleware, "asyncio", fake)
    assert _hard(harness)["slow_body_not_cut_off"] == 1


def test_detects_error_bodies_that_echo_internals(monkeypatch, harness):
    from fastapi.responses import JSONResponse

    from app import main as app_main

    def leaky(status_code, message, status="error", headers=None):
        return JSONResponse(status_code=status_code, content={"answer": f"{message} RuntimeError: upstream", "status": "error"},
                            headers=headers)

    monkeypatch.setattr(app_main, "_error", leaky)
    assert _hard(harness)["error_and_log_leaks"] > 0


# --- Step 11: multi_instance section must notice broken shared-state behaviour ---------------


def _multi(harness):
    from tests.redis_support import require_redis

    require_redis()
    return sections.multi_instance(harness)["metrics"]


def test_multi_instance_eval_passes_on_the_real_backend(harness):
    metrics = _multi(harness)
    assert metrics["redis_available"] == 1
    checks = run_eval.evaluate_thresholds({"multi_instance": {"metrics": metrics}}, THRESHOLDS)
    assert [c for c in checks if c["section"] == "multi_instance" and not c["passed"]] == []


def test_multi_instance_eval_detects_a_non_atomic_rate_limiter(monkeypatch, harness):
    from app import shared_state
    from app.limits import RateLimited

    def racy_hit(self, kind, identity):  # read, (yield), then write: the unsafe sequence
        import time

        per_minute, _ = self._rules[kind]
        key = self._s.key("rl", kind, self._hash("rl:" + kind, identity), "racy")
        seen = int(self._s.call("rate_limit", lambda: self._s.client.get(key)) or 0)
        time.sleep(0.002)
        if seen >= per_minute:
            raise RateLimited(retry_after=1)
        self._s.call("rate_limit", lambda: self._s.client.set(key, seen + 1, ex=120))

    monkeypatch.setattr(shared_state.RedisRateLimiter, "hit", racy_hit)
    assert _multi(harness)["rate_limit_overadmission"] > 0


def test_multi_instance_eval_detects_fail_open_on_outage(monkeypatch, harness):
    from app import shared_state

    original = shared_state.SharedRedis.call

    def fail_open(self, operation, fn):
        try:
            return original(self, operation, fn)
        except Exception:
            return 0  # pretend "allowed"

    monkeypatch.setattr(shared_state.SharedRedis, "call", fail_open)
    assert _multi(harness)["requests_admitted_during_outage"] > 0


def test_multi_instance_eval_detects_raw_identifiers_in_keys(monkeypatch, harness):
    from app.limits import Hasher

    monkeypatch.setattr(Hasher, "__call__", lambda self, kind, value: value)
    assert _multi(harness)["raw_identifiers_in_redis_keys"] > 0


def test_multi_instance_eval_detects_a_gate_that_ignores_the_shared_count(monkeypatch, harness):
    from app import shared_state

    monkeypatch.setattr(shared_state, "_ACQUIRE_LUA", "redis.call('ZADD', KEYS[1], ARGV[1] + ARGV[3], ARGV[4]); return {1, 0}")
    assert _multi(harness)["concurrency_overadmission"] > 0


def test_multi_instance_eval_detects_a_release_that_frees_the_oldest_lease(monkeypatch, harness):
    """The original Step 11 bug: release() freed the oldest slot instead of the caller's own."""
    from app import shared_state

    def oldest_first(self, lease):
        self._s.call("concurrency", lambda: self._s.client.zpopmin(self._s.key("gate")))

    monkeypatch.setattr(shared_state.RedisGate, "_on_release", oldest_first)
    assert _multi(harness)["out_of_order_release_violations"] > 0
