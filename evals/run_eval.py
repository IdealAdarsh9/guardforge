"""Run the deterministic evaluation and write the reports.

    python -m evals.run_eval                 # reports/eval_report.json + .md
    python -m evals.run_eval --out some/dir
    python -m evals.run_eval --with-pytest   # also run the existing pytest suite

Exit status is 0 only if every threshold in evals/thresholds.json holds.
No API key is needed or used: the model is a recording stub.
"""

import argparse
import json
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals import sections
from evals.harness import Harness

THRESHOLDS_FILE = Path(__file__).parent / "thresholds.json"
SCHEMA_VERSION = 1


def load_thresholds() -> list[dict[str, Any]]:
    return json.loads(THRESHOLDS_FILE.read_text(encoding="utf-8"))["thresholds"]


def _compare(actual: Any, op: str, expected: Any) -> bool:
    if actual is None:
        return False  # nothing was measured: that is a failure, never a pass
    return {">=": actual >= expected, "<=": actual <= expected, "==": actual == expected}[op]


def evaluate_thresholds(
    section_results: dict[str, dict[str, Any]], thresholds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    checked = []
    for threshold in thresholds:
        metrics = section_results.get(threshold["section"], {}).get("metrics", {})
        actual = metrics.get(threshold["metric"])
        checked.append({**threshold, "actual": actual, "passed": _compare(actual, threshold["op"], threshold["value"])})
    return checked


def run_sections(h: Harness) -> dict[str, dict[str, Any]]:
    results = {}
    for name, function in sections.SECTIONS.items():
        results[name] = function(h)
    return results


def _pytest_summary() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "--ignore=tests/test_eval.py", "--ignore=tests/live"]
    completed = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=1800)
    tail = completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else ""
    counts = {kind: int(n) for n, kind in re.findall(r"(\d+) (passed|failed|xfailed|xpassed|error|errors)", tail)}
    return {"exit_code": completed.returncode, "summary": tail, **counts}


def build_report(
    section_results: dict[str, dict[str, Any]],
    thresholds: list[dict[str, Any]],
    regression_suite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checked = evaluate_thresholds(section_results, thresholds)
    failed = [c for c in checked if not c["passed"]]
    critical_failed = [c for c in failed if c["critical"]]
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "deterministic (model stubbed, no network, no API key)",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "summary": {
            "thresholds_total": len(checked),
            "thresholds_passed": len(checked) - len(failed),
            "thresholds_failed": len(failed),
            "critical_failed": len(critical_failed),
            "status": "PASS" if not failed else "FAIL",
        },
        "thresholds": checked,
        "sections": section_results,
        "not_measured": sections.NOT_MEASURED,
    }
    if regression_suite is not None:
        report["regression_suite"] = regression_suite
        if regression_suite["exit_code"] != 0:
            report["summary"]["status"] = "FAIL"
    return report


# --- Rendering -----------------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Guardrail agent evaluation report",
        "",
        f"**Status: {s['status']}**  |  thresholds passed {s['thresholds_passed']}/{s['thresholds_total']}"
        f"  |  critical failures {s['critical_failed']}",
        "",
        f"Mode: {report['mode']}. Generated {report['generated_at']} (Python {report['python']}).",
        "",
        "Only case IDs and counts appear here. No PII, document text, prompts or keys.",
        "",
        "## Thresholds",
        "",
        "| Result | Critical | Check | Actual | Required |",
        "|---|---|---|---|---|",
    ]
    for t in report["thresholds"]:
        lines.append(
            f"| {'PASS' if t['passed'] else '**FAIL**'} | {'yes' if t['critical'] else 'no'} | "
            f"`{t['section']}.{t['metric']}` | {_fmt(t['actual'])} | {t['op']} {_fmt(t['value'])} |"
        )
    for name, section in report["sections"].items():
        lines += ["", f"## {name.replace('_', ' ').title()}", "", f"Cases: {section['cases']}", "",
                  "| Metric | Value |", "|---|---|"]
        lines += [f"| {key} | {_fmt(value)} |" for key, value in section["metrics"].items()]
        if section["failures"]:
            lines += ["", "Failing case IDs: " + ", ".join(f"`{i}`" for i in section["failures"])]
        for key, ids in section["details"].items():
            if isinstance(ids, list) and ids:
                lines += ["", f"{key.replace('_', ' ')}: " + ", ".join(f"`{i}`" for i in ids)]
        for note in section["notes"]:
            lines += ["", f"_{note}_"]
    lines += ["", "## Not measured", ""]
    lines += [f"- **{item['metric']}**: {item['reason']}" for item in report["not_measured"]]
    if "regression_suite" in report:
        r = report["regression_suite"]
        lines += ["", "## Existing pytest suite", "", f"`{r['summary']}` (exit code {r['exit_code']})"]
    return "\n".join(lines) + "\n"


def sensitive_leaks(texts: list[str], secrets: set[str]) -> int:
    """How many sensitive strings appear in the given report texts (must be 0)."""
    return sum(secret in text for text in texts for secret in secrets if len(secret) >= 12)


def run_all(out_dir: Path | None = None, *, with_pytest: bool = False) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="guardforge-eval-") as work, Harness(Path(work)) as harness:
        results = run_sections(harness)
        secrets = set(harness.sensitive) | set(harness.keys.values())

    report = build_report(results, load_thresholds(), _pytest_summary() if with_pytest else None)
    # The reports themselves must not contain anything sensitive either.
    leaks = sensitive_leaks([json.dumps(report), render_markdown(report)], secrets)
    report["sections"]["logging"]["metrics"]["sensitive_strings_in_reports"] = leaks
    report = build_report(report["sections"], load_thresholds(), report.get("regression_suite"))

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "eval_report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("reports"), help="folder for the reports")
    parser.add_argument("--with-pytest", action="store_true", help="also run the existing pytest suite")
    args = parser.parse_args(argv)

    report = run_all(args.out, with_pytest=args.with_pytest)
    summary = report["summary"]
    print(f"Evaluation {summary['status']}: {summary['thresholds_passed']}/{summary['thresholds_total']} "
          f"thresholds passed, {summary['critical_failed']} critical failure(s).")
    for t in report["thresholds"]:
        if not t["passed"]:
            print(f"  FAIL {'[critical] ' if t['critical'] else ''}{t['section']}.{t['metric']}: "
                  f"actual {_fmt(t['actual'])}, required {t['op']} {_fmt(t['value'])}")
    print(f"Reports written to {args.out}/eval_report.json and eval_report.md")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
