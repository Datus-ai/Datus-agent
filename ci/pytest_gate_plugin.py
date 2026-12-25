"""Record collected and executed nodeids, including xdist skips and crashes."""

import json
import os
import re
import time
from pathlib import Path

import pytest

_collected: set[str] = set()
_executed: set[str] = set()
_outcomes: dict[str, str] = {}
_excluded: dict[str, str] = {}
_case_details: dict[str, dict] = {}
_session_started = None
_config = None
_last_checkpoint = 0.0


def _report_reason(report):
    crash = getattr(report.longrepr, "reprcrash", None)
    if crash:
        message = crash.message
    elif isinstance(report.longrepr, tuple):
        message = report.longrepr[-1]
    else:
        message = str(report.longrepr)
    lines = str(message).strip().splitlines()
    if not lines:
        return None
    # Summary files and artifacts do not receive the runner's stdout masking.
    reason = lines[0]
    spans = []
    for name, value in os.environ.items():
        if not value or not re.search(r"(?:PASSWORD|PASSWD|SECRET|TOKEN|API_KEY|PRIVATE_KEY|WEBHOOK_URL)(?:_|$)", name):
            continue
        start = reason.find(value)
        while start >= 0:
            spans.append((start, start + len(value)))
            start = reason.find(value, start + 1)
    if spans:
        parts = []
        end = 0
        for start, stop in sorted(spans):
            if start >= end:
                parts.extend((reason[end:start], "[REDACTED]"))
            end = max(end, stop)
        reason = "".join(parts) + reason[end:]
    reason = re.sub(r"(?i)(\bBearer\s+)\S+", r"\1[REDACTED]", reason)
    reason = re.sub(
        r"""(?i)((?:password|passwd|token|api[_-]?key|secret)['"]?\s*[:=]\s*)"""
        r"""(?:"(?:\\.|[^"\\])*(?:"|$)|'(?:\\.|[^'\\])*(?:'|$)|[^\s,;&'"]+)""",
        r"\1[REDACTED]",
        reason,
    )
    reason = re.sub(r"(://[^/\s:@]+:)[^@/\s]+@", r"\1[REDACTED]@", reason)
    return f"{report.when}: {reason[:500]}"


def _write_report(config, *, completed=False, exit_code=pytest.ExitCode.INTERRUPTED, force=False):
    """Keep honest partial evidence even when a watchdog calls os._exit()."""
    global _last_checkpoint
    target = config.getoption("--gate-report")
    if not target or hasattr(config, "workerinput"):
        return
    now = time.monotonic()
    # Full unit suites collect tens of thousands of nodeids. Avoid rewriting
    # that snapshot for every setup/call/teardown report.
    if not force and now - _last_checkpoint < 1.0:
        return
    identity = {"source_id": os.environ["DATUS_GATE_SOURCE_ID"]} if os.environ.get("DATUS_GATE_SOURCE_ID") else {}
    report = {
        "collected": sorted(_collected),
        "executed": sorted(_executed),
        "outcomes": _outcomes,
        "excluded": _excluded,
        "exit_code": int(exit_code),
        "completed": completed,
        **identity,
    }
    if _session_started is not None:
        report["case_details"] = _case_details
        report["duration_seconds"] = round(now - _session_started, 6)
    path = Path(target)
    # Tests can remove their workspace while running. Recreate the original
    # report directory, never a directory relative to the test's current cwd.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(temporary, path)
    _last_checkpoint = now


def pytest_addoption(parser):
    parser.addoption("--gate-report", help="Write machine-readable collection/execution evidence")
    parser.addoption(
        "--pr-gate", action="store_true", help="Keep deterministic integration and all affected unit tests"
    )


def pytest_sessionstart(session):
    global _config, _last_checkpoint, _session_started
    _config = session.config
    target = _config.getoption("--gate-report")
    if target:
        # Resolve once, before fixtures or application tools change cwd. Both
        # incremental checkpoints and the final report must use this identity.
        _config.option.gate_report = str(Path(target).resolve())
    if target and (directory := os.getenv("NIGHTLY_FUNCTION_DIR")) and os.getenv("DATUS_TEST_LAYER") == "nightly":
        from ci.nightly_calls import NightlyCalls

        _config.pluginmanager.register(NightlyCalls(Path(directory), Path.cwd().resolve()), "nightly_calls")
    _collected.clear()
    _executed.clear()
    _outcomes.clear()
    _excluded.clear()
    _case_details.clear()
    _session_started = time.monotonic() if target and os.getenv("DATUS_NIGHTLY_SUITE_NAME") else None
    _last_checkpoint = 0.0


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if not config.getoption("--pr-gate"):
        return
    from ci.harness.pr_test_plan import nightly_pr_contracts
    from ci.harness.test_plan import covers

    contracts = nightly_pr_contracts()
    selected, deselected = [], []
    for item in items:
        marks = {mark.name for mark in item.iter_markers()}
        integration = item.nodeid.startswith("tests/integration/")
        deterministic = bool(marks & {"acceptance", "component", "llm_harness"})
        nightly = "nightly" in marks and not any(covers(ref, item.nodeid) for ref in contracts)
        if "quarantine" in marks or nightly or (integration and not deterministic):
            deselected.append(item)
            _excluded[item.nodeid] = (
                "quarantine" if "quarantine" in marks else "nightly" if nightly else "integration-not-deterministic"
            )
        else:
            selected.append(item)
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


def pytest_deselected(items):
    # pytest's -m filter runs before our final selection hook.
    for item in items:
        if item.config.getoption("--pr-gate") and item.get_closest_marker("quarantine"):
            _excluded[item.nodeid] = "quarantine"


def pytest_collection_finish(session):
    _collected.update(item.nodeid for item in session.items)
    _write_report(session.config, force=True)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    _collected.update(ids)
    _write_report(node.config, force=True)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    _excluded.update(getattr(node, "workeroutput", {}).get("gate_excluded", {}))


@pytest.hookimpl(trylast=True)
def pytest_runtest_logreport(report):
    if report.when == "call":
        _executed.add(report.nodeid)
    # pytest-rerunfailures changes a failed report's outcome to "rerun".
    # Treat it as the original failure, even if a diagnostic retry later passes.
    failed = report.failed or report.outcome == "rerun"
    if _session_started is not None:
        detail = _case_details.setdefault(report.nodeid, {})
        duration = getattr(report, "duration", None)
        if duration is not None:
            # Include setup, call, teardown and diagnostic retries.
            detail["duration_seconds"] = detail.get("duration_seconds", 0.0) + duration
        if (failed or report.skipped) and report.longrepr:
            reason = _report_reason(report)
            if reason:
                detail.setdefault("failure_reason" if failed else "skip_reason", reason)
    if failed:
        _outcomes[report.nodeid] = "failed"
    elif report.when == "call" or report.skipped:
        previous = _outcomes.get(report.nodeid)
        if previous not in {"failed", "skipped"}:
            _outcomes[report.nodeid] = "xfailed" if getattr(report, "wasxfail", None) else report.outcome
    if failed and _config is not None and not hasattr(_config, "workerinput"):
        reporter = _config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_sep("=", f"Immediate failure: {report.nodeid} [{report.when}]")
            # Pytest already formatted longrepr with the selected traceback and
            # locals options, including reports transported back from xdist.
            report.toterminal(reporter._tw)
            reporter._tw.flush()
    if _config is not None:
        _write_report(_config, force=failed)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    if os.getenv("NIGHTLY_FUNCTION_DIR") and (calls := session.config.pluginmanager.get_plugin("nightly_calls")):
        passed = {case for case in _executed if _outcomes.get(case) == "passed"} if not session.exitstatus else set()
        calls.finish(session.config, passed)
    if hasattr(session.config, "workeroutput"):
        session.config.workeroutput["gate_excluded"] = _excluded
    target = session.config.getoption("--gate-report")
    if target and not hasattr(session.config, "workerinput"):
        if session.exitstatus == pytest.ExitCode.OK and "failed" in _outcomes.values():
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        _write_report(session.config, completed=True, exit_code=session.exitstatus, force=True)
