"""Record nightly pytest case trace references and agent process evidence.

This plugin is inert unless the nightly layer is active and at least one of
``DATUS_NIGHTLY_TRACE_REFERENCES_FILE`` or ``DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR``
is set. It is loaded by the nightly runner so trace references and process
evidence can be joined back to pytest nodeids after the run.

Each attempt (including pytest-rerunfailures retries) gets its own capture
container bound before setup, so references produced in child async tasks are
attributed to the attempt that created them. Process evidence is written for
attempts whose nodeid matches ``DATUS_NIGHTLY_PROCESS_SCOPE`` (comma separated
nodeid prefixes) as one atomically replaced JSON file per attempt.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from contextvars import Token
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from ci.collect_nightly_trace_summary import attempt_number

if TYPE_CHECKING:
    from ci.nightly_process_capture import AttemptCapture

DEFAULT_PROCESS_SCOPE = (
    "tests/integration/agent/test_core_live.py",
    "tests/integration/agent/test_gen_dashboard_agentic.py",
)

_uninstall = None


# Outputs that tests must not resolve against their own (changed) working directory.
_OUTPUT_PATH_VARIABLES = (
    "DATUS_NIGHTLY_TRACE_REFERENCES_FILE",
    "DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR",
    "DATUS_NIGHTLY_BI_EVIDENCE_DIR",
)


def pytest_configure(config: pytest.Config) -> None:
    global _uninstall
    if not _capture_enabled() or _uninstall is not None:
        return
    # Tests may chdir into temporary projects; pin outputs to the invocation directory.
    _resolve_output_paths(Path(config.invocation_params.dir))
    try:
        from ci.nightly_process_capture import install

        _uninstall = install()
    except Exception as exc:  # noqa: BLE001 - diagnostics must never block the test run.
        warnings.warn(f"Nightly process capture is unavailable: {exc}", RuntimeWarning, stacklevel=2)


def pytest_unconfigure(config: pytest.Config) -> None:
    global _uninstall
    if _uninstall is not None:
        _uninstall()
        _uninstall = None


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_setup(item: pytest.Item):
    item.stash[_trace_before_key] = _current_trace_metadata()
    if _uninstall is not None:
        from ci.nightly_process_capture import observe

        observe(lambda: _start_attempt(item))
    yield


def _start_attempt(item: pytest.Item) -> None:
    from ci.nightly_process_capture import AttemptCapture

    process_dir = os.environ.get("DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR", "")
    attempt = AttemptCapture(
        _attempt_key(item),
        process_enabled=bool(process_dir) and _in_process_scope(item.nodeid),
        output_dir=Path(process_dir) if process_dir else None,
    )
    attempt.trace_expected = _truthy(os.environ.get("DATUS_NIGHTLY_TRACE_EXPECTED", ""))
    # Bound in the parent context before fixtures and the test body create child tasks.
    item.stash[_attempt_key_stash] = (attempt, attempt.bind())
    attempt.checkpoint()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call":
        return

    if os.environ.get("DATUS_TEST_LAYER") != "nightly":
        return

    attempt = _close_attempt(item, report)
    output_file = os.environ.get("DATUS_NIGHTLY_TRACE_REFERENCES_FILE", "")
    if not output_file:
        return

    current = _current_trace_metadata()
    before = item.stash.get(_trace_before_key, None)
    references: list[dict[str, str]] = attempt.unique_trace_references() if attempt is not None else []
    if not references and current and current != before:
        references = [current]
    group_expected = _truthy(os.environ.get("DATUS_NIGHTLY_TRACE_EXPECTED", ""))
    # Model-free cases in a traced suite must not count as missing traces.
    trace_expected = attempt.trace_applicable() if attempt is not None else group_expected

    if not references and not trace_expected:
        return

    row: dict[str, Any] = {
        "suite": os.environ.get("DATUS_NIGHTLY_SUITE_NAME", ""),
        "nodeid": item.nodeid,
        "attempt": _execution_count(item),
        "worker": _worker(),
        "outcome": report.outcome,
        "duration_seconds": getattr(report, "duration", None),
        "trace_expected": trace_expected,
        "trace_reference_captured": bool(references),
        "recorded_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    case = item.stash.get(_bi_case_key, {})
    if case:
        from ci.bi_diagnostics import trace_rows

        case["outcome"] = report.outcome
        path = _write_bi_case(case)
        captured = trace_rows(case)
        row["trace_expected"] = trace_expected and bool(case.get("runs"))
        if captured:
            for reference in captured:
                _append_jsonl(
                    Path(output_file),
                    {**row, **reference, "trace_reference_captured": True, "evidence_file": str(path)},
                )
            return
        row["evidence_file"] = str(path)
    if not references:
        _append_jsonl(Path(output_file), row)
        return
    for reference in references:
        _append_jsonl(Path(output_file), {**row, **reference})


def _close_attempt(item: pytest.Item, report: pytest.TestReport) -> AttemptCapture | None:
    return _finish_attempt(item, report.outcome, getattr(report, "duration", None))


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    # Setup failures and skips never produce a call report; still finalize them.
    _finish_attempt(item, "not_run", None)


def _finish_attempt(item: pytest.Item, outcome: str, duration: float | None) -> AttemptCapture | None:
    """Close the attempt and release its context token exactly once.

    The stash entry is removed before closing, so a later hook (teardown after
    the call report) cannot release the same token again even if closing failed.
    """

    stored = item.stash.get(_attempt_key_stash, None)
    if stored is None:
        return None
    del item.stash[_attempt_key_stash]
    attempt, token = stored
    from ci.nightly_process_capture import observe

    observe(lambda: attempt.close(outcome=outcome, duration_seconds=duration))
    attempt.unbind(token)
    return attempt


_bi_case_key: pytest.StashKey[dict] = pytest.StashKey()
_attempt_key_stash: pytest.StashKey[tuple[AttemptCapture, Token[AttemptCapture | None]]] = pytest.StashKey()


@pytest.fixture(autouse=True)
def _capture_bi_execution(request, monkeypatch):
    if not os.environ.get("DATUS_NIGHTLY_BI_EVIDENCE_DIR") or not any(
        name in request.node.nodeid for name in ("test_gen_dashboard_agentic.py", "test_bi_chart_lifecycle.py")
    ):
        return
    from ci.bi_diagnostics import install_capture

    case = {
        "nodeid": request.node.nodeid,
        "suite": os.environ.get("DATUS_NIGHTLY_SUITE_NAME", ""),
        "outcome": "running",
    }
    request.node.stash[_bi_case_key] = case
    install_capture(monkeypatch, case, checkpoint=lambda: _write_bi_case(case))
    _write_bi_case(case)


def _write_bi_case(case: dict) -> Path:
    directory = Path(os.environ["DATUS_NIGHTLY_BI_EVIDENCE_DIR"])
    path = directory / (hashlib.sha256(case["nodeid"].encode()).hexdigest()[:16] + ".json")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        data = json.dumps(case, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w", dir=directory, prefix=path.stem, suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(data)
        temporary.replace(path)
    except (OSError, RuntimeError) as exc:
        warnings.warn(f"Failed to write BI execution evidence: {exc}", RuntimeWarning, stacklevel=2)
    return path


_trace_before_key: pytest.StashKey[dict[str, str] | None] = pytest.StashKey()


def _capture_enabled() -> bool:
    if os.environ.get("DATUS_TEST_LAYER") != "nightly":
        return False
    return bool(
        os.environ.get("DATUS_NIGHTLY_TRACE_REFERENCES_FILE") or os.environ.get("DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR")
    )


def _in_process_scope(nodeid: str) -> bool:
    configured = os.environ.get("DATUS_NIGHTLY_PROCESS_SCOPE")
    prefixes = [part.strip() for part in configured.split(",")] if configured is not None else DEFAULT_PROCESS_SCOPE
    return any(prefix and nodeid.startswith(prefix) for prefix in prefixes)


def _attempt_key(item: pytest.Item) -> dict[str, Any]:
    return {
        "run_id": os.environ.get("DATUS_NIGHTLY_RUN_ID", "local"),
        "suite": os.environ.get("DATUS_NIGHTLY_SUITE_NAME", ""),
        "nodeid": item.nodeid,
        "worker": _worker(),
        "attempt": _execution_count(item),
    }


def _execution_count(item: Any) -> int:
    # pytest-rerunfailures increments this for each retry of the same item.
    return attempt_number(getattr(item, "execution_count", None))


def _resolve_output_paths(base: Path) -> None:
    for variable in _OUTPUT_PATH_VARIABLES:
        value = os.environ.get(variable, "")
        if value and not Path(value).is_absolute():
            os.environ[variable] = str(base / value)


def _worker() -> str:
    return os.environ.get("PYTEST_XDIST_WORKER", "main")


def _current_trace_metadata() -> dict[str, str] | None:
    try:
        from datus.utils.traceable_utils import get_trace_reference

        ref = get_trace_reference()
    except Exception:
        return None
    if ref is None:
        return None
    return ref.to_metadata()


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError as exc:
        warnings.warn(
            f"Failed to write nightly trace reference to {path}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
