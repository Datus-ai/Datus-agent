"""The nightly trace plugin attributes child-task traces to each pytest attempt."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ci.collect_nightly_trace_summary import dedupe_trace_refs

pytestmark = pytest.mark.acceptance

REPO_ROOT = Path(__file__).resolve().parents[3]

INNER_TESTS = textwrap.dedent(
    """
    import asyncio
    from types import SimpleNamespace

    from datus.observability.manager import ObservabilityManager
    from datus.observability.model_call import ModelCall

    ATTEMPTS = {"retried": 0}


    def span(trace_id):
        context = SimpleNamespace(
            is_valid=True, trace_flags=SimpleNamespace(sampled=True), trace_id=trace_id, span_id=1
        )
        return SimpleNamespace(get_span_context=lambda: context)


    def model_call(trace_id):
        with ModelCall(model="deepseek-chat", model_impl="litellm", protocol="chat_completions"):
            ObservabilityManager()._trace_reference_from_span(span(trace_id))


    def test_child_task_trace(monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)

        async def main():
            await asyncio.create_task(asyncio.to_thread(model_call, 0xA))

        asyncio.run(main())


    def test_model_free_case():
        pass


    def test_retried():
        ATTEMPTS["retried"] += 1
        model_call(0xB0 + ATTEMPTS["retried"])
        assert ATTEMPTS["retried"] > 1
    """
)


@pytest.fixture(scope="module")
def nightly_run(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("nightly_plugin")
    (tmp_path / "test_inner.py").write_text(INNER_TESTS)
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    references = tmp_path / "out" / "references.jsonl"
    evidence = tmp_path / "out" / "process"
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "DATUS_TEST_LAYER": "nightly",
        "DATUS_NIGHTLY_RUN_ID": "run-7",
        "DATUS_NIGHTLY_SUITE_NAME": "Core Real Model Tests",
        "DATUS_NIGHTLY_TRACE_EXPECTED": "1",
        # Relative on purpose: the inner test chdirs before its trace is written.
        "DATUS_NIGHTLY_TRACE_REFERENCES_FILE": "out/references.jsonl",
        "DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR": "out/process",
        "DATUS_NIGHTLY_PROCESS_SCOPE": "test_inner.py",
    }
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_XDIST_WORKER", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "ci.pytest_trace_reference_plugin",
            "-p",
            "pytest_rerunfailures",
            "--reruns",
            "1",
            "-p",
            "no:cacheprovider",
            "test_inner.py",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in references.read_text().splitlines()]
    attempts = [json.loads(path.read_text()) for path in sorted(evidence.glob("*.json"))]
    return rows, attempts


def test_child_task_trace_reaches_the_reference_file(nightly_run):
    rows, _ = nightly_run

    (row,) = [row for row in rows if row["nodeid"] == "test_inner.py::test_child_task_trace"]
    assert row["trace_id"] == f"{0xA:032x}"
    assert row["trace_expected"] is True
    assert row["trace_reference_captured"] is True
    assert row["attempt"] == 1


def test_model_free_case_in_a_traced_suite_is_not_reported_missing(nightly_run):
    rows, attempts = nightly_run

    assert not [row for row in rows if row["nodeid"].endswith("test_model_free_case")]
    (attempt,) = [item for item in attempts if item["nodeid"].endswith("test_model_free_case")]
    assert attempt["trace"] == {"applicable": False, "reference_captured": False, "trace_ids": []}


def test_each_rerun_attempt_keeps_its_own_trace_and_process_record(nightly_run):
    rows, attempts = nightly_run

    retried = [row for row in dedupe_trace_refs(rows) if row["nodeid"].endswith("test_retried")]
    assert {(row["attempt"], row["outcome"], row["trace_id"]) for row in retried} == {
        (1, "failed", f"{0xB1:032x}"),
        (2, "passed", f"{0xB2:032x}"),
    }
    records = [item for item in attempts if item["nodeid"].endswith("test_retried")]
    assert sorted((item["attempt"], item["outcome"]) for item in records) == [(1, "failed"), (2, "passed")]
    assert all(item["status"] == "finalized" and item["run_id"] == "run-7" for item in attempts)
    assert len(attempts) == 4


def test_failed_final_write_releases_the_context_token_once(monkeypatch, tmp_path):
    import warnings
    from types import SimpleNamespace

    from ci import nightly_process_capture as capture
    from ci import pytest_trace_reference_plugin as plugin

    def failing_write(path, payload):
        warnings.warn("disk full", RuntimeWarning, stacklevel=2)

    monkeypatch.setattr(capture, "write_json_atomic", failing_write)
    monkeypatch.setattr(capture, "_REPORTED_FAILURES", set())
    attempt = capture.AttemptCapture({"nodeid": "n"}, process_enabled=True, output_dir=tmp_path)
    item = SimpleNamespace(stash=pytest.Stash())
    item.stash[plugin._attempt_key_stash] = (attempt, attempt.bind())
    report = SimpleNamespace(outcome="passed", duration=1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert plugin._close_attempt(item, report) is attempt
        # Teardown runs after the call report; it must not touch the released token.
        plugin.pytest_runtest_teardown(item, None)

    assert attempt.closed is True
    assert capture.current_attempt() is None
    assert plugin._attempt_key_stash not in item.stash
