"""Failure diagnostics must survive a later interrupted pytest session."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _pytest.reports import TestReport

from ci import pytest_gate_plugin as gate


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("remove_report_directory", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_evidence_path_survives_test_cwd_and_directory_changes(tmp_path, absolute, remove_report_directory, fails):
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "other").mkdir()
    source = tmp_path / "test_chdir.py"
    source.write_text(
        "import os, shutil\nfrom pathlib import Path\n"
        "def test_changes_directory():\n"
        "    root = Path(__file__).parent\n"
        f"    if {remove_report_directory!r}: shutil.rmtree(root / 'reports')\n"
        "    os.chdir(root / 'other')\n"
        f"    assert not {fails!r}, 'EXPECTED_TEST_FAILURE'\n"
    )
    evidence_path = tmp_path / "reports" / "execution.json"
    evidence_path.parent.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "-p",
            "ci.pytest_gate_plugin",
            "--gate-report",
            str(evidence_path if absolute else evidence_path.relative_to(tmp_path)),
            "-q",
            str(source),
        ],
        cwd=tmp_path,
        env={
            **{key: value for key, value in os.environ.items() if key not in {"PYTEST_ADDOPTS", "PYTEST_PLUGINS"}},
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == int(fails), result.stdout + result.stderr
    assert "INTERNALERROR" not in result.stdout
    evidence = json.loads(evidence_path.read_text())
    assert evidence["completed"] is True
    assert evidence["exit_code"] == int(fails)
    assert evidence["executed"] == ["test_chdir.py::test_changes_directory"]
    assert evidence["outcomes"] == {"test_chdir.py::test_changes_directory": "failed" if fails else "passed"}
    assert not (tmp_path / "other" / "reports").exists()


def test_execution_evidence_survives_a_hard_timeout(tmp_path):
    """pytest-timeout's thread watchdog bypasses every session-finish hook."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_timeout.py").write_text(
        "import time\ndef test_completed():\n    time.sleep(1.1)\ndef test_hangs():\n    time.sleep(60)\n"
    )
    evidence_path = tmp_path / "execution.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "-p",
            "ci.pytest_gate_plugin",
            "-p",
            "pytest_timeout",
            "--timeout=2",
            "--timeout-method=thread",
            "--gate-report",
            str(evidence_path),
            "-q",
            str(tmp_path / "test_timeout.py"),
        ],
        cwd=tmp_path,
        env={
            **{key: value for key, value in os.environ.items() if key != "PYTEST_ADDOPTS"},
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "Timeout" in result.stdout
    evidence = json.loads(evidence_path.read_text())
    assert evidence["collected"] == ["test_timeout.py::test_completed", "test_timeout.py::test_hangs"]
    assert evidence["executed"] == ["test_timeout.py::test_completed"]
    assert evidence["outcomes"] == {"test_timeout.py::test_completed": "passed"}
    assert evidence["exit_code"] != 0
    assert evidence["completed"] is False


@pytest.mark.parametrize("showlocals", [False, True])
def test_failure_traceback_is_printed_before_the_next_test(tmp_path, showlocals, monkeypatch):
    # Nightly exports parent-only options, including a basetemp above this cwd.
    parent_options = f"--basetemp={shlex.quote(str(tmp_path.parent))} --no-showlocals --maxfail=1"
    monkeypatch.setenv("PYTEST_ADDOPTS", parent_options)
    source = tmp_path / "test_early_failure.py"
    source.write_text(
        'def test_fails():\n    local_value = 6 * 7\n    assert False, "EARLY_FAILURE"\n'
        'def test_after():\n    print("SECOND_TEST_STARTED", flush=True)\n'
    )
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n")
    report_path = tmp_path / "execution.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "-c",
            str(config),
            "-p",
            "no:cacheprovider",
            "-p",
            "ci.pytest_gate_plugin",
            "--gate-report",
            str(report_path),
            "--tb=short",
            "--showlocals" if showlocals else "--no-showlocals",
            "-s",
            "-q",
            str(source),
        ],
        cwd=tmp_path,
        env={
            **{name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"},
            "DATUS_NIGHTLY_SUITE_NAME": "Example suite",
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert os.environ["PYTEST_ADDOPTS"] == parent_options
    assert "SECOND_TEST_STARTED" in result.stdout
    before_next_test = result.stdout.split("SECOND_TEST_STARTED", 1)[0]
    assert "AssertionError: EARLY_FAILURE" in before_next_test, result.stdout
    assert ("local_value = 42" in before_next_test) is showlocals
    evidence = json.loads(report_path.read_text())
    assert evidence["outcomes"] == {
        "test_early_failure.py::test_fails": "failed",
        "test_early_failure.py::test_after": "passed",
    }
    assert evidence["exit_code"] == 1
    first = evidence["case_details"]["test_early_failure.py::test_fails"]
    assert first["duration_seconds"] > 0
    assert first["failure_reason"] == "call: AssertionError: EARLY_FAILURE"
    assert evidence["case_details"]["test_early_failure.py::test_after"]["duration_seconds"] > 0
    assert evidence["duration_seconds"] >= first["duration_seconds"]


@pytest.mark.parametrize("worker", [False, True])
def test_failure_accounting_survives_missing_reporter_or_worker(worker, monkeypatch):
    with monkeypatch.context() as isolated:
        # This module can itself run under the gate plugin; preserve its live state.
        for name in ("_collected", "_executed"):
            isolated.setattr(gate, name, set())
        for name in ("_outcomes", "_excluded", "_case_details"):
            isolated.setattr(gate, name, {})
        isolated.setattr(gate, "_config", None)
        isolated.setattr(gate, "_session_started", None)
        reporter = Mock()
        config = SimpleNamespace(
            pluginmanager=SimpleNamespace(get_plugin=lambda _name: reporter if worker else None),
            getoption=lambda _: None,
        )
        if worker:
            config.workerinput = {}
        gate.pytest_sessionstart(SimpleNamespace(config=config))
        report = TestReport(
            nodeid="test_example.py::test_failure",
            location=("test_example.py", 1, "test_failure"),
            keywords={},
            outcome="failed",
            longrepr="failure detail",
            when="call",
        )
        gate.pytest_runtest_logreport(report)
        assert gate._outcomes == {"test_example.py::test_failure": "failed"}
        assert gate._executed == {"test_example.py::test_failure"}
        assert reporter.mock_calls == []


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("phase", ["call", "setup", "setup_stopped", "pass"])
def test_gate_keeps_first_failure_when_real_pytest_retry_passes(tmp_path, phase, distributed):
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n")
    source = tmp_path / "test_retry.py"
    source.write_text(
        "from pathlib import Path\nimport pytest\nattempt = 0\n"
        "@pytest.fixture\ndef ready():\n"
        "    global attempt\n"
        f'    if {phase!r} in ("setup", "setup_stopped"):\n'
        "        attempt += 1\n"
        f'        assert attempt > 1 and {phase!r} != "setup_stopped", "FIRST_SETUP_FAILURE"\n'
        "def test_retry(ready):\n"
        "    global attempt\n"
        f'    if {phase!r} in ("call", "pass"):\n'
        "        attempt += 1\n"
        f'    assert attempt > 1 or {phase!r} == "pass", "FIRST_CALL_FAILURE"\n'
        '    Path("recovered-attempt").write_text(str(attempt))\n'
    )
    report_path = tmp_path / "execution.json"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--noconftest",
        "-c",
        str(config),
        "-p",
        "no:cacheprovider",
        "-p",
        "pytest_rerunfailures",
        "-p",
        "ci.pytest_gate_plugin",
        "--gate-report",
        str(report_path),
        "--reruns",
        "1",
        "--reruns-delay",
        "0",
        "--tb=short",
        "--no-showlocals",
        "-q",
        str(source),
    ]
    command += ["-p", "xdist.plugin", "-n", "2"] if distributed else []
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env={
            **{name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"},
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        # Distributed runs start a controller and two fresh Python workers.
        # Keep the serial limit and leave room for cold imports under disk contention.
        timeout=90 if distributed else 20,
    )
    expected_failure = phase != "pass"
    assert result.returncode == (1 if expected_failure else 0), result.stdout + result.stderr
    evidence = json.loads(report_path.read_text())
    assert evidence["outcomes"] == {"test_retry.py::test_retry": "failed" if expected_failure else "passed"}
    assert evidence["executed"] == ([] if phase == "setup_stopped" else ["test_retry.py::test_retry"])
    assert evidence["exit_code"] == (1 if expected_failure else 0)
    marker = tmp_path / "recovered-attempt"
    recovered_attempt = marker.read_text() if marker.exists() else None
    assert recovered_attempt == (None if phase == "setup_stopped" else "1" if phase == "pass" else "2")
    expected_diagnostics = 0 if phase == "pass" else 2 if phase == "setup_stopped" else 1
    assert result.stdout.count("Immediate failure:") == expected_diagnostics, result.stdout
    assert ("FIRST_CALL_FAILURE" in result.stdout) is (phase == "call")
    assert ("FIRST_SETUP_FAILURE" in result.stdout) is (phase in {"setup", "setup_stopped"})


@pytest.mark.parametrize(
    "enabled,initial,expected",
    [(True, pytest.ExitCode.INTERRUPTED, pytest.ExitCode.INTERRUPTED), (False, pytest.ExitCode.OK, pytest.ExitCode.OK)],
)
def test_sticky_failure_preserves_nonzero_or_ungated_exit(monkeypatch, tmp_path, enabled, initial, expected):
    with monkeypatch.context() as isolated:
        # Full Nightly exports the directory to unit tests without registering the nightly_calls plugin.
        isolated.setenv("NIGHTLY_FUNCTION_DIR", str(tmp_path / "functions"))
        isolated.setattr(gate, "_outcomes", {"test_example.py::test_failure": "failed"})
        session = SimpleNamespace(
            config=SimpleNamespace(
                pluginmanager=pytest.PytestPluginManager(),
                getoption=lambda _: str(tmp_path / "gate.json") if enabled else None,
            ),
            exitstatus=initial,
        )
        gate.pytest_sessionfinish(session, initial)
        assert session.exitstatus == expected


def test_case_failure_reason_masks_credentials_before_truncation(monkeypatch):
    monkeypatch.setenv("EXAMPLE_API_KEY", "example-private-value")
    report = SimpleNamespace(
        when="setup",
        longrepr="ValueError: example-private-value rejected, token=abc123, Bearer auth123 postgres://db:pass@host",
    )
    assert gate._report_reason(report) == (
        "setup: ValueError: [REDACTED] rejected, token=[REDACTED], Bearer [REDACTED] postgres://db:[REDACTED]@host"
    )


def test_reason_masks_overlapping_environment_matches_and_complete_quoted_values(monkeypatch):
    monkeypatch.setenv("SHORT_TOKEN", "abc123")
    monkeypatch.setenv("LONG_API_KEY", "abc123xyz")
    monkeypatch.setenv("TAIL_SECRET", "xyz456")
    report = SimpleNamespace(when="call", longrepr="""abc123xyz456 password="one two" token='three; four' ok""")
    assert gate._report_reason(report) == "call: [REDACTED] password=[REDACTED] token=[REDACTED] ok"


def test_nightly_records_only_passed_calls_and_merges_worker_results(tmp_path):
    from ci.nightly_calls import NightlyCalls

    worker = NightlyCalls(tmp_path, tmp_path)
    module = {}
    exec(compile("class Store:\n    def read(self): return 42", str(tmp_path / "datus" / "store.py"), "exec"), module)
    read = module["Store"]().read
    config = SimpleNamespace(workeroutput={})
    nodeid = "tests/integration/test_store.py::test_read"
    try:
        for case in (nodeid + "[ok]", nodeid + "[skipped]", "tests/unit_tests/test_store.py::test_unit"):
            hook = worker.pytest_runtest_call(SimpleNamespace(nodeid=case))
            next(hook)
            assert read() == 42
            with pytest.raises(StopIteration):
                next(hook)
    finally:
        worker.finish(config, set())
    controller = NightlyCalls(tmp_path, tmp_path)
    controller.pytest_testnodedown(config, error=None)
    controller.finish(
        SimpleNamespace(getoption=lambda option: "suite.json"),
        {nodeid + "[ok]", "tests/unit_tests/test_store.py::test_unit"},
    )
    assert json.loads((tmp_path / "suite.json").read_text()) == {nodeid + "[ok]": ["datus/store.py::Store.read"]}
