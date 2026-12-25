from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from ci.pytest_trace_reference_plugin import _append_jsonl
from tests.unit_tests import conftest as unit_conftest

REPO_ROOT = Path(__file__).resolve().parents[3]
NIGHTLY_SCRIPT = REPO_ROOT / "ci" / "run-nightly-tests.sh"


def _nightly_script_text() -> str:
    return NIGHTLY_SCRIPT.read_text(encoding="utf-8")


def _nightly_shell_commands() -> list[str]:
    commands: list[str] = []
    fragments: list[str] = []

    for raw_line in _nightly_script_text().splitlines():
        line = raw_line.strip()
        continued = line.endswith("\\")
        fragments.append(line[:-1].rstrip() if continued else line)
        if continued:
            continue

        commands.append(" ".join(fragment for fragment in fragments if fragment))
        fragments = []

    assert not fragments
    return commands


def _pytest_script_line_containing(label: str) -> str:
    matches = [line for line in _nightly_script_text().splitlines() if label in line and " uv run pytest " in line]
    assert len(matches) == 1
    return matches[0]


def test_nightly_broad_suites_do_not_collect_unit_tests():
    script = _nightly_script_text()

    assert "NIGHTLY_PYTEST_ROOTS=(tests/integration tests/regression)" in script

    for suite_name in (
        "Main Nightly Tests",
        "Product E2E Nightly Tests",
        "Provider Health Tests",
    ):
        line = _pytest_script_line_containing(suite_name)
        if suite_name == "Product E2E Nightly Tests":
            assert '"${PRODUCT_E2E_ROOTS[@]}"' in line
            assert 'PRODUCT_E2E_ROOTS=("${NIGHTLY_PYTEST_ROOTS[@]}")' in script
        else:
            assert '"${NIGHTLY_PYTEST_ROOTS[@]}"' in line
        assert " tests/ " not in line


def test_nightly_pytest_commands_set_explicit_test_layer():
    pytest_commands = [
        command
        for command in _nightly_shell_commands()
        if (" uv run pytest " in command or " uv run python -m pytest " in command)
        and any(wrapper in command for wrapper in ("run_logged", "run_compose_suite", "run_with_agent_home"))
    ]

    assert pytest_commands
    assert any("tests/integration/adapters/test_postgresql.py" in command for command in pytest_commands)
    assert any("tests/integration/adapters/test_mysql.py" in command for command in pytest_commands)
    assert any("tests/integration/adapters/test_starrocks.py" in command for command in pytest_commands)
    for command in pytest_commands:
        expected_layer = "unit" if "Full Unit Tests" in command else "nightly"
        assert f"env DATUS_TEST_LAYER={expected_layer}" in command


@pytest.mark.parametrize(
    ("test_layer", "expected_cleanup_enabled"),
    [
        (None, True),
        ("", True),
        ("unit", True),
        ("ci", True),
        ("nightly", False),
        (" Nightly ", False),
        ("integration", False),
        ("regression", False),
        ("product_e2e", False),
        ("provider_health", False),
    ],
)
def test_unit_conftest_keeps_external_tracing_for_non_unit_layers(test_layer, expected_cleanup_enabled):
    assert unit_conftest._external_tracing_cleanup_enabled(test_layer) == expected_cleanup_enabled


def _restore_unit_conftest_langfuse_state(saved_env: dict[str, str | None], stripped: bool) -> None:
    unit_conftest._saved_langfuse_env.clear()
    unit_conftest._saved_langfuse_env.update(saved_env)
    unit_conftest._langfuse_env_stripped = stripped


def test_unit_conftest_pytest_configure_keeps_langfuse_env_for_nightly_layer(monkeypatch):
    original_saved_env = dict(unit_conftest._saved_langfuse_env)
    original_stripped = unit_conftest._langfuse_env_stripped
    expected_env = {
        "LANGFUSE_PUBLIC_KEY": "pk-test",
        "LANGFUSE_SECRET_KEY": "sk-test",
        "LANGFUSE_BASE_URL": "https://langfuse.test",
    }

    try:
        unit_conftest._saved_langfuse_env.clear()
        monkeypatch.setenv("DATUS_TEST_LAYER", "nightly")
        for key, value in expected_env.items():
            monkeypatch.setenv(key, value)

        unit_conftest.pytest_configure(config=None)

        observed_env = {key: os.environ[key] for key in expected_env}
        assert observed_env == expected_env
        assert unit_conftest._saved_langfuse_env == {}
        assert unit_conftest._langfuse_env_stripped is False

        unit_conftest.pytest_unconfigure(config=None)

        observed_env = {key: os.environ[key] for key in expected_env}
        assert observed_env == expected_env
    finally:
        _restore_unit_conftest_langfuse_state(original_saved_env, original_stripped)


def test_unit_conftest_pytest_configure_strips_and_restores_langfuse_env_for_unit_layer(monkeypatch):
    original_saved_env = dict(unit_conftest._saved_langfuse_env)
    original_stripped = unit_conftest._langfuse_env_stripped
    expected_env = {
        "LANGFUSE_PUBLIC_KEY": "pk-test",
        "LANGFUSE_SECRET_KEY": "sk-test",
        "LANGFUSE_BASE_URL": "https://langfuse.test",
    }
    expected_saved_env = {**expected_env, "LANGFUSE_HOST": None}

    try:
        unit_conftest._saved_langfuse_env.clear()
        monkeypatch.delenv("DATUS_TEST_LAYER", raising=False)
        for key, value in expected_env.items():
            monkeypatch.setenv(key, value)

        unit_conftest.pytest_configure(config=None)

        observed_env = {key: os.environ.get(key) for key in expected_env}
        assert observed_env == dict.fromkeys(expected_env)
        assert unit_conftest._saved_langfuse_env == expected_saved_env
        assert unit_conftest._langfuse_env_stripped is True

        unit_conftest.pytest_unconfigure(config=None)

        observed_env = {key: os.environ[key] for key in expected_env}
        assert observed_env == expected_env
    finally:
        _restore_unit_conftest_langfuse_state(original_saved_env, original_stripped)


def test_trace_reference_jsonl_write_is_warn_only(monkeypatch, tmp_path):
    output = tmp_path / "missing-parent" / "trace.jsonl"

    def fail_mkdir(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)

    with pytest.warns(RuntimeWarning, match="Failed to write nightly trace reference"):
        _append_jsonl(output, {"trace_id": "trace-1"})

    assert not output.exists()


def test_nightly_diagnostic_outputs_are_absolute_and_collected_before_cleanup(tmp_path):
    script = _nightly_script_text()
    function = script[script.index("nightly_absolute_path() {") :]
    function = function[: function.index("\n}\n") + 3]
    result = subprocess.run(
        [
            "bash",
            "-c",
            f"REPO_ROOT=/repo\n{function}\nnightly_absolute_path rel.jsonl; nightly_absolute_path /abs.jsonl",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == ["/repo/rel.jsonl", "/abs.jsonl"]
    for variable in (
        "NIGHTLY_TRACE_REFERENCES_FILE",
        "NIGHTLY_PROCESS_EVIDENCE_ROOT",
        "NIGHTLY_PROCESS_EVALUATION_FILE",
        "NIGHTLY_PROCESS_SUMMARY_FILE",
    ):
        assert f'{variable}="$(nightly_absolute_path "${variable}")"' in script

    cleanup = script[script.index("cleanup_all() {") :]
    cleanup = cleanup[: cleanup.index("\n}\n")]
    assert cleanup.index("collect_nightly_process_evaluation") < cleanup.index('rm -rf "$NIGHTLY_PYTEST_BASETEMP"')
    for runner in ("run_logged_unfiltered() {", "run_logged_warn_only_unfiltered() {"):
        body = script[script.index(runner) :]
        body = body[: body.index("\n}\n")]
        assert 'DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR="${NIGHTLY_PROCESS_EVIDENCE_DIR:-}"' in body


@pytest.mark.parametrize(
    ("target", "allowed"),
    [
        ("{repo}/nightly-process-evidence", True),
        ("{repo}//nightly-process-evidence/", True),
        ("{other}/process-evidence", True),
        ("/", False),
        ("", False),
        ("relative/evidence", False),
        ("{repo}/../etc", False),
        ("{repo}/./evidence", False),
        ("{repo}", False),
        ("{repo}/", False),
        ("{root}//home//runner", False),
        ("{root}/home", False),
        ("{root}/work", False),
        ("{link}", False),
        ("{link}/runner", False),
    ],
)
def test_process_evidence_parent_refuses_protected_paths(tmp_path, target, allowed):
    home, repo, work, other = (tmp_path / "home" / "runner", tmp_path / "repo", tmp_path / "work", tmp_path / "other")
    for directory in (home, repo, work, other):
        directory.mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "home")
    target = target.format(root=tmp_path, repo=repo, other=other, link=tmp_path / "link")
    script = _nightly_script_text()
    start = script.index("canonical_path() {")
    functions = script[start : script.index("collect_nightly_process_evaluation() {")]
    result = subprocess.run(
        ["bash", "-c", f'{functions}\nvalidate_process_evidence_dir "$1"', "harness", target],
        env={"PATH": os.environ["PATH"], "HOME": str(home), "REPO_ROOT": str(repo), "WORKSPACE_ROOT": str(work)},
        capture_output=True,
        text=True,
    )

    assert (result.returncode == 0) is allowed, result.stderr
    assert result.stdout.strip() == (os.path.realpath(target) if allowed else "")


@pytest.mark.parametrize("protected", [False, True])
def test_unsafe_process_evidence_dir_disables_evidence_without_stopping_the_run(tmp_path, protected):
    repo = tmp_path / "repo"
    evidence = repo / ("" if protected else "nightly-process-evidence")
    evidence.mkdir(parents=True)
    existing = evidence / "existing.json"
    existing.write_text("keep me")
    script = _nightly_script_text()
    functions = script[script.index("canonical_path() {") : script.index("collect_nightly_process_evaluation() {")]
    startup = script[script.index("# Process evidence is diagnostic") :]
    startup = startup[: startup.index("export NIGHTLY_PROCESS_EVIDENCE_DIR\n")]
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'set -u\nlog() {{ echo "$*"; }}\n{functions}\n{startup}\nprintf "dir=%s\\n" "$NIGHTLY_PROCESS_EVIDENCE_DIR"',
        ],
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path / "home"),
            "REPO_ROOT": str(repo),
            "WORKSPACE_ROOT": str(tmp_path / "work"),
            "NIGHTLY_PROCESS_EVIDENCE_ROOT": str(evidence),
            "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        },
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert ("process evidence disabled" in result.stdout) is protected
    assert existing.read_text() == "keep me"
    if protected:
        assert result.stdout.endswith("dir=\n")
    else:
        run_dir = Path(result.stdout.strip().removeprefix("dir="))
        assert run_dir.parent == evidence.resolve()
        assert list(run_dir.iterdir()) == []
        assert (tmp_path / "outputs").read_text() == f"process_evidence={run_dir}/*.json\n"


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        # Builds AgentConfig without observability (local telemetry only), so it never exports traces.
        ("Core Real Model Tests", False),
        ("Product E2E Nightly Tests", True),
        ("Superset Product Tests - Dashboard", True),
    ],
)
def test_trace_expectation_matches_whether_the_suite_exports_traces(group, expected):
    script = _nightly_script_text()
    function = script[script.index("nightly_trace_expected_for_group() {") :]
    function = function[: function.index("\n}\n") + 3]
    result = subprocess.run(["bash", "-c", f'{function}\nnightly_trace_expected_for_group "$1"', "harness", group])

    assert (result.returncode == 0) is expected
