"""CI provider exclusions are explicit and independent of credentials."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ci import nightly_manifest

ROOT = Path(__file__).resolve().parents[3]

INIT = "tests/integration/cli/test_init_live.py::test_scoped_init_supplements_existing_documents"
SCALE = "tests/integration/cli/test_init_live.py::test_init_large_catalog_in_one_loop"
CAPACITY = "tests/integration/models/test_deepseek_capacity_live.py::test_long_input_and_automatic_compaction"


def _function(name: str) -> str:
    source = (ROOT / "ci/run-nightly-tests.sh").read_text()
    start = source.index(f"{name}() {{")
    return source[start : source.index("\n}\n", start) + 3]


@pytest.mark.parametrize("scale,capacity", [(False, False), (True, False), (False, True), (True, True)])
def test_dedicated_live_cases_remain_required_without_weekly_opt_ins(monkeypatch, scale, capacity):
    monkeypatch.setenv("DATUS_RUN_LIVE_INIT_SCALE", "1" if scale else "0")
    monkeypatch.setenv("DATUS_RUN_LIVE_CAPACITY", "1" if capacity else "0")
    # Unavailable credentials must not make core flows disappear from the plan.
    for name in ("DASHSCOPE_API_KEY", "QWEN_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    cases = {case["nodeid"]: case for case in nightly_manifest.nightly_case_scope()}
    for nodeid in (INIT, SCALE, CAPACITY):
        assert cases[nodeid]["status"] == "required"
        assert cases[nodeid]["frequency"] == "nightly"
        assert cases[nodeid]["target"] == "deepseek"
    assert all(case["reason"] for case in cases.values())


@pytest.mark.parametrize("enabled", [False, True])
def test_daily_shell_selection_consumes_the_same_plan_as_the_manifest(tmp_path, enabled):
    env = {
        **os.environ,
        "DATUS_RUN_LIVE_INIT_SCALE": "1" if enabled else "0",
        "DATUS_RUN_LIVE_CAPACITY": "1" if enabled else "0",
    }
    harness = "\n".join(
        [
            f'uv() {{ shift 2; "{sys.executable}" "$@"; }}',
            _function("prepare_nightly_case_scope"),
            "prepare_nightly_case_scope || exit 1",
            'printf "%s\\n" "${NIGHTLY_FREQUENCY_DESELECTS[@]}"',
        ]
    )
    result = subprocess.run(["bash", "-c", harness], cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    expected = [case["nodeid"] for case in nightly_manifest.nightly_case_scope() if case["status"] != "required"]
    assert result.stdout.splitlines() == [
        value for nodeid in expected for value in ("--deselect" if "::" in nodeid else "--ignore", nodeid)
    ]

    output = tmp_path / "manifest.json"
    subprocess.run(
        [
            sys.executable,
            "ci/nightly_manifest.py",
            "init",
            "--repo-root",
            str(ROOT),
            "--external-repos-root",
            str(tmp_path / "external"),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    manifest = json.loads(output.read_text())
    excluded = [case["nodeid"] for case in manifest["case_scope"] if case["status"] != "required"]
    assert excluded == expected


def test_actual_shell_scope_keeps_only_deepseek_and_local_contracts(tmp_path):
    """Execute the same exclusions as CI, including before-import module ignores."""
    cases = nightly_manifest.nightly_case_scope()
    for case in cases:
        if case["status"] == "required":
            continue
        path, *suffix = case["nodeid"].split("::")
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if suffix:
            with target.open("a") as handle:
                handle.write(f"def {suffix[0]}():\n    raise AssertionError('excluded real model executed')\n")
        else:
            target.write_text("raise AssertionError('excluded provider imported')\n")
    model_root = tmp_path / "tests/integration/models"
    (model_root / "test_deepseek_model.py").write_text("def test_deepseek():\n    assert True\n")
    local = model_root / "test_custom_model_preflight.py"
    with local.open("a") as handle:
        handle.write("def test_local_http_contract():\n    assert True\n")
    harness = "\n".join(
        [
            f'uv() {{ shift 3; "{sys.executable}" "{ROOT}/ci/nightly_manifest.py" "$@"; }}',
            _function("prepare_nightly_case_scope"),
            "prepare_nightly_case_scope || exit 1",
            f'"{sys.executable}" -m pytest tests/integration --noconftest -c /dev/null --rootdir . '
            "-q -p ci.pytest_gate_plugin --gate-report execution.json "
            '-p ci.pytest_fail_on_skip_plugin --fail-on-skip "${NIGHTLY_FREQUENCY_DESELECTS[@]}"',
        ]
    )
    result = subprocess.run(
        ["bash", "-c", harness],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": "", "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        # Two cold Python processes share disk I/O with the other Nightly jobs.
        # Keep a hard bound below the outer 300s pytest watchdog.
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    report = json.loads((tmp_path / "execution.json").read_text())
    assert report["completed"] is True and report["exit_code"] == 0
    assert report["outcomes"] == {
        "tests/integration/models/test_deepseek_model.py::test_deepseek": "passed",
        "tests/integration/models/test_custom_model_preflight.py::test_local_http_contract": "passed",
    }


def test_provider_health_and_broad_groups_use_the_same_exclusions():
    script = (ROOT / "ci/run-nightly-tests.sh").read_text()
    for group in ("Main Nightly Tests", "Product E2E Nightly Tests", "Provider Health Tests"):
        command = next(line for line in script.splitlines() if line.startswith("run_") and f'"{group}"' in line)
        assert '"${NIGHTLY_FREQUENCY_DESELECTS[@]}"' in command
    assert "\nrun_self_hosted_vision_suite\n" not in script
    assert 'run_logged "Provider Health Tests"' in script


def test_only_deepseek_has_blocking_live_generation():
    import yaml

    providers = yaml.safe_load((ROOT / "ci/provider-coverage.yml").read_text())["providers"]
    catalog = yaml.safe_load((ROOT / "datus/conf/providers.yml").read_text())["providers"]
    assert set(providers) == set(catalog)
    for name, config in providers.items():
        live = config["live_provider_health"]
        if name == "deepseek":
            assert live["mode"] == "blocking"
            assert (
                "tests/integration/models/test_provider_catalog_live.py::test_deepseek_returns_challenge"
                in live["nodeids"]
            )
        else:
            assert live == {"mode": "not-tested", "nodeids": []}
        coverage = config["deterministic"]
        parent = coverage.get("inherits_from")
        inherited = providers[parent]["deterministic"]["nodeids"] if parent else []
        cases = [*inherited, *coverage.get("nodeids", [])]
        assert len(cases) >= 1, name
        assert all((ROOT / case.split("::")[0]).is_file() for case in cases), cases


def test_nightly_credential_sources_and_runner_model_pinning(tmp_path, monkeypatch):
    import yaml

    from ci.configure_nightly_model import pin_model
    from datus.configuration.agent_config import load_model_config

    workflow = (ROOT / ".github/workflows/run-nightly.yml").read_text()
    assert "DEEPSEEK_API_KEY: ${{ secrets.CI_DEEPSEEK_API_KEY }}" in workflow
    assert "CI_DEEPSEEK_MODEL_NAME: ${{ vars.CI_DEEPSEEK_MODEL_NAME }}" in workflow
    assert workflow.index("- name: Load environment variables") < workflow.index("ci/configure_nightly_model.py")
    path = tmp_path / "agent.yml"
    path.write_text(
        "agent:\n  target: other\n  target_provider: other\n  target_model: old\n"
        "  nodes: {generate: {model: other}}\n  agentic_nodes: {chat: {model: other}}\n"
        "  services: {example: {setting: keep}}\n"
    )
    pin_model(path)
    agent = yaml.safe_load(path.read_text())["agent"]
    assert agent["target"] == "deepseek" and not {"target_provider", "target_model"}.intersection(agent)
    assert agent["nodes"]["generate"]["model"] == agent["agentic_nodes"]["chat"]["model"] == "deepseek"
    assert agent["services"] == {"example": {"setting": "keep"}}
    tracked = yaml.safe_load((ROOT / "tests/conf/agent.yml").read_text())["agent"]
    monkeypatch.setenv("CI_DEEPSEEK_MODEL_NAME", "nightly-selected")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    for config in (agent["models"]["deepseek"], tracked["models"]["deepseek"], tracked["models"]["deepseek-r1"]):
        model = load_model_config(config)
        assert (model.type, model.model, model.api_key) == ("deepseek", "nightly-selected", "test-key")
