import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "run-nightly.yml"
RELEASE_CANDIDATE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-candidate.yml"
NIGHTLY_SCRIPT = REPO_ROOT / "ci" / "run-nightly-tests.sh"


def _bash_function_source(name: str) -> str:
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")
    start = script.index(f"{name}() {{")
    end = script.index("\n}\n", start) + len("\n}\n")
    return script[start:end]


@pytest.mark.parametrize(
    "path,expected",
    [
        ("tests/integration/plugins/test_dashboard_bootstrap_plugin.py", "nightly"),
        ("datus/agent/node/semantic_modeling_agentic_node.py", "nightly and not product_e2e"),
    ],
)
def test_targeted_service_selection_keeps_dashboard_product_cases(path, expected):
    from ci.harness.test_plan import impact_plan

    plan = impact_plan([path])
    groups = ["Product E2E Nightly Tests", *plan["nightly_groups"]]
    group_filter = "^(" + "|".join(re.escape(group) for group in groups) + ")$"
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")
    assignment = script.index('    DASHBOARD_MARK_EXPR="nightly"')
    start = script.rfind("\n  if ", 0, assignment)
    end = script.index("\n  fi", assignment) + len("\n  fi")
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'DASHBOARD_MARK_EXPR="nightly and not product_e2e"\n'
            + script[start:end]
            + '\nprintf "%s" "$DASHBOARD_MARK_EXPR"',
        ],
        env={**os.environ, "NIGHTLY_GROUP_FILTER": group_filter},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("targeted", [True, False])
@pytest.mark.parametrize("skip", [False, True, "setup"])
def test_targeted_group_records_executed_pytest_results(tmp_path, targeted, skip, wrapped):
    source = tmp_path / "test_product.py"
    source.write_text(
        "import pytest\n@pytest.fixture\ndef ready(): pytest.skip('unavailable')\ndef test_product(ready): pass\n"
        if skip == "setup"
        else "import pytest\ndef test_product(): " + ('pytest.skip("unavailable")\n' if skip else "assert 2 + 2 == 4\n")
    )
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    reports = tmp_path / "reports"
    reports.mkdir()
    env = {
        **os.environ,
        "REPO_ROOT": str(REPO_ROOT),
        "PRODUCT_EXECUTION_DIR": str(reports) if targeted else "",
        "NIGHTLY_MANIFEST_FILE": str(tmp_path / "manifest.json"),
        "NIGHTLY_HOME": str(tmp_path / "home"),
        "NIGHTLY_PROJECT_ROOT": str(tmp_path / "workspace"),
        "GAUSSDB_COMPOSE": "gaussdb-compose.yml",
        "RUNNER_TEMP": str(tmp_path),
        "NIGHTLY_PYTEST_BASETEMP": str(tmp_path / "collection"),
        "LOG_FILE": str(tmp_path / "nightly.log"),
        "NIGHTLY_TRACE_REFERENCES_FILE": str(tmp_path / "traces.jsonl"),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    env.pop("PYTEST_ADDOPTS", None)
    harness = "\n".join(
        [
            "set -uo pipefail",
            "test_exit_code=0",
            "log() { :; }",
            "utc_now() { echo now; }",
            "nightly_trace_expected_for_group() { return 1; }",
            "manifest_record_collection() { :; }",
            "manifest_record_suite() { :; }",
            "manifest_update() { :; }",
            "compose_project_name() { echo nightly-gaussdb; }",
            'compose_cmd() { printf "test CA" > "$5"; }',
            'cleanup_gaussdb_tls_host_artifacts() { if [ -n "${GAUSSDB_TLS_HOST_DIR:-}" ]; then rm -rf "$GAUSSDB_TLS_HOST_DIR"; fi; }',
            'run_with_agent_home() { shift 2; "$@"; }',
            _bash_function_source("run_gaussdb_adapter_tests"),
            _bash_function_source("command_contains_pytest"),
            _bash_function_source("collect_pytest_suite"),
            _bash_function_source("run_logged_unfiltered"),
            'run_logged_unfiltered "Semantic Modeling Product Tests" '
            + ("run_gaussdb_adapter_tests " if wrapped else "")
            + '"$1" -m pytest "$2" -q',
            'exit "$test_exit_code"',
        ]
    )
    result = subprocess.run(
        ["bash", "-c", harness, "product-group", sys.executable, str(source)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == (1 if skip else 0), result.stdout + result.stderr
    execution_dir = reports if targeted else tmp_path / "manifest.json.execution"
    report = json.loads((execution_dir / "Semantic_Modeling_Product_Tests.json").read_text())
    assert report["collected"] == ["test_product.py::test_product"]
    assert report["executed"] == ([] if skip == "setup" else ["test_product.py::test_product"])
    assert report["exit_code"] == (1 if skip else 0)
    assert report["outcomes"] == {"test_product.py::test_product": "skipped" if skip else "passed"}
    detail = report["case_details"]["test_product.py::test_product"]
    assert detail["duration_seconds"] > 0
    # Skipped cases carry the unavailable reason; passing cases carry no skip reason.
    assert ("unavailable" in detail.get("skip_reason", "")) is bool(skip)


def test_nightly_preserves_checkout_packages_after_locked_sync():
    workflow = WORKFLOW.read_text(encoding="utf-8")

    assert 'UV_NO_SYNC: "1"' in workflow
    assert "uv sync --locked" in workflow
    assert "uv run --no-sync python ci/verify_nightly_adapter_sources.py" in workflow
    assert "uv pip check" in workflow
    assert "uv run --no-sync playwright install chromium" in workflow
    # System packages come from apt only when Chromium cannot launch, so a broken
    # dpkg state on the self-hosted runner does not fail every nightly.
    fallback = workflow.index("if ! uv run --no-sync python -c")
    assert workflow.index("uv run --no-sync playwright install-deps chromium") > fallback


@pytest.mark.parametrize("force", [None, "1", "0"])
@pytest.mark.parametrize("verify,ca_cert", [("true", "/runner/private-ca.pem"), ("false", None)])
def test_nightly_clickhouse_profile_matches_selected_endpoint(force, verify, ca_cert):
    """Forced compose runs use HTTP; explicit external profiles retain TLS settings."""
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")
    start = script.index('if [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ]; then')
    end = script.index("\nfi\n", start) + len("\nfi\n")
    profile = {
        "CLICKHOUSE_HOST": "clickhouse.example.com",
        "CLICKHOUSE_PORT": "18443",
        "CLICKHOUSE_USER": "tls_user",
        "CLICKHOUSE_PASSWORD": "test_password",
        "CLICKHOUSE_DATABASE": "analytics",
        "CLICKHOUSE_PROTOCOL": "https",
        "CLICKHOUSE_VERIFY": verify,
        "CLICKHOUSE_CA_CERT": ca_cert,
    }
    environment = {"PATH": os.defpath, **{key: value for key, value in profile.items() if value is not None}}
    if force is not None:
        environment["NIGHTLY_FORCE_ADAPTER_ENV"] = force
    environment["CLICKHOUSE_HTTP_HOST_PORT"] = "38123"
    harness = f"""set -eu
{script[start:end]}
"$1" - <<'PY'
import json
import os
print(json.dumps({{key: os.environ.get(key) for key in {tuple(profile)!r}}}))
PY
"""
    result = subprocess.run(
        ["bash", "-c", harness, "nightly-profile-test", sys.executable],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    expected = profile
    if force != "0":
        expected = {
            "CLICKHOUSE_HOST": "127.0.0.1",
            "CLICKHOUSE_PORT": "38123",
            "CLICKHOUSE_USER": "default_user",
            "CLICKHOUSE_PASSWORD": "default_test",
            "CLICKHOUSE_DATABASE": "default_test",
            "CLICKHOUSE_PROTOCOL": None,
            "CLICKHOUSE_VERIFY": None,
            "CLICKHOUSE_CA_CERT": None,
        }
    assert json.loads(result.stdout) == expected


@pytest.mark.parametrize("force", [None, "1", "0"])
@pytest.mark.parametrize("verify,ca_cert", [("true", "/runner/private-ca.pem"), ("false", None)])
def test_nightly_trino_profile_matches_selected_endpoint(force, verify, ca_cert):
    """Forced compose runs use HTTP; explicit external profiles retain TLS settings."""
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")
    start = script.index('if [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ]; then')
    end = script.index("\nfi\n", start) + len("\nfi\n")
    profile = {
        "TRINO_HOST": "trino.example.com",
        "TRINO_PORT": "18443",
        "TRINO_USER": "tls_user",
        "TRINO_PASSWORD": "test_password",
        "TRINO_HTTP_SCHEME": "https",
        "TRINO_VERIFY": verify,
        "TRINO_CA_CERT": ca_cert,
    }
    environment = {"PATH": os.defpath, **{key: value for key, value in profile.items() if value is not None}}
    if force is not None:
        environment["NIGHTLY_FORCE_ADAPTER_ENV"] = force
    environment["TRINO_HOST_PORT"] = "38123"
    harness = f"""set -eu
{script[start:end]}
"$1" - <<'PY'
import json
import os
print(json.dumps({{key: os.environ.get(key) for key in {tuple(profile)!r}}}))
PY
"""
    result = subprocess.run(
        ["bash", "-c", harness, "nightly-profile-test", sys.executable],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    expected = profile
    if force != "0":
        expected = {
            "TRINO_HOST": "127.0.0.1",
            "TRINO_PORT": "38123",
            "TRINO_USER": "trino",
            "TRINO_PASSWORD": "",
            "TRINO_HTTP_SCHEME": "http",
            "TRINO_VERIFY": None,
            "TRINO_CA_CERT": None,
        }
    assert json.loads(result.stdout) == expected


def test_nightly_feishu_notification_drains_response_and_has_timeout():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    notification = workflow.split("- name: Send Feishu notification", maxsplit=1)[1]

    assert "await new Promise((resolve, reject)" in notification
    assert "res.on('data'," in notification
    assert "res.on('end'" in notification
    assert "JSON.parse(body)" in notification
    assert "res.statusCode !== 200 || code !== 0" in notification
    assert notification.count("https.request(") == 1
    assert "req.setTimeout(10_000" in notification


def test_nightly_kb_cache_tracks_all_adapter_checkouts():
    workflow = WORKFLOW.read_text(encoding="utf-8")

    for repo in (
        "external/datus-db-adapters",
        "external/datus-bi-adapters",
        "external/datus-scheduler-adapters",
        "external/datus-storage-adapters",
    ):
        assert repo in workflow

    assert 'git -C "$repo" rev-parse HEAD' in workflow
    assert "kb-v6-datus_agent_nightly" in workflow


def test_nightly_installs_storage_packages_from_latest_checkout():
    workflow = WORKFLOW.read_text(encoding="utf-8")

    assert "repository: Datus-ai/datus-storage-adapters" in workflow
    assert "ref: main" in workflow
    assert "path: external/datus-storage-adapters" in workflow
    for package_name, package_path in (
        ("datus-storage-base", "./external/datus-storage-adapters/datus-storage-base"),
        ("datus-storage-postgresql", '"./external/datus-storage-adapters/datus-storage-postgresql[dev]"'),
    ):
        assert f"--reinstall-package {package_name}" in workflow
        assert package_path in workflow


def test_nightly_installs_p0_plugins_only_through_managed_store():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "repository: Datus-ai/Datus-Plugins" in workflow
    assert "path: external/Datus-Plugins" in workflow
    assert "external/datus-sql-policies" not in workflow
    install_block = workflow.split("- name: Install dependencies", maxsplit=1)[1].split("- name:", maxsplit=1)[0]
    assert "datus-sql-policies" not in install_block
    assert "./external/Datus-Plugins/datus-superset-plugin" not in install_block
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")
    assert "EXTERNAL_REPOS_ROOT" in next(line for line in script.splitlines() if line.startswith("export LOG_FILE"))


@pytest.mark.parametrize(
    ("schedule_key", "group", "base", "weekly", "only"),
    [
        ("nightly-2026-11-29", "", "", True, False),
        ("nightly-2026-11-30", "", "", False, False),
        ("", "", "", False, False),
        ("", "Databricks SQL Warehouse", "", True, True),
        ("nightly-2026-11-29", "Trino Adapter Tests", "", False, False),
        ("nightly-2026-11-29", "Databricks SQL Warehouse", "main", False, False),
    ],
)
def test_weekly_databricks_selection(tmp_path, schedule_key, group, base, weekly, only):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["run-nightly"]["steps"]
    selector = next(step["run"] for step in steps if step.get("id") == "weekly")
    output = tmp_path / "outputs"
    subprocess.run(
        [sys.executable, "-c", selector],
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "SCHEDULE_KEY": schedule_key,
            "NIGHTLY_GROUP_FILTER": group,
            "PRODUCT_TEST_BASE_REF": base,
        },
        check=True,
        timeout=10,
    )
    assert output.read_text().splitlines() == [
        f"databricks={str(weekly).lower()}",
        f"warehouse_only={str(only).lower()}",
    ]


def test_nightly_consumes_policy_releases_without_native_build_jobs():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert set(workflow["jobs"]) == {"run-nightly"}
    steps = workflow["jobs"]["run-nightly"]["steps"]
    release = next(step for step in steps if step.get("id") == "policy_release")
    assert release["env"]["GH_TOKEN"] == "${{ secrets.RELEASE_BOT_TOKEN }}"
    assert release["env"]["POLICY_RELEASE"] == "${{ inputs.policy_release }}"
    assert '--release "$POLICY_RELEASE"' in release["run"]
    assert 'mktemp -d "$RUNNER_TEMP/datus-policy-release.XXXXXX"' in release["run"]
    assert not any("rust-toolchain" in step.get("uses", "") for step in steps)
    assert not any("cargo " in step.get("run", "") or "maturin" in step.get("run", "") for step in steps)
    upload = next(step for step in steps if step.get("name") == "Upload test results")
    assert "${{ env.DATUS_SQL_POLICY_RECEIPT }}" in upload["with"]["path"]
    assert ".whl" not in upload["with"]["path"]
    cleanup = next(step for step in steps if step.get("name") == "Clean up policy Release workspace")
    assert cleanup["if"] == "always()"
    assert steps.index(upload) < steps.index(cleanup)
    assert "DATUS_SQL_POLICY_WORK" in cleanup["run"]


def test_nightly_policy_release_tooling_comes_from_the_workflow_revision():
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["run-nightly"]["steps"]
    checkout = next(step for step in steps if step.get("name") == "Checkout Nightly policy release tooling")
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    assert checkout["with"]["sparse-checkout-cone-mode"] is False
    assert set(checkout["with"]["sparse-checkout"].splitlines()) == {
        "ci/sql_policy_release.py",
        "ci/sql_policy_probe.py",
    }
    prepare = next(step for step in steps if step.get("id") == "policy_release")
    assert ".venv/bin/python .nightly-workflow/ci/sql_policy_release.py" in prepare["run"]


@pytest.mark.parametrize("status", [0, 1])
def test_nightly_runs_the_checkout_and_preserves_status_and_diagnostics(tmp_path, status):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["run-nightly"]["steps"]
    run = next(step for step in steps if step.get("name") == "Run nightly tests")
    upload = next(step for step in steps if step.get("name") == "Upload test results")
    (tmp_path / "ci").mkdir()
    runner = tmp_path / "ci/run-nightly-tests.sh"
    runner.write_text(
        f"#!/bin/bash\nmkdir -p test-results/mcp\necho diagnostics > test-results/mcp/stderr.log\nexit {status}\n"
    )
    runner.chmod(0o755)
    result = subprocess.run(
        ["bash", "-e", "-c", run["run"]],
        cwd=tmp_path,
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == status, result.stdout + result.stderr
    assert (tmp_path / "test-results/mcp/stderr.log").read_text() == "diagnostics\n"
    assert "test-results/mcp/" in upload["with"]["path"]


def test_nightly_installs_new_database_adapters_from_latest_checkout():
    workflow = WORKFLOW.read_text(encoding="utf-8")

    for package_name in (
        "datus-doris",
        "datus-hologres",
        "datus-oracle",
        "datus-gaussdb",
        "datus-tidb",
        "datus-dws",
        "datus-hana",
    ):
        assert f"--reinstall-package {package_name}" in workflow
        assert f"./external/datus-db-adapters/{package_name}" in workflow


def test_nightly_runs_postgresql_storage_adapter_tests_from_checkout():
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")

    assert 'STORAGE_ADAPTERS_ROOT="$(default_repo_root' in script
    assert 'run_logged "PostgreSQL Storage Adapter Tests" run_postgresql_storage_tests env' in script
    assert 'uv run --no-sync pytest "$STORAGE_ADAPTERS_ROOT/datus-storage-postgresql/tests"' in script
    assert '"PostgreSQL Storage Adapter Tests"' in script.split("DOCKER_GROUPS=(", maxsplit=1)[1]


@pytest.mark.parametrize(("run_id", "expected"), [("ci-run", "true"), ("", "false")])
def test_storage_adapter_uses_run_scoped_cleanup_only_with_a_run_id(run_id, expected):
    wrapper = _bash_function_source("run_postgresql_storage_tests")
    result = subprocess.run(
        [
            "bash",
            "-c",
            wrapper + "\n" + """run_postgresql_storage_tests bash -c 'echo "$TESTCONTAINERS_RYUK_DISABLED"; exit 7'""",
        ],
        env={**os.environ, "DATUS_TEST_RUN_ID": run_id, "TESTCONTAINERS_RYUK_DISABLED": "false"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 7
    assert result.stdout.strip() == expected


def test_nightly_product_suites_keep_required_cases_without_reruns_or_skips():
    from ci.harness.test_plan import covers, load_map
    from ci.sql_policy_gate import NODEIDS as policy_nodeids

    required = {
        "Core Acceptance Tests": load_map()["execution"]["core_nodeids"],
        "Core Real Model Tests": [
            "tests/integration/agent/test_core_live.py::test_question_is_answered_with_real_sql",
            "tests/integration/agent/test_core_live.py::test_followup_keeps_the_original_question",
            "tests/integration/agent/test_core_live.py::test_sql_node_returns_an_executable_query",
        ],
        "PostgreSQL Agent Storage Tests": [
            "tests/integration/storage/test_postgresql_semantic_kb.py::test_postgresql_semantic_kb_reconcile_is_idempotent",
            "tests/integration/storage/test_postgresql_feedback_store.py::test_postgresql_feedback_storage_write_read_update_and_delete",
        ],
        "SQL Policy Plugin Tests": policy_nodeids,
        "Semantic Modeling Product Tests": [
            "tests/integration/agent/test_semantic_modeling_agentic.py::test_semantic_modeling_authors_one_queryable_dosi_model_with_real_llm",
        ],
        "Superset Product Tests": next(
            entry["required_targets"]
            for entry in load_map()["execution"]["impact_rules"]
            if entry["id"] == "superset-plugin"
        ),
    }
    script = NIGHTLY_SCRIPT.read_text()
    for group, nodeids in required.items():
        commands = [
            shlex.split(line)
            for line in script.splitlines()
            if line.lstrip().startswith(("run_logged ", "run_compose_suite ")) and f'"{group}"' in line
        ]
        assert commands, group
        for command in commands:
            assert "--fail-on-skip" in command
            assert "DATUS_TEST_LAYER=nightly" in command
            assert "--reruns" not in command
            for nodeid in nodeids:
                assert any(covers(target, nodeid) for target in command), (group, nodeid)
    assert "p0_plan" not in script


@pytest.mark.parametrize(
    "group_filter, workers, expected_workers",
    [("", None, "2"), ("^Full Unit Tests$", "3", "3")],
)
def test_nightly_unit_selection_and_worker_limit(group_filter, workers, expected_workers):
    script = NIGHTLY_SCRIPT.read_text()
    start = script.index("UNIT_TEST_TARGETS=(")
    end = script.index("\n", script.index('run_logged "Full Unit Tests"', start))
    command = "\n".join(
        [_bash_function_source("should_run_group"), 'run_logged() { printf "%s\\n" "$@"; }', script[start:end]]
    )
    env = {
        **os.environ,
        "UNIT_TEST_HOME": "/tmp/unit-home",
        "UNIT_TEST_PROJECT_ROOT": "/tmp/unit-workspace",
        "NIGHTLY_GROUP_FILTER": group_filter,
    }
    env.pop("NIGHTLY_UNIT_WORKERS", None)
    if workers is not None:
        env["NIGHTLY_UNIT_WORKERS"] = workers
    result = subprocess.run(
        ["bash", "-eu", "-c", command],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    args = result.stdout.splitlines()
    assert args[args.index("-n") + 1] == expected_workers
    assert "tests/unit_tests/" in args
    if group_filter:
        assert "--deselect" not in args
    else:
        assert args[args.index("--deselect") + 1] == (
            "tests/unit_tests/tools/registry/test_capabilities.py::test_generated_catalog_matches_source"
        )


def test_nightly_filter_requires_a_matching_group():
    harness = "\n".join(
        [
            "set -uo pipefail",
            f'REPO_ROOT="{REPO_ROOT}"',
            "LOG_FILE=/dev/null",
            'NIGHTLY_GROUP_FILTER="$1"',
            _bash_function_source("validate_nightly_group_filter"),
            "validate_nightly_group_filter",
        ]
    )
    for pattern, expected in [("^Core ", 0), ("^DOES_NOT_EXIST$", 1), ("[", 1)]:
        result = subprocess.run(
            ["bash", "-c", harness, "filter", pattern],
            cwd=REPO_ROOT,
            env={**os.environ, "UV_NO_SYNC": "1"},
            capture_output=True,
            text=True,
        )
        assert result.returncode == expected, result.stderr


def test_nightly_tracebacks_do_not_publish_local_credentials():
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")

    pytest_addopts = [line for line in script.splitlines() if 'export PYTEST_ADDOPTS="' in line]
    assert len(pytest_addopts) == 2
    assert all("--no-showlocals" in line for line in pytest_addopts)


def test_release_candidate_runs_smoke_without_repeating_nightly():
    nightly = WORKFLOW.read_text(encoding="utf-8")
    release = RELEASE_CANDIDATE_WORKFLOW.read_text(encoding="utf-8")

    assert "workflow_call:" in nightly
    assert "\npermissions:\n  contents: read\n" in nightly
    assert "DATUS_AGENT_REF: ${{ inputs.datus_agent_ref || github.ref_name }}" in nightly
    assert "NIGHTLY_GROUP_FILTER: ${{ inputs.nightly_group_filter || '' }}" in nightly

    candidate = yaml.safe_load(release)
    assert set(candidate["jobs"]) == {"package-smoke"}
    assert "RELEASE_BOT_TOKEN" not in release
    assert "test_profile:" not in nightly
    assert "candidate_artifact:" not in nightly
    assert "requirements-p0" not in nightly
    for workflow_name, job_name in (
        ("prepare-release.yml", "release-candidate-validation"),
        ("publish-release.yml", "validate-candidate"),
    ):
        workflow = yaml.safe_load((REPO_ROOT / ".github/workflows" / workflow_name).read_text(encoding="utf-8"))
        validation = workflow["jobs"][job_name]
        assert validation["uses"] == "./.github/workflows/release-candidate.yml"
        assert "secrets" not in validation


def test_every_adapter_suite_is_excluded_from_the_main_nightly_run():
    """An adapter suite with its own compose lifecycle must be excluded from the
    generic nightly command, or it runs a second time with no container up and
    fails on connection rather than skipping."""
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")
    exclude_blocks = [
        script.split(f"{name}=(", maxsplit=1)[1].split(")", maxsplit=1)[0]
        for name in ("NIGHTLY_DEDICATED_SUITE_DESELECTS", "NIGHTLY_OPTIONAL_CLOUD_IGNORES")
    ]

    pattern = r"tests/integration/adapters/test_\w+\.py"
    excluded = set(re.findall(pattern, "\n".join(exclude_blocks)))
    referenced = set(re.findall(pattern, script))

    assert referenced <= excluded, f"adapter suites missing an exclusion: {sorted(referenced - excluded)}"


@pytest.mark.parametrize("group", ["Main Nightly Tests", "Product E2E Nightly Tests", "Provider Health Tests"])
def test_strict_broad_collection_excludes_unprovisioned_cloud_acceptance(tmp_path, group):
    """Use the runner's actual exclusion arguments before pytest imports opt-in modules."""
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")
    command = next(line for line in script.splitlines() if line.startswith("run_") and f'"{group}"' in line)
    assert '"${NIGHTLY_OPTIONAL_CLOUD_IGNORES[@]}"' in command
    declaration = re.search(r"^NIGHTLY_OPTIONAL_CLOUD_IGNORES=\([^)]*\)", script, re.MULTILINE)[0]
    cloud_dir = tmp_path / "tests/integration/adapters"
    cloud_dir.mkdir(parents=True)
    for module in ("test_snowflake_secrets.py", "test_databricks.py"):
        shutil.copyfile(REPO_ROOT / "tests/integration/adapters" / module, cloud_dir / module)
    (tmp_path / "tests/integration/test_ready.py").write_text("def test_ready():\n    assert True\n")
    result = subprocess.run(
        [
            "bash",
            "-c",
            declaration + '\n"$1" -m pytest tests/integration "${NIGHTLY_OPTIONAL_CLOUD_IGNORES[@]}" '
            "--noconftest -c /dev/null --collect-only -q",
            "cloud-collection",
            sys.executable,
        ],
        cwd=tmp_path,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(REPO_ROOT),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "DATUS_STRICT_NIGHTLY_REQUIREMENTS": "1",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_ready.py::test_ready" in result.stdout
    assert "1 test collected" in result.stdout


def test_nightly_runs_doris_agent_contract_from_checkout():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")

    assert 'echo "ADAPTERS_DORIS=1" >> $GITHUB_ENV' in workflow
    assert 'echo "DORIS_QUERY_HOST_PORT=29031" >> $GITHUB_ENV' in workflow
    assert 'echo "DORIS_HTTP_HOST_PORT=28031" >> $GITHUB_ENV' in workflow
    assert 'DORIS_COMPOSE="${DORIS_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-doris/docker-compose.yml}"' in script
    # The db-adapters compose file runs the all-in-one image as a single
    # `doris` service; waiting on the retired `doris-fe`/`doris-be` names
    # aborts the suite before pytest starts.
    assert 'run_compose_suite "Doris Adapter Tests" "$DORIS_COMPOSE" "doris:600" --' in script
    assert 'uv run --no-sync python "$DB_ADAPTERS_ROOT/datus-doris/scripts/wait_for_doris.py"' in script
    assert 'wait_for_doris_client_readiness "${DORIS_READY_TIMEOUT:-600}"' in script
    assert 'wait_for_tcp_readiness "Doris"' not in script
    assert "tests/integration/adapters/test_doris.py" in script


def test_nightly_runs_tidb_agent_contract_from_checkout():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")

    assert 'echo "ADAPTERS_TIDB=1" >> $GITHUB_ENV' in workflow
    assert 'echo "TIDB_HOST_PORT=24000" >> $GITHUB_ENV' in workflow
    assert 'TIDB_COMPOSE="${TIDB_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-tidb/docker-compose.yml}"' in script
    # One container: the adapter's compose runs TiDB's built-in unistore engine.
    assert 'run_compose_suite "TiDB Adapter Tests" "$TIDB_COMPOSE" "tidb:120" --' in script
    # Assert the whole readiness call, not just the function name: a wrong port
    # or path would still satisfy a fragment search.
    assert (
        'wait_for_http_readiness "TiDB" "http://${TIDB_HOST:-127.0.0.1}:${TIDB_STATUS_HOST_PORT:-20080}/status" 300'
    ) in script
    assert "tests/integration/adapters/test_tidb.py" in script
    assert '"TiDB Adapter Tests"' in script.split("COMPOSE_GROUPS=(", maxsplit=1)[1]


def test_nightly_runs_gaussdb_agent_contract_from_checkout():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    script = NIGHTLY_SCRIPT.read_text(encoding="utf-8")

    assert 'echo "ADAPTERS_GAUSSDB=1" >> $GITHUB_ENV' in workflow
    assert 'GAUSSDB_COMPOSE="${GAUSSDB_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-gaussdb/docker-compose.yml}"' in script
    assert 'run_compose_suite "GaussDB Adapter Tests" "$GAUSSDB_COMPOSE" "gaussdb:600"' in script
    assert "tests/integration/adapters/test_gaussdb.py" in script
    assert '"GaussDB Adapter Tests"' in script.split("COMPOSE_GROUPS=(", maxsplit=1)[1]


def test_doris_readiness_failure_is_logged_and_propagated(tmp_path):
    log_file = tmp_path / "nightly.log"
    function_source = _bash_function_source("wait_for_doris_client_readiness")
    harness = f"""
set -u
set -o pipefail
test_exit_code=0
uv() {{
  printf 'uv_args=%s\n' "$*"
  echo "simulated Doris readiness failure"
  return 23
}}
{function_source}
wait_for_doris_client_readiness 17
readiness_status=$?
printf 'readiness_status=%s test_exit_code=%s\n' "$readiness_status" "$test_exit_code"
"""

    result = subprocess.run(
        ["bash", "-c", harness],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "DB_ADAPTERS_ROOT": str(tmp_path / "db-adapters"),
            "LOG_FILE": str(log_file),
        },
    )

    assert "readiness_status=23 test_exit_code=23" in result.stdout
    assert "--timeout 17" in result.stdout
    assert "simulated Doris readiness failure" in log_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", [False, True])
def test_trino_readiness_uses_adapter_and_propagates_failure(tmp_path, failure):
    source = _bash_function_source("wait_for_trino_client_readiness")
    uv = tmp_path / "uv"
    uv.write_text(f"#!/bin/sh\nprintf 'uv_args=%s\\n' \"$*\"\nexit {23 if failure else 0}\n")
    uv.chmod(0o755)
    harness = f"""
set -u
set -o pipefail
test_exit_code=0
log() {{ :; }}
sleep() {{ SECONDS=1000; }}
{source}
wait_for_trino_client_readiness 2
status=$?
printf 'status=%s test_exit_code=%s\n' "$status" "$test_exit_code"
"""
    log_file = tmp_path / "nightly.log"
    result = subprocess.run(
        ["bash", "-c", harness],
        check=True,
        capture_output=True,
        text=True,
        env={
            "PATH": os.pathsep.join([str(tmp_path), str(Path(sys.executable).parent), os.defpath]),
            "LOG_FILE": str(log_file),
            "RUNNER_TEMP": str(tmp_path),
        },
    )
    expected = 1 if failure else 0
    assert f"status={expected} test_exit_code={expected}" in result.stdout
    probe = next(tmp_path.glob("datus-trino-readiness-*.log")).read_text()
    assert "uv_args=run --no-sync python -" in probe
    assert "TrinoConnector(config_from_env())" in probe
    source = _bash_function_source("wait_for_compose_client_readiness")
    trino_case = source.split('"Trino Adapter Tests")', 1)[1].split(";;", 1)[0]
    assert "wait_for_trino_client_readiness 300" in trino_case


def test_trino_readiness_deadline_stops_stalled_probe_and_child(tmp_path):
    """A stalled driver cannot outlive the deadline or leave its child running."""
    uv = tmp_path / "uv"
    pids = tmp_path / "probe-pids.json"
    # Keep probe setup cheap so the one-second budget measures cancellation,
    # rather than a second interpreter's cold startup under parallel coverage.
    uv.write_text('#!/bin/sh\nset -eu\nsleep 30 &\nprintf "[%s,%s]" "$$" "$!" > "$TRINO_PROBE_PIDS"\nwait\n')
    uv.chmod(0o755)
    source = _bash_function_source("wait_for_trino_client_readiness")
    harness = f"""
set -u
set -o pipefail
test_exit_code=0
log() {{ :; }}
{source}
wait_for_trino_client_readiness 1
status=$?
printf 'status=%s test_exit_code=%s\n' "$status" "$test_exit_code"
"""
    started = time.monotonic()
    process = subprocess.Popen(
        ["bash", "-c", harness],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env={
            "PATH": os.pathsep.join([str(tmp_path), str(Path(sys.executable).parent), os.defpath]),
            "LOG_FILE": str(tmp_path / "nightly.log"),
            "RUNNER_TEMP": str(tmp_path),
            "TRINO_PROBE_PIDS": str(pids),
        },
    )
    owned_pids = []
    try:
        stdout, stderr = process.communicate(timeout=8)
        assert process.returncode == 0, stderr
        assert "status=1 test_exit_code=1" in stdout
        assert "exceeded the remaining deadline" in stdout
        assert time.monotonic() - started < 5
        owned_pids = json.loads(pids.read_text())
        assert len(owned_pids) == 2
        for pid in owned_pids:
            state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
            assert not state.stdout.strip() or state.stdout.strip().startswith("Z"), (
                f"probe process still running: {pid}"
            )
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        # Also clean up when a regression leaves the separately grouped probe alive.
        if pids.exists():
            for pid in json.loads(pids.read_text()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.parametrize(
    "binding,expected,port",
    [("127.0.0.1:38301", 0, "38301"), ("127.0.0.1:0", 1, ""), ("0.0.0.0:38301", 1, ""), ("", 1, "")],
)
def test_trino_uses_only_its_compose_published_port(binding, expected, port):
    harness = """
set -eu
TRINO_COMPOSE=trino.yml
AIRFLOW_COMPOSE=airflow.yml
TRINO_HOST_PORT=0
log() { :; }
compose_project_name() { echo current-project; }
manifest_record_compose_project() { :; }
docker_compose() {
  [ "$*" = "-p current-project -f trino.yml port trino 8080" ]
  [ "$TRINO_HOST_PORT" = "127.0.0.1:0" ]
  printf '%s' "$BINDING"
}
""" + "\n".join(_bash_function_source(name) for name in ("compose_cmd", "resolve_trino_published_port"))
    result = subprocess.run(
        ["bash", "-c", harness + '\nresolve_trino_published_port\nprintf "%s" "$TRINO_PORT"'],
        env={"PATH": os.defpath, "BINDING": binding},
        text=True,
        capture_output=True,
    )
    assert result.returncode == expected, result.stderr
    assert result.stdout == port


def test_nightly_isolates_starrocks_storage_only_for_its_own_compose():
    override = REPO_ROOT / "ci/nightly-starrocks.compose.yml"
    harness = """
set -eu
AIRFLOW_COMPOSE=airflow.yml
STARROCKS_COMPOSE=starrocks.yml
docker_compose() { printf '%s\\n' "$*"; }
""" + _bash_function_source("compose_cmd")
    result = subprocess.run(
        ["bash", "-c", harness + "\ncompose_cmd sr starrocks.yml up -d\ncompose_cmd db mysql.yml up -d"],
        env={"PATH": os.defpath, "REPO_ROOT": str(REPO_ROOT)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        f"-p sr -f starrocks.yml -f {override} up -d",
        "-p db -f mysql.yml up -d",
    ]
    service = yaml.safe_load(override.read_text())["services"]["starrocks"]
    assert "tmpfs" not in service  # A separate tmpfs entry collides with the adapter volume.
    assert service["volumes"] == [
        {"type": "tmpfs", "target": "/data/deploy/starrocks/be/storage", "tmpfs": {"size": 2 * 1024**3}}
    ]


def test_trino_uses_auto_allocation_when_preferred_loopback_port_is_occupied():
    import socket

    harness = """
set -eu
test_exit_code=0
NIGHTLY_FORCE_ADAPTER_ENV=1
should_run_group() { return 0; }
utc_now() { echo now; }
log() { :; }
compose_project_name() { echo current; }
compose_host_port_specs() { :; }
manifest_record_compose_project() { :; }
manifest_record_suite() { :; }
compose_down() { :; }
check_compose_host_ports_available() { :; }
compose_up() { printf 'selected:%s' "$TRINO_HOST_PORT"; return 1; }
finish_compose_suite() { :; }
LOG_FILE=/dev/null
"""
    harness += _bash_function_source("can_bind_host_port") + _bash_function_source("run_compose_suite")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        result = subprocess.run(
            ["bash", "-c", harness + '\nrun_compose_suite "Trino Adapter Tests" trino.yml trino:300 -- true'],
            env={"PATH": os.defpath, "TRINO_HOST_PORT": str(listener.getsockname()[1])},
            capture_output=True,
            text=True,
            check=True,
        )
    assert "selected:0" in result.stdout
