import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def _find_node_executable() -> str:
    if node := shutil.which("node"):
        return node

    search_roots = []
    for env_name in ("GITHUB_WORKSPACE", "RUNNER_TEMP"):
        if value := os.environ.get(env_name):
            search_roots.extend(Path(value).resolve().parents)

    for root in search_roots:
        externals_dir = root / "externals"
        for candidate in externals_dir.glob("node*/bin/node"):
            if candidate.is_file():
                return str(candidate)

    pytest.fail("node executable is required to test the nightly Feishu formatter")


@pytest.mark.component
@pytest.mark.parametrize(
    "exit_code,policy_result,expected",
    [
        ("0", "success", "PASSED"),
        ("0", "failure", "FAILED"),
        ("0", "skipped", "FAILED"),
        ("1", "success", "FAILED"),
        ("", "success", "FAILED"),
        ("0", "cancelled", "FAILED"),
        ("0", "", "FAILED"),
    ],
)
def test_nightly_notification_requires_verified_policy_release(exit_code, policy_result, expected):
    module = str(REPO_ROOT / "ci/format-nightly-feishu-report.js")
    script = (
        f"const {{nightlyStatus}} = require({json.dumps(module)}); "
        f"console.log(nightlyStatus({json.dumps(exit_code)}, {json.dumps(policy_result)}));"
    )
    result = subprocess.run([_find_node_executable(), "-e", script], check=True, capture_output=True, text=True)
    assert result.stdout.strip() == expected


@pytest.mark.component
@pytest.mark.parametrize(
    "exit_code,policy_result,test_outcome,cleanup_outcome,warehouse_only,job_status,expected",
    [
        ("0", "success", "success", "success", False, "success", "PASSED"),
        ("1", "success", "success", "success", False, "success", "FAILED"),
        ("", "success", "success", "success", False, "success", "FAILED"),
        *[
            ("0", "success", outcome, "success", False, "success", "FAILED")
            for outcome in ("failure", "cancelled", "skipped", "")
        ],
        *[
            ("0", "success", "success", outcome, False, "success", "FAILED")
            for outcome in ("failure", "cancelled", "skipped", "")
        ],
        *[
            ("0", outcome, "success", "success", False, "success", "FAILED")
            for outcome in ("failure", "cancelled", "skipped", "")
        ],
        ("", "success", "skipped", "success", True, "success", "PASSED"),
        ("", "success", "skipped", "success", True, "failure", "FAILED"),
    ],
)
def test_workflow_notification_requires_test_and_cleanup_step_success(
    exit_code, policy_result, test_outcome, cleanup_outcome, warehouse_only, job_status, expected
):
    """Execute the deployed caller's status decision without sending a webhook."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/run-nightly.yml").read_text())
    steps = workflow["jobs"]["run-nightly"]["steps"]
    cleanup = next(step for step in steps if step["name"] == "Stop nightly services")
    notification = next(step for step in steps if step["name"] == "Send Feishu notification")
    deployed_script = notification["with"]["script"]
    start = deployed_script.index("const policyResult =")
    end = deployed_script.index("const today =", start)
    status_script = textwrap.dedent(deployed_script[start:end])
    values = {
        "job.status": job_status,
        "steps.weekly.outputs.databricks": str(warehouse_only).lower(),
        "steps.weekly.outputs.warehouse_only": str(warehouse_only).lower(),
        "steps.databricks_tests.outcome": "success" if warehouse_only else "skipped",
        "steps.policy_release.outcome": policy_result,
        "steps.nightly_tests.outputs.test_exit_code": exit_code,
        "steps.nightly_tests.outcome": test_outcome,
        f"steps.{cleanup.get('id', 'unidentified_cleanup')}.outcome": cleanup_outcome,
    }
    for expression, value in values.items():
        status_script = status_script.replace("'${{ " + expression + " }}'", json.dumps(value))
    module = str(REPO_ROOT / "ci/format-nightly-feishu-report.js")
    script = f"const {{nightlyStatus}} = require({json.dumps(module)});\n" + status_script
    script += "\nconsole.log(testStatus);"
    result = subprocess.run([_find_node_executable(), "-e", script], check=True, capture_output=True, text=True)
    assert result.stdout.strip() == expected


def test_nightly_feishu_report_separates_blocking_failures_from_diagnostics(tmp_path):
    (tmp_path / "nightly-manifest.json").write_text(
        json.dumps(
            {
                "summary": {
                    "suite_count": 20,
                    "collected_nodeid_count": 13557,
                    "status_counts": {"failed": 3, "passed": 17},
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "nightly-failure-classification.json").write_text(
        json.dumps(
            {
                "summary": {
                    "blocking_category_counts": {
                        "credential_or_config": 1,
                        "docker_infra": 1,
                        "product_regression": 2,
                        "provider_outage": 1,
                    },
                    "category_counts": {
                        "credential_or_config": 1,
                        "docker_infra": 1,
                        "known_flaky": 2,
                        "product_regression": 2,
                        "provider_outage": 2,
                        "unknown_flaky": 4,
                    },
                },
                "findings": [
                    {
                        "blocking": True,
                        "category": "product_regression",
                        "title": "Gen Agent Tests failed",
                        "details": {"suite": "Gen Agent Tests", "exit_code": 1},
                    },
                    {
                        "blocking": True,
                        "category": "provider_outage",
                        "title": "Product E2E Nightly Tests failed",
                        "details": {"suite": "Product E2E Nightly Tests", "exit_code": 1},
                    },
                    {
                        "blocking": False,
                        "category": "known_flaky",
                        "title": "Registered rerun observed",
                        "details": {
                            "nodeid": (
                                "tests/integration/tools/test_bi_dashboard.py::"
                                "TestE2EIntegration::test_complete_workflow"
                            )
                        },
                    },
                    {
                        "blocking": False,
                        "category": "unknown_flaky",
                        "title": "Unregistered rerun observed",
                        "details": {
                            "nodeid": (
                                "tests/integration/agent/test_semantic_modeling_agentic.py::"
                                "TestGenMetricsAgentic::test_execute_stream_generates_metric"
                            )
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    script = f"""
const {{ buildNightlyFeishuMessage }} = require({json.dumps(str(REPO_ROOT / "ci/format-nightly-feishu-report.js"))});
const message = buildNightlyFeishuMessage({{
  status: 'FAILED',
  runNumber: '75',
  runUrl: 'https://example.test/run/75',
  date: '2026-05-18',
  workspace: {json.dumps(str(tmp_path))},
  logContent: '',
}});
console.log(message);
"""
    result = subprocess.run([_find_node_executable(), "-e", script], check=True, capture_output=True, text=True)
    message = result.stdout

    assert (
        "**Blocking:** credential_or_config: 1, docker_infra: 1, product_regression: 2, provider_outage: 1." in message
    )
    assert "**Diagnostics:** known_flaky: 2, provider_outage: 1, unknown_flaky: 4." in message
    assert "### Blocking Failures" in message
    assert "### Diagnostic Signals" in message
    assert "all findings" not in message
    assert "### Failure Classification" not in message


def test_nightly_feishu_report_includes_trace_diagnostics(tmp_path):
    (tmp_path / "nightly-process-diagnostics.json").write_text(
        json.dumps(
            {
                "summary": {
                    "case_count": 3,
                    "trace_reference_count": 2,
                    "trace_fetch_status_counts": {"fetched": 2, "missing_trace_reference": 1},
                    "finding_type_counts": {"failed_span": 1, "slow_span": 2},
                    "failed_span_count": 1,
                    "avg_duration_seconds": 12.5,
                    "token_usage": {"total": 100},
                }
            }
        ),
        encoding="utf-8",
    )

    script = f"""
const {{ buildNightlyFeishuMessage }} = require({json.dumps(str(REPO_ROOT / "ci/format-nightly-feishu-report.js"))});
const message = buildNightlyFeishuMessage({{
  status: 'PASSED',
  runNumber: '76',
  runUrl: 'https://example.test/run/76',
  date: '2026-05-18',
  workspace: {json.dumps(str(tmp_path))},
  logContent: '',
}});
console.log(message);
"""
    result = subprocess.run([_find_node_executable(), "-e", script], check=True, capture_output=True, text=True)
    message = result.stdout

    assert (
        "**Trace Diagnostics:** 3 expected/traced cases, 2 trace refs (fetched: 2, missing_trace_reference: 1), avg trace duration: 12.5s, total tokens: 100, failed spans: 1."
        in message
    )
    assert "**Trace Findings:** failed_span: 1, slow_span: 2." in message
