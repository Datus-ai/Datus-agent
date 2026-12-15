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
    end = deployed_script.index("const { payload,", start)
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


@pytest.mark.parametrize("partial", [False, True])
def test_nightly_feishu_report_includes_trace_diagnostics(tmp_path, partial):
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
                    "token_usage_partial": partial,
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
        "**Trace Diagnostics:** 3 trace records, 2 trace refs (fetched: 2, missing_trace_reference: 1), avg trace duration: 12.5s, total tokens: 100"
        + (" (partial)" if partial else "")
        + ", failed spans: 1."
        in message
    )
    assert "**Trace Findings:** failed_span: 1, slow_span: 2." in message


def _render_case_report(workspace, **overrides):
    options = {
        "workspace": str(workspace),
        "warehouseOnly": False,
        "warehouseSelected": False,
        "warehouseResult": "skipped",
        "nightlyOutcome": "success",
        "status": "PASSED",
        "runUrl": "https://example.test/actions/runs/1",
        "artifactUrl": "https://example.test/artifacts/2",
        "policyResult": "success",
        "cleanupOutcome": "success",
        **overrides,
    }
    module = str(REPO_ROOT / "ci/nightly-case-report.js")
    script = (
        f"const r = require({json.dumps(module)}); const opts = {json.dumps(options)}; "
        "r.prepareReport(opts); console.log(JSON.stringify(r.publishReport(opts)));"
    )
    result = subprocess.run([_find_node_executable(), "-e", script], check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    return report["payload"]["card"], report["githubSummary"], (workspace / "nightly-case-report.md").read_text()


def test_tracing_counts_expected_cases_and_observed_ids_independently(tmp_path):
    suites = [{"name": name, "status": "passed"} for name in ("Agent", "Other", "Optional")]
    (tmp_path / "nightly-manifest.json").write_text(json.dumps({"suites": suites}))
    case = {"suite": "Agent", "nodeid": "one", "trace_expected": True}
    rows = [
        {**case, "attempt": 1},
        {**case, "attempt": 2, "trace_id": "a", "trace_observed": True},
        # The token-bearing row must not erase a successful observation on a previous attempt.
        {**case, "attempt": 3, "trace_id": "a", "trace_observed": False, "recorded_tokens": 12},
        {**case, "trace_id": "b", "trace_fetch_status": "fetched", "observation_count": 0},
        {**case, "nodeid": "two", "trace_id": "c", "trace_fetch_status": "fetched", "observation_count": 2},
        {**case, "suite": "Other"},
        {**case, "suite": "Other", "attempt": 2},
        {**case, "suite": "Optional", "trace_expected": False, "trace_id": "a", "trace_observed": True},
        {**case, "suite": "Optional", "trace_expected": False, "trace_id": "d", "trace_observed": True},
    ]
    (tmp_path / "nightly-trace-summary.jsonl").write_text("\n".join(map(json.dumps, rows)))
    card, summary, full = _render_case_report(tmp_path)
    body = card["elements"][0]["text"]["content"]
    for text in (body, summary, full):
        assert "Trace coverage:** 66.7% (2/3 cases)" in text
        assert "Missing cases:** 1" in text
        assert "Langfuse success:** 75% (3/4 traces)" in text
    assert body.index("Trace coverage") < body.index("**Agent**")
    for text in (summary, full):
        assert "| Agent | 2 | 2 | 0 | 100% | 66.7% (2/3) |" in text
        assert "| Other | 1 | 0 | 1 | 0% | N/A |" in text
        assert "| Optional | 0 | 0 | 0 | N/A | 100% (2/2) |" in text


def test_tracing_distinguishes_missing_files_from_missing_references(tmp_path):
    card, summary, _ = _render_case_report(tmp_path)
    assert "Tracing:** Unavailable" in card["elements"][0]["text"]["content"]
    assert "Tracing:** Unavailable" in summary
    row = {"suite": "Agent", "nodeid": "one", "trace_expected": True}
    (tmp_path / "nightly-trace-summary.jsonl").write_text(json.dumps(row) + '\n{"broken":')
    card, summary, _ = _render_case_report(tmp_path)
    for text in (card["elements"][0]["text"]["content"], summary):
        assert "Trace coverage:** 0% (0/1 cases)" in text and "partial" in text
        assert "Langfuse success:** N/A" in text
    weekly, summary, _ = _render_case_report(tmp_path, warehouseOnly=True, warehouseSelected=True)
    assert "Trace coverage" not in weekly["elements"][0]["text"]["content"]
    assert "Trace coverage" not in summary


def test_case_report_joins_trace_usage_and_prioritizes_failures(tmp_path):
    extra = [f"case-{i}-" + "用" * 100 for i in range(3000)]
    suite = {
        "name": "Agent tests",
        "status": "failed",
        "started_at": "2026-01-01T00:00:00Z",
        "ended_at": "2026-01-01T00:00:10Z",
        "execution": {
            "collected": [*extra, "zero", "no result", "bad"],
            "outcomes": {**dict.fromkeys(extra, "passed"), "zero": "passed", "bad": "failed"},
            "case_details": {"bad": {"duration_seconds": 2.5, "failure_reason": "call: expected A | B"}},
        },
    }
    (tmp_path / "nightly-manifest.json").write_text(json.dumps({"suites": [suite]}))
    refs = [
        {"nodeid": "zero", "trace_id": "t0", "token_usage": {"total": 0}},
        {"nodeid": "bad", "trace_id": "t1", "token_usage": {"input": 15, "output": 5}},
        {"nodeid": "bad", "trace_id": "t1", "token_usage": {"input": 15, "output": 5}},
        {"nodeid": "bad", "trace_id": "t2", "token_usage": {"total_tokens": 10, "total": 10}},
        {"nodeid": "bad", "trace_id": "t3", "token_usage": {}},
        {"nodeid": "bad", "trace_id": "t1", "recorded_tokens": None},
        {"nodeid": "late missing", "trace_id": "t1", "recorded_tokens": None},
    ]
    (tmp_path / "nightly-trace-summary.jsonl").write_text(
        "\n".join(json.dumps({**row, "suite": "Agent tests"}) for row in refs) + '\n{"partial":'
    )
    card, summary, full = _render_case_report(tmp_path, status="FAILED")
    assert card["header"]["template"] == "red"
    assert card["header"]["title"]["content"] == "Datus-agent Nightly: FAILED"
    assert card["elements"][-1]["actions"][0]["url"].endswith("/actions/runs/1")
    assert "30 (partial, 2/3004 cases measured)" in card["elements"][0]["text"]["content"]
    assert "Duration: 10s" in card["elements"][0]["text"]["content"]
    assert "bad | FAILED | 2.5s | 30 (partial) | call: expected A &#124; B" in summary
    assert "no result | NO RESULT | Unavailable | Unavailable | No pytest outcome recorded" in summary
    assert "zero | SUCCESS | Unavailable | 0 |" in full
    assert extra[-1] in full and extra[-1] not in summary
    assert len(summary.encode()) < 1024 * 1024 and "of 3004 cases" in summary
    assert "https://example.test/artifacts/2" in summary


@pytest.mark.parametrize("warehouse_only,cadence", [(True, "Weekly"), (False, "Nightly")])
def test_databricks_is_included_only_for_selected_runs(tmp_path, warehouse_only, cadence):
    folder = tmp_path / "test-results/databricks"
    folder.mkdir(parents=True)
    (folder / "agent.json").write_text(
        json.dumps(
            {
                "collected": ["sql"],
                "outcomes": {"sql": "passed"},
                "duration_seconds": 3.75,
                "case_details": {"sql": {"duration_seconds": 0.25}},
            }
        )
    )
    (tmp_path / "nightly-manifest.json").write_text(json.dumps({"suites": [{"name": "Daily", "status": "passed"}]}))
    card, summary, full = _render_case_report(
        tmp_path, warehouseOnly=warehouse_only, warehouseSelected=True, warehouseResult="success"
    )
    assert card["header"] == {
        "template": "green",
        "title": {"tag": "plain_text", "content": f"Datus-agent {cadence}: SUCCESS"},
    }
    assert "Databricks SQL Warehouse | SUCCESS | 3.75s | Unavailable | 1" in summary
    assert "sql | SUCCESS | 0.25s | Unavailable" in full
    assert ("Daily" in summary) is not warehouse_only
    _, ordinary, _ = _render_case_report(tmp_path)
    assert "Databricks SQL Warehouse" not in ordinary


def test_interrupted_nightly_uses_partial_gate_checkpoint(tmp_path):
    folder = tmp_path / "nightly-manifest.json.execution"
    folder.mkdir()
    (folder / "S.json").write_text(
        json.dumps({"collected": ["a", "b"], "outcomes": {"a": "passed"}, "completed": False})
    )
    (tmp_path / "nightly-manifest.json").write_text(json.dumps({"suites": [{"name": "S"}]}))
    _, summary, _ = _render_case_report(tmp_path, status="FAILED")
    assert "| S | INTERRUPTED | Unavailable | Unavailable | 2 |" in summary
    assert "| S | b | NO RESULT |" in summary
    assert "| S | a | SUCCESS |" in summary


def test_large_card_keeps_failed_groups_and_detail_link(tmp_path):
    suites = [{"name": f"Suite {i} " + "測" * 60, "status": "passed"} for i in range(200)]
    suites.append({"name": "Required check", "status": "failed"})
    (tmp_path / "nightly-manifest.json").write_text(json.dumps({"suites": suites}))
    card, _, full = _render_case_report(tmp_path, status="FAILED")
    assert len(json.dumps(card, ensure_ascii=False).encode()) < 20_000
    body = card["elements"][0]["text"]["content"]
    assert "Required check" in body and "additional groups" in body
    assert card["elements"][-1]["actions"][0]["url"].endswith("/actions/runs/1")
    assert "Suite 199" in full
