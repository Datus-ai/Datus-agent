import pytest

from ci.harness.coverage_map import load_map
from ci.harness.verify_nightly_e2e import verify

CASE = "tests/integration/sample.py::test_market[slack]"
FLOW = {"id": "chat", "coverage": {"nightly": {"required_e2e": [CASE]}}}
COVERAGE = {"flow_groups": {"chat": {"flows": [FLOW]}}}
TRACE = [
    {
        "suite": "product",
        "outcome": "passed",
        "trace_fetch_status": "fetched",
        "trace_id": "1",
        "nodeid": CASE,
        "observation_count": 1,
    }
]


def manifest():
    return {
        "suites": [
            {
                "name": "product",
                "mode": "blocking",
                "status": "passed",
                "execution": {
                    "collected": [CASE],
                    "executed": [CASE],
                    "completed": True,
                    "exit_code": 0,
                    "outcomes": {CASE: "passed"},
                },
            }
        ]
    }


def test_accepts_successful_exact_variant_and_observation():
    assert verify(COVERAGE, manifest(), TRACE) == []


def test_completed_mixed_suite_preserves_individual_outcomes():
    report = manifest()
    suite = report["suites"][0]
    suite["status"] = "failed"
    execution = suite["execution"]
    sibling = "tests/integration/sample.py::test_sibling"
    execution["collected"].append(sibling)
    execution["executed"].append(sibling)
    execution["outcomes"][sibling] = "failed"
    execution["exit_code"] = 1
    assert verify(COVERAGE, report, TRACE) == []
    coverage = {
        "flow_groups": {"chat": {"flows": [{"id": "chat", "coverage": {"nightly": {"required_e2e": [CASE, sibling]}}}]}}
    }
    assert verify(coverage, report, TRACE) == [f"chat: missing successful execution: {sibling}"]
    execution["exit_code"] = 2
    assert any(CASE in error for error in verify(COVERAGE, report, TRACE))


def test_manual_gateway_flow_needs_no_nightly_evidence():
    gateway = {"id": "chat_surface.im_gateway", "coverage": {"nightly": {"status": "manual"}}}
    coverage = {"flow_groups": {"chat": {"flows": [FLOW, gateway]}}}
    assert verify(coverage, manifest(), TRACE) == []
    gateway["coverage"]["nightly"]["status"] = "covered"
    assert verify(coverage, manifest(), TRACE) == ["chat_surface.im_gateway: no required E2E declared"]


@pytest.mark.parametrize(
    "change",
    [
        {"collected": []},
        {"executed": []},
        {"completed": False},
        {"exit_code": 1},
        {"outcomes": {CASE: "failed"}},
        {"outcomes": {CASE: "skipped"}},
        {"outcomes": {CASE: "xfailed"}},
        {"outcomes": {CASE.replace("slack", "feishu"): "passed"}},
    ],
)
def test_execution_evidence_cannot_be_substituted(change):
    report = manifest()
    report["suites"][0]["execution"].update(change)
    assert any(CASE in error for error in verify(COVERAGE, report, TRACE))


def test_warn_only_and_empty_trace_cannot_satisfy_gate():
    report = manifest()
    report["suites"][0]["mode"] = "warn-only"
    assert verify(COVERAGE, report, TRACE)
    assert verify(COVERAGE, manifest(), [{**TRACE[0], "observation_count": 0}])
    assert verify(COVERAGE, manifest(), [{**TRACE[0], "outcome": "failed"}])
    assert verify({"flow_groups": {"chat": {"flows": [{"id": "new", "coverage": {"nightly": {}}}]}}}, report, [])


def test_trace_from_another_suite_cannot_satisfy_gate():
    report = manifest()
    report["suites"].append({**report["suites"][0], "name": "repeat", "status": "failed"})
    failures = verify(COVERAGE, report, [{**TRACE[0], "suite": "repeat"}])
    assert failures == ["quality_and_ops.observability: no required passing E2E has a retrievable Langfuse trace"]


def test_every_automated_flow_has_a_required_nightly_case():
    failures = verify(load_map(), {}, [])
    assert not [failure for failure in failures if "no required E2E declared" in failure]


def test_request_context_enforcement_requires_the_managed_chat_route():
    flows = load_map()["flow_groups"]["data_access"]["flows"]
    flow = next(flow for flow in flows if flow["id"] == "data_access.sql_policy_enforcement")
    case = "tests/integration/plugins/test_managed_wheel.py::test_managed_plugin_checks_request_context"
    assert case in flow["coverage"]["nightly"]["required_e2e"]
