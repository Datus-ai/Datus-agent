import pytest

from ci.harness.verify_nightly_e2e import verify

CASE = "tests/integration/sample.py::test_market[slack]"
FLOW = {"id": "chat", "coverage": {"nightly": {"required_e2e": [CASE]}}}
COVERAGE = {"flow_groups": {"chat": {"flows": [FLOW]}}}
TRACE = [{"trace_fetch_status": "fetched", "trace_id": "1", "nodeid": CASE, "observation_count": 1}]


def manifest():
    return {
        "suites": [
            {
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
    assert verify({"flow_groups": {"chat": {"flows": [{"id": "new", "coverage": {"nightly": {}}}]}}}, report, [])
