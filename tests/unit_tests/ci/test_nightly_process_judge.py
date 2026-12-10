"""Rules for repeated SQL failures in nightly agent trajectories."""

import pytest

from ci.nightly_process_judge import (
    CONFIRMED_INEFFECTIVE_RETRY,
    INSUFFICIENT_EVIDENCE,
    REPEATED_ERROR_CANDIDATE,
    evaluate_attempt,
)


def sql_step(step, *, batch, status="failed", input_ref=1, target=1, run=1, category="column_not_found"):
    return {
        "step": step,
        "run": run,
        "tool": "execute_sql",
        "status": status,
        "pairing": "paired",
        "sql_scope": "inline_read",
        "input": input_ref,
        "target": target,
        "error_category": category if status == "failed" else None,
        "batch": batch,
    }


def tool_step(step, tool, *, batch, run=1):
    return {
        "step": step,
        "run": run,
        "tool": tool,
        "status": "success",
        "pairing": "paired",
        "sql_scope": None,
        "input": None,
        "target": None,
        "error_category": None,
        "batch": batch,
    }


def attempt(steps, *, model_calls=None, **overrides):
    record = {
        "status": "finalized",
        "applicable": True,
        "truncated": False,
        "node_runs": [{"run": 1, "node": "chat", "status": "success"}],
        "steps": steps,
        "model_calls": model_calls
        if model_calls is not None
        else [{"batch": batch, "run": 1, "fed_steps": list(range(1, 20))} for batch in range(1, 6)],
    }
    record.update(overrides)
    return record


def findings_of(result, kind):
    return [finding for finding in result["findings"] if finding["type"] == kind]


def test_identical_failed_sql_after_feedback_is_confirmed_even_when_later_fixed():
    result = evaluate_attempt(
        attempt(
            [
                sql_step(1, batch=1),
                tool_step(2, "describe_table", batch=2),
                sql_step(3, batch=3),
                sql_step(4, batch=4, status="success", input_ref=2),
            ]
        )
    )

    assert result["capture_completeness"] == "complete"
    assert findings_of(result, CONFIRMED_INEFFECTIVE_RETRY) == [
        {
            "type": CONFIRMED_INEFFECTIVE_RETRY,
            "steps": [1, 3],
            "tool": "execute_sql",
            "error_category": "column_not_found",
            "same_input": True,
            "batches": [1, 3],
        }
    ]
    assert result["finding_type_counts"] == {CONFIRMED_INEFFECTIVE_RETRY: 1}


def test_calls_from_one_model_reply_are_never_reported_even_when_run_in_order():
    result = evaluate_attempt(attempt([sql_step(1, batch=1), sql_step(2, batch=1)]))

    assert result["findings"] == []
    assert result["counts"]["exempt"] == {"same_batch": 1}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"model_calls": [{"batch": 2, "run": 1, "fed_steps": []}]}, "feedback_unconfirmed"),
        ({"model_calls": []}, "feedback_unconfirmed"),
        ({"second_batch": None}, "batch_unknown"),
        ({"between": "write_file"}, "state_unconfirmed"),
        ({"between": "bash"}, "state_unconfirmed"),
        ({"between": "unknown_mcp_tool"}, "state_unconfirmed"),
    ],
)
def test_missing_confirmation_evidence_downgrades_to_candidate(change, reason):
    between = [tool_step(2, change["between"], batch=1)] if "between" in change else []
    steps = [sql_step(1, batch=1), *between, sql_step(3, batch=change.get("second_batch", 2))]
    overrides = {"model_calls": change["model_calls"]} if "model_calls" in change else {}

    result = evaluate_attempt(attempt(steps, **overrides))

    assert findings_of(result, CONFIRMED_INEFFECTIVE_RETRY) == []
    (candidate,) = findings_of(result, REPEATED_ERROR_CANDIDATE)
    assert reason in candidate["reasons"]
    assert candidate["steps"] == [1, 3]


def test_state_change_between_failures_is_also_an_evidence_gap():
    steps = [sql_step(1, batch=1), tool_step(2, "edit_memory", batch=2), sql_step(3, batch=3)]

    result = evaluate_attempt(attempt(steps))

    assert result["capture_completeness"] == "partial"
    assert {"type": INSUFFICIENT_EVIDENCE, "reason": "out_of_scope_tool_between", "steps": [1, 3]} in result["findings"]


def test_write_sql_between_failures_prevents_confirmation():
    write = sql_step(2, batch=2, status="success", input_ref=None)
    write["sql_scope"] = "inline_write"

    result = evaluate_attempt(attempt([sql_step(1, batch=1), write, sql_step(3, batch=3)]))

    assert findings_of(result, CONFIRMED_INEFFECTIVE_RETRY) == []
    assert "state_unconfirmed" in findings_of(result, REPEATED_ERROR_CANDIDATE)[0]["reasons"]


def test_changed_sql_with_same_deterministic_error_is_a_candidate():
    result = evaluate_attempt(attempt([sql_step(1, batch=1), sql_step(2, batch=2, input_ref=2)]))

    (candidate,) = result["findings"]
    assert candidate["type"] == REPEATED_ERROR_CANDIDATE
    assert candidate["same_input"] is False
    assert candidate["reasons"] == ["sql_changed"]


@pytest.mark.parametrize(
    "second",
    [
        sql_step(2, batch=2, run=2),
        sql_step(2, batch=2, target=2),
        sql_step(2, batch=2, category="table_not_found"),
        sql_step(2, batch=2, category="unclassified"),
        sql_step(2, batch=2, status="success"),
    ],
    ids=["other_node_run", "other_target", "other_category", "unclassified", "success"],
)
def test_unrelated_failures_are_not_paired(second):
    result = evaluate_attempt(attempt([sql_step(1, batch=1), second]))

    assert findings_of(result, CONFIRMED_INEFFECTIVE_RETRY) == []
    assert findings_of(result, REPEATED_ERROR_CANDIDATE) == []


@pytest.mark.parametrize("category", ["timeout", "rate_limit", "connection"])
def test_transient_errors_are_exempt(category):
    steps = [sql_step(1, batch=1, category=category), sql_step(2, batch=2, category=category)]

    result = evaluate_attempt(attempt(steps))

    assert result["findings"] == []
    assert result["counts"]["exempt"] == {"transient_error": 2}


def test_each_repeat_in_a_chain_is_paired_with_its_latest_identical_predecessor():
    steps = [sql_step(1, batch=1), sql_step(2, batch=2, input_ref=2), sql_step(3, batch=3), sql_step(4, batch=4)]

    result = evaluate_attempt(attempt(steps))

    pairs = {tuple(finding["steps"]): finding["type"] for finding in result["findings"]}
    assert pairs == {
        (1, 2): REPEATED_ERROR_CANDIDATE,
        (1, 3): CONFIRMED_INEFFECTIVE_RETRY,
        (3, 4): CONFIRMED_INEFFECTIVE_RETRY,
    }


@pytest.mark.parametrize(
    ("overrides", "steps", "reason"),
    [
        ({"status": "running"}, [], "attempt_not_finalized"),
        ({"truncated": True}, [], "truncated"),
        ({"node_runs": [{"run": 1, "node": "chat", "status": "running"}]}, [], "node_run_unfinished"),
        ({}, [dict(sql_step(1, batch=1), pairing="end_only")], "unpaired_end_event"),
        ({}, [dict(sql_step(1, batch=1), status="processing", pairing="start_only")], "missing_end_event"),
        ({}, [dict(sql_step(1, batch=1), status="cancelled")], "unknown_status"),
        ({}, [sql_step(1, batch=None)], "batch_unknown"),
    ],
)
def test_evidence_gaps_make_capture_partial_and_are_listed(overrides, steps, reason):
    result = evaluate_attempt(attempt(steps, **overrides))

    assert result["capture_completeness"] == "partial"
    assert reason in {finding.get("reason") for finding in findings_of(result, INSUFFICIENT_EVIDENCE)}


def test_cases_without_an_agentic_node_run_are_not_applicable():
    result = evaluate_attempt(attempt([sql_step(1, batch=1), sql_step(2, batch=2)], applicable=False, node_runs=[]))

    assert result["capture_completeness"] == "not_applicable"
    assert result["not_applicable_reason"] == "no_agentic_node_run"
    assert result["findings"] == []
    assert result["counts"]["failed_sql_step_count"] == 2


def test_counts_cover_out_of_scope_tools_without_judging_them():
    steps = [tool_step(1, "write_file", batch=1), tool_step(2, "write_file", batch=2), sql_step(3, batch=3)]

    result = evaluate_attempt(attempt(steps))

    assert result["counts"]["out_of_scope_tool_counts"] == {"write_file": 2}
    assert result["counts"]["inline_read_sql_step_count"] == 1
    assert result["findings"] == []


@pytest.mark.parametrize("applicable", [True, False])
def test_every_branch_returns_the_same_structure(applicable):
    result = evaluate_attempt(attempt([sql_step(1, batch=1)], applicable=applicable))

    assert set(result) == {"capture_completeness", "not_applicable_reason", "findings", "finding_type_counts", "counts"}
    assert set(result["counts"]) == {
        "step_count",
        "sql_step_count",
        "inline_read_sql_step_count",
        "failed_step_count",
        "failed_sql_step_count",
        "error_category_counts",
        "out_of_scope_tool_counts",
        "exempt",
    }
