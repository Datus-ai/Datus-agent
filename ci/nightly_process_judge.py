"""Pure rules for evaluating nightly agent tool trajectories.

The judge consumes a whitelisted attempt record produced by
``ci.nightly_process_capture``. Records hold step numbers, tool names, fixed
error categories and ordinal references for SQL inputs and targets; they never
hold SQL text, rows, free-form error text or credentials. The judge performs
no IO, so its output depends only on its input.

Business correctness is still owned by each test's assertions. The judge
reports how complete the captured evidence is and lists findings:

* ``confirmed_ineffective_retry``: the model repeated the same inline read-only
  SQL against the same target, in a later decision batch, after the previous
  error was sent back to it, with no possible state change in between, and got
  the same deterministic error again.
* ``repeated_error_candidate``: a repeated deterministic failure where the SQL
  changed or one piece of the confirmation evidence is missing.
* ``insufficient_evidence``: an evidence gap that prevents a confident verdict.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

SCHEMA_VERSION = 1

CONFIRMED_INEFFECTIVE_RETRY = "confirmed_ineffective_retry"
REPEATED_ERROR_CANDIDATE = "repeated_error_candidate"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"

COMPLETE = "complete"
PARTIAL = "partial"
NOT_APPLICABLE = "not_applicable"

SQL_TOOLS = frozenset({"execute_sql", "read_query"})
INLINE_READ = "inline_read"

# Errors that a later identical request can reproduce. Anything else is either
# transient (exempt) or unclassified (not used to confirm a repeated failure).
DETERMINISTIC_ERROR_CATEGORIES = frozenset(
    {
        "ambiguous_column",
        "column_not_found",
        "function_not_found",
        "policy_denied",
        "syntax_error",
        "table_not_found",
        "type_mismatch",
    }
)
TRANSIENT_ERROR_CATEGORIES = frozenset({"connection", "rate_limit", "timeout"})

# Tools that cannot change database, file or memory state. Any other tool
# between two failures means the judge cannot confirm the state was unchanged.
READ_ONLY_TOOLS = frozenset(
    {
        "check_datasource_quality",
        "describe_table",
        "get_bi_serving_target",
        "get_chart",
        "get_chart_data",
        "get_current_date",
        "get_dashboard",
        "get_dataset",
        "get_document",
        "get_reference_sql",
        "get_table_ddl",
        "glob",
        "grep",
        "list_bi_databases",
        "list_charts",
        "list_dashboards",
        "list_databases",
        "list_datasets",
        "list_document_nav",
        "list_schemas",
        "list_subject_tree",
        "list_tables",
        "parse_temporal_expressions",
        "read_file",
        "read_image",
        "read_memory",
        "search_document",
        "search_metrics",
        "search_reference_sql",
        "search_semantic_objects",
        "search_table",
    }
)

FINDING_TYPES = (CONFIRMED_INEFFECTIVE_RETRY, REPEATED_ERROR_CANDIDATE, INSUFFICIENT_EVIDENCE)


def evaluate_attempt(attempt: dict[str, Any]) -> dict[str, Any]:
    """Return capture completeness, findings and counts for one attempt."""

    steps = sorted(_steps(attempt), key=lambda step: step["step"])
    # Every branch returns the same keys, including an empty ``exempt`` map.
    counts = {**_counts(steps), "exempt": {}}
    if not attempt.get("applicable"):
        return {
            "capture_completeness": NOT_APPLICABLE,
            "not_applicable_reason": attempt.get("not_applicable_reason") or "no_agentic_node_run",
            "findings": [],
            "finding_type_counts": {},
            "counts": counts,
        }

    gaps = _evidence_gaps(attempt, steps)
    batches = {call.get("batch"): call for call in attempt.get("model_calls") or [] if call.get("batch") is not None}
    findings: list[dict[str, Any]] = []
    exempt = Counter()
    for position, current in enumerate(steps):
        if not _is_sql_failure(current):
            continue
        category = current.get("error_category")
        if category in TRANSIENT_ERROR_CATEGORIES:
            exempt["transient_error"] += 1
            continue
        if category not in DETERMINISTIC_ERROR_CATEGORIES:
            continue
        previous = _previous_failure(steps[:position], current)
        if previous is None:
            continue
        verdict = _judge_pair(previous, current, steps, batches)
        if verdict is None:
            exempt["same_batch"] += 1
            continue
        findings.append(verdict)
        if "state_unconfirmed" in verdict.get("reasons", []):
            gaps.append(
                {
                    "type": INSUFFICIENT_EVIDENCE,
                    "reason": "out_of_scope_tool_between",
                    "steps": verdict["steps"],
                }
            )

    findings.extend(gaps)
    counts["exempt"] = dict(sorted(exempt.items()))
    return {
        "capture_completeness": PARTIAL if gaps else COMPLETE,
        "not_applicable_reason": None,
        "findings": findings,
        "finding_type_counts": dict(sorted(Counter(finding["type"] for finding in findings).items())),
        "counts": counts,
    }


def _steps(attempt: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for step in attempt.get("steps") or [] if isinstance(step, dict) and isinstance(step.get("step"), int)]


def _counts(steps: list[dict[str, Any]]) -> dict[str, Any]:
    sql_steps = [step for step in steps if step.get("tool") in SQL_TOOLS]
    out_of_scope = Counter(str(step.get("tool") or "unknown") for step in steps if step.get("sql_scope") != INLINE_READ)
    return {
        "step_count": len(steps),
        "sql_step_count": len(sql_steps),
        "inline_read_sql_step_count": sum(step.get("sql_scope") == INLINE_READ for step in sql_steps),
        "failed_step_count": sum(step.get("status") == "failed" for step in steps),
        "failed_sql_step_count": sum(step.get("status") == "failed" for step in sql_steps),
        "error_category_counts": dict(
            sorted(Counter(step["error_category"] for step in steps if step.get("error_category")).items())
        ),
        "out_of_scope_tool_counts": dict(sorted(out_of_scope.items())),
    }


def _evidence_gaps(attempt: dict[str, Any], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gaps: list[dict[str, Any]] = []

    def gap(reason: str, **fields: Any) -> None:
        gaps.append({"type": INSUFFICIENT_EVIDENCE, "reason": reason, **fields})

    if attempt.get("status") != "finalized":
        gap("attempt_not_finalized")
    if attempt.get("truncated"):
        gap("truncated")
    for run in attempt.get("node_runs") or []:
        if run.get("status") == "running":
            gap("node_run_unfinished", run=run.get("run"))
    for step in steps:
        number = step["step"]
        if step.get("pairing") == "end_only":
            gap("unpaired_end_event", step=number)
        elif step.get("status") == "processing":
            gap("missing_end_event", step=number)
        elif step.get("status") not in {"success", "failed"}:
            gap("unknown_status", step=number)
        if step.get("sql_scope") == INLINE_READ and step.get("batch") is None:
            gap("batch_unknown", step=number)
    return gaps


def _is_sql_failure(step: dict[str, Any]) -> bool:
    return step.get("sql_scope") == INLINE_READ and step.get("status") == "failed" and step.get("pairing") != "end_only"


def _previous_failure(earlier: list[dict[str, Any]], current: dict[str, Any]) -> dict[str, Any] | None:
    """Prefer the latest identical request; fall back to the latest changed one."""

    matching = [
        step
        for step in earlier
        if _is_sql_failure(step)
        and step.get("run") == current.get("run")
        and step.get("target") == current.get("target")
        and step.get("error_category") == current.get("error_category")
    ]
    same_input = [step for step in matching if _same_input(step, current)]
    if same_input:
        return same_input[-1]
    return matching[-1] if matching else None


def _same_input(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first.get("input") is not None and first.get("input") == second.get("input")


def _judge_pair(
    previous: dict[str, Any],
    current: dict[str, Any],
    steps: list[dict[str, Any]],
    batches: dict[Any, dict[str, Any]],
) -> dict[str, Any] | None:
    first_batch, second_batch = previous.get("batch"), current.get("batch")
    reasons: list[str] = []
    if first_batch is None or second_batch is None:
        reasons.append("batch_unknown")
    elif first_batch == second_batch:
        # The model emitted both calls before it could see either result.
        return None
    elif previous["step"] not in (batches.get(second_batch) or {}).get("fed_steps", []):
        reasons.append("feedback_unconfirmed")

    between = [step for step in steps if previous["step"] < step["step"] < current["step"]]
    if any(not _keeps_state(step) for step in between):
        reasons.append("state_unconfirmed")

    same_input = _same_input(previous, current)
    if not same_input:
        reasons.insert(0, "sql_changed")
    finding = {
        "type": REPEATED_ERROR_CANDIDATE if reasons else CONFIRMED_INEFFECTIVE_RETRY,
        "steps": [previous["step"], current["step"]],
        "tool": current.get("tool"),
        "error_category": current.get("error_category"),
        "same_input": same_input,
        "batches": [first_batch, second_batch],
    }
    if reasons:
        finding["reasons"] = reasons
    return finding


def _keeps_state(step: dict[str, Any]) -> bool:
    if step.get("tool") in SQL_TOOLS:
        return step.get("sql_scope") == INLINE_READ
    return step.get("tool") in READ_ONLY_TOOLS
