"""Per-attempt process evidence is summarized without leaking content."""

import json

import pytest

from ci.collect_nightly_process_evaluation import build_rows, build_summary, load_attempts, main, merge_summaries

pytestmark = pytest.mark.acceptance


def sql_step(step, batch, *, status="failed", category="column_not_found"):
    return {
        "step": step,
        "run": 1,
        "tool": "execute_sql",
        "status": status,
        "pairing": "paired",
        "sql_scope": "inline_read",
        "input": 1,
        "target": 1,
        "error_category": category if status == "failed" else None,
        "batch": batch,
    }


def attempt_record(nodeid="tests/integration/agent/test_core_live.py::test_a", attempt=1, **overrides):
    record = {
        "schema_version": 1,
        "run_id": "run-1",
        "suite": "Core Real Model Tests",
        "nodeid": nodeid,
        "worker": "main",
        "attempt": attempt,
        "status": "finalized",
        "outcome": "passed",
        "applicable": True,
        "node_runs": [{"run": 1, "node": "chat", "status": "success"}],
        "model_calls": [
            {"batch": 1, "run": 1, "fed_steps": []},
            {"batch": 2, "run": 1, "fed_steps": [1]},
        ],
        "model_call_count": 2,
        "steps": [sql_step(1, 1), sql_step(2, 2), sql_step(3, 3, status="success")],
        "truncated": False,
        "checkpoints": 3,
        "trace": {"applicable": True, "reference_captured": True, "trace_ids": ["trace-a"]},
    }
    record.update(overrides)
    return record


def write_attempts(directory, *records):
    directory.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(records):
        (directory / f"{index}.json").write_text(json.dumps(record))


def test_rows_reevaluate_attempts_and_join_observed_traces(tmp_path):
    write_attempts(
        tmp_path,
        attempt_record(),
        attempt_record(attempt=2, status="running", outcome=None, trace={"trace_ids": ["trace-missing"]}),
    )
    (tmp_path / "partial.tmp").write_text("{")
    traces = [{"trace_id": "trace-a", "trace_fetch_status": "fetched", "observation_count": 4}]

    first, second = build_rows(load_attempts(tmp_path), traces)

    assert first["evaluation"]["capture_completeness"] == "complete"
    assert first["evaluation"]["finding_type_counts"] == {"confirmed_ineffective_retry": 1}
    assert first["trace"]["observed"] is True
    # An attempt killed by a timeout keeps its evidence with an explicit gap.
    assert second["evaluation"]["capture_completeness"] == "partial"
    assert {"type": "insufficient_evidence", "reason": "attempt_not_finalized"} in second["evaluation"]["findings"]
    assert second["trace"]["observed"] is False


def test_rows_keep_only_whitelisted_fields(tmp_path):
    leaky = attempt_record(sql="SELECT secret", error="password=hunter2")
    leaky["steps"][0]["sql"] = "SELECT secret"
    leaky["steps"][0]["error_text"] = "password=hunter2"
    leaky["node_runs"][0]["prompt"] = "private prompt"
    write_attempts(tmp_path, leaky)

    (row,) = build_rows(load_attempts(tmp_path), [])

    text = json.dumps(row)
    assert "secret" not in text and "hunter2" not in text and "private prompt" not in text


def test_summary_counts_applicability_completeness_and_judgeable_failures(tmp_path):
    write_attempts(
        tmp_path,
        attempt_record(),
        attempt_record(nodeid="tests/x.py::test_bi", applicable=False, node_runs=[], steps=[], model_calls=[]),
    )
    summary = build_summary(build_rows(load_attempts(tmp_path), []))

    totals = summary["totals"]
    assert totals["attempt_count"] == 2
    assert totals["applicable_count"] == 1
    assert (totals["complete_count"], totals["partial_count"], totals["not_applicable_count"]) == (1, 0, 1)
    assert totals["judgeable_failure_count"] == 2
    assert totals["finding_type_counts"] == {
        "confirmed_ineffective_retry": 1,
        "repeated_error_candidate": 0,
        "insufficient_evidence": 0,
    }
    assert summary["fingerprints"] == [
        {
            "nodeid": "tests/integration/agent/test_core_live.py::test_a",
            "finding_type": "confirmed_ineffective_retry",
            "tool": "execute_sql",
            "error_category": "column_not_found",
            "count": 1,
            "run_ids": ["run-1"],
        }
    ]


def test_daily_summaries_merge_into_a_multi_day_view(tmp_path):
    write_attempts(tmp_path, attempt_record())
    today = build_summary(build_rows(load_attempts(tmp_path), []))
    yesterday = json.loads(json.dumps(today))
    yesterday["run_ids"] = ["run-0"]
    yesterday["fingerprints"][0]["run_ids"] = ["run-0"]

    merged = merge_summaries(today, yesterday)

    assert merged["run_ids"] == ["run-0", "run-1"]
    assert merged["totals"]["attempt_count"] == 2
    assert merged["suites"]["Core Real Model Tests"]["finding_type_counts"]["confirmed_ineffective_retry"] == 2
    assert merged["fingerprints"][0]["count"] == 2
    assert merged["fingerprints"][0]["run_ids"] == ["run-0", "run-1"]


def test_cli_is_non_blocking_and_writes_both_artifacts(tmp_path):
    write_attempts(tmp_path / "evidence", attempt_record())
    history = tmp_path / "history.json"
    history.write_text("not json")
    output, summary = tmp_path / "rows.jsonl", tmp_path / "summary.json"

    assert (
        main(
            [
                "--evidence-dir",
                str(tmp_path / "evidence"),
                "--output-jsonl",
                str(output),
                "--summary-json",
                str(summary),
                "--trace-summary-jsonl",
                str(tmp_path / "missing.jsonl"),
                "--history-summary",
                str(history),
            ]
        )
        == 0
    )
    assert len(output.read_text().splitlines()) == 1
    assert json.loads(summary.read_text())["totals"]["attempt_count"] == 1
    assert main(["--evidence-dir", str(tmp_path / "none"), "--output-jsonl", "/", "--summary-json", "/"]) == 0


@pytest.mark.parametrize(
    "invalid",
    [
        {"fingerprints": [{}]},
        {"totals": {"attempt_count": "many"}},
        {"totals": {"attempt_count": True}},
        {"totals": {"attempt_count": None}},
        {"totals": {"trace": {"observed_count": -1}}},
        {"suites": []},
        {"suites": {"S": {"attempt_count": False}}},
        {"run_ids": "run-9"},
        {"fingerprints": [{"nodeid": "n", "finding_type": "f", "tool": "t", "error_category": "c", "count": True}]},
    ],
    ids=[
        "fingerprint_keys",
        "non_numeric_count",
        "bool_count",
        "null_count",
        "negative_count",
        "wrong_shape",
        "bool_suite_count",
        "run_ids_string",
        "bool_fingerprint_count",
    ],
)
def test_invalid_history_is_skipped_while_valid_history_and_current_artifacts_are_kept(tmp_path, invalid):
    write_attempts(tmp_path / "evidence", attempt_record())
    valid = build_summary(build_rows(load_attempts(tmp_path / "evidence"), []))
    valid["run_ids"] = ["run-0"]
    (tmp_path / "valid.json").write_text(json.dumps(valid))
    # The whole invalid file is skipped: none of its run IDs may leak into the merge.
    (tmp_path / "invalid.json").write_text(json.dumps({"run_ids": ["run-bad"], **invalid}))
    output, summary = tmp_path / "rows.jsonl", tmp_path / "summary.json"

    main(
        [
            "--evidence-dir",
            str(tmp_path / "evidence"),
            "--output-jsonl",
            str(output),
            "--summary-json",
            str(summary),
            "--history-summary",
            str(tmp_path / "invalid.json"),
            "--history-summary",
            str(tmp_path / "valid.json"),
        ]
    )

    assert len(output.read_text().splitlines()) == 1
    merged = json.loads(summary.read_text())
    assert merged["run_ids"] == ["run-0", "run-1"]
    assert merged["totals"]["attempt_count"] == 2


def test_empty_evidence_setting_never_reads_the_current_directory(tmp_path, monkeypatch):
    write_attempts(tmp_path, attempt_record())
    monkeypatch.chdir(tmp_path)

    assert load_attempts("") == []
