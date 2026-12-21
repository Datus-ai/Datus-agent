import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

from ci import collect_nightly_trace_summary as collector
from ci.collect_nightly_trace_summary import (
    _collect_token_usage,
    build_process_diagnostics,
    dedupe_trace_refs,
    fetch_observations,
    summarize_observations,
    summarize_rows,
)


def test_summarize_observations_reports_counts_tokens_and_findings():
    observations = [
        {
            "id": "agent-1",
            "type": "AGENT",
            "name": "Agent workflow",
            "startTime": "2026-05-28T00:00:00Z",
            "endTime": "2026-05-28T00:00:10Z",
        },
        {
            "id": "gen-1",
            "type": "GENERATION",
            "name": "generation",
            "startTime": "2026-05-28T00:00:01Z",
            "endTime": "2026-05-28T00:00:40Z",
            "usageDetails": {"input": 12, "output": 8, "total": 20},
        },
        {
            "id": "tool-1",
            "type": "TOOL",
            "name": "read_query",
            "level": "ERROR",
            "statusMessage": "query failed",
            "startTime": "2026-05-28T00:00:03Z",
            "endTime": "2026-05-28T00:00:04Z",
        },
    ]

    summary = summarize_observations(observations, slow_span_threshold_seconds=30.0)

    assert summary["observation_count"] == 3
    assert summary["agent_span_count"] == 1
    assert summary["generation_span_count"] == 1
    assert summary["tool_span_count"] == 1
    assert summary["failed_span_count"] == 1
    assert summary["token_usage"] == {"input": 12, "output": 8, "total": 20}
    assert summary["finding_type_counts"] == {"failed_span": 1}


def test_build_process_diagnostics_groups_by_suite():
    diagnostics = build_process_diagnostics(
        [
            {
                "suite": "Gen Agent Tests",
                "nodeid": "tests/test_agent.py::test_a",
                "trace_id": "trace-a",
                "trace_fetch_status": "fetched",
                "observation_count": 3,
                "tool_span_count": 1,
                "generation_span_count": 1,
                "agent_span_count": 1,
                "failed_span_count": 0,
                "duration_seconds": 10.0,
                "finding_type_counts": {"slow_span": 1},
                "token_usage": {"total": 100},
            },
            {
                "suite": "Gen Agent Tests",
                "nodeid": "tests/test_agent.py::test_b",
                "trace_fetch_status": "missing_trace_reference",
                "observation_count": 0,
                "finding_type_counts": {},
                "token_usage": {},
            },
        ]
    )

    assert diagnostics["summary"]["case_count"] == 2
    assert diagnostics["summary"]["trace_reference_count"] == 1
    assert diagnostics["summary"]["trace_fetch_status_counts"] == {
        "fetched": 1,
        "missing_trace_reference": 1,
    }
    assert diagnostics["summary"]["finding_type_counts"] == {"slow_span": 1}
    assert diagnostics["summary"]["token_usage"] == {"total": 100}
    assert diagnostics["suites"][0]["suite"] == "Gen Agent Tests"


def test_dedupe_trace_refs_keeps_latest_row_for_same_case():
    rows = [
        {"suite": "S", "nodeid": "n", "trace_id": "t", "outcome": "failed"},
        {"suite": "S", "nodeid": "n", "trace_id": "t", "outcome": "passed"},
        {"suite": "S", "nodeid": "n", "outcome": "passed"},
    ]

    deduped = dedupe_trace_refs(json.loads(json.dumps(rows)))

    assert deduped == [
        {"suite": "S", "nodeid": "n", "outcome": "passed"},
        {"suite": "S", "nodeid": "n", "trace_id": "t", "outcome": "passed"},
    ]


def test_standalone_replay_needs_no_site_packages_or_checkout(tmp_path):
    script = tmp_path / "collector.py"
    script.write_bytes(Path(collector.__file__).read_bytes())
    refs = tmp_path / "refs.jsonl"
    refs.write_text('{"nodeid":"a"}\n{"nodeid":"b","trace_id":"abc"}\n')
    rows = tmp_path / "summary.jsonl"
    details = tmp_path / "diagnostics.json"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(script),
            "--trace-references-jsonl",
            str(refs),
            "--output-jsonl",
            str(rows),
            "--diagnostics-json",
            str(details),
            "--public-key",
            "",
            "--secret-key",
            "",
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    statuses = [json.loads(line)["trace_fetch_status"] for line in rows.read_text().splitlines()]
    assert statuses == ["missing_trace_reference", "no_credentials"]
    assert json.loads(details.read_text())["summary"]["trace_fetch_status_counts"] == {
        "missing_trace_reference": 1,
        "no_credentials": 1,
    }


def test_managed_run_retries_only_passing_configured_sources(tmp_path, monkeypatch):
    coverage = tmp_path / "map.yml"
    coverage.write_text("layers: {nightly: {langfuse_sources: [selected]}}\n")
    refs = tmp_path / "refs.jsonl"
    attempts = [
        {"nodeid": "selected", "trace_id": "shared", "attempt": 1, "outcome": "failed"},
        {"nodeid": "selected", "trace_id": "shared", "attempt": 2, "outcome": "passed"},
        {"nodeid": "other", "trace_id": "other", "attempt": 1, "outcome": "passed"},
    ]
    refs.write_text("".join(json.dumps(row) + "\n" for row in attempts))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collector",
            "--coverage-map",
            str(coverage),
            "--trace-references-jsonl",
            str(refs),
            "--output-jsonl",
            str(tmp_path / "rows.jsonl"),
            "--diagnostics-json",
            str(tmp_path / "diagnostics.json"),
            "--public-key",
            "fake",
            "--secret-key",
            "fake",
        ],
    )
    retries = {}

    def fetch(*, retry_empty, **kwargs):
        retries.setdefault(kwargs["trace_id"], []).append(retry_empty)
        return []

    monkeypatch.setattr(collector, "fetch_with_retry", fetch)
    assert collector.main() == 0
    assert retries == {"shared": [False, True], "other": [False]}
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert [(row["attempt"], row["outcome"]) for row in rows if row["trace_id"] == "shared"] == [
        (1, "failed"),
        (2, "passed"),
    ]


def test_retry_only_empty_trace_reads_with_a_bounded_budget(monkeypatch):

    sleeps = []
    monkeypatch.setattr(collector.time, "sleep", sleeps.append)
    results = iter([[], [{"id": "visible"}], [], [], [], []])
    monkeypatch.setattr(collector, "fetch_observations", lambda **kwargs: next(results))
    assert collector.fetch_with_retry(retry_empty=True) == [{"id": "visible"}]
    assert sleeps == [2]
    assert collector.fetch_with_retry(retry_empty=True) == []
    assert sleeps == [2, 2, 5]
    assert collector.fetch_with_retry(retry_empty=False) == []
    assert sleeps == [2, 2, 5]


def test_fetch_observations_uses_v2_cursor_from_meta(monkeypatch):
    requested_cursors: list[str] = []
    requested_fields: list[str] = []

    class FakeResponse:
        def __init__(self, payload: dict):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

    responses = [
        {"data": [{"id": "first"}], "meta": {"cursor": "cursor-2"}},
        {"data": [{"id": "second"}], "meta": {}},
    ]

    def fake_urlopen(request, timeout):
        parsed = urllib.parse.urlparse(request.full_url)
        query = urllib.parse.parse_qs(parsed.query)
        requested_cursors.append(query.get("cursor", [""])[0])
        requested_fields.append(query.get("fields", [""])[0])
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr("ci.collect_nightly_trace_summary.urllib.request.urlopen", fake_urlopen)

    observations = fetch_observations(
        trace_id="trace-1",
        base_url="https://langfuse.test",
        public_key="pk",
        secret_key="sk",
        from_start_time="2026-05-28T00:00:00Z",
        to_start_time="2026-05-28T01:00:00Z",
        timeout=1.0,
        max_pages=3,
    )

    assert [item["id"] for item in observations] == ["first", "second"]
    assert requested_cursors == ["", "cursor-2"]
    assert requested_fields == ["core,basic,usage,metrics", "core,basic,usage,metrics"]


def test_collect_token_usage_prefers_one_usage_payload_over_top_level_fields():
    usage = _collect_token_usage(
        [
            {
                "usageDetails": {"input": 10, "output": 5, "total": 15},
                "usage": {"input": 99, "output": 99, "total": 198},
                "promptTokens": 10,
                "completionTokens": 5,
                "totalTokens": 15,
            },
            {"promptTokens": 3, "completionTokens": 2, "totalTokens": 5},
        ]
    )

    assert usage == {"input": 10, "output": 5, "total": 15, "input_tokens": 3, "output_tokens": 2, "total_tokens": 5}


def test_recorded_tokens_normalizes_each_model_span_before_aggregation():
    observations = [
        {"type": "AGENT", "usageDetails": {"total": 30}},
        {"id": "a", "type": "GENERATION", "usageDetails": {"total": 20, "total_tokens": 20}},
        {"id": "a", "type": "GENERATION", "usageDetails": {"total": 20}},
        {"type": "GENERATION", "promptTokens": 7, "completionTokens": 3},
        {"type": "GENERATION", "usageDetails": {"input": 5}},
    ]
    summary = summarize_observations(observations)
    assert summary["recorded_tokens"] == 30
    assert summary["token_usage_partial"] is True
    assert summarize_observations([])["recorded_tokens"] is None
    assert summarize_observations([{"type": "GENERATION", "usageDetails": {"total": 0}}])["recorded_tokens"] == 0


def test_token_summary_preserves_incomplete_and_zero_measurements():
    zero = {"trace_id": "zero", "recorded_tokens": 0}
    assert summarize_rows([zero])["recorded_tokens"] == 0
    assert not summarize_rows([zero])["token_usage_partial"]
    measured = {"trace_id": "partial", "recorded_tokens": 20, "token_usage_partial": True}
    summary = summarize_rows([zero, measured, measured])
    assert summary["recorded_tokens"] == 20
    assert summary["token_usage_partial"]


def test_dedupe_keeps_each_rerun_attempt_while_tokens_count_each_trace_once():
    rows = [
        {"suite": "S", "nodeid": "n", "attempt": 1, "trace_id": "t", "outcome": "failed", "recorded_tokens": 10},
        {"suite": "S", "nodeid": "n", "attempt": 2, "trace_id": "t", "outcome": "passed", "recorded_tokens": 10},
        {"suite": "S", "nodeid": "n", "attempt": 2, "trace_id": "t", "outcome": "passed", "recorded_tokens": 10},
    ]

    deduped = dedupe_trace_refs(rows)

    assert [(row["attempt"], row["outcome"]) for row in deduped] == [(1, "failed"), (2, "passed")]
    assert summarize_rows(deduped)["recorded_tokens"] == 10


def test_trace_status_separates_expected_captured_and_observed():
    from ci.collect_nightly_trace_summary import build_missing_row, summarize_trace

    expected_missing = build_missing_row(
        {"suite": "S", "nodeid": "a", "trace_expected": True}, "missing_trace_reference"
    )
    unfetched = build_missing_row({"suite": "S", "nodeid": "b", "trace_id": "t1"}, "no_credentials")
    observed = summarize_trace(
        {"suite": "S", "nodeid": "c", "trace_id": "t2", "trace_expected": True, "attempt": 2},
        [{"id": "g", "type": "GENERATION"}],
        base_url="https://langfuse.test",
        project_id="",
        slow_span_threshold_seconds=30.0,
    )

    assert (expected_missing["trace_reference_captured"], expected_missing["trace_observed"]) == (False, False)
    assert (unfetched["trace_reference_captured"], unfetched["trace_observed"]) == (True, False)
    assert (observed["trace_reference_captured"], observed["trace_observed"], observed["attempt"]) == (True, True, 2)
    summary = summarize_rows([expected_missing, unfetched, observed])
    assert summary["trace_expected_count"] == 2
    assert summary["expected_trace_missing_count"] == 1
    assert summary["trace_observed_count"] == 1


def test_token_usage_counts_a_trace_shared_by_rerun_attempts_once():
    rows = [
        {"suite": "S", "nodeid": "n", "attempt": attempt, "trace_id": "t", "token_usage": {"total_tokens": 10}}
        for attempt in (1, 2)
    ] + [{"suite": "S", "nodeid": "m", "trace_id": "u", "token_usage": {"total_tokens": 5}}]

    summary = summarize_rows(dedupe_trace_refs(rows))

    assert summary["case_count"] == 3
    assert summary["unique_case_count"] == 2
    assert summary["token_usage"] == {"total_tokens": 15}


def test_token_usage_uses_the_first_successful_fetch_of_a_shared_trace():
    from ci.collect_nightly_trace_summary import build_missing_row

    failed = build_missing_row({"suite": "S", "nodeid": "n", "attempt": 1, "trace_id": "t"}, "api_error", "boom")
    fetched = {"suite": "S", "nodeid": "n", "attempt": 2, "trace_id": "t", "token_usage": {"total_tokens": 10}}

    for rows in ([failed, fetched], [fetched, failed], [fetched, dict(fetched, attempt=3)]):
        assert summarize_rows(rows)["token_usage"] == {"total_tokens": 10}
