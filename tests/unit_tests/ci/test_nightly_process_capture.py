"""Per-attempt capture keeps child-task evidence and never stores raw content."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from ci import nightly_process_capture as capture
from ci.nightly_process_capture import (
    AttemptCapture,
    classify_error,
    normalize_sql,
    sql_scope,
    tool_result_ids,
)

pytestmark = pytest.mark.acceptance

SECRET_SQL = "SELECT secret_salary, 'hunter2-token' FROM payroll WHERE ssn = '123-45-6789'"
SECRET_ERROR = "no such column: secret_salary (password=hunter2-token)"


def key(nodeid="tests/integration/agent/test_core_live.py::test_case", attempt=1):
    return {"run_id": "run-1", "suite": "Core Real Model Tests", "nodeid": nodeid, "worker": "gw0", "attempt": attempt}


def tool_action(action_id, status, *, tool="execute_sql", sql=SECRET_SQL, datasource="sales", output=None):
    return SimpleNamespace(
        action_id=action_id,
        role="tool",
        action_type=tool,
        status=status,
        input={"function_name": tool, "arguments": json.dumps({"sql": sql, "datasource": datasource})},
        output=output,
    )


def failed_output(message=SECRET_ERROR):
    return {"success": False, "raw_output": json.dumps({"success": 0, "error": message, "result": None})}


def sampled_span(trace_id=0xABC, span_id=0x1):
    context = SimpleNamespace(
        is_valid=True, trace_flags=SimpleNamespace(sampled=True), trace_id=trace_id, span_id=span_id
    )
    return SimpleNamespace(get_span_context=lambda: context)


@pytest.fixture
def installed():
    uninstall = capture.install()
    try:
        yield
    finally:
        uninstall()


@pytest.mark.parametrize(
    ("message", "category"),
    [
        ("no such column: amount2", "column_not_found"),
        ('column "amount2" does not exist', "column_not_found"),
        ('Binder Error: Referenced column "amt" not found in FROM clause!', "column_not_found"),
        ("(1054, \"Unknown column 'x' in 'field list'\")", "column_not_found"),
        ("no such table: order", "table_not_found"),
        ('relation "public.orders2" does not exist', "table_not_found"),
        ("Catalog Error: Table with name foo does not exist!", "table_not_found"),
        ('near "SELEC": syntax error', "syntax_error"),
        ("Parser Error: syntax error at or near FROM", "syntax_error"),
        ("ambiguous column name: id", "ambiguous_column"),
        ("no such function: DATE_TRUNC", "function_not_found"),
        ("Conversion Error: Could not convert string 'a' to INT32", "type_mismatch"),
        ("SQL blocked by row access policy", "policy_denied"),
        ("This agent is read-only: DELETE is not available.", "policy_denied"),
        ("Query timed out after 30s", "timeout"),
        ("syntax error: statement timeout exceeded", "timeout"),
        ("Error 429: Too Many Requests", "rate_limit"),
        ("connection refused by host", "connection"),
        ("something unexpected happened", "unclassified"),
    ],
)
def test_error_text_maps_to_fixed_categories(message, category):
    assert classify_error(message) == category


@pytest.mark.parametrize(
    ("sql", "scope"),
    [
        ("SELECT 1", "inline_read"),
        ("  select * from t;", "inline_read"),
        ("WITH x AS (SELECT 1) SELECT * FROM x", "inline_read"),
        ("-- leading comment\nSELECT 1", "inline_read"),
        ("/* block */ (SELECT 1)", "inline_read"),
        ("SELECT 'drop table x' AS text", "inline_read"),
        ("PRAGMA table_info(orders)", "inline_read"),
        ("DESCRIBE orders", "inline_read"),
        ("INSERT INTO t VALUES (1)", "inline_write"),
        ("WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x", "inline_write"),
        ("SELECT 1; DROP TABLE t", "inline_write"),
        ("CREATE TABLE t AS SELECT 1", "inline_write"),
        ("SELECT * INTO new_t FROM t", "inline_write"),
        ("WITH x AS (SELECT 1) SELECT * INTO new_t FROM x", "inline_write"),
        ("PRAGMA foreign_keys = OFF", "inline_write"),
        ("PRAGMA schema.journal_mode=WAL", "inline_write"),
        ("PRAGMA foreign_keys(OFF)", "inline_write"),
        ("PRAGMA main.foreign_keys (0)", "inline_write"),
        ("PRAGMA foreign_keys", "inline_write"),
        ("PRAGMA main.index_list(orders)", "inline_read"),
        ("pragma table_xinfo('orders')", "inline_read"),
        ("SELECT 'into' AS word FROM t", "inline_read"),
        ("SELECT a = 1 FROM t", "inline_read"),
        ("sql/session_1/query.sql", "file_ref"),
        ("", "missing"),
        (None, "missing"),
    ],
)
def test_sql_scope_recognizes_only_single_inline_reads(sql, scope):
    assert sql_scope(sql) == scope


def test_normalization_is_conservative():
    assert normalize_sql("SELECT  a,\n\tb FROM t ;") == "SELECT a, b FROM t"
    assert normalize_sql("SELECT 'a   b'") != normalize_sql("SELECT 'a b'")
    assert normalize_sql("SELECT a FROM t") != normalize_sql("select a from t")


@pytest.mark.parametrize(
    "payload",
    [
        [{"type": "function_call_output", "call_id": "call-1", "output": "x"}],
        [{"role": "tool", "tool_call_id": "call-1", "content": "x"}],
        [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call-1"}]}],
        {"messages": [{"role": "assistant", "content": [{"role": "tool", "tool_call_id": "call-1"}]}]},
        [SimpleNamespace(model_dump=lambda: {"type": "function_call_output", "call_id": "call-1"})],
    ],
    ids=["responses", "chat", "anthropic_nested", "messages_key", "pydantic"],
)
def test_tool_results_sent_to_the_model_are_found_in_every_request_shape(payload):
    assert tool_result_ids(payload) == {"call-1"}


def test_snapshot_never_contains_sql_arguments_or_error_text(tmp_path):
    attempt = AttemptCapture(key(), process_enabled=True, output_dir=tmp_path)
    token = attempt.bind()
    try:
        attempt.record_action(tool_action("call-1", "processing"))
        attempt.record_action(tool_action("complete_call-1", "failed", output=failed_output()))
        attempt.close(outcome="passed", duration_seconds=1.0)
    finally:
        attempt.unbind(token)

    (saved,) = tmp_path.glob("*.json")
    text = saved.read_text()
    for secret in ("secret_salary", "hunter2", "123-45-6789", "payroll", "sales", "no such column"):
        assert secret not in text
    record = json.loads(text)
    assert record["steps"][0]["error_category"] == "column_not_found"
    assert record["steps"][0]["input"] == 1 and record["steps"][0]["target"] == 1
    assert record["status"] == "finalized"


@pytest.mark.parametrize("delimiter", ["$$", "$Tag_1$"])
def test_dollar_quoted_literals_preserve_internal_whitespace(delimiter):
    literal = f"{delimiter}a  b -- ' /* x */\nc{delimiter}"
    assert normalize_sql(f"SELECT   {literal}   FROM t;") == f"SELECT {literal} FROM t"


def test_identical_sql_shares_an_input_reference_and_whitespace_does_not_matter():
    attempt = AttemptCapture(key(), process_enabled=True)
    attempt.record_action(tool_action("a", "processing", sql="SELECT  x FROM t"))
    attempt.record_action(tool_action("b", "processing", sql="SELECT x\nFROM t;"))
    attempt.record_action(tool_action("c", "processing", sql="SELECT y FROM t"))
    attempt.record_action(tool_action("d", "processing", sql="SELECT y FROM t", datasource="other"))

    steps = attempt.snapshot()["steps"]
    assert [step["input"] for step in steps] == [1, 1, 2, 2]
    assert [step["target"] for step in steps] == [1, 1, 1, 2]


def test_duplicate_forwarded_actions_and_orphans_are_counted_once():
    attempt = AttemptCapture(key(), process_enabled=True)
    for action in (
        tool_action("call-1", "processing"),
        tool_action("call-1", "processing"),
        tool_action("complete_call-1", "success"),
        tool_action("complete_call-1", "success"),
        tool_action("complete_orphan", "success", tool="tool_result"),
    ):
        attempt.record_action(action)

    steps = attempt.snapshot()["steps"]
    assert [(step["tool"], step["pairing"], step["status"]) for step in steps] == [
        ("execute_sql", "paired", "success"),
        ("unknown", "end_only", "success"),
    ]


def test_step_cap_marks_truncation():
    attempt = AttemptCapture(key(), process_enabled=True, max_steps=2)
    for index in range(3):
        attempt.record_action(tool_action(f"call-{index}", "processing", tool="list_tables"))

    snapshot = attempt.snapshot()
    assert len(snapshot["steps"]) == 2 and snapshot["truncated"] is True


def test_checkpoints_are_bounded_but_the_final_write_always_happens(tmp_path):
    attempt = AttemptCapture(key(), process_enabled=True, output_dir=tmp_path, max_checkpoints=2)
    for index in range(5):
        attempt.record_action(tool_action(f"call-{index}", "processing"))
        attempt.record_action(tool_action(f"complete_call-{index}", "failed", output=failed_output()))
    assert attempt.checkpoints == 2
    attempt.close(outcome="failed", duration_seconds=None)

    (saved,) = tmp_path.glob("*.json")
    record = json.loads(saved.read_text())
    assert record["checkpoints"] == 3 and len(record["steps"]) == 5


def test_attempt_files_are_unique_per_worker_and_retry(tmp_path):
    paths = {
        AttemptCapture({**key(), **change}, process_enabled=True, output_dir=tmp_path).path()
        for change in ({}, {"attempt": 2}, {"worker": "gw1"}, {"suite": "Other"}, {"run_id": "run-2"})
    }
    assert len(paths) == 5


@pytest.mark.asyncio
async def test_child_task_trace_is_attributed_to_the_owning_attempt_only(installed):
    from datus.observability.manager import ObservabilityManager

    manager = ObservabilityManager()
    first, second = AttemptCapture(key(attempt=1)), AttemptCapture(key(attempt=2))
    release = asyncio.Event()

    async def late_child():
        await release.wait()
        manager._trace_reference_from_span(sampled_span(trace_id=0xDEAD))

    token = first.bind()
    try:
        await asyncio.create_task(asyncio.to_thread(manager._trace_reference_from_span, sampled_span()))
        await asyncio.create_task(asyncio.sleep(0))
        lingering = asyncio.create_task(late_child())
        manager._trace_reference_from_span(sampled_span())
    finally:
        first.unbind(token)
    first.close(outcome="passed", duration_seconds=None)

    token = second.bind()
    try:
        release.set()
        await lingering
    finally:
        second.unbind(token)

    assert [ref["trace_id"] for ref in first.unique_trace_references()] == [f"{0xABC:032x}"]
    assert second.unique_trace_references() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "second", "finding"),
    [
        (SECRET_SQL, SECRET_SQL, "confirmed_ineffective_retry"),
        ("SELECT $$a  b$$ FROM t", "SELECT $$a b$$ FROM t", "repeated_error_candidate"),
    ],
)
async def test_installed_capture_links_tool_calls_to_model_batches_and_feedback(monkeypatch, first, second, finding):
    from datus.agent.node.agentic_node import AgenticNode
    from datus.observability.model_call import ModelCall

    async def fake_stream(node, *args, **kwargs):
        for batch, call_id in enumerate(("call-1", "call-2"), start=1):
            call = ModelCall(model="deepseek-chat", model_impl="litellm", protocol="chat_completions")
            with call:
                fed = [{"role": "tool", "tool_call_id": "call-1"}] if batch == 2 else []
                call.request({"tools": [], "messages": fed})
                call.record_tool_calls([{"type": "function_call", "call_id": call_id}])
            sql = first if batch == 1 else second
            yield tool_action(call_id, "processing", sql=sql)
            yield tool_action(f"complete_{call_id}", "failed", sql=sql, output=failed_output())
        node.result = SimpleNamespace(success=True)

    # Install around a fake node stream so the real wrapper observes it.
    monkeypatch.setattr(AgenticNode, "execute_stream", fake_stream)
    uninstall = capture.install()
    attempt = AttemptCapture(key(), process_enabled=True)
    token = attempt.bind()
    try:
        node = SimpleNamespace(get_node_name=lambda: "chat", result=None)
        actions = [action async for action in AgenticNode.execute_stream(node)]
    finally:
        attempt.unbind(token)
        uninstall()

    assert len(actions) == 4
    attempt.close(outcome="passed", duration_seconds=None)
    snapshot = attempt.snapshot()
    assert snapshot["node_runs"] == [{"run": 1, "node": "chat", "status": "success"}]
    assert [step["batch"] for step in snapshot["steps"]] == [1, 2]
    assert snapshot["model_calls"][1]["fed_steps"] == [1]
    assert snapshot["evaluation"]["finding_type_counts"] == {finding: 1}
    assert snapshot["model_call_count"] == 2


def test_uninstall_restores_every_patched_attribute():
    from datus.agent.node.agentic_node import AgenticNode
    from datus.models.observed_model import _ObservedModel
    from datus.observability.manager import ObservabilityManager
    from datus.observability.model_call import ModelCall

    targets = [
        (ObservabilityManager, "_trace_reference_from_span"),
        (ModelCall, "__enter__"),
        (ModelCall, "request"),
        (ModelCall, "record_tool_calls"),
        (_ObservedModel, "_new_call"),
        (_ObservedModel, "get_response"),
        (_ObservedModel, "stream_response"),
        (AgenticNode, "execute_stream"),
    ]
    before = [owner.__dict__[name] for owner, name in targets]
    uninstall = capture.install()
    assert all(owner.__dict__[name] is not original for (owner, name), original in zip(targets, before))
    uninstall()
    assert [owner.__dict__[name] for owner, name in targets] == before


def test_trace_is_only_applicable_when_the_attempt_reached_a_model():
    attempt = AttemptCapture(key())
    attempt.trace_expected = True
    assert attempt.trace_applicable() is False
    attempt.on_model_call("model-call-1", set())
    assert attempt.trace_applicable() is True
    attempt.trace_expected = False
    assert attempt.trace_applicable() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_sdk_model_requests_record_fed_results_and_emitted_calls(installed, streaming):
    from datus.models.observed_model import _ObservedModel

    output = [{"type": "function_call", "call_id": "call-2", "name": "execute_sql", "arguments": "{}"}]

    class Provider:
        async def stream_response(self, *args, **kwargs):
            yield SimpleNamespace(response=SimpleNamespace(usage=None, output=output))

        async def get_response(self, *args, **kwargs):
            return SimpleNamespace(usage=None, output=output)

    class FakeModel(_ObservedModel, Provider):
        model = "deepseek-chat"

    history = [{"type": "function_call_output", "call_id": "call-1", "output": SECRET_ERROR}]
    attempt = AttemptCapture(key(), process_enabled=True)
    token = attempt.bind()
    try:
        model = FakeModel()
        if streaming:
            events = [event async for event in model.stream_response("system", history, None, [], None, [])]
            assert len(events) == 1
        else:
            await model.get_response("system", history, None, [], None, [])
    finally:
        attempt.unbind(token)

    (record,) = attempt._model_calls.values()
    assert record["fed"] == {"call-1"} and record["batch"] == 1
    assert list(attempt._batch_by_call) == ["call-2"]
    assert "_datus_process_fed" not in vars(model)


def test_line_comment_boundary_keeps_queries_distinct():
    with_newline = normalize_sql("SELECT missing -- note\nFROM t")
    folded = normalize_sql("SELECT missing -- note FROM t")

    assert with_newline != folded
    assert normalize_sql("SELECT  missing -- note\n   FROM   t") == with_newline
    assert normalize_sql("SELECT '--not a comment'  FROM t") == "SELECT '--not a comment' FROM t"


def test_quotes_inside_block_comments_do_not_hide_literal_changes():
    assert normalize_sql("SELECT /* ' */ 'a  b' FROM t") != normalize_sql("SELECT /* ' */ 'a b' FROM t")
    assert normalize_sql("SELECT /* x */   1  FROM t") == "SELECT /* x */ 1 FROM t"
    assert normalize_sql("SELECT 1 /* -- ' */  FROM  t") == "SELECT 1 /* -- ' */ FROM t"


@pytest.mark.asyncio
@pytest.mark.parametrize("process_enabled", [True, False])
async def test_closing_the_wrapper_early_awaits_the_node_stream_cleanup(monkeypatch, process_enabled):
    from datus.agent.node.agentic_node import AgenticNode

    cleaned = []

    async def fake_stream(node, *args, **kwargs):
        try:
            yield tool_action("call-1", "processing", tool="list_tables")
            yield tool_action("complete_call-1", "success", tool="list_tables")
        finally:
            await asyncio.sleep(0)
            cleaned.append(True)

    monkeypatch.setattr(AgenticNode, "execute_stream", fake_stream)
    uninstall = capture.install()
    attempt = AttemptCapture(key(), process_enabled=process_enabled)
    token = attempt.bind()
    try:
        stream = AgenticNode.execute_stream(SimpleNamespace(get_node_name=lambda: "chat", result=None))
        await stream.__anext__()
        await stream.aclose()
    finally:
        attempt.unbind(token)
        uninstall()

    assert cleaned == [True]


def test_error_categories_match_the_judge():
    from ci.nightly_process_judge import DETERMINISTIC_ERROR_CATEGORIES, TRANSIENT_ERROR_CATEGORIES

    produced = {category for category, _ in capture._ERROR_PATTERNS}
    assert produced == DETERMINISTIC_ERROR_CATEGORIES | TRANSIENT_ERROR_CATEGORIES


class ExplodingAttempt(AttemptCapture):
    def __getattribute__(self, name):
        if name in {"start_node_run", "record_action", "finish_node_run", "on_model_call", "add_trace_reference"}:
            raise RuntimeError(f"capture bug in {name}")
        return super().__getattribute__(name)


@pytest.mark.asyncio
async def test_capture_failures_never_reach_the_node_stream_or_model_call(monkeypatch):
    from datus.agent.node.agentic_node import AgenticNode
    from datus.observability.manager import ObservabilityManager
    from datus.observability.model_call import ModelCall

    async def fake_stream(node, *args, **kwargs):
        with ModelCall(model="deepseek-chat", model_impl="litellm", protocol="chat_completions"):
            ObservabilityManager()._trace_reference_from_span(sampled_span())
        yield tool_action("call-1", "processing")
        yield tool_action("complete_call-1", "success")
        node.result = SimpleNamespace(success=True)

    monkeypatch.setattr(AgenticNode, "execute_stream", fake_stream)
    monkeypatch.setattr(capture, "_REPORTED_FAILURES", set())
    uninstall = capture.install()
    attempt = ExplodingAttempt(key(), process_enabled=True)
    token = attempt.bind()
    try:
        node = SimpleNamespace(get_node_name=lambda: "chat", result=None)
        with pytest.warns(RuntimeWarning, match="capture failed and was skipped"):
            actions = [action async for action in AgenticNode.execute_stream(node)]
    finally:
        attempt.unbind(token)
        uninstall()

    assert [action.action_id for action in actions] == ["call-1", "complete_call-1"]
    assert node.result.success is True


def test_snapshot_failure_skips_the_checkpoint_instead_of_raising(tmp_path, monkeypatch):
    attempt = AttemptCapture(key(), process_enabled=True, output_dir=tmp_path)
    monkeypatch.setattr(attempt, "snapshot", lambda: 1 / 0)
    monkeypatch.setattr(capture, "_REPORTED_FAILURES", set())

    with pytest.warns(RuntimeWarning):
        attempt.close(outcome="passed", duration_seconds=None)

    assert list(tmp_path.iterdir()) == []
    assert attempt.closed is True


def test_capture_failure_is_contained_even_when_warnings_are_errors(monkeypatch):
    import warnings

    monkeypatch.setattr(capture, "_REPORTED_FAILURES", set())

    def broken():
        raise RuntimeError("capture bug")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert capture.observe(broken) is None
