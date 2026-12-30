# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from datus.mcp_server import DatusMCPServer
from datus.observability.adapters.langfuse import _LangfuseBaggageSpanProcessor
from datus.observability.manager import get_observability_manager
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.reference_template_tools import ReferenceTemplateTools
from datus.utils.mcp_decorators import MCPToolConfig, create_dynamic_tool_wrapper, create_static_tool_wrapper


@pytest.fixture
def spans(monkeypatch):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(_LangfuseBaggageSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(get_observability_manager(), "_adapters", [SimpleNamespace(name="langfuse")])
    yield exporter
    provider.shutdown()


def wrapper(instance, name, dynamic):
    common = dict(method_name=name, config=MCPToolConfig(), format_result=DatusMCPServer._format_result)
    if dynamic:
        ctx = SimpleNamespace(tool=instance, available=True, datasource="warehouse", subagent="analyst")
        return create_dynamic_tool_wrapper(
            method=getattr(type(instance), name),
            context_getter=lambda: ctx,
            instance_attr="tool",
            availability_attr="available",
            **common,
        )
    return create_static_tool_wrapper(bound_method=getattr(instance, name), **common)


@pytest.fixture
def template_store():
    with patch("datus.tools.func_tool.reference_template_tools.ReferenceTemplateRAG", autospec=True) as factory:
        factory.return_value.get_reference_template_size.return_value = 1
        yield factory.return_value


@pytest.mark.asyncio
@pytest.mark.parametrize(("dynamic", "expected_datasource"), [(False, None), (True, "warehouse")])
async def test_template_request_spans_and_no_db_on_render_failure(spans, template_store, dynamic, expected_datasource):
    template_store.get_reference_template_detail.return_value = [
        dict(name="orders", template="select {{ required }}", parameters="[]")
    ]
    tools = ReferenceTemplateTools(None, db_func_tool=Mock())
    server = FastMCP("probe")
    server.tool()(wrapper(tools, "execute_reference_template", dynamic))
    async with create_connected_server_and_client_session(server) as client:
        response = await client.call_tool(
            "execute_reference_template",
            {
                "subject_path": ["sales"],
                "name": "orders",
                "params": '{"private":"sensitive-value"}',
            },
        )
    assert "Rendering failed" in response.content[0].text
    tools.db_func_tool.read_query.assert_not_called()
    obs = {s.name: s for s in spans.get_finished_spans()}
    root = obs["mcp.tools/call execute_reference_template"]
    tool = obs["execute_reference_template"]
    assert root.parent is None and tool.parent.span_id == root.context.span_id
    assert root.attributes["langfuse.observation.type"] == "chain"
    assert tool.attributes["langfuse.observation.type"] == "tool"
    assert root.attributes["datus.mcp.queue_wait_ms"] >= 0
    assert obs["template.lookup"].parent.span_id == tool.context.span_id
    assert obs["template.render"].parent.span_id == tool.context.span_id
    assert all(obs[n].status.status_code == StatusCode.ERROR for n in (root.name, tool.name, "template.render"))
    assert "db.query" not in obs
    assert "sensitive-value" not in "".join(s.to_json() for s in obs.values())
    assert root.attributes.get("datus.datasource") == expected_datasource


@pytest.mark.asyncio
async def test_async_tool_keeps_generation_under_tool_and_isolates_calls(spans):
    class Tools:
        async def example(self):
            await asyncio.sleep(0)
            with get_observability_manager().span("llm.generate", {"langfuse.observation.type": "generation"}):
                return FuncToolResult(success=1, result="done")

    call = wrapper(Tools(), "example", False)
    await asyncio.gather(call(), call())
    finished = spans.get_finished_spans()
    traces = {s.context.trace_id for s in finished}
    assert len(traces) == 2
    for tid in traces:
        group = {s.name: s for s in finished if s.context.trace_id == tid}
        assert group["llm.generate"].parent.span_id == group["example"].context.span_id
        assert group["example"].parent.span_id == group["mcp.tools/call example"].context.span_id
        assert {s.attributes["langfuse.trace.name"] for s in group.values()} == {"mcp.tools/call example"}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_query", [False, True])
async def test_template_to_real_sqlite(spans, tmp_path, template_store, bad_query):
    from datus.tools.db_tools.config import SQLiteConfig
    from datus.tools.db_tools.sqlite_connector import SQLiteConnector
    from datus.tools.func_tool.database import DBFuncTool

    query = "select * from no_such_table" if bad_query else "select '{{ value }}' as v"
    template_store.get_reference_template_detail.return_value = [dict(name="orders", template=query, parameters="[]")]
    connector = SQLiteConnector(SQLiteConfig(db_path=str(tmp_path / "probe.sqlite")))
    db = DBFuncTool(connector, default_datasource="warehouse")
    try:
        tools = ReferenceTemplateTools(None, db_func_tool=db)
        server = FastMCP("probe")
        server.tool()(wrapper(tools, "execute_reference_template", False))
        async with create_connected_server_and_client_session(server) as client:
            response = await client.call_tool(
                "execute_reference_template",
                {
                    "subject_path": ["sales"],
                    "name": "orders",
                    "params": '{"value":"redact_this"}',
                },
            )
        import json

        assert json.loads(response.content[0].text)["success"] == int(not bad_query)
        obs = {s.name: s for s in spans.get_finished_spans()}
        db_span = obs["db.query"]
        assert db_span.parent.span_id == obs["execute_reference_template"].context.span_id
        assert (db_span.status.status_code == StatusCode.ERROR) is bad_query
        assert ("result.compress" in obs) is not bad_query
        assert len({s.context.trace_id for s in obs.values()}) == 1
        assert "redact_this" not in "".join(s.to_json() for s in obs.values())
    finally:
        connector.close()


@pytest.mark.asyncio
async def test_real_date_tool_uses_one_generation_per_provider_request(spans, monkeypatch):
    import httpx
    from openai import OpenAI

    from datus.configuration.agent_config import ModelConfig
    from datus.models.openai_model import OpenAIModel
    from datus.tools.func_tool.date_parsing_tools import DateParsingTools

    # Keep request capacity checks off OpenRouter and the local catalog cache.
    monkeypatch.setattr("datus.models.openai_compatible._load_model_specs", lambda: {})
    model = OpenAIModel(ModelConfig(type="openai", model="gpt-4o", api_key="test"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    completion = Mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"dates": []}'}]}],
                "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
            },
        )
    )
    client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(completion)))
    monkeypatch.setattr(model, "_build_sync_openai_client", lambda: client)
    tool = DateParsingTools(None, model)
    response = await wrapper(tool, "parse_temporal_expressions", False)(task_text="no dates", current_date="2026-12-12")
    assert response["success"] == 1
    completion.assert_called_once()
    request = completion.call_args.args[0]
    assert request.url.path == "/v1/responses"
    obs = spans.get_finished_spans()
    gens = [s for s in obs if s.attributes.get("langfuse.observation.type") == "generation"]
    assert len(gens) == 1
    assert gens[0].parent.span_id == next(s for s in obs if s.name == "parse_temporal_expressions").context.span_id
    assert gens[0].attributes["llm.model_name"] == "gpt-4o"


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_finish_running_tool_span(spans):
    import threading

    from datus.utils.mcp_execution import MCPToolExecutor

    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    executor = MCPToolExecutor(max_workers=1, max_queue_size=1)

    class Tools:
        def blocked(self):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return FuncToolResult(result="ok")

    call = create_static_tool_wrapper(
        "blocked", Tools().blocked, MCPToolConfig(), DatusMCPServer._format_result, executor
    )
    task = asyncio.create_task(call())
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        before_release = {s.name: s for s in spans.get_finished_spans()}
        assert "blocked" not in before_release
        root = before_release["mcp.tools/call blocked"]
        assert root.attributes["error.type"] == "cancelled"
        release.set()
        # A following job in the same one-worker pool means the original call actually finished.
        await executor.run(lambda: None)
        tool = next(s for s in spans.get_finished_spans() if s.name == "blocked")
        assert tool.parent.span_id == root.context.span_id
        assert tool.status.status_code != StatusCode.ERROR
        assert tool.end_time >= root.end_time
    finally:
        release.set()
        executor.shutdown()


@pytest.mark.asyncio
async def test_tracing_disabled_does_not_emit_even_with_a_host_provider(spans, monkeypatch):
    monkeypatch.setattr(get_observability_manager(), "_adapters", [])

    class Tools:
        def read(self):
            return FuncToolResult(result="ok")

    assert (await wrapper(Tools(), "read", False)())["result"] == "ok"
    assert not spans.get_finished_spans()
