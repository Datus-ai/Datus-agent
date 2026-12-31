# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytest_asyncio
from agents import Agent, ModelSettings, RunConfig, Runner, function_tool
from openai import AsyncOpenAI

from datus.models.chat_completions_model import ChatCompletionsDialect, DatusChatCompletionsModel
from datus.models.litellm_adapter import LiteLLMAdapter
from datus.models.observed_model import ObservedLitellmModel, ObservedResponsesModel
from datus.observability.model_call import ModelCall, current_model_call, model_phase, observation_run
from datus.observability.tool_calls import observe_tool_hooks


@pytest_asyncio.fixture(autouse=True)
async def close_model_test_clients(monkeypatch):
    # These tests make real local HTTP calls in separate pytest event loops.
    # Give each test its own LiteLLM logging worker so an impacted-suite xdist
    # worker cannot inherit a task bound to an event loop from an earlier test.
    from litellm import close_litellm_async_clients
    from litellm.litellm_core_utils import logging_worker

    test_logging_worker = logging_worker.LoggingWorker()
    monkeypatch.setattr(logging_worker, "GLOBAL_LOGGING_WORKER", test_logging_worker)

    yield
    try:
        await asyncio.wait_for(test_logging_worker.flush(), timeout=2)
    finally:
        await test_logging_worker.stop()
        await close_litellm_async_clients()


@pytest.fixture
def model_endpoint():
    """Real HTTP JSON/SSE evidence: header IDs deliberately differ from body IDs."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            number = len(requests)
            responses = self.path.endswith("/responses")
            self.send_response(200)
            self.send_header("x-request-id", f"provider-raw-{number}")
            streaming = request.get("stream", False)
            self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
            self.end_headers()
            tool_called = any(message.get("role") == "tool" for message in request.get("messages", []))
            tool_called |= any(item.get("type") == "function_call_output" for item in request.get("input", []))
            invoke = (
                bool(request.get("tools"))
                and not tool_called
                and (not responses or any(tool.get("name") == "echo" for tool in request["tools"]))
            )
            message = {"role": "assistant", "content": "done"}
            if invoke:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "tool-1", "type": "function", "function": {"name": "echo", "arguments": '{"text":"ok"}'}}
                    ],
                }
            if responses:
                response = {
                    "id": f"resp-body-{number}",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "test-model",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg-1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "done", "annotations": []}],
                        }
                    ],
                    "tools": request.get("tools", []),
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                }
                if invoke:
                    response["output"] = [
                        {
                            "type": "function_call",
                            "id": "fc-1",
                            "call_id": "tool-1",
                            "name": "echo",
                            "arguments": '{"text":"ok"}',
                            "status": "completed",
                        }
                    ]
                payload = (
                    {"type": "response.completed", "sequence_number": 0, "response": response}
                    if streaming
                    else response
                )
                wire = f"data: {json.dumps(payload)}\n\n" if streaming else json.dumps(payload)
            elif streaming:
                if invoke:
                    message["tool_calls"][0]["index"] = 0
                payload = {
                    "id": f"chatcmpl-body-{number}",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": message, "finish_reason": None}],
                }
                final = {
                    **payload,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if invoke else "stop"}],
                }
                usage = {
                    **payload,
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                }
                wire = (
                    f"data: {json.dumps(payload)}\n\ndata: {json.dumps(final)}\n\n"
                    f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n"
                )
            else:
                wire = json.dumps(
                    {
                        "id": f"chatcmpl-body-{number}",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "test-model",
                        "choices": [
                            {"index": 0, "message": message, "finish_reason": "tool_calls" if invoke else "stop"}
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                    }
                )
            self.wfile.write(wire.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("protocol", ["litellm", "responses", "native_chat"])
@pytest.mark.component
async def test_wire_tools_and_raw_ids_match_each_exported_generation(
    exported_calls, model_endpoint, protocol, streaming, monkeypatch
):
    exporter, _, _ = exported_calls
    endpoint, requests = model_endpoint
    executed = []
    tool_logger = Mock()
    monkeypatch.setattr("datus.observability.tool_calls.logger", tool_logger)

    @function_tool
    async def echo(text: str) -> str:
        """Echo a supplied string."""
        executed.append(text)
        return text

    @function_tool(is_enabled=False)
    async def hidden() -> str:
        """This disabled tool must not appear on the wire or in Available tools."""
        raise AssertionError("disabled tool ran")

    client = AsyncOpenAI(api_key="local-test-only", base_url=endpoint, max_retries=0)
    if protocol == "responses":
        model = ObservedResponsesModel("test-model", client)
    elif protocol == "native_chat":
        adapter = LiteLLMAdapter("openai", "test-model", "local-test-only", base_url=endpoint)
        model = DatusChatCompletionsModel(ChatCompletionsDialect.from_adapter(adapter), client)
    else:
        model = ObservedLitellmModel(model="openai/test-model", base_url=endpoint, api_key="local-test-only")
    agent = Agent(
        name="test",
        model=model,
        model_settings=ModelSettings(include_usage=True),
        tools=[echo, hidden],
        hooks=observe_tool_hooks(),
    )
    config = RunConfig(tracing_disabled=False, workflow_name="model-call-test")
    try:
        with observation_run():
            if streaming:
                result = Runner.run_streamed(agent, "Use echo.", run_config=config)
                async for _ in result.stream_events():
                    pass
            else:
                result = await Runner.run(agent, "Use echo.", run_config=config)
    finally:
        await client.close()
    assert result.final_output == "done"
    assert executed == ["ok"]
    spans = [span for span in exporter.get_finished_spans() if span.attributes.get("openinference.span.kind") == "LLM"]
    expected_events = [
        {
            "tool_call_id": "tool-1",
            "remote_correlation_id": "provider-raw-1",
            "model_call_id": spans[0].attributes["datus.llm.model_call_id"],
            "status": "success",
        }
        for _ in executed
    ]
    events = [
        {key: entry.kwargs[key] for key in ("tool_call_id", "remote_correlation_id", "model_call_id", "status")}
        for entry in tool_logger.debug.call_args_list
        if entry.args[0] == "tool.finished"
    ]
    assert events == expected_events
    assert [entry.args[0] for entry in tool_logger.debug.call_args_list] == ["tool.started", "tool.finished"]
    assert len(spans) == len(requests)
    assert len({span.attributes["datus.llm.model_call_id"] for span in spans}) == len(requests)
    for number, (span, request) in enumerate(zip(spans, requests), 1):
        attrs = span.attributes
        assert attrs["datus.llm.remote_correlation_id"] == f"provider-raw-{number}"
        assert attrs["datus.llm.tools_count"] == 1
        assert attrs["datus.llm.tools_capture_state"] == "complete"
        assert json.loads(attrs["llm.tools.0.tool.json_schema"]) == request["tools"][0]
        assert attrs["llm.tools.0.tool.name"] == "echo"
        assert json.loads(attrs["llm.invocation_parameters"])["tools"] == request["tools"]
        assert attrs["datus.llm.remote_correlation_coverage"] == "adapter_visible_response"
        assert attrs["llm.token_count.prompt"] == 10
        assert attrs["llm.token_count.completion"] == 2
        inputs = json.loads(attrs["input.value"])["messages"]
        assert inputs[0] == {"role": "user", "content": "Use echo."}
        assert attrs["llm.output_messages.0.message.role"] == "assistant"
        (output,) = json.loads(attrs["output.value"])["messages"]
        assert output["role"] == "assistant"
        if number == 1:
            assert output["tool_calls"] == [
                {"id": "tool-1", "type": "function", "function": {"name": "echo", "arguments": '{"text":"ok"}'}}
            ]
        else:
            content = output["content"]
            assert (content if isinstance(content, str) else "".join(part["text"] for part in content)) == "done"
        structured_text = protocol == "responses" or streaming
        assert attrs.get("llm.output_messages.0.message.content") == (
            "done" if number == 2 and not structured_text else None
        )
        assert attrs.get("llm.output_messages.0.message.contents.0.message_content.text") == (
            "done" if number == 2 and structured_text else None
        )
        expected_results = [{"role": "tool", "tool_call_id": "tool-1", "content": "ok"}] if number == 2 else []
        assert [message for message in inputs if message["role"] == "tool"] == expected_results
        assert not any(key.startswith("gen_ai.") for key in attrs)


def test_capture_policy_empty_tools_and_redaction(exported_calls):
    exporter, manager, provider = exported_calls
    tools = [{"type": "function", "function": {"name": "lookup", "description": "secret-123", "parameters": {}}}]
    manager._tracing_config.redact.patterns = [r"secret-\d+"]
    tracer = provider.get_tracer(__name__)
    for enabled, definitions in [(True, tools), (False, tools), (True, [])]:
        manager._tracing_config.capture.tool_definitions = enabled
        with (
            tracer.start_as_current_span("generation") as span,
            ModelCall(model="m", model_impl="test", protocol="test") as call,
        ):
            span.set_attribute("llm.invocation_parameters", json.dumps({"temperature": 0.5, "tools": definitions}))
            call.bind_span(span)
            call.request({"tools": definitions})
    spans = exporter.get_finished_spans()
    assert spans[0].attributes["datus.llm.tools_capture_state"] == "redacted"
    assert "secret-123" not in json.dumps(dict(spans[0].attributes))
    assert spans[1].attributes["datus.llm.tools_count"] == 1
    assert spans[1].attributes["datus.llm.tools_capture_state"] == "disabled"
    assert not any(key.startswith("llm.tools.") for key in spans[1].attributes)
    assert "tools" not in json.loads(spans[1].attributes.get("llm.invocation_parameters", "{}"))
    assert spans[2].attributes["datus.llm.tools_count"] == 0
    assert spans[2].attributes["datus.llm.tools_capture_state"] == "complete"
    assert json.loads(spans[2].attributes["llm.invocation_parameters"])["tools"] == []
    assert [json.loads(s.attributes["llm.invocation_parameters"])["temperature"] for s in spans] == [0.5] * 3


@pytest.mark.asyncio
async def test_cancel_after_headers_and_concurrent_calls_do_not_lose_or_mix_ids(exported_calls):
    exporter, _, provider = exported_calls

    async def invoke(request_id):
        with provider.get_tracer(__name__).start_as_current_span("generation") as span:
            with ModelCall(model="m", model_impl="test", protocol="test") as call:
                call.bind_span(span)
                call.request({"tools": []})
                call.response(
                    SimpleNamespace(_response_headers={"X-Request-ID": request_id}, id="wrong"), streaming=True
                )
                await asyncio.sleep(0)
                assert current_model_call() is call
                if request_id == "cancelled":
                    raise asyncio.CancelledError()

    await asyncio.gather(invoke("cancelled"), invoke("succeeded"), return_exceptions=True)
    spans = {span.attributes["datus.llm.remote_correlation_id"]: span for span in exporter.get_finished_spans()}
    assert spans["cancelled"].attributes["datus.llm.status"] == "cancelled"
    assert spans["succeeded"].attributes["datus.llm.status"] == "success"
    assert current_model_call() is None


def test_stream_chunks_do_not_re_export_the_span(exported_calls, monkeypatch):
    # Regression: response() runs once per raw LiteLLM chunk, and every export
    # re-redacts and re-serialises all tool definitions. Exporting on each
    # chunk made one streamed reply cost (chunks x tools) redactions on the
    # event loop and froze the backend for tens of seconds. The number of
    # exports must not depend on how many chunks the stream has.
    exporter, _, provider = exported_calls
    tools = [
        {"type": "function", "function": {"name": f"tool_{i}", "description": "d", "parameters": {"type": "object"}}}
        for i in range(5)
    ]
    exports = []
    export_to = ModelCall.export_to

    def counting_export_to(self, span):
        exports.append(self.model_call_id)
        return export_to(self, span)

    monkeypatch.setattr(ModelCall, "export_to", counting_export_to)
    tracer = provider.get_tracer(__name__)
    counts = {}
    for chunks in (3, 300):
        exports.clear()
        with (
            tracer.start_as_current_span("generation") as span,
            ModelCall(model="m", model_impl="test", protocol="test") as call,
        ):
            call.bind_span(span)
            call.request({"tools": tools})
            call.response(SimpleNamespace(_response_headers={"x-request-id": f"req-{chunks}"}), streaming=True)
            # New information still reaches the span when it arrives, not only at the end.
            assert span.attributes["datus.llm.remote_correlation_id"] == f"req-{chunks}"
            for _ in range(chunks):
                call.response(SimpleNamespace(id="chatcmpl-1", usage=None))
            call.response(
                SimpleNamespace(id="chatcmpl-1", usage={"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12})
            )
            assert span.attributes["datus.llm.total_tokens"] == 12
        counts[chunks] = len(exports)

    assert counts[3] == counts[300]
    spans = exporter.get_finished_spans()
    assert [s.attributes["datus.llm.remote_correlation_id"] for s in spans] == ["req-3", "req-300"]
    assert [s.attributes["datus.llm.tools_captured_count"] for s in spans] == [5, 5]
    assert [s.attributes["datus.llm.status"] for s in spans] == ["success", "success"]


@pytest.fixture
def usage_on_every_chunk_endpoint():
    """Real SSE stream that reports running token usage on every chunk.

    Some OpenAI-compatible servers (vLLM's continuous_usage_stats, for one) do
    this. The number of content chunks is read from ``state`` per request.
    """
    state = {"content_chunks": 0, "usage_chunks_sent": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("x-request-id", "provider-raw-usage")
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            total = state["content_chunks"]
            for index in range(total + 1):
                finished = index == total
                completion = min(index + 1, total)
                chunk = {
                    "id": "chatcmpl-usage",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {} if finished else {"content": "x"},
                            "finish_reason": "stop" if finished else None,
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": completion, "total_tokens": 10 + completion},
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                state["usage_chunks_sent"] += 1
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", state
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


@pytest.mark.asyncio
@pytest.mark.component
@pytest.mark.parametrize("native", [False, True])
async def test_usage_on_every_chunk_does_not_re_export_per_chunk(
    exported_calls, usage_on_every_chunk_endpoint, monkeypatch, native
):
    # LiteLLM coalesces running counts. The native SDK forwards every chunk.
    exporter, _, _ = exported_calls
    endpoint, state = usage_on_every_chunk_endpoint

    @function_tool
    async def lookup(name: str) -> str:
        """Look a name up."""
        return name

    exports = []
    export_to = ModelCall.export_to

    def counting_export_to(self, span):
        exports.append(self.model_call_id)
        return export_to(self, span)

    monkeypatch.setattr(ModelCall, "export_to", counting_export_to)
    # The terminal totals are LiteLLM's to compute (it re-tokenises the streamed
    # text rather than trusting a provider's running counts), so pinning numbers
    # would test LiteLLM. What this change owns is that the span ends up with
    # the LAST usage the call received, not a value left over from an earlier
    # export. Record that last value per call and compare against the span.
    last_total_tokens = {}
    usage = ModelCall.usage

    def recording_usage(self, value):
        result = usage(self, value)
        if value is not None:
            last_total_tokens[self.model_call_id] = self.fields.get("total_tokens")
        return result

    monkeypatch.setattr(ModelCall, "usage", recording_usage)
    config = RunConfig(tracing_disabled=False, workflow_name="usage-every-chunk-test")
    counts = {}
    for content_chunks in (3, 300):
        exports.clear()
        state.update(content_chunks=content_chunks, usage_chunks_sent=0)
        agent = Agent(
            name="usage",
            model=LiteLLMAdapter("openai", "test-model", "local-test-only", base_url=endpoint).get_agents_sdk_model()
            if native
            else ObservedLitellmModel(model="openai/test-model", base_url=endpoint, api_key="local-test-only"),
            model_settings=ModelSettings(include_usage=True),
            tools=[lookup],
        )
        try:
            result = Runner.run_streamed(agent, "Say x.", run_config=config)
            async for _ in result.stream_events():
                pass
        finally:
            if native:
                await agent.model.aclose()
        assert result.final_output == "x" * content_chunks
        assert state["usage_chunks_sent"] == content_chunks + 1
        counts[content_chunks] = len(exports)

    assert counts[3] == counts[300]
    spans = [span for span in exporter.get_finished_spans() if span.attributes.get("openinference.span.kind") == "LLM"]
    assert [span.attributes["datus.llm.remote_correlation_id"] for span in spans] == ["provider-raw-usage"] * 2
    assert all(isinstance(span.attributes.get("datus.llm.total_tokens"), int) for span in spans)
    terminal = [last_total_tokens.get(span.attributes["datus.llm.model_call_id"]) for span in spans]
    assert all(isinstance(total, int) for total in terminal)
    assert [span.attributes["datus.llm.total_tokens"] for span in spans] == terminal


def test_no_synthetic_id_and_summary_phase():
    with model_phase("compact_summary"), ModelCall(model="m", model_impl="test", protocol="test") as call:
        call.request({"tools": [], "tool_choice": "none"})
        call.response(SimpleNamespace(id="__fake_id__", _response_headers={}))
    assert "remote_correlation_id" not in call.fields
    assert call.fields["remote_correlation_status"] == "absent"
    assert call.fields["phase"] == "compact_summary"


@pytest.mark.asyncio
@pytest.mark.parametrize("tracing_disabled", [False, True])
@pytest.mark.component
async def test_same_named_concurrent_agents_do_not_compare_each_others_tools(
    exported_calls, model_endpoint, tracing_disabled, monkeypatch
):
    log = Mock()
    monkeypatch.setattr("datus.observability.model_call.logger", log)

    @function_tool
    async def lookup_a() -> str:
        return "a"

    @function_tool
    async def lookup_b() -> str:
        return "b"

    endpoint, _ = model_endpoint
    client = AsyncOpenAI(api_key="local-test-only", base_url=endpoint, max_retries=0)
    try:
        # Shared model and outer operation are common for parallel sub-agent tasks.
        model = ObservedResponsesModel("test-model", client)
        with observation_run():
            await asyncio.gather(
                *(
                    Runner.run(
                        Agent(name="worker", model=model, tools=[tool]),
                        "Test.",
                        run_config=RunConfig(tracing_disabled=tracing_disabled),
                    )
                    for tool in (lookup_a, lookup_b)
                )
            )
    finally:
        await client.close()
    events = [call.args[0] for call in log.method_calls]
    assert "tools.changed" not in events
    assert events.count("tools.available") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("tracing_disabled", [False, True])
@pytest.mark.component
async def test_sdk_handled_tool_exception_is_not_logged_as_success(
    exported_calls, model_endpoint, monkeypatch, tracing_disabled
):
    @function_tool(name_override="echo")
    async def fail(text: str) -> str:
        raise ValueError("controlled failure")

    endpoint, _ = model_endpoint
    tool_logger = Mock()
    monkeypatch.setattr("datus.observability.tool_calls.logger", tool_logger)
    model = ObservedLitellmModel(model="openai/test-model", base_url=endpoint, api_key="local-test-only")
    with observation_run():
        result = await Runner.run(
            Agent(name="test", model=model, tools=[fail], hooks=observe_tool_hooks()),
            "Test.",
            run_config=RunConfig(tracing_disabled=tracing_disabled),
        )
    assert result.final_output == "done"
    finished = next(entry for entry in tool_logger.debug.call_args_list if entry.args[0] == "tool.finished")
    assert finished.kwargs["status"] == ("returned" if tracing_disabled else "error")


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.component
async def test_tool_definition_capture_is_independent_of_prompt_content(exported_calls, model_endpoint, enabled):
    from openinference.instrumentation import TraceConfig

    from datus.observability.adapters.otlp import _build_openinference_trace_config
    from datus.observability.config import TracingConfig
    from datus.observability.openai_agents import instrument_openai_agents

    exporter, manager, provider = exported_calls
    config = TracingConfig.from_dict(
        {"enabled": True, "capture_content": False, "capture": {"tool_definitions": enabled}}
    )
    manager._tracing_config = config
    instrument_openai_agents(tracer_provider=provider, config=_build_openinference_trace_config(TraceConfig, config))

    @function_tool
    async def lookup() -> str:
        return "ok"

    endpoint, _ = model_endpoint
    client = AsyncOpenAI(api_key="local-test-only", base_url=endpoint, max_retries=0)
    try:
        await Runner.run(
            Agent(name="test", model=ObservedResponsesModel("test-model", client), tools=[lookup]),
            "PRIVATE-PROMPT-TEXT",
            run_config=RunConfig(tracing_disabled=False),
        )
    finally:
        await client.close()
    (span,) = [s for s in exporter.get_finished_spans() if s.attributes.get("openinference.span.kind") == "LLM"]
    assert span.attributes["datus.llm.tools_capture_state"] == ("complete" if enabled else "disabled")
    assert span.attributes["datus.llm.tools_count"] == 1
    if enabled:
        assert json.loads(span.attributes["llm.tools.0.tool.json_schema"])["name"] == "lookup"
        assert json.loads(span.attributes["llm.invocation_parameters"])["tools"][0]["name"] == "lookup"
    else:
        assert not any(key.startswith("llm.tools.") for key in span.attributes)
        assert "tools" not in json.loads(span.attributes.get("llm.invocation_parameters", "{}"))
    assert "gen_ai.input.messages" not in span.attributes
    assert "gen_ai.output.messages" not in span.attributes
    assert "PRIVATE-PROMPT-TEXT" not in json.dumps(dict(span.attributes))
