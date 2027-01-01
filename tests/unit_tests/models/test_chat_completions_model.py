# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Chat Completions wire contracts through the real OpenAI and Agents SDKs."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace

import certifi
import httpx
import litellm
import openai
import pytest
from agents import ModelSettings, RunConfig, Runner, function_tool
from agents.models._retry_runtime import provider_managed_retries_disabled
from agents.models.interface import ModelTracing

from datus.configuration.agent_config import ModelConfig
from datus.models.base import LLMBaseModel
from datus.models.chat_completions_model import ChatCompletionsDialect
from datus.models.litellm_adapter import LiteLLMAdapter
from datus.models.request_capacity import effective_request
from datus.observability.model_call import current_model_call
from datus.utils.exceptions import DatusException, ErrorCode

pytestmark = pytest.mark.component
PRIVATE = "https://gateway.example/v1"


def build(provider, model, **kwargs):
    if provider == "openai":
        kwargs.setdefault("base_url", PRIVATE)
    return LLMBaseModel.from_config(ModelConfig(type=provider, model=model, api_key="test", max_retry=1, **kwargs))


async def invoke(agent, items="hello"):
    try:
        return await agent.model.get_response(
            agent.instructions, items, agent.model_settings, [], None, [], ModelTracing.DISABLED
        )
    finally:
        await agent.model.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,name,wire,endpoint,effort,expected",
    [
        (
            "deepseek",
            "deepseek/deepseek-flash",
            "deepseek-flash",
            "https://api.deepseek.com",
            "high",
            {"thinking": {"type": "enabled"}},
        ),
        (
            "deepseek",
            "deepseek-v4-pro",
            "deepseek-v4-pro",
            "https://api.deepseek.com",
            "none",
            {"thinking": {"type": "disabled"}, "reasoning_effort": "none"},
        ),
        ("kimi", "moonshot/kimi-k3", "kimi-k3", "https://api.moonshot.cn/v1", "medium", {"reasoning_effort": "high"}),
        ("kimi", "kimi-k2.6", "kimi-k2.6", "https://api.moonshot.cn/v1", "none", {"thinking": {"type": "disabled"}}),
        ("qwen", "dashscope/qwen-max", "qwen-max", "https://dashscope.aliyuncs.com/compatible-mode/v1", "high", {}),
        ("glm", "openai/glm-5.3", "glm-5.3", "https://open.bigmodel.cn/api/paas/v4", "high", {}),
        ("minimax", "MiniMax-M2", "MiniMax-M2", "https://api.minimaxi.com/v1", "low", {}),
        (
            "openrouter",
            "openrouter/anthropic/claude-sonnet-4",
            "anthropic/claude-sonnet-4",
            "https://openrouter.ai/api/v1",
            "max",
            {"reasoning_effort": "xhigh"},
        ),
        ("openai", "z-ai/yumcode-pro", "z-ai/yumcode-pro", PRIVATE, "medium", {}),
        ("openai", "openai/gpt-5-mini", "gpt-5-mini", PRIVATE, "medium", {"reasoning_effort": "medium"}),
        ("openai", "o3", "o3", PRIVATE, "low", {"reasoning_effort": "low"}),
    ],
)
async def test_same_wire_dialect_for_generation_json_probe_and_agent(
    chat_http, monkeypatch, provider, name, wire, endpoint, effort, expected
):
    if provider == "openrouter":
        monkeypatch.setattr(litellm, "supports_reasoning", lambda model: model == name)
    model = build(provider, name, reasoning_effort=effort, max_tokens=512, temperature=0.4, top_p=0.8)
    chat_http.content = '{"ok":true}'
    assert model.generate("hello") == chat_http.content
    assert model.generate_with_json_output("hello") == {"ok": True}
    assert await model.test_connection() == (True, "")
    result = await invoke(model._build_agent("hello", str, False, {}, []))
    assert result.output[-1].content[0].text == chat_http.content
    assert chat_http.bodies[1]["response_format"] == {"type": "json_object"}
    assert len(chat_http.requests) == 4
    for request, body, limit in zip(chat_http.requests, chat_http.bodies, [512, 512, 1, 512], strict=True):
        assert str(request.url) == endpoint + "/chat/completions"
        assert body["model"] == wire
        assert {
            k: body[k] for k in ("reasoning_effort", "thinking", "enable_thinking", "usage") if k in body
        } == expected
        key = "max_completion_tokens" if wire in {"o3", "gpt-5-mini"} else "max_tokens"
        assert {k: body[k] for k in ("max_tokens", "max_completion_tokens") if k in body} == {key: limit}
        sampling = {} if provider == "kimi" or wire in {"o3", "gpt-5-mini"} else {"temperature": 0.4, "top_p": 0.8}
        assert {k: body[k] for k in ("temperature", "top_p") if k in body} == sampling
    assert len(chat_http.used_clients) == 4
    assert all(client.is_closed for client in chat_http.used_clients)


@pytest.mark.parametrize(
    "name,effort,expected",
    [
        ("kimi-k3", "minimal", {"reasoning_effort": "low"}),
        ("kimi-k3", "max", {"reasoning_effort": "max"}),
        ("kimi-k3", "none", {}),
        ("kimi-k3", "off", {}),
        ("kimi-k2.6", "high", {}),
        ("kimi-k2.6", None, {}),
        ("moonshot-v1-8k", "high", {"temperature": 1, "top_p": 0.8}),
        ("kimi-k2", "none", {"temperature": 1, "top_p": 0.8}),
    ],
)
def test_kimi_sampling_and_reasoning(name, effort, expected, chat_http):
    build("kimi", name, reasoning_effort=effort).generate("test", temperature=1.6, top_p=0.8)
    body = chat_http.bodies[0]
    assert {k: body[k] for k in ("temperature", "top_p", "reasoning_effort", "thinking") if k in body} == expected


@pytest.mark.parametrize(
    "provider,name,effort,padded",
    [
        ("deepseek", "deepseek-flash", "high", [0, 1]),
        ("deepseek", "deepseek-reasoner", None, [0, 1]),
        ("deepseek", "deepseek-v4-pro", "none", []),
        ("deepseek", "deepseek-chat", "off", []),
        ("kimi", "kimi-k3", "low", [1]),
        ("kimi", "kimi-k2.6", None, [1]),
        ("kimi", "kimi-k2", "high", []),
    ],
)
def test_padding_preserves_replayed_content_and_session(provider, name, effort, padded):
    messages = [
        {"role": "assistant", "content": "hello"},
        {"role": "assistant", "tool_calls": [{"id": "1"}]},
        {"role": "assistant", "reasoning_content": "original", "tool_calls": [{"id": "2"}]},
    ]
    raw = {"messages": messages, "reasoning_effort": effort, "extra_body": {"other": True}}
    before = deepcopy(raw)
    dialect = ChatCompletionsDialect.from_adapter(LiteLLMAdapter(provider, name, "test"))
    body = effective_request(dialect.prepare_request(raw))
    assert raw == before
    assert body["other"] is True
    assert [i for i, m in enumerate(body["messages"]) if m.get("reasoning_content") == " "] == padded
    assert body["messages"][2]["reasoning_content"] == "original"
    assert ("thinking" in body) == (provider == "deepseek" and effort in ("high", "none"))


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,name", [("deepseek", "deepseek-v4-pro"), ("openrouter", "openai/gpt-4o-mini")])
async def test_empty_content_after_streamed_tool_call_keeps_result_adjacent(chat_http, provider, name):
    @function_tool
    async def read_probe() -> str:
        return "probe result"

    call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_probe", "arguments": "{}"}}

    def respond(request):
        turn = len(chat_http.bodies)
        deltas = [{"tool_calls": [call]}, {"content": ""}] if turn == 1 else [{"content": "done"}]
        finish = "tool_calls" if turn == 1 else "stop"
        base = {"id": f"response_{turn}", "object": "chat.completion.chunk", "created": 1, "model": name}
        frames = []
        for delta in deltas:
            choice = {"index": 0, "delta": delta, "finish_reason": None}
            frames.append(json.dumps({**base, "choices": [choice]}))
        frames.append(json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {frame}\n\n" for frame in [*frames, "[DONE]"]),
        )

    chat_http.handler = respond
    agent = build(provider, name)._build_agent("Read.", str, False, {}, [read_probe])
    try:
        result = Runner.run_streamed(agent, "Run the probe.", run_config=RunConfig(tracing_disabled=True))
        async for _ in result.stream_events():
            pass
    finally:
        await agent.model.aclose()

    assert result.final_output == "done"
    assert len(chat_http.bodies) == 2
    messages = chat_http.bodies[1]["messages"]
    index = next(i for i, message in enumerate(messages) if message.get("tool_calls"))
    assistant, tool = messages[index : index + 2]
    assert (assistant["role"], tool["role"]) == ("assistant", "tool")
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_1"
    assert tool["content"] == "probe result"


@pytest.mark.asyncio
async def test_kimi_parallel_tool_history_matches_capacity(chat_http):
    model = build("kimi", "kimi-k3", reasoning_effort="high")
    agent = model._build_agent("Read.", str, False, {}, [])
    items = [
        {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Reading.", "annotations": []}],
            "status": "completed",
        },
        {"type": "function_call", "call_id": "b", "name": "read", "arguments": "{}"},
        *[{"type": "function_call_output", "call_id": key, "output": "ok"} for key in ("a", "b")],
    ]
    original = deepcopy(items)
    plan = agent.model.capacity_payload("Read.", items, agent.model_settings, [], None, [])
    await invoke(agent, items)
    messages = chat_http.bodies[0]["messages"]
    assert messages == plan["messages"]
    assert [m["role"] for m in messages] == ["system", "assistant", "tool", "tool"]
    assert [c["id"] for c in messages[1]["tool_calls"]] == ["a", "b"]
    assert messages[1]["reasoning_content"] == " "
    assert items == original


@pytest.mark.asyncio
async def test_openai_proxy_uses_environment_endpoint_and_key(chat_http, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", PRIVATE)
    monkeypatch.setenv("OPENAI_API_KEY", "proxy-key")
    model = LLMBaseModel.from_config(ModelConfig(type="openai", model="local", api_key=None))
    assert model.generate("hello") == "done"
    await invoke(model._build_agent("hello", str, False, {}, []))
    assert len(chat_http.requests) == 2
    for request in chat_http.requests:
        assert str(request.url) == PRIVATE + "/chat/completions"
        assert request.headers["Authorization"] == "Bearer proxy-key"


@pytest.mark.parametrize("environment_key", [None, "official-account-key"])
@pytest.mark.asyncio
async def test_keyless_chat_transports_ignore_environment(chat_http, monkeypatch, environment_key):
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if environment_key:
        monkeypatch.setenv("OPENAI_API_KEY", environment_key)
    model = build("openai", "local")
    model.api_key = None
    assert model.generate("hello") == "done"
    adapter = LiteLLMAdapter("openai", "local", api_key="", base_url=PRIVATE)
    transport = adapter.get_agents_sdk_model()
    try:
        with provider_managed_retries_disabled(True):
            await transport.get_response(None, "hello", ModelSettings(), [], None, [], ModelTracing.DISABLED)
    finally:
        await transport.aclose()
    assert len(chat_http.requests) == 2
    for request in chat_http.requests:
        assert str(request.url) == PRIVATE + "/chat/completions"
        assert "authorization" not in request.headers


@pytest.mark.asyncio
async def test_direct_adapter_preserves_default_headers(chat_http, monkeypatch):
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Other: unrelated")
    adapter = LiteLLMAdapter(
        "openai", "local", "test", base_url=PRIVATE, default_headers={"X-Test": "yes", "User-Agent": "custom-client"}
    )
    model = adapter.get_agents_sdk_model()
    try:
        await model.get_response(None, "hello", ModelSettings(), [], None, [], ModelTracing.DISABLED)
        await model.get_response(
            None, "hello", ModelSettings(extra_headers={"User-Agent": "override"}), [], None, [], ModelTracing.DISABLED
        )
    finally:
        await model.aclose()
    for request, expected in zip(chat_http.requests, ["custom-client", "override"], strict=True):
        assert request.headers.get_list("X-Test") == ["yes"]
        assert request.headers.get_list("User-Agent") == [expected]
        assert "x-other" not in request.headers


@pytest.mark.parametrize(
    "configured,env,expected",
    [
        (False, "true", False),
        (certifi.where(), "false", certifi.where()),
        (None, "false", False),
        (None, certifi.where(), certifi.where()),
        (None, "  ", None),
    ],
)
@pytest.mark.asyncio
async def test_owned_clients_isolate_account_headers_and_honor_tls(chat_http, monkeypatch, configured, env, expected):
    monkeypatch.setenv("OPENAI_ORG_ID", "unrelated")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "unrelated")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Other: unrelated\nAuthorization: unrelated")
    monkeypatch.setenv("SSL_VERIFY", env)
    model = build(
        "glm", "glm-5", ssl_verify=configured, default_headers={"User-Agent": "custom-client", "X-Test": "yes"}
    )
    # Model initialization can publish the configured value into the environment.
    monkeypatch.setenv("SSL_VERIFY", env)
    check = model.summary_capacity_checker("summary", "continue", "responses", 512)
    assert check([{"role": "user", "content": "one"}]) > 0
    assert chat_http.clients == []
    model.generate("hello")
    await invoke(model._build_agent("hello", str, False, {}, []))
    assert len(chat_http.used_clients) == 2
    clients = dict(chat_http.clients)
    for client in chat_http.used_clients:
        assert client.is_closed
        assert clients[client] == expected
    for request in chat_http.requests:
        assert request.headers.get_list("User-Agent") == ["custom-client"]
        assert request.headers["Authorization"] == "Bearer test"
        assert request.headers["X-Test"] == "yes"
        assert not {"x-other", "openai-organization", "openai-project"}.intersection(request.headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["x-ds-trace-id", "msh-request-id", "trace-id", "x-request-id"])
async def test_nonstream_correlation_before_parse(chat_http, header):
    calls = []

    def respond(request):
        calls.append(current_model_call())
        return httpx.Response(
            200,
            headers={header: "remote"},
            json={
                "id": "completion",
                "object": "chat.completion",
                "model": "test",
                "created": 1,
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "answer"}}
                ],
            },
        )

    chat_http.handler = respond
    model = build("openai", "private")
    assert model.generate("hello") == "answer"
    await invoke(model._build_agent("hello", str, False, {}, []))
    assert len(calls) == 2
    for call in calls:
        assert call.fields["remote_correlation_id"] == "remote"
        assert call.fields["remote_correlation_source"] == f"header:{header}"
        assert call.fields["model_impl"] == "openai_chat_completions"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["complete", "error", "cancel", "early"])
async def test_native_glm_stream_lifecycle_and_chunk_request_id(chat_http, outcome):
    calls = []
    closed = asyncio.Event()
    waiting = asyncio.Event()

    class Frames(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = {
                "id": "completion",
                "request_id": "glm-request",
                "object": "chat.completion.chunk",
                "model": "glm-5",
                "created": 1,
                "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            if outcome == "error":
                yield b'data: {"error":{"message":"provider failure"}}\n\n'
            if outcome == "cancel":
                waiting.set()
                await asyncio.Event().wait()
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            closed.set()

    def respond(request):
        calls.append(current_model_call())
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Frames())

    chat_http.handler = respond
    transport = build("glm", "glm-5").litellm_adapter.get_agents_sdk_model()

    async def read():
        stream = transport.stream_response(None, "hi", ModelSettings(), [], None, [], ModelTracing.DISABLED)
        try:
            async for event in stream:
                if outcome == "early" and event.type == "response.output_text.delta":
                    return event.delta
                if event.type == "response.completed":
                    return event.response.output[0].content[0].text
        finally:
            await stream.aclose()

    try:
        if outcome == "error":
            with pytest.raises(openai.APIError, match="provider failure"):
                await read()
        elif outcome == "cancel":
            task = asyncio.create_task(read())
            await asyncio.wait_for(waiting.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await read() == "hello"
        await asyncio.wait_for(closed.wait(), 2)
        assert calls[0].fields["remote_correlation_id"] == "glm-request"
        assert calls[0].fields["remote_correlation_source"] == "field:request_id"
    finally:
        await transport.aclose()


@pytest.mark.parametrize(
    "status,code",
    [
        (401, ErrorCode.MODEL_AUTHENTICATION_ERROR),
        (408, ErrorCode.MODEL_TIMEOUT_ERROR),
        (429, ErrorCode.MODEL_RATE_LIMIT),
        (503, ErrorCode.MODEL_OVERLOADED),
        (504, ErrorCode.MODEL_TIMEOUT_ERROR),
    ],
)
def test_sync_retries_only_retryable_errors_on_one_client(chat_http, monkeypatch, status, code):
    delays = []
    monkeypatch.setattr("datus.models.openai_compatible.time", SimpleNamespace(sleep=delays.append))
    chat_http.handler = lambda request: httpx.Response(status, json={"error": {"message": "rejected"}})
    with pytest.raises(DatusException) as caught:
        build("openai", "private").generate("hi")
    assert caught.value.code == code
    assert delays == ([] if status == 401 else [1, 2, 4])
    assert len(chat_http.requests) == len(delays) + 1
    assert len(chat_http.clients) == 1 and chat_http.clients[0][0].is_closed


@pytest.mark.parametrize("status", [408, 504])
@pytest.mark.parametrize("json_output", [False, True])
def test_sync_generation_recovers_from_http_timeout(chat_http, monkeypatch, status, json_output):
    delays = []
    monkeypatch.setattr("datus.models.openai_compatible.time", SimpleNamespace(sleep=delays.append))

    def fail_once(request):
        chat_http.handler = None
        return httpx.Response(status, json={"error": {"message": "Gateway problem"}})

    chat_http.handler = fail_once
    model = build("openai", "private")
    if json_output:
        chat_http.content = '{"ok":true}'
        assert model.generate_with_json_output("hi") == {"ok": True}
    else:
        assert model.generate("hi") == "done"
    assert delays == [1]
    assert len(chat_http.bodies) == 2
    assert chat_http.bodies[0] == chat_http.bodies[1]


@pytest.mark.asyncio
async def test_deepseek_explicit_gateway_effort_survives_sdk_conversion(chat_http):
    model = build("deepseek", "deepseek-v4-flash", base_url=PRIVATE, reasoning_effort="high")
    agent = model._build_agent("hello", str, False, {}, [])
    agent.model_settings.extra_body = {"reasoning_effort": "low"}
    await invoke(agent)
    [body] = chat_http.bodies
    assert body["reasoning_effort"] == "low"
    assert body["thinking"] == {"type": "enabled"}


def test_extra_body_limit_and_reasoning_take_precedence(chat_http):
    model = build("openai", "Qwen3.5-397B", reasoning_effort="high")
    model.generate("hello", max_tokens=1024, extra_body={"max_completion_tokens": 512, "reasoning_effort": "low"})
    body = chat_http.bodies[0]
    assert body["max_completion_tokens"] == 512 and "max_tokens" not in body
    assert body["reasoning_effort"] == "low"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,name,session_name",
    [
        ("qwen", "qwen-max", "dashscope/qwen-max"),
        ("glm", "glm-5.3", "openai/glm-5.3"),
        ("minimax", "MiniMax-M2", "openai/MiniMax-M2"),
        ("openai", "deepseek/deepseek-reasoner", "deepseek/deepseek-reasoner"),
    ],
)
async def test_response_reasoning_replays_without_effort(chat_http, monkeypatch, provider, name, session_name):
    def respond(request):
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 1,
                "model": "resolved-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "answer",
                            "reasoning_content": "prior thoughts",
                        },
                    }
                ],
            },
        )

    chat_http.handler = respond
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    model = build(provider, name, base_url=None)
    result = await invoke(model._build_agent("", str, False, {}, []))
    history = result.to_input_items()
    assert history[0]["provider_data"]["model"] == session_name
    await invoke(model._build_agent("", str, False, {}, []), [*history, {"role": "user", "content": "continue"}])
    assert chat_http.bodies[1]["messages"][0]["reasoning_content"] == "prior thoughts"
    assert "reasoning_effort" not in chat_http.bodies[1]


@pytest.mark.asyncio
async def test_env_alias_uses_private_capacity_and_headers(monkeypatch, chat_http):
    monkeypatch.setenv("OPENAI_BASE_URL", PRIVATE)
    monkeypatch.setenv("OPENAI_API_BASE", "https://fallback.example/v1")
    monkeypatch.setattr(litellm, "model_cost", {})
    model = LLMBaseModel.from_config(ModelConfig(type="openai", model="Qwen3.5-397B", api_key="test"))
    assert model.request_capacity().send_default_output is False
    assert model.generate("hi") == "done"
    await invoke(model._build_agent("", str, False, {}, []))
    assert [str(r.url) for r in chat_http.requests] == [PRIVATE + "/chat/completions"] * 2
    for body in chat_http.bodies:
        assert body["model"] == "Qwen3.5-397B"
        assert not {"max_tokens", "max_completion_tokens", "prompt_cache_key", "prompt_cache_retention"}.intersection(
            body
        )


def test_openrouter_drops_unsupported_effort(chat_http, monkeypatch):
    monkeypatch.setattr(litellm, "supports_reasoning", lambda model: False)
    model = build("openrouter", "openai/gpt-4o", reasoning_effort="high")
    assert model.generate("hello") == "done"
    assert chat_http.bodies[0]["model"] == "openai/gpt-4o"
    assert "reasoning_effort" not in chat_http.bodies[0]
