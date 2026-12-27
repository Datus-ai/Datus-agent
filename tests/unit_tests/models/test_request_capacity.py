from itertools import product
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import anthropic
import litellm
import openai
import pytest
from agents import ModelSettings
from agents.models.interface import ModelTracing

from datus.configuration.agent_config import ModelConfig, load_model_config
from datus.models.openai_model import OpenAIModel
from datus.models.request_capacity import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_TOKENS,
    ContextCapacityError,
    RequestCapacity,
    effective_request,
    guard_request,
)
from datus.observability.model_call import ModelCall
from datus.tools.registry.contracts import tool_contract
from datus.utils.token_estimate import estimate_tokens

pytestmark = pytest.mark.component


def test_budget_uses_actual_output():
    capacity = RequestCapacity("gpt-4o", 262144, 8192)
    assert capacity.input_limit() == 240844
    assert capacity.input_limit(4000) == 245036


@pytest.mark.parametrize("custom", [False, True], ids=["official", "private"])
@pytest.mark.parametrize(
    "provider,name", [("claude", "claude-sonnet-4-5"), ("deepseek", "deepseek-v4-flash"), ("openai", "gpt-6.3-astra")]
)
def test_an_estimate_over_the_window_never_refuses_a_request(provider, name, custom):
    from datus.models.base import LLMBaseModel

    official = {"claude": "https://api.anthropic.com", "deepseek": "https://api.deepseek.com", "openai": None}
    model = LLMBaseModel.from_config(
        ModelConfig(
            type=provider,
            model=name,
            api_key="test",
            context_length=8192,
            max_tokens=1024,
            base_url="https://private.example/v1" if custom else official[provider],
        )
    )
    payload = {"messages": [{"role": "user", "content": "word " * 20000}]}
    assert model.request_capacity().check(payload) > model.request_capacity().input_limit()
    assert model.check_request(payload)["messages"] == payload["messages"]


def test_unresolved_capacity_has_defaults():
    assert RequestCapacity("unknown", None, 100).check({"input": "hello"}) > 0
    assert RequestCapacity("unknown-proxy-name", 262144, 100).check({"input": "hello"}) > 0


def test_custom_model_keeps_fallback_output_reservation_off_wire():
    model = OpenAIModel(
        ModelConfig(type="openai", model="private-deployment", api_key="test", base_url="https://private.example/v1")
    )
    capacity = model.request_capacity()
    assert capacity.default_output == model.max_tokens() == DEFAULT_MAX_TOKENS
    assert capacity.input_limit() == capacity.context_length - DEFAULT_MAX_TOKENS - capacity.margin
    assert "max_tokens" not in model.check_request({"input": "hello"})
    assert model._build_agent("", str, False, {}, []).model_settings.max_tokens is None
    assert model.check_request({"input": "hello", "max_tokens": 512})["max_tokens"] == 512
    assert model._build_agent("", str, False, {}, [], max_tokens=512).model_settings.max_tokens == 512


def test_custom_model_sends_known_output_default(monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/catalogued-custom-output",
        {"max_input_tokens": 128000, "max_output_tokens": 8192},
    )
    model = OpenAIModel(
        ModelConfig(
            type="openai", model="catalogued-custom-output", api_key="test", base_url="https://private.example/v1"
        )
    )
    assert model.check_request({"input": "hello"})["max_tokens"] == 8192
    assert model._build_agent("", str, False, {}, []).model_settings.max_tokens == 8192


def test_native_anthropic_keeps_required_output_parameter():
    from datus.models.claude_model import ClaudeModel

    model = ClaudeModel(
        ModelConfig(type="claude", model="private-deployment", api_key="test", base_url="https://private.example")
    )
    assert model.check_request({"messages": [{"role": "user", "content": "hello"}]})["max_tokens"] > 0


@pytest.mark.parametrize("context,output", product([None, 4096], [None, 512]))
def test_custom_model_capacity_settings_are_independently_optional(context, output):
    config = {
        "type": "openai",
        "model": "private-deployment",
        "api_key": "test",
        "base_url": "https://proxy.example/v1",
    }
    config.update({k: v for k, v in {"context_length": context, "max_tokens": output}.items() if v})
    model = OpenAIModel(load_model_config(config))
    capacity = model.request_capacity()
    expected_context = context or DEFAULT_CONTEXT_LENGTH
    expected_output = output or (1024 if context == 4096 else DEFAULT_MAX_TOKENS)
    assert model.context_length() == capacity.context_length == expected_context
    assert model.max_tokens() == capacity.default_output == expected_output
    # Resolving defaults must not persist them as explicit user overrides.
    assert model.model_config.context_length == context
    assert model.model_config.max_tokens == output
    request = {"messages": [{"role": "user", "content": "Describe the order schema"}]}
    assert model.check_request(request).get("max_tokens") == output
    assert model._build_agent("Follow the task", str, False, {}, []).model_settings.max_tokens == output
    assert model.check_request({**request, "max_tokens": 256})["max_tokens"] == 256


@pytest.mark.parametrize(
    "context,output,expected_output", [(65536, 12000, 12000), (2097152, 12000, 12000), (4096, 8192, 1024)]
)
def test_catalogue_specs_precede_defaults_for_both_sdk_and_request_budget(
    monkeypatch, context, output, expected_output
):
    import litellm

    monkeypatch.setitem(
        litellm.model_cost, "catalogued-deployment", {"max_input_tokens": context, "max_output_tokens": output}
    )
    model = OpenAIModel(ModelConfig(type="openai", model="catalogued-deployment", api_key="test"))
    capacity = model.request_capacity()
    assert model.context_length() == capacity.context_length == context
    assert model.max_tokens() == capacity.default_output == expected_output
    assert model._build_agent("", str, False, {}, []).model_settings.max_tokens == expected_output
    model.check_request({"messages": [{"role": "user", "content": "hello"}]})


def test_check_records_the_estimate_of_the_complete_request():
    capacity = RequestCapacity("private-deployment", 128000, 8192)
    payload = {
        "instructions": "Verify the order schema",
        "messages": [{"role": "user", "content": "SELECT amount FROM orders"}],
        "tools": [{"name": "describe_table", "description": "Read the table schema"}],
    }
    with ModelCall(model=capacity.model, model_impl="litellm", protocol="chat") as call:
        assert capacity.check(payload) == estimate_tokens(payload)
    assert call.fields["capacity_input_tokens"] == estimate_tokens(payload)
    assert call.fields["capacity_input_limit"] == capacity.input_limit()
    assert call.fields["capacity_over_budget"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["private-deployment", "z-ai/yumcode-pro"])
async def test_custom_model_without_new_settings_reaches_transport_despite_estimated_overflow(model_name):
    import litellm

    model = OpenAIModel(
        ModelConfig(type="openai", model=model_name, api_key="test", base_url="https://proxy.example/v1")
    )
    response = litellm.ModelResponse(
        model=model_name,
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    )
    with patch("litellm.acompletion", new_callable=AsyncMock, return_value=response) as send:
        # Requests above the former 256K fallback must reach the transport.
        prompt = "Inspect the schema.\n" + "column_name " * 25000
        result = await model.generate_with_tools(prompt, max_turns=1)
        assert result["content"] == "done"
        assert send.await_args.kwargs["max_tokens"] is None
        send.reset_mock()
        result = await model.generate_with_tools("\N{EURO SIGN}" * DEFAULT_CONTEXT_LENGTH, max_turns=1)
        assert result["content"] == "done"
        send.assert_awaited_once()


@pytest.mark.asyncio
async def test_real_tool_with_type_parameter_reaches_transport():
    import litellm
    from agents import function_tool

    @function_tool
    def search(type: str) -> str:
        """Search for a type of result."""
        return type

    model = OpenAIModel(
        ModelConfig(type="openai", model="private-deployment", api_key="test", base_url="https://proxy.example/v1")
    )
    response = litellm.ModelResponse(
        model="private-deployment",
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    )
    with patch("litellm.acompletion", new_callable=AsyncMock, return_value=response) as send:
        result = await model.generate_with_tools("hello", tools=[search], max_turns=1)
    assert result["content"] == "done"
    assert send.await_args.kwargs["tools"][0]["function"]["parameters"]["properties"]["type"]["type"] == "string"


def test_small_context_default_reserves_both_margin_and_input():
    model = OpenAIModel(ModelConfig(type="openai", model="gpt-4o", api_key="test", context_length=4096))
    capacity = model.request_capacity()
    assert capacity.margin == 2048
    assert model.max_tokens() == capacity.default_output == 1024
    assert capacity.input_limit() == 1024
    request = {"messages": [{"role": "user", "content": "hello"}]}
    assert model.check_request(request)["max_tokens"] == 1024
    assert model._build_agent("Hello", str, False, {}, []).model_settings.max_tokens == 1024
    assert model.check_request({**request, "max_tokens": 1500})["max_tokens"] == 1500
    with pytest.raises(ContextCapacityError, match="CONTEXT_LIMIT_EXCEEDED"):
        model.check_request({**request, "max_tokens": 2048})
    model.model_config.max_tokens = 2048
    assert model.max_tokens() == 2048
    with pytest.raises(ContextCapacityError, match="CONTEXT_LIMIT_EXCEEDED"):
        model.check_request(request)


def test_known_output_ceiling_is_not_silently_clamped():
    capacity = RequestCapacity("gpt-4o", 262144, 8192, output_ceiling=16384)
    with pytest.raises(ContextCapacityError, match="OUTPUT_LIMIT_EXCEEDED"):
        capacity.output_limit(20000)
    assert capacity.output_limit(4000) == 4000


@pytest.mark.parametrize("sdk", [openai, anthropic], ids=["openai", "anthropic"])
def test_effective_request_merges_sdk_overrides(sdk):
    payload = {
        "prompt": sdk.Omit(),
        "text": sdk.NotGiven(),
        "max_tokens": 100,
        "temperature": 1,
        "extra_args": {"max_tokens": 200, "temperature": sdk.NotGiven(), "tools": ["search"], "prompt": "first"},
        "extra_body": {"max_tokens": sdk.NotGiven(), "tools": sdk.Omit(), "prompt": None, "input": "hello"},
    }
    assert effective_request(payload) == {"max_tokens": 200, "temperature": 1, "prompt": None, "input": "hello"}


def test_guard_ignores_omitted_responses_fields():
    capacity = RequestCapacity("private-deployment", 8192, 1024)
    payload = {"input": "hello"}
    omitted = dict.fromkeys(("max_output_tokens", "prompt", "text", "tool_choice"), openai.Omit())
    with ModelCall(model=capacity.model, model_impl="openai_responses", protocol="responses") as call:
        assert guard_request(capacity, {**payload, **omitted}) == estimate_tokens(payload)
    assert call.fields["capacity_max_output_tokens"] == 1024


@pytest.mark.parametrize(
    "base,extra_body,reason",
    [
        (100, {"max_tokens": 8192}, "CONTEXT_LIMIT_EXCEEDED"),
        (8192, {"max_tokens": openai.NotGiven()}, "CONTEXT_LIMIT_EXCEEDED"),
        (8192, {"max_tokens": anthropic.Omit()}, None),
        (8192, {"max_completion_tokens": None}, "CONTEXT_LIMIT_EXCEEDED"),
        (8192, {"max_completion_tokens": 0}, "CONTEXT_SPEC_MISSING"),
        (8192, {"max_completion_tokens": False}, "CONTEXT_SPEC_MISSING"),
    ],
    ids=["override", "preserve", "remove", "null-alias", "zero", "false"],
)
def test_extra_body_effective_output_is_counted(base, extra_body, reason):
    capacity = RequestCapacity("gpt-4o", 8192, 100)
    content = {"messages": [{"role": "user", "content": "hello"}]}
    payload = {**content, "max_tokens": base, "extra_body": extra_body}
    if reason is None:
        assert guard_request(capacity, payload) == estimate_tokens(content)
    else:
        with pytest.raises(ContextCapacityError, match=reason):
            guard_request(capacity, payload)


@pytest.mark.parametrize("field,value", [("context_length", 0), ("max_tokens", -1), ("context_length", True)])
def test_model_capacity_config_is_validated(field, value):
    with pytest.raises(ValueError):
        ModelConfig(type="openai", api_key="test", model="proxy", **{field: value})


def test_capacity_config_round_trips():
    model = load_model_config(
        {
            "type": "openai",
            "model": "proxy",
            "context_length": 262144,
            "max_tokens": 8192,
        }
    )
    assert load_model_config(model.to_dict()) == model


@pytest.mark.parametrize("value", ["tiktoken:o200k_base", "/missing/tokenizer.json", "", 5])
def test_a_leftover_tokenizer_setting_is_ignored(value):
    """Contract: a removed YAML key must not stop an existing configuration from loading."""
    config = {"type": "openai", "model": "gpt-4o", "api_key": "test", "context_length": 262144}
    assert load_model_config({**config, "tokenizer_ref": value}) == load_model_config(config)


@pytest.fixture
def model():
    return OpenAIModel(
        ModelConfig(
            type="openai",
            api_key="test",
            model="gpt-4o",
            base_url="https://proxy.example/v1",
            context_length=8192,
            max_tokens=1024,
        )
    )


def test_direct_generation_is_blocked_before_http(model):
    model.model_config.max_tokens = 8192
    with patch("datus.models.openai_compatible.litellm.completion") as send:
        with pytest.raises(ContextCapacityError, match="leaves no room for input"):
            model.generate("hello")
    send.assert_not_called()


def test_sdk_and_summary_output_override_reaches_settings(model):
    agent = model._build_agent("", str, True, {}, [], max_tokens=400)
    assert agent.model_settings.max_tokens == 400
    assert model.max_tokens() == 1024


def test_rewriter_reserves_subscription_ceiling_instead_of_smaller_request(model):
    from types import SimpleNamespace

    from datus.agent.node.context_rewriter import MidTurnCompactor

    capacity = RequestCapacity("gpt-4o", 262144, 16384, supports_output_limit=False, output_ceiling=32768)
    with patch.object(model, "request_capacity", return_value=capacity):
        rewriter = MidTurnCompactor(SimpleNamespace(model=model))
        rewriter.set_request_context("system", [], 4000)
        assert rewriter._output_tokens == 32768


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_sdk_transport_blocks_before_http_for_both_modes(model, stream):
    agent = model._build_agent("", str, True, {}, [])
    with patch("litellm.acompletion", new_callable=AsyncMock) as send:
        with pytest.raises(ContextCapacityError, match="leaves no room for input"):
            await agent.model._fetch_response(
                "system",
                [{"role": "user", "content": "hello"}],
                ModelSettings(max_tokens=8192),
                [],
                None,
                [],
                MagicMock(),
                ModelTracing.DISABLED,
                stream=stream,
            )
    send.assert_not_called()


def test_response_transport_checks_merged_extra_body():
    from openai import AsyncOpenAI

    from datus.models.observed_model import ObservedResponsesModel

    transport = ObservedResponsesModel("gpt-4o", AsyncOpenAI(api_key="test"))
    transport._datus_capacity = RequestCapacity("gpt-4o", 8192, 100)
    with pytest.raises(ContextCapacityError, match="CONTEXT_LIMIT_EXCEEDED"):
        transport._build_response_create_kwargs(
            "system",
            [{"role": "user", "content": "hello"}],
            ModelSettings(max_tokens=100, extra_body={"max_output_tokens": 8192}),
            [],
            None,
            [],
        )


def test_native_transport_blocks_before_create():
    from datus.models.claude_model import ClaudeModel

    cfg = ModelConfig(
        type="claude",
        api_key="sk-ant-test",
        model="claude-sonnet-4-5",
        use_native_api=True,
        context_length=8192,
        max_tokens=1024,
    )
    native = ClaudeModel(cfg)
    with patch.object(native, "_raw_anthropic_messages_create") as send:
        with pytest.raises(ContextCapacityError, match="leaves no room for input"):
            native._anthropic_messages_create(
                model=cfg.model, messages=[{"role": "user", "content": "hello"}], max_tokens=8192
            )
    send.assert_not_called()


@pytest.mark.asyncio
async def test_summary_chunks_and_merge_each_fit_actual_budget(model):
    from datus.models.summary_chunks import bounded_summary, summary_payload

    items = [{"role": "user", "content": "word " * 3500}]
    with patch.object(
        model,
        "summarize_items",
        new_callable=AsyncMock,
        return_value={"content": "short summary", "usage": {"output_tokens": 3}},
    ) as summarize:
        text, used = await bounded_summary(
            model, items, instruction="summarize", prompt="keep progress", item_format="responses", agent_name="test"
        )
    assert text == "short summary"
    assert 2 < summarize.await_count <= 8
    assert used == summarize.await_count * 3
    for call in summarize.await_args_list:
        assert call.kwargs["max_tokens"] == 4000
        model.request_capacity().check(summary_payload(call.args[0], "summarize", "keep progress"), 4000)
    assert items[0]["content"] == "word " * 3500
    assert model.max_tokens() == 1024


@pytest.mark.asyncio
async def test_summary_chunks_fit_the_real_sdk_transport(model):
    import litellm

    from datus.models.summary_chunks import bounded_summary

    response = litellm.ModelResponse(
        model="gpt-4o",
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "short summary"}}],
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    )
    # Exercise the real summary method, SDK converter, and transport guard.
    # Only the external completion is replaced; an oversized planned chunk
    # fails in the actual transport before this mock can be reached.
    with patch("litellm.acompletion", new_callable=AsyncMock, return_value=response) as send:
        summary, _ = await bounded_summary(
            model,
            [{"role": "assistant", "content": "catalog entry " * 2000}],
            instruction="Retain project decisions.",
            prompt="Summarize progress.",
            item_format="responses",
            agent_name="test",
        )
    assert summary == "short summary"
    assert 2 < send.await_count <= 8


@pytest.mark.asyncio
async def test_summary_planning_supports_official_responses_transport():
    from datus.models.summary_chunks import bounded_summary

    model = OpenAIModel(
        ModelConfig(type="openai", api_key="test", model="gpt-4o", context_length=8192, max_tokens=1024)
    )
    with patch.object(
        model, "summarize_items", new_callable=AsyncMock, return_value={"content": "short summary", "usage": {}}
    ) as summarize:
        text, _ = await bounded_summary(
            model,
            [{"role": "assistant", "content": "catalog entry " * 2000}],
            instruction="Retain project decisions.",
            prompt="Summarize progress.",
            item_format="responses",
            agent_name="test",
        )
    assert text == "short summary"
    assert 2 < summarize.await_count <= 8


@pytest.mark.asyncio
async def test_summary_budget_exhaustion_does_not_start_unbounded_calls(model):
    from datus.models.summary_chunks import bounded_summary

    with patch.object(model, "summarize_items", new_callable=AsyncMock) as summarize:
        with pytest.raises(ContextCapacityError, match="SUMMARY_LIMIT_EXCEEDED"):
            await bounded_summary(
                model,
                [{"role": "user", "content": "word " * 50000}],
                instruction="summarize",
                prompt="keep facts",
                item_format="responses",
                agent_name="test",
            )
    summarize.assert_not_awaited()


def test_subscription_budget_reserves_service_ceiling_without_wire_parameter():
    capacity = RequestCapacity("gpt-4o", 262144, 16384, supports_output_limit=False, output_ceiling=32768)
    assert capacity.output_limit(4000) == 32768
    assert capacity.input_limit(4000) == 216268


def test_codex_responses_builder_reserves_subscription_ceiling(monkeypatch):
    from datus.models.codex_model import CodexModel

    name = "gpt-5.3-codex"
    monkeypatch.setitem(litellm.model_cost, name, {"max_output_tokens": 32768})
    with patch("datus.models.codex_model.OAuthManager"):
        model = CodexModel(ModelConfig(type="codex", api_key="test", model=name, max_tokens=1024))
    transport = model._get_responses_model()
    with ModelCall(model=name, model_impl="codex", protocol="responses") as call:
        params = transport._build_response_create_kwargs("system", "hello", ModelSettings(), [], None, [])
    assert isinstance(params["max_output_tokens"], openai.Omit)
    assert call.fields["capacity_max_output_tokens"] == 32768


@pytest.mark.parametrize("structured", [False, True])
def test_subscription_capacity_failure_keeps_diagnostics_without_retry(structured):
    from datus.models.codex_model import CodexModel

    with patch("datus.models.codex_model.OAuthManager"):
        model = CodexModel(ModelConfig(type="codex", api_key="", model="gpt-5.3-codex", auth_type="oauth"))
    error = ContextCapacityError("CONTEXT_LIMIT_EXCEEDED", "too large", input_tokens=200000)
    with (
        patch.object(model, "_refresh_client_token"),
        patch.object(model, "_generate_direct_response", side_effect=error) as send,
    ):
        with pytest.raises(ContextCapacityError) as raised:
            (model.generate_with_json_output if structured else model.generate)("prompt")
    assert raised.value is error
    assert send.call_count == 1
    model.oauth_manager.refresh_tokens.assert_not_called()


@pytest.mark.asyncio
async def test_a_request_over_the_estimate_is_sent_when_compaction_fails(model):
    from types import SimpleNamespace

    from datus.agent.node.context_rewriter import MidTurnCompactor

    node = SimpleNamespace(
        model=model,
        compact_mid_turn=AsyncMock(side_effect=RuntimeError("summary failed")),
        context_length=8192,
        running_turn_usage=None,
    )
    rewriter = MidTurnCompactor(node)
    rewriter.set_request_context("system", [], 1024)
    items = [{"role": "user", "content": "word " * 20000}]
    assert await rewriter.rewrite_sdk_input(items) == items
    node.compact_mid_turn.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_room_for_input_stops_before_compaction(model):
    from types import SimpleNamespace

    from datus.agent.node.context_rewriter import MidTurnCompactor

    node = SimpleNamespace(model=model, compact_mid_turn=AsyncMock(), context_length=8192, running_turn_usage=None)
    rewriter = MidTurnCompactor(node)
    rewriter.set_request_context("system", [], 8192)
    with pytest.raises(ContextCapacityError, match="leaves no room for input"):
        await rewriter.rewrite_sdk_input([{"role": "user", "content": "hello"}])
    node.compact_mid_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_real_sdk_receives_native_page_without_reader(model, tmp_path, two_turn_agents_model):
    """The producer returns a page to both the model and tool events."""
    from types import SimpleNamespace

    from agents import Agent, Runner

    from datus.agent.node.context_rewriter import MidTurnCompactor
    from datus.models.base import LLMBaseModel
    from datus.tools.func_tool.base import FuncToolResult, trans_to_function_tool
    from datus.utils.result_pagination import SnapshotStore, list_page, native_pagination
    from datus.utils.tool_archive import ToolArchive
    from datus.utils.tool_result_store import ToolResultStore, parse_result

    tables = [{"name": f"table_{i}"} for i in range(30000)]

    @tool_contract(access="read", direct_call=True, category="db_tools")
    @native_pagination()
    def list_tables(page_size: int | None = None):
        """Return a table inventory page, default 200, with no hard size cap."""
        rid = SnapshotStore().save("list_tables", tables, {}, {})
        return FuncToolResult(result=list_page(tables, rid, page_size, 0))

    store = ToolResultStore(ToolArchive("p", "s", base_dir=tmp_path))
    node = SimpleNamespace(
        model=model,
        context_length=8192,
        running_turn_usage=None,
        _get_tool_result_store=lambda: store,
        compact_mid_turn=AsyncMock(return_value={"mode": "noop", "success": True}),
    )
    rewriter = MidTurnCompactor(node)
    scripted = two_turn_agents_model(tool_name="list_tables")
    agent = Agent(name="paging", model=scripted, tools=[trans_to_function_tool(list_tables)])
    config = LLMBaseModel._build_run_config(model, context_rewriter=rewriter, agent_name="paging")
    config.tracing_disabled = True
    run = Runner.run_streamed(agent, input="inspect tables", run_config=config)
    events = [event async for event in run.stream_events()]
    assert scripted.turn == 2
    output = next(item for item in scripted.inputs[1] if item.get("type") == "function_call_output")
    page = parse_result(output["output"])
    assert page["result"]["has_more"] is True
    assert len(page["result"]["items"]) == 200
    raw_event = next(
        event.item for event in events if getattr(getattr(event, "item", None), "type", None) == "tool_call_output_item"
    )
    assert raw_event.output == page
    assert len(tables) == 30000


@pytest.mark.parametrize(
    "setting,output",
    [("config", 16384), ("max_tokens", 16384), ("max_completion_tokens", 8192), ("max_output_tokens", 6144)],
)
def test_explicit_output_reservation_must_fit_configured_window(setting, output):
    model = OpenAIModel(
        ModelConfig(
            type="openai",
            model="private-deployment",
            api_key="test",
            base_url="https://private.example/v1",
            context_length=8192,
            max_tokens=output if setting == "config" else 1024,
        )
    )
    payload = {"messages": [{"role": "user", "content": "hello"}]}
    if setting != "config":
        payload[setting] = output
    with pytest.raises(ContextCapacityError, match="CONTEXT_LIMIT_EXCEEDED"):
        model.check_request(payload)


@pytest.mark.parametrize("name", ["gpt-4o", "private-deployment"])
def test_inferred_custom_window_does_not_reject_explicit_output_reservation(name):
    model = OpenAIModel(
        ModelConfig(
            type="openai", model=name, api_key="test", base_url="https://private.example/v1", max_tokens=2000000
        )
    )
    assert model.check_request({"input": "hello"})["max_tokens"] == 2000000


@pytest.mark.parametrize("name", ["gpt-4o", "gpt-4o-selfhost"])
def test_custom_endpoint_explicit_output_overrides_catalog_ceiling(name):
    model = OpenAIModel(
        ModelConfig(type="openai", model=name, api_key="test", base_url="https://private.example/v1", max_tokens=32768)
    )
    request = model.check_request({"messages": [{"role": "user", "content": "hello"}]})
    assert request["max_tokens"] == 32768
    assert model._build_agent("", str, False, {}, []).model_settings.max_tokens == 32768


def test_missing_limits_use_flash_budget_and_leave_room_for_input():
    model = OpenAIModel(
        ModelConfig(type="openai", model="private-deployment", api_key="test", base_url="https://private.example/v1")
    )
    assert model.context_length() == 1048576
    assert model.max_tokens() == 384000
    assert "max_tokens" not in model.check_request({"input": "hello"})

    small = OpenAIModel(ModelConfig(type="openai", model="private-deployment", api_key="test", context_length=32768))
    assert 0 < small.max_tokens() < small.context_length() // 2

    missing = RequestCapacity("private-deployment", None, None)
    assert missing.check({"input": "hello"}) > 0


def test_metadata_lookup_failure_uses_defaults(monkeypatch):
    model = OpenAIModel(
        ModelConfig(type="openai", model="private-deployment", api_key="test", base_url="https://private.example/v1")
    )
    monkeypatch.setattr(model, "_lookup_spec", Mock(side_effect=OSError("catalog unavailable")))
    capacity = model.request_capacity()
    assert capacity.context_length == 1048576
    assert capacity.default_output == 384000
    assert "max_tokens" not in model.check_request({"input": "hello"})
    assert model.max_tokens() == 384000
    assert model.context_length() == 1048576


def test_live_capacity_fixture_fits_serialized_chat_budget():
    from tests.integration.models.test_deepseek_capacity_live import near_limit_messages

    capacity = RequestCapacity("deepseek/deepseek-v4-flash", 32768, 8192)
    records = [f'Catalog record "{number}": tenant archive ledger event.' for number in range(4000)]
    messages, tokens = near_limit_messages(
        capacity, records, "Maintain project notes.", "Return the marker.", "A73", 8192
    )
    assert messages[-1]["content"].endswith("Approved project marker: A73.\nReturn the marker.")
    assert 0.9 * capacity.input_limit(8192) <= tokens <= 0.95 * capacity.input_limit(8192)
    assert capacity.check({"messages": messages, "temperature": 0, "max_tokens": 8192}, 8192) < capacity.input_limit(
        8192
    )
