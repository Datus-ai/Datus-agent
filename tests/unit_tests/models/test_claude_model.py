# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/models/claude_model.py.

CI-level: zero external dependencies. Anthropic client and all I/O mocked.
"""

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from agents import Usage

from datus.models.claude_model import (
    ClaudeModel,
    _anthropic_trace_input,
    _anthropic_trace_model_config,
    _anthropic_trace_output,
    _anthropic_trace_usage,
    convert_tools_for_anthropic,
    wrap_prompt_cache,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _content_block(block_type: str, **attrs):
    """A native Anthropic content block.

    Every real block carries ``type``; a bare ``MagicMock`` does not, and that
    looseness is what let ``content[0].text`` ship — the fixture answered to
    any attribute the parser reached for.
    """
    block = MagicMock()
    block.type = block_type
    for name, value in attrs.items():
        setattr(block, name, value)
    return block


def _text_block(text: str):
    return _content_block("text", text=text)


def _thinking_block(thinking: str = "considering the request"):
    """A thinking block, which has ``.thinking`` and no ``.text``.

    ``interleaved-thinking-2025-05-14`` rides in ``OAUTH_BETA_HEADERS``, so a
    thinking-capable model on the native path leads with one of these.
    """
    block = MagicMock(spec=["type", "thinking"])
    block.type = "thinking"
    block.thinking = thinking
    return block


def _make_model_config(
    model="claude-sonnet-4-5",
    api_key="sk-ant-test",
    base_url=None,
    use_native_api=False,
    temperature=None,
    top_p=None,
    enable_thinking=False,
    auth_type="api_key",
):
    cfg = MagicMock()
    cfg.model = model
    cfg.type = "claude"
    cfg.api_key = api_key
    cfg.base_url = base_url
    cfg.use_native_api = use_native_api
    cfg.temperature = temperature
    cfg.top_p = top_p
    cfg.enable_thinking = enable_thinking
    cfg.default_headers = {}
    cfg.max_retry = 3
    cfg.retry_interval = 0.0
    cfg.strict_json_schema = True
    cfg.auth_type = auth_type
    cfg.context_length = None
    cfg.max_tokens = None
    return cfg


def _make_claude_model(model_config=None):
    """Create ClaudeModel with all external dependencies mocked."""
    if model_config is None:
        model_config = _make_model_config()

    mock_litellm_adapter = MagicMock()
    mock_litellm_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
    mock_litellm_adapter.provider = "anthropic"
    mock_litellm_adapter.is_thinking_model = False
    mock_litellm_adapter.get_agents_sdk_model.return_value = MagicMock()

    mock_anthropic_client = MagicMock()

    with (
        patch("datus.models.openai_compatible.LiteLLMAdapter", return_value=mock_litellm_adapter),
        patch("anthropic.Anthropic", return_value=mock_anthropic_client),
        patch("langsmith.wrappers.wrap_anthropic", side_effect=lambda c: c),
        patch(
            "os.environ.get",
            side_effect=lambda key, default=None: "sk-ant-test" if key == "ANTHROPIC_API_KEY" else default,
        ),
    ):
        model = ClaudeModel(model_config)
        model.litellm_adapter = mock_litellm_adapter
        model.anthropic_client = mock_anthropic_client
        # Existing tests mock the sync ``anthropic_client.messages.create`` API.
        # Disabling the async streaming client routes those tests through the
        # non-streaming fallback in ``_generate_with_mcp_stream`` so they keep
        # working without rewriting every mock; the streaming code path has
        # dedicated tests in ``TestGenerateWithMcpStreamTextDeltas``.
        model.async_anthropic_client = None
        return model


# ---------------------------------------------------------------------------
# wrap_prompt_cache
# ---------------------------------------------------------------------------


class TestWrapPromptCache:
    def test_adds_cache_control_to_last_content_block(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]}]
        result = wrap_prompt_cache(messages)
        last_content = result[-1]["content"]
        assert last_content[-1].get("cache_control") == {"type": "ephemeral"}

    def test_does_not_modify_original(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "original"}]}]
        wrap_prompt_cache(messages)
        assert "cache_control" not in messages[0]["content"][0]

    def test_string_content_not_modified(self):
        messages = [{"role": "user", "content": "plain string"}]
        result = wrap_prompt_cache(messages)
        # String content should remain unchanged (not list, so no cache_control added)
        assert result[-1]["content"] == "plain string"


class TestAnthropicTraceNormalization:
    def test_normalizes_input_output_and_usage_without_mutating_request(self):
        request = {
            "system": [{"type": "text", "text": "system"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
            "max_tokens": 2048,
            "temperature": 0.2,
        }
        response = _make_response(
            [
                _make_text_block("working"),
                _make_tool_use_block("sync_semantic", "toolu_1", {"model": "orders"}),
            ],
            input_tokens=5,
            output_tokens=7,
        )
        response.usage.cache_read_input_tokens = 100
        response.usage.cache_creation_input_tokens = 20

        traced_input = _anthropic_trace_input(request)
        traced_output = _anthropic_trace_output(response)

        assert traced_input[0] == {"role": "system", "content": [{"type": "text", "text": "system"}]}
        assert traced_input[1]["role"] == "user"
        traced_input[1]["content"][0]["text"] = "changed"
        assert request["messages"][0]["content"][0]["text"] == "hello"
        assert traced_output[0]["content"] == "working"
        assert traced_output[0]["tool_calls"] == [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "sync_semantic", "arguments": '{"model": "orders"}'},
            }
        ]
        assert _anthropic_trace_usage(response) == {
            "requests": 1,
            "input_tokens": 125,
            "output_tokens": 7,
            "total_tokens": 132,
            "input_tokens_details": {
                "cache_write_tokens": 20,
                "cached_tokens": 100,
            },
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        assert _anthropic_trace_usage(response, cache_write_supported=False) == {
            "requests": 1,
            "input_tokens": 125,
            "output_tokens": 7,
            "total_tokens": 132,
            "input_tokens_details": {
                "cache_write_tokens": 0,
                "cached_tokens": 100,
            },
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        assert _anthropic_trace_model_config(request) == {
            "provider": "anthropic",
            "system": "anthropic",
            "max_tokens": 2048,
            "temperature": 0.2,
        }


# ---------------------------------------------------------------------------
# convert_tools_for_anthropic
# ---------------------------------------------------------------------------


class TestConvertToolsForAnthropic:
    def _make_mcp_tool(self, name="query_db", description="run query", input_schema=None):
        tool = MagicMock()
        tool.name = name
        tool.description = description
        tool.inputSchema = input_schema or {"type": "object", "properties": {"query": {"type": "string"}}}
        tool.annotations = None
        return tool

    def test_converts_single_tool(self):
        tool = self._make_mcp_tool()
        result = convert_tools_for_anthropic([tool])
        assert len(result) == 1
        assert result[0]["name"] == "query_db"
        assert result[0]["description"] == "run query"

    def test_adds_cache_control_to_last_tool(self):
        tools = [self._make_mcp_tool("t1"), self._make_mcp_tool("t2")]
        result = convert_tools_for_anthropic(tools)
        assert "cache_control" in result[-1]
        assert "cache_control" not in result[0]

    def test_empty_tools_returns_empty(self):
        result = convert_tools_for_anthropic([])
        assert result == []

    def test_desc_key_renamed_to_description(self):
        tool = self._make_mcp_tool(input_schema={"type": "object", "properties": {"q": {"desc": "the query"}}})
        result = convert_tools_for_anthropic([tool])
        prop = result[0]["input_schema"]["properties"]["q"]
        assert "description" in prop
        assert "desc" not in prop

    def test_annotations_added_when_present(self):
        tool = self._make_mcp_tool()
        tool.annotations = {"readOnlyHint": True}
        result = convert_tools_for_anthropic([tool])
        assert result[0]["annotations"] == {"readOnlyHint": True}


# ---------------------------------------------------------------------------
# ClaudeModel.__init__ / properties
# ---------------------------------------------------------------------------


class TestClaudeModelInit:
    def test_model_name_set(self):
        model = _make_claude_model()
        assert model.model_name == "claude-sonnet-4-5"

    def test_use_native_api_false_by_default(self):
        model = _make_claude_model()
        assert model.use_native_api is False

    def test_use_native_api_true_when_configured(self):
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)
        assert model.use_native_api is True

    def test_anthropic_client_initialized(self):
        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter"),
            patch("anthropic.Anthropic") as mock_anthropic_cls,
            patch("langsmith.wrappers.wrap_anthropic", side_effect=lambda c: c),
            patch(
                "os.environ.get",
                side_effect=lambda key, default=None: "sk-ant-test" if key == "ANTHROPIC_API_KEY" else default,
            ),
        ):
            model = ClaudeModel(_make_model_config())
        # Verify anthropic.Anthropic constructor was called (client is not merely assigned)
        mock_anthropic_cls.assert_called_once()
        assert model.anthropic_client is mock_anthropic_cls.return_value

    def test_model_specs_contains_expected_models(self):
        model = _make_claude_model()
        specs = model.model_specs
        assert "claude-sonnet-4-5" in specs
        assert "claude-sonnet-4" in specs
        assert "context_length" in specs["claude-sonnet-4-5"]
        assert "max_tokens" in specs["claude-sonnet-4-5"]


# ---------------------------------------------------------------------------
# _get_api_key
# ---------------------------------------------------------------------------


class TestGetApiKey:
    def test_returns_config_api_key(self):
        cfg = _make_model_config(api_key="sk-ant-explicit")
        model = _make_claude_model(cfg)
        # The api_key attr should be set from config
        assert model.api_key == "sk-ant-explicit"

    def test_raises_when_no_api_key(self):
        cfg = _make_model_config(api_key=None)
        cfg.api_key = None

        from datus.utils.exceptions import DatusException

        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter"),
            patch("anthropic.Anthropic"),
            patch.dict("os.environ", {}, clear=True),
        ):
            with pytest.raises(DatusException) as exc_info:
                ClaudeModel(cfg)
            assert "300011" in str(exc_info.value)


# ---------------------------------------------------------------------------
# _get_base_url
# ---------------------------------------------------------------------------


class TestGetBaseUrl:
    def test_returns_config_base_url(self):
        cfg = _make_model_config(base_url="https://myproxy.com")
        model = _make_claude_model(cfg)
        assert model.base_url == "https://myproxy.com"

    def test_defaults_to_anthropic_api(self):
        cfg = _make_model_config(base_url=None)
        model = _make_claude_model(cfg)
        # When base_url is None, _get_base_url falls back to anthropic.com
        assert model._get_base_url() == "https://api.anthropic.com"


class TestSupportsBuiltinWebSearch:
    """Hosted ``web_search_20250305`` is gated on the official Anthropic host.

    Third-party Claude-compatible proxies (e.g. ``kimi_coding`` at
    ``api.kimi.com/coding``) share ``type: claude`` but return malformed
    ``server_tool_use`` blocks for the hosted tool, so it must NOT be injected
    for them — they fall back to the local Tavily backend.
    """

    def test_official_anthropic_enables_web_search(self):
        model = _make_claude_model(_make_model_config(base_url="https://api.anthropic.com"))
        assert model.supports_builtin_web_search() is True

    def test_default_base_url_enables_web_search(self):
        # base_url=None resolves to the Anthropic default host.
        model = _make_claude_model(_make_model_config(base_url=None))
        assert model.supports_builtin_web_search() is True

    def test_kimi_coding_proxy_disables_web_search(self):
        model = _make_claude_model(_make_model_config(base_url="https://api.kimi.com/coding/"))
        assert model.supports_builtin_web_search() is False

    def test_arbitrary_proxy_disables_web_search(self):
        model = _make_claude_model(_make_model_config(base_url="https://myproxy.example.com/v1"))
        assert model.supports_builtin_web_search() is False


# ---------------------------------------------------------------------------
# generate (litellm path vs native path)
# ---------------------------------------------------------------------------


class TestClaudeModelGenerate:
    def test_litellm_path_calls_super(self):
        model = _make_claude_model()
        with patch(
            "datus.models.openai_compatible.OpenAICompatibleModel.generate", return_value="from litellm"
        ) as mock_super:
            result = model.generate("hello")
        mock_super.assert_called_once()
        assert result == "from litellm"

    def test_claude_generate_does_not_send_top_p_to_litellm(self):
        """Regression test for the Anthropic "temperature and top_p" 400.

        Exercises the full pipeline (no mock at the parent boundary) so
        a regression in either layer surfaces. The suppression is
        owned by ``OpenAICompatibleModel._generate_operation`` and gates
        on ``litellm_adapter.provider == LLMProvider.CLAUDE``, so this
        test relies on ``_make_claude_model`` exposing the correct
        runtime provider — override the fixture's default value
        explicitly to make the contract visible.
        """
        model = _make_claude_model()
        model.litellm_adapter.provider = "claude"
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "ok"
        mock_resp.choices[0].message.reasoning_content = None
        mock_resp.choices[0].finish_reason = "stop"
        mock_resp.model = "claude-sonnet-4-5"
        mock_resp.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("hello")
        call_kwargs = mock_lit.call_args[1]
        assert "top_p" not in call_kwargs, (
            "Anthropic rejects requests with both temperature and top_p; "
            f"the suppression contract must reach litellm.completion. Got top_p={call_kwargs.get('top_p')!r}."
        )

    def test_native_api_path_calls_anthropic_client(self):
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        mock_response = MagicMock()
        mock_response.content = [_text_block("native response")]
        mock_create = MagicMock(return_value=mock_response)
        model.anthropic_client.messages.create = mock_create

        result = model.generate("hello world")
        assert result == "native response"
        mock_create.assert_called_once()

    def test_native_api_extracts_system_message(self):
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        mock_response = MagicMock()
        mock_response.content = [_text_block("ok")]
        mock_create = MagicMock(return_value=mock_response)
        model.anthropic_client.messages.create = mock_create

        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hi"},
        ]
        model.generate(messages)
        call_kwargs = mock_create.call_args[1]
        assert call_kwargs["system"] == "You are helpful"

    def test_native_api_returns_empty_when_no_content(self):
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        mock_response = MagicMock()
        mock_response.content = []
        mock_create = MagicMock(return_value=mock_response)
        model.anthropic_client.messages.create = mock_create

        result = model.generate("hello")
        assert result == ""


class TestNativeThinkingBlocks:
    """A leading thinking block must not cost us the answer.

    Regression: ``content[0].text`` raised ``'BetaThinkingBlock' object has no
    attribute 'text'`` and the caller saw a failed request instead of the
    complete text sitting in the next block. It surfaced as an AI permission
    review reporting "unavailable", but it breaks every non-streaming native
    call: OAuth subscription tokens force this path and the client carries
    ``interleaved-thinking-2025-05-14``, so the server may think whether or not
    the caller asked it to — ``generate`` never forwards ``enable_thinking``.
    """

    @staticmethod
    def _generate(content, prompt="review this"):
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)
        mock_response = MagicMock()
        mock_response.content = content
        model.anthropic_client.messages.create = MagicMock(return_value=mock_response)
        return model.generate(prompt)

    def test_thinking_block_before_text_still_returns_the_text(self):
        assert self._generate([_thinking_block(), _text_block('{"decision": "allow"}')]) == '{"decision": "allow"}'

    def test_thinking_only_response_returns_empty_not_an_error(self):
        """No text to return, but a truncated think must not raise."""
        assert self._generate([_thinking_block()]) == ""

    def test_redacted_thinking_block_is_skipped(self):
        redacted = MagicMock(spec=["type", "data"])
        redacted.type = "redacted_thinking"
        redacted.data = "encrypted"

        assert self._generate([redacted, _text_block("answer")]) == "answer"

    def test_tool_use_block_is_skipped(self):
        tool_use = MagicMock(spec=["type", "id", "name", "input"])
        tool_use.type = "tool_use"

        assert self._generate([_text_block("answer"), tool_use]) == "answer"

    def test_multiple_text_blocks_are_joined(self):
        assert self._generate([_text_block("first"), _text_block("second")]) == "first\nsecond"

    def test_empty_text_block_does_not_add_a_blank_line(self):
        assert self._generate([_text_block(""), _text_block("only")]) == "only"

    def test_none_content_returns_empty(self):
        assert self._generate(None) == ""

    def test_json_survives_the_reviewer_round_trip(self):
        """The concrete failure: a verdict that never reached the reviewer."""
        import json

        verdict = {
            "risk_level": "low",
            "user_authorization": "high",
            "decision": "allow",
            "confidence": 0.97,
            "rationale": "deletes a temp dir, regenerable",
        }
        raw = self._generate([_thinking_block(), _text_block(json.dumps(verdict))])

        assert json.loads(raw) == verdict


# ---------------------------------------------------------------------------
# generate_with_tools routing
# ---------------------------------------------------------------------------


class TestClaudeModelGenerateWithTools:
    @pytest.mark.asyncio
    async def test_native_api_with_mcp_routes_to_generate_with_mcp(self):
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)
        mock_mcp_servers = {"server1": MagicMock()}

        with patch.object(
            model, "generate_with_mcp", new_callable=AsyncMock, return_value={"content": "x", "sql_contexts": []}
        ) as mock_mcp:
            await model.generate_with_tools(
                prompt="test",
                mcp_servers=mock_mcp_servers,
                instruction="instr",
                output_type=str,
            )
        mock_mcp.assert_called_once()

    @pytest.mark.asyncio
    async def test_litellm_path_when_not_native_api(self):
        cfg = _make_model_config(use_native_api=False)
        model = _make_claude_model(cfg)

        from datus.models.openai_compatible import OpenAICompatibleModel

        with patch.object(
            OpenAICompatibleModel,
            "generate_with_tools",
            new_callable=AsyncMock,
            return_value={"content": "litellm", "sql_contexts": []},
        ) as mock_parent:
            await model.generate_with_tools(prompt="test", instruction="instr")
        mock_parent.assert_called_once()

    @pytest.mark.asyncio
    async def test_litellm_path_when_native_with_regular_tools(self):
        """native_api=True but tools (not mcp_servers) provided -> use parent."""
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)
        regular_tools = [MagicMock()]

        from datus.models.openai_compatible import OpenAICompatibleModel

        with patch.object(
            OpenAICompatibleModel,
            "generate_with_tools",
            new_callable=AsyncMock,
            return_value={"content": "ok", "sql_contexts": []},
        ) as mock_parent:
            await model.generate_with_tools(prompt="test", tools=regular_tools, instruction="instr")
        mock_parent.assert_called_once()


# ---------------------------------------------------------------------------
# aclose / close
# ---------------------------------------------------------------------------


class TestClaudeModelClose:
    def test_close_calls_proxy_client_close(self):
        model = _make_claude_model()
        model.proxy_client = MagicMock()
        model.close()
        model.proxy_client.close.assert_called_once()

    def test_close_calls_anthropic_client_close(self):
        model = _make_claude_model()
        model.close()
        model.anthropic_client.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_aclose_closes_clients(self):
        model = _make_claude_model()
        model.proxy_client = MagicMock()
        await model.aclose()
        model.proxy_client.close.assert_called_once()
        model.anthropic_client.close.assert_called_once()

    def test_context_manager_calls_close(self):
        model = _make_claude_model()
        with patch.object(model, "close") as mock_close:
            with model:
                pass
        mock_close.assert_called_once()

    def test_close_handles_exception_gracefully(self):
        model = _make_claude_model()
        model.anthropic_client.close.side_effect = RuntimeError("already closed")
        with patch("datus.models.claude_model.logger") as mock_logger:
            # Should not raise — exception is swallowed and logged
            model.close()
        # Exception must be logged as a warning (see claude_model.py close())
        mock_logger.warning.assert_called_once()
        logged_msg = mock_logger.warning.call_args[0][0]
        assert "already closed" in logged_msg


# ---------------------------------------------------------------------------
# Subscription auth
# ---------------------------------------------------------------------------


class TestClaudeModelSubscriptionAuth:
    def test_subscription_auth_calls_credential_resolver(self):
        cfg = _make_model_config(api_key="sk-ant-oat01-sub-token")
        cfg.auth_type = "subscription"

        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter") as mock_adapter_cls,
            patch("anthropic.Anthropic"),
            patch(
                "datus.auth.claude_credential.get_claude_subscription_token",
                return_value=("sk-ant-oat01-sub-token", "config (agent.yml)"),
            ) as mock_resolver,
        ):
            mock_adapter = MagicMock()
            mock_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
            mock_adapter.provider = "anthropic"
            mock_adapter.is_thinking_model = False
            mock_adapter.get_agents_sdk_model.return_value = MagicMock()
            mock_adapter_cls.return_value = mock_adapter

            model = ClaudeModel(cfg)
            mock_resolver.assert_called_once_with("sk-ant-oat01-sub-token")
            assert model.api_key == "sk-ant-oat01-sub-token"

    def test_subscription_auth_type_in_config(self):
        cfg = _make_model_config(api_key="")
        cfg.auth_type = "subscription"

        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter") as mock_adapter_cls,
            patch("anthropic.Anthropic"),
            patch(
                "datus.auth.claude_credential.get_claude_subscription_token",
                return_value=("sk-ant-oat01-from-env", "env CLAUDE_CODE_OAUTH_TOKEN"),
            ),
        ):
            mock_adapter = MagicMock()
            mock_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
            mock_adapter.provider = "anthropic"
            mock_adapter.is_thinking_model = False
            mock_adapter.get_agents_sdk_model.return_value = MagicMock()
            mock_adapter_cls.return_value = mock_adapter

            model = ClaudeModel(cfg)
            assert model.api_key == "sk-ant-oat01-from-env"

    def test_non_subscription_auth_ignores_resolver(self):
        """Default auth_type='api_key' should not call the credential resolver."""
        cfg = _make_model_config(api_key="sk-ant-regular-key")
        cfg.auth_type = "api_key"
        model = _make_claude_model(cfg)
        assert model.api_key == "sk-ant-regular-key"


# ---------------------------------------------------------------------------
# OAuth token: Bearer auth + client headers
# ---------------------------------------------------------------------------


class TestClaudeModelOAuthHeaders:
    def test_oauth_token_forces_native_api(self):
        """When auth_type='subscription', use_native_api should be forced to True."""
        cfg = _make_model_config(api_key="sk-ant-oat01-test-token", use_native_api=False)
        cfg.auth_type = "subscription"
        model = _make_claude_model(cfg)
        assert model._is_oauth_token is True
        assert model.use_native_api is True

    def test_oauth_uses_auth_token_not_api_key(self):
        """Native client should be created with auth_token for OAuth tokens."""
        cfg = _make_model_config(api_key="sk-ant-oat01-test-token")
        cfg.auth_type = "subscription"

        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter") as mock_adapter_cls,
            patch("anthropic.Anthropic") as mock_anthropic_cls,
        ):
            mock_adapter = MagicMock()
            mock_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
            mock_adapter.provider = "anthropic"
            mock_adapter.is_thinking_model = False
            mock_adapter.get_agents_sdk_model.return_value = MagicMock()
            mock_adapter_cls.return_value = mock_adapter

            ClaudeModel(cfg)

            # Verify Anthropic was called with auth_token, not api_key
            call_kwargs = mock_anthropic_cls.call_args[1]
            assert call_kwargs["auth_token"] == "sk-ant-oat01-test-token"
            assert call_kwargs["api_key"] is None

    def test_oauth_injects_client_headers(self):
        """OAuth tokens should inject user-agent, x-app, and dangerous-direct-browser-access headers."""
        cfg = _make_model_config(api_key="sk-ant-oat01-test-token")
        cfg.auth_type = "subscription"

        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter") as mock_adapter_cls,
            patch("anthropic.Anthropic") as mock_anthropic_cls,
        ):
            mock_adapter = MagicMock()
            mock_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
            mock_adapter.provider = "anthropic"
            mock_adapter.is_thinking_model = False
            mock_adapter.get_agents_sdk_model.return_value = MagicMock()
            mock_adapter_cls.return_value = mock_adapter

            ClaudeModel(cfg)

            call_kwargs = mock_anthropic_cls.call_args[1]
            headers = call_kwargs["default_headers"]
            assert "user-agent" in headers
            assert headers["x-app"] == "cli"
            assert headers["anthropic-dangerous-direct-browser-access"] == "true"

    def test_oauth_beta_headers_correct(self):
        """OAuth beta headers should contain the expected values."""
        assert "claude-code-20250219" in ClaudeModel.OAUTH_BETA_HEADERS
        assert "oauth-2025-04-20" in ClaudeModel.OAUTH_BETA_HEADERS
        assert "interleaved-thinking-2025-05-14" in ClaudeModel.OAUTH_BETA_HEADERS
        assert "prompt-caching-scope-2026-01-05" in ClaudeModel.OAUTH_BETA_HEADERS
        # fine-grained-tool-streaming should NOT be present
        assert "fine-grained-tool-streaming-2025-05-14" not in ClaudeModel.OAUTH_BETA_HEADERS

    def test_non_oauth_uses_api_key(self):
        """Regular API key (auth_type='api_key') should use api_key, not auth_token."""
        cfg = _make_model_config(api_key="sk-ant-oat01-looks-like-oauth-but-not")
        cfg.auth_type = "api_key"

        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter") as mock_adapter_cls,
            patch("anthropic.Anthropic") as mock_anthropic_cls,
        ):
            mock_adapter = MagicMock()
            mock_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
            mock_adapter.provider = "anthropic"
            mock_adapter.is_thinking_model = False
            mock_adapter.get_agents_sdk_model.return_value = MagicMock()
            mock_adapter_cls.return_value = mock_adapter

            ClaudeModel(cfg)

            call_kwargs = mock_anthropic_cls.call_args[1]
            assert call_kwargs["api_key"] == "sk-ant-oat01-looks-like-oauth-but-not"
            assert "auth_token" not in call_kwargs


class TestDiagnoseOAuth401:
    """Tests for _diagnose_oauth_401 smart error handling."""

    def test_non_oauth_token_does_nothing(self):
        """Non-OAuth tokens should pass through without raising."""
        cfg = _make_model_config(api_key="sk-ant-regular-key", auth_type="api_key")
        model = _make_claude_model(cfg)
        original_error = Exception("401 Unauthorized")
        try:
            result = model._diagnose_oauth_401(original_error)
        except Exception as exc:  # pragma: no cover - failure path
            pytest.fail(f"_diagnose_oauth_401 unexpectedly raised for non-OAuth token: {exc}")
        # Helper is fire-and-return for non-OAuth tokens; verify it did not
        # mutate state into an exception object or substitute the input error.
        assert result is None

    def test_expired_token_raises_expired_error(self, tmp_path):
        """When credentials file shows expired token, raise CLAUDE_SUBSCRIPTION_TOKEN_EXPIRED."""
        import json
        import time

        from datus.utils.exceptions import DatusException, ErrorCode

        # Create a credentials file with expired token
        claude_dir = tmp_path / ".claude"
        claude_dir.mkdir()
        cred_file = claude_dir / ".credentials.json"
        expired_ms = int((time.time() - 3600) * 1000)  # 1 hour ago
        cred_file.write_text(
            json.dumps({"claudeAiOauth": {"accessToken": "sk-ant-oat01-test", "expiresAt": expired_ms}})
        )

        cfg = _make_model_config(api_key="sk-ant-oat01-test", auth_type="subscription")
        model = _make_claude_model(cfg)

        original_error = Exception("401 Unauthorized")
        with patch("datus.models.claude_model.Path.home", return_value=tmp_path):
            with pytest.raises(DatusException) as exc_info:
                model._diagnose_oauth_401(original_error)
            assert exc_info.value.code == ErrorCode.CLAUDE_SUBSCRIPTION_TOKEN_EXPIRED

    def test_valid_token_raises_auth_failed(self, tmp_path):
        """When token is not expired but 401, raise CLAUDE_SUBSCRIPTION_AUTH_FAILED."""
        import json
        import time

        from datus.utils.exceptions import DatusException, ErrorCode

        # Create a credentials file with valid (non-expired) token
        claude_dir = tmp_path / ".claude"
        claude_dir.mkdir()
        cred_file = claude_dir / ".credentials.json"
        future_ms = int((time.time() + 3600) * 1000)  # 1 hour from now
        cred_file.write_text(
            json.dumps({"claudeAiOauth": {"accessToken": "sk-ant-oat01-test", "expiresAt": future_ms}})
        )

        cfg = _make_model_config(api_key="sk-ant-oat01-test", auth_type="subscription")
        model = _make_claude_model(cfg)

        original_error = Exception("401 Unauthorized")
        with patch("datus.models.claude_model.Path.home", return_value=tmp_path):
            with patch("datus.auth.claude_credential._read_keychain_credentials", return_value=None):
                with pytest.raises(DatusException) as exc_info:
                    model._diagnose_oauth_401(original_error)
            assert exc_info.value.code == ErrorCode.CLAUDE_SUBSCRIPTION_AUTH_FAILED

    def test_no_credentials_file_raises_auth_failed(self, tmp_path):
        """When no credentials file exists, raise CLAUDE_SUBSCRIPTION_AUTH_FAILED."""
        from datus.utils.exceptions import DatusException, ErrorCode

        cfg = _make_model_config(api_key="sk-ant-oat01-test", auth_type="subscription")
        model = _make_claude_model(cfg)

        original_error = Exception("401 Unauthorized")
        with patch("datus.models.claude_model.Path.home", return_value=tmp_path):
            with patch("datus.auth.claude_credential._read_keychain_credentials", return_value=None):
                with pytest.raises(DatusException) as exc_info:
                    model._diagnose_oauth_401(original_error)
            assert exc_info.value.code == ErrorCode.CLAUDE_SUBSCRIPTION_AUTH_FAILED

    def test_malformed_credentials_file_raises_auth_failed(self, tmp_path):
        """When credentials file is malformed, fall through to auth_failed."""
        from datus.utils.exceptions import DatusException, ErrorCode

        claude_dir = tmp_path / ".claude"
        claude_dir.mkdir()
        cred_file = claude_dir / ".credentials.json"
        cred_file.write_text("not-valid-json{{{")

        cfg = _make_model_config(api_key="sk-ant-oat01-test", auth_type="subscription")
        model = _make_claude_model(cfg)

        original_error = Exception("401 Unauthorized")
        with patch("datus.models.claude_model.Path.home", return_value=tmp_path):
            with patch("datus.auth.claude_credential._read_keychain_credentials", return_value=None):
                with pytest.raises(DatusException) as exc_info:
                    model._diagnose_oauth_401(original_error)
            assert exc_info.value.code == ErrorCode.CLAUDE_SUBSCRIPTION_AUTH_FAILED

    def test_preserves_original_error_as_cause(self, tmp_path):
        """The original 401 error should be chained as __cause__."""
        from datus.utils.exceptions import DatusException

        cfg = _make_model_config(api_key="sk-ant-oat01-test", auth_type="subscription")
        model = _make_claude_model(cfg)

        original_error = Exception("401 from Anthropic API")
        with patch("datus.models.claude_model.Path.home", return_value=tmp_path):
            with pytest.raises(DatusException) as exc_info:
                model._diagnose_oauth_401(original_error)
            assert exc_info.value.__cause__ is original_error


# ---------------------------------------------------------------------------
# _generate_with_mcp_stream & generate_with_mcp
# ---------------------------------------------------------------------------


def _make_text_block(text="final answer"):
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _make_tool_use_block(name="read_query", block_id="tool_1", input_data=None):
    block = MagicMock()
    block.type = "tool_use"
    block.name = name
    block.id = block_id
    block.input = input_data or {"query": "SELECT 1"}
    return block


def _make_server_tool_use_block(block_id="srv_1", name="web_search", input_data=None):
    """A server_tool_use block whose model_dump carries an output-only
    ``citations`` field (as the streaming accumulator attaches it)."""
    block = MagicMock()
    block.type = "server_tool_use"
    block.id = block_id
    block.name = name
    block.input = input_data or {"query": "datus"}
    block.model_dump = lambda mode="json": {
        "type": "server_tool_use",
        "id": block_id,
        "name": name,
        "input": block.input,
        "citations": None,
    }
    return block


def _make_web_search_result_block(tool_use_id="srv_1"):
    block = MagicMock()
    block.type = "web_search_tool_result"
    block.tool_use_id = tool_use_id
    block.model_dump = lambda mode="json": {
        "type": "web_search_tool_result",
        "tool_use_id": tool_use_id,
        "content": [{"type": "web_search_result", "title": "t", "url": "https://x"}],
        "cache_control": {"type": "ephemeral"},
    }
    return block


def _make_response(content_blocks, input_tokens=100, output_tokens=50):
    response = MagicMock()
    response.content = content_blocks
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.cache_creation_input_tokens = 0
    usage.cache_read_input_tokens = 0
    response.usage = usage
    return response


class TestGenerateWithMcpStream:
    @pytest.mark.asyncio
    async def test_no_tool_calls_yields_final_action(self):
        """When API returns no tool_use, should yield a single ASSISTANT action."""
        from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        response = _make_response([_make_text_block("hello world")])
        model.anthropic_client.messages.create.return_value = response

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
            ):
                actions.append(action)

        assert len(actions) == 1
        assert actions[0].role == ActionRole.ASSISTANT
        assert actions[0].action_type == "final_response"
        assert actions[0].status == ActionStatus.SUCCESS
        assert "hello world" in actions[0].output["raw_output"]

    @pytest.mark.asyncio
    async def test_web_search_only_turn_persists_sanitized_server_blocks(self):
        """A web_search-only completion (no local tool_use) must enable the
        server-side web_search tool and persist its sanitized server_tool_use /
        web_search_tool_result blocks into the session on the break path."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        message_blocks = [
            _make_server_tool_use_block("srv_1"),
            _make_web_search_result_block("srv_1"),
            _make_text_block("Here is what I found."),
        ]
        model.anthropic_client.messages.create.return_value = _make_response(message_blocks)

        session = AsyncMock()
        ahm = ActionHistoryManager()
        captured_tools = {}
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="search the web",
                mcp_servers={},
                instruction="sys",
                output_type={},
                builtin_web_tools={"web_search": True, "web_fetch": True},
                session=session,
                action_history_manager=ahm,
            ):
                pass
            captured_tools = model.anthropic_client.messages.create.call_args.kwargs.get("tools", [])

        # The hosted web_search tool is enabled; the local-only web_fetch is NOT.
        tool_types = {t.get("type") for t in captured_tools if isinstance(t, dict)}
        assert "web_search_20250305" in tool_types
        assert "web_fetch_20250910" not in tool_types

        # The persisted assistant message keeps the sanitized server blocks
        # (citations / cache_control stripped to the input schema).
        session.add_items.assert_awaited()
        persisted = session.add_items.await_args.args[0]
        assistant_blocks = [b for m in persisted if m["role"] == "assistant" for b in m["content"]]
        srv = next(b for b in assistant_blocks if b.get("type") == "server_tool_use")
        assert set(srv) == {"type", "id", "name", "input"}
        result = next(b for b in assistant_blocks if b.get("type") == "web_search_tool_result")
        assert set(result) == {"type", "tool_use_id", "content"}

    @pytest.mark.asyncio
    async def test_server_tool_use_with_null_id_does_not_crash(self):
        """Regression: a ``server_tool_use`` block with a missing ``id`` (as
        ``kimi_coding``'s Anthropic-compatible endpoint returns for the hosted
        web_search tool) must not crash ActionHistory validation.

        The provider omits ``id`` / ``tool_use_id``, which the SDK parses as
        ``None``. The post-stream server-tool pass used to build the action with
        ``action_id=block.id`` (=None) and the dedup-by-id check missed it,
        raising ``ValidationError: action_id Input should be a valid string``.
        The fix substitutes a generated ``srv_*`` id so action_id is never None.
        """
        from datus.schemas.action_history import ActionHistoryManager, ActionRole

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        # Mirror the captured kimi response: server_tool_use + result both lack ids.
        message_blocks = [
            _make_server_tool_use_block(block_id=None),
            _make_web_search_result_block(tool_use_id=None),
            _make_text_block("done"),
        ]
        model.anthropic_client.messages.create.return_value = _make_response(message_blocks)

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            # Must not raise pydantic ValidationError.
            async for action in model._generate_with_mcp_stream(
                prompt="select 1",
                mcp_servers={},
                instruction="sys",
                output_type={},
                builtin_web_tools={"web_search": True},
                action_history_manager=ahm,
            ):
                actions.append(action)

        # Every emitted action carries a valid non-None string action_id.
        assert actions, "expected at least the final assistant action"
        assert all(isinstance(a.action_id, str) and a.action_id for a in actions)
        # The server tool was still surfaced with a generated fallback id.
        tool_actions = [a for a in actions if a.role == ActionRole.TOOL]
        assert tool_actions, "server_tool_use should still surface as a TOOL action"
        assert all(a.action_id.startswith(("srv_", "complete_")) for a in tool_actions)

    @pytest.mark.asyncio
    async def test_tool_call_yields_processing_and_success(self):
        """When API returns tool_use, should yield PROCESSING + SUCCESS + final."""
        from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block(name="list_tables", block_id="call_1", input_data={"db": "main"})
        # First call: returns tool_use, second call: returns text (done)
        resp_tool = _make_response([tool_block], input_tokens=200, output_tokens=80)
        resp_final = _make_response([_make_text_block("done")], input_tokens=300, output_tokens=100)
        model.anthropic_client.messages.create.side_effect = [resp_tool, resp_final]

        # Mock func_tool
        func_tool = MagicMock()
        func_tool.name = "list_tables"
        func_tool.description = "List tables"
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value='["table1", "table2"]')

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ahm,
            ):
                actions.append(action)

        # Should have: PROCESSING, SUCCESS, ASSISTANT
        assert len(actions) == 3
        assert actions[0].role == ActionRole.TOOL
        assert actions[0].status == ActionStatus.PROCESSING
        assert actions[0].action_type == "list_tables"
        assert actions[1].role == ActionRole.TOOL
        assert actions[1].status == ActionStatus.SUCCESS
        assert actions[1].output["raw_output"] == '["table1", "table2"]'
        assert actions[2].role == ActionRole.ASSISTANT

    @pytest.mark.asyncio
    async def test_structured_tool_result_uses_canonical_action_output(self):
        """Structured native-Claude tool results match OpenAI-compatible actions.

        ActionHistory consumers need the FuncToolResult envelope as a mapping,
        while the Anthropic Messages API must still receive a JSON string in the
        next turn's tool_result block.
        """
        from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block(
            name="search_reference_sql", block_id="call_1", input_data={"query": "orders"}
        )
        resp_tool = _make_response([tool_block])
        resp_final = _make_response([_make_text_block("done")])
        model.anthropic_client.messages.create.side_effect = [resp_tool, resp_final]

        # Real shape: trans_to_function_tool returns FuncToolResult.model_dump(),
        # an envelope dict whose records live under "result" — not a bare list.
        records = [
            {"name": "task:0", "sql": "SELECT 1", "summary": "x", "tags": [], "source_context_id": "refsql:task:0"},
            {"name": "task:9", "sql": "SELECT 2", "summary": "y", "tags": [], "source_context_id": "refsql:task:9"},
        ]
        envelope = {"success": 1, "error": None, "result": records}
        func_tool = MagicMock()
        func_tool.name = "search_reference_sql"
        func_tool.description = "Search reference SQL"
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value=envelope)

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ahm,
            ):
                actions.append(action)

        success = [a for a in actions if a.role == ActionRole.TOOL and a.status == ActionStatus.SUCCESS]
        assert len(success) == 1
        output = success[0].output

        assert output["raw_output"] == envelope

        # Keep the unwrapped records for existing provenance consumers.
        assert output.get("result") == records
        ids = [item["source_context_id"] for item in output["result"]]
        assert ids == ["refsql:task:0", "refsql:task:9"]

        # The provider-facing replay remains a string even though ActionHistory is
        # structured, so this change does not alter the Anthropic wire contract.
        second_turn_messages = model.anthropic_client.messages.create.call_args_list[1].kwargs["messages"]
        tool_result = next(
            block
            for message in second_turn_messages
            if message.get("role") == "user" and isinstance(message.get("content"), list)
            for block in message["content"]
            if block.get("type") == "tool_result"
        )
        assert isinstance(tool_result["content"], str)
        assert json.loads(tool_result["content"]) == envelope

    @pytest.mark.asyncio
    async def test_func_tool_receives_tool_call_id_matching_block_id(self):
        """The func tool must be invoked with a context whose ``tool_call_id``
        equals the tool_use block id (== the PROCESSING action's ``action_id``).

        Regression: claude_model previously passed a bare ``RunContextWrapper``
        (no ``tool_call_id``), so the ``task`` tool could not link sub-agent
        actions' ``parent_action_id`` to the wrapping task action and the CLI
        renderer mis-rendered the group as separate ``<node>_request`` /
        ``<node>_response`` blocks.
        """
        from agents import RunContextWrapper

        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block(name="task", block_id="toolu_abc123", input_data={"type": "gen_sql"})
        resp_tool = _make_response([tool_block], input_tokens=200, output_tokens=80)
        resp_final = _make_response([_make_text_block("done")], input_tokens=300, output_tokens=100)
        model.anthropic_client.messages.create.side_effect = [resp_tool, resp_final]

        func_tool = MagicMock()
        func_tool.name = "task"
        func_tool.description = "Spawn a sub-agent"
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value='{"success": 1}')

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ahm,
            ):
                actions.append(action)

        func_tool.on_invoke_tool.assert_awaited_once()
        passed_ctx = func_tool.on_invoke_tool.await_args.args[0]
        # Must remain a RunContextWrapper subtype so on_invoke_tool accepts it,
        # and must expose the block id as tool_call_id for parent-action linking.
        assert isinstance(passed_ctx, RunContextWrapper)
        assert getattr(passed_ctx, "tool_call_id", None) == "toolu_abc123"
        # The PROCESSING action's id is the same block id the tool now sees,
        # so the sub-agent's parent_action_id resolves to a real anchor.
        assert actions[0].action_id == "toolu_abc123"

    @pytest.mark.asyncio
    async def test_token_usage_accumulated(self):
        """Token usage should be accumulated across turns and included in final action."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block()
        resp1 = _make_response([tool_block], input_tokens=100, output_tokens=50)
        resp2 = _make_response([_make_text_block("answer")], input_tokens=200, output_tokens=80)
        model.anthropic_client.messages.create.side_effect = [resp1, resp2]

        func_tool = MagicMock()
        func_tool.name = "read_query"
        func_tool.description = ""
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value="result")

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ahm,
            ):
                actions.append(action)

        # Final action should have accumulated usage
        final = actions[-1]
        usage = final.output["usage"]
        assert usage["input_tokens"] == 300  # 100 + 200
        assert usage["output_tokens"] == 130  # 50 + 80
        assert usage["total_tokens"] == 430
        assert usage["requests"] == 2

    @pytest.mark.asyncio
    async def test_token_usage_folds_cache_into_input(self):
        """Anthropic reports cache_read / cache_creation separately from
        ``input_tokens``. The native loop must fold them back in so the reported
        input, total, cache-hit-rate and context-usage ratios are correct —
        otherwise heavy prompt caching collapses input to a few tokens and
        inflates cache_hit_rate beyond 1.0 (the original bug)."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block()
        # Mimic Claude Code subscription: tiny fresh input, large cache read.
        resp1 = _make_response([tool_block], input_tokens=3, output_tokens=50)
        resp1.usage.cache_creation_input_tokens = 12000
        resp1.usage.cache_read_input_tokens = 0
        resp2 = _make_response([_make_text_block("answer")], input_tokens=1, output_tokens=80)
        resp2.usage.cache_creation_input_tokens = 0
        resp2.usage.cache_read_input_tokens = 12003
        model.anthropic_client.messages.create.side_effect = [resp1, resp2]

        func_tool = MagicMock()
        func_tool.name = "read_query"
        func_tool.description = ""
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value="result")

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ahm,
            ):
                actions.append(action)

        usage = actions[-1].output["usage"]
        # input = (3 + 0 + 12000) + (1 + 12003 + 0) = 24007
        assert usage["input_tokens"] == 24007
        assert usage["output_tokens"] == 130  # 50 + 80
        assert usage["total_tokens"] == 24137
        assert usage["cached_tokens"] == 12003  # cumulative cache_read
        # cache_hit_rate must stay a sane fraction (12003 / 24007), never > 1.
        assert 0 < usage["cache_hit_rate"] <= 1
        assert usage["cache_hit_rate"] == round(12003 / 24007, 3)
        # last call's real context window = 1 + 12003 + 0 = 12004
        assert usage["last_call_input_tokens"] == 12004
        assert usage["last_call_output_tokens"] == 80

    @pytest.mark.asyncio
    async def test_tool_failure_yields_failed_action(self):
        """When a tool fails, should yield FAILED action."""
        from datus.schemas.action_history import ActionHistoryManager, ActionStatus

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block(name="bad_tool", block_id="call_fail")
        resp_tool = _make_response([tool_block])
        resp_final = _make_response([_make_text_block("fallback")])
        model.anthropic_client.messages.create.side_effect = [resp_tool, resp_final]

        # No func_tools and no MCP servers → tool cannot be executed
        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
            ):
                actions.append(action)

        # PROCESSING + FAILED + ASSISTANT
        assert actions[0].status == ActionStatus.PROCESSING
        assert actions[1].status == ActionStatus.FAILED
        assert actions[1].output["summary"] == "Failed"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("close_after_tool", [False, True])
    async def test_session_persists_user_and_assistant_across_turns(self, close_after_tool, tmp_path, request):
        """OAuth-subscription native path must persist multi-turn history through ``session``.

        Regression: prior to the fix, ``_generate_with_mcp_stream`` ignored the
        ``session`` parameter entirely, so subsequent turns started from an empty
        history and the assistant could not see the user's prior message.
        """
        from contextlib import aclosing

        from datus.agent.node.token_usage_hook import TokenUsageHook
        from datus.models.session_manager import SessionManager
        from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        # Two independent invocations on the same session — turn 1 then turn 2.
        first_blocks = [_make_tool_use_block()] if close_after_tool else [_make_text_block("answer-1")]
        resp1 = _make_response(first_blocks)
        resp2 = _make_response([_make_text_block("answer-2")])
        model.anthropic_client.messages.create.side_effect = [resp1, resp2]

        manager = SessionManager(session_dir=str(tmp_path))
        request.addfinalizer(manager.close_all_sessions)
        session = manager.get_session("claude-test")
        first_total = resp1.usage.input_tokens + resp1.usage.output_tokens

        ahm = ActionHistoryManager()
        hooks = TokenUsageHook(
            SimpleNamespace(
                model=model, session_id=session.session_id, session_manager=manager, _current_action_history=ahm
            )
        )
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            # Turn 1
            stream = model._generate_with_mcp_stream(
                prompt="hello",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
                session=session,
                hooks=hooks,
            )
            async with aclosing(stream):
                async for action in stream:
                    if close_after_tool and action.role == ActionRole.TOOL and action.status != ActionStatus.PROCESSING:
                        break

            # A closed stream still needs a complete, replayable first turn.
            session_store = await session.get_items()
            assert len(session_store) == 2
            assert any(
                isinstance(item, dict) and item.get("role") == "user" and "hello" in str(item.get("content"))
                for item in session_store
            ), f"user prompt not stored: {session_store}"
            assistant = session_store[-1]
            assert assistant["role"] == "assistant"
            assert all(block["type"] == "text" and block["text"] for block in assistant["content"])
            expected_text = "Turn interrupted" if close_after_tool else "answer-1"
            assert expected_text in str(assistant["content"])
            usage = manager.get_detailed_usage(session.session_id)
            assert usage["running"] is None
            assert [(turn["turn_number"], turn["total_tokens"]) for turn in usage["turns"]] == [(1, first_total)]
            assert usage["total"]["total_tokens"] == first_total

            # Turn 2
            async for _ in model._generate_with_mcp_stream(
                prompt="follow up",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
                session=session,
            ):
                pass

        # Anthropic API on turn 2 must have seen the prior turn's history.
        assert model.anthropic_client.messages.create.call_count == 2
        turn2_messages = model.anthropic_client.messages.create.call_args_list[1].kwargs["messages"]
        flattened = str(turn2_messages)
        assert "hello" in flattened, f"turn2 messages missing turn1 user: {turn2_messages}"
        assert turn2_messages[1] == assistant
        assert "follow up" in flattened
        usage = manager.get_detailed_usage(session.session_id)
        assert [turn["turn_number"] for turn in usage["turns"]] == [1, 2]

    @pytest.mark.asyncio
    async def test_session_get_items_failure_falls_back_to_fresh_history(self):
        """A broken session must not abort the turn — log and start fresh instead."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        model.anthropic_client.messages.create.return_value = _make_response([_make_text_block("ok")])

        session = MagicMock()
        session.get_items = AsyncMock(side_effect=RuntimeError("disk error"))
        session.add_items = AsyncMock()

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            actions = []
            async for action in model._generate_with_mcp_stream(
                prompt="probe",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
                session=session,
            ):
                actions.append(action)

        # Native turn still completed despite the load failure.
        assert any(a.action_type == "final_response" for a in actions)
        # And we still tried to persist this turn for the next call.
        assert session.add_items.await_count == 1

    @pytest.mark.asyncio
    async def test_session_checkpoints_and_seals_when_final_content_empty(self):
        """When ``max_turns`` is exhausted while still tool-calling, ``final_content``
        stays empty. Every completed tool round must already be durable, and the
        run must append a non-empty assistant seal so the next user turn replays
        with valid role alternation.
        """
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        # Every turn keeps tool-calling; the loop exits via max_turns with no
        # text response. Use max_turns=2 so the test is fast.
        tool_block = _make_tool_use_block()
        model.anthropic_client.messages.create.return_value = _make_response([tool_block])

        func_tool = MagicMock()
        func_tool.name = "read_query"
        func_tool.description = ""
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value="result")

        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock()

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            actions = []
            async for action in model._generate_with_mcp_stream(
                prompt="probe",
                mcp_servers={},
                instruction="sys",
                output_type={},
                max_turns=2,
                func_tools=[func_tool],
                action_history_manager=ahm,
                session=session,
            ):
                actions.append(action)

        # final_response still yielded so the caller gets a response.
        final = next(a for a in actions if a.action_type == "final_response")
        assert "max_turns=2" in final.output["raw_output"]
        assert final.output["stop_reason"] == "max_turns"
        # Two complete tool rounds checkpointed, followed by one assistant seal.
        assert session.add_items.await_count == 3
        persisted = [item for call in session.add_items.await_args_list for item in call.args[0]]
        assert persisted[0]["role"] == "user"
        assert (
            sum(
                block.get("type") == "tool_use"
                for item in persisted
                for block in item.get("content", [])
                if isinstance(block, dict)
            )
            == 2
        )
        assert (
            sum(
                block.get("type") == "tool_result"
                for item in persisted
                for block in item.get("content", [])
                if isinstance(block, dict)
            )
            == 2
        )
        assert persisted[-1]["role"] == "assistant"
        assert "max_turns=2" in persisted[-1]["content"][0]["text"]
        assert all(
            block.get("text", "x") != ""
            for item in persisted
            for block in item.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        )

    @pytest.mark.asyncio
    async def test_max_turns_keeps_delta_fragments_out_of_final_response(self):
        """A final response containing text plus tool_use is incomplete as an
        agent run. Its model-authored text is streamed and persisted, while the
        incomplete final_response stays empty. Each delta is one fragment."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        text_start = MagicMock()
        text_start.type = "text"
        delta1 = MagicMock(type="text_delta", text="First fragment. ")
        delta2 = MagicMock(type="text_delta", text="Second fragment.")
        full_text = "First fragment. Second fragment."
        final_msg = _make_response([_make_text_block(full_text), _make_tool_use_block()])
        stream_manager = _FakeAsyncStreamManager(
            [
                _FakeStreamEvent("content_block_start", content_block=text_start),
                _FakeStreamEvent("content_block_delta", delta=delta1),
                _FakeStreamEvent("content_block_delta", delta=delta2),
                _FakeStreamEvent("content_block_stop"),
            ],
            final_msg,
        )
        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        func_tool = MagicMock()
        func_tool.name = "read_query"
        func_tool.description = ""
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value="result")
        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock()

        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="probe",
                mcp_servers={},
                instruction="sys",
                output_type={},
                max_turns=1,
                func_tools=[func_tool],
                action_history_manager=ActionHistoryManager(),
                session=session,
            ):
                actions.append(action)

        deltas = [action for action in actions if action.action_type == "thinking_delta"]
        assert [action.output["delta"] for action in deltas] == ["First fragment. ", "Second fragment."]
        final = next(action for action in actions if action.action_type == "final_response")
        assert final.output["raw_output"] == ""

        persisted = [item for call in session.add_items.await_args_list for item in call.args[0]]
        text_blocks = [
            block["text"]
            for item in persisted
            if item.get("role") == "assistant"
            for block in item.get("content", [])
            if block.get("type") == "text"
        ]
        assert full_text in text_blocks
        assert any("max_turns=1" in text for text in text_blocks)

    @pytest.mark.asyncio
    async def test_prompt_list_variant_is_normalized_to_string(self):
        """The ``prompt`` parameter signature accepts ``List[Dict[str, str]]`` for
        legacy callers; the native Anthropic ``text`` field requires a string, so
        list inputs must be serialised rather than handed through verbatim.
        """
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        model.anthropic_client.messages.create.return_value = _make_response([_make_text_block("ok")])

        list_prompt = [{"role": "user", "content": "structured-input"}]
        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt=list_prompt,
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
            ):
                pass

        # The user message sent to Anthropic must carry a single string ``text``
        # field; the list payload should have been json-serialised.
        call_messages = model.anthropic_client.messages.create.call_args.kwargs["messages"]
        user_text = call_messages[0]["content"][0]["text"]
        assert isinstance(user_text, str)
        assert "structured-input" in user_text

    @pytest.mark.asyncio
    async def test_session_add_items_failure_does_not_break_turn(self):
        """If persistence fails after a successful turn, the user still gets the response."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        model.anthropic_client.messages.create.return_value = _make_response([_make_text_block("ok")])

        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock(side_effect=RuntimeError("disk full"))

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            actions = []
            async for action in model._generate_with_mcp_stream(
                prompt="probe",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
                session=session,
            ):
                actions.append(action)

        # The final action is still yielded even though persistence raised.
        assert any(a.action_type == "final_response" for a in actions)


class TestNativeTokenUsageStreaming:
    """The native OAuth loop bypasses the SDK Runner, so it must drive the
    per-LLM-call token-usage hook and persist durable turn usage itself.
    These tests pin that contract (the bug: status bar showed 0 usage /
    context for native Claude because neither happened)."""

    def _usage_hook(self):
        """Build a real ``TokenUsageHook`` over a fake node that records the
        emitted snapshots — exercises the genuine emit pipeline, not a stub."""
        from datus.agent.node.token_usage_hook import TokenUsageHook
        from datus.schemas.action_history import ActionHistoryManager

        emitted: list = []

        node = MagicMock()
        node.model = MagicMock()
        node.context_length = 200_000
        node._current_action_history = ActionHistoryManager()
        node.action_bus = None
        node.session_id = "chat_session_native"
        node.actions = []
        node.running_turn_usage = None

        sm = MagicMock()
        sm.upsert_running_turn_usage = MagicMock(side_effect=lambda **kw: emitted.append(kw))
        node.session_manager = sm
        node._notify_status_dirty = MagicMock()

        return TokenUsageHook(node), node, emitted

    @pytest.mark.asyncio
    async def test_native_loop_drives_per_call_usage_updates(self):
        """Each Anthropic response must push a cumulative snapshot through the
        hook so the status bar refreshes mid-turn (one update per LLM call)."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block(name="read_query", block_id="c1")
        resp1 = _make_response([tool_block], input_tokens=100, output_tokens=40)
        resp2 = _make_response([_make_text_block("done")], input_tokens=250, output_tokens=90)
        model.anthropic_client.messages.create.side_effect = [resp1, resp2]

        func_tool = MagicMock()
        func_tool.name = "read_query"
        func_tool.description = ""
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value="ok")

        hook, node, emitted = self._usage_hook()
        # The native loop now feeds usage through the standard ``on_llm_end``
        # hook, which reads ``node.model._extract_usage_info`` — point it at the
        # real model so the SDK ``Usage`` snapshot is parsed for real.
        node.model = model

        ahm = ActionHistoryManager()
        node._current_action_history = ahm
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ahm,
                hooks=hook,
            ):
                pass

        # Two Anthropic responses → two per-call usage updates persisted.
        assert len(emitted) == 2
        # Cumulative grows monotonically across calls.
        assert emitted[0]["cumulative"]["input_tokens"] == 100
        assert emitted[0]["cumulative"]["output_tokens"] == 40
        assert emitted[1]["cumulative"]["input_tokens"] == 350  # 100 + 250
        assert emitted[1]["cumulative"]["output_tokens"] == 130  # 40 + 90
        assert emitted[1]["cumulative"]["total_tokens"] == 480
        # Context length flows through so the status bar can render the ratio.
        assert emitted[1]["context_length"] == 200_000
        # The node's live snapshot reflects the final cumulative for the
        # status bar's next paint.
        assert node.running_turn_usage.total_tokens == 480

    @pytest.mark.asyncio
    async def test_native_loop_persists_durable_turn_usage(self):
        """At turn end the native loop must write the durable ``turn_usage``
        row via ``store_run_usage`` (with cached tokens), otherwise the status
        bar's cumulative total resets to 0 once the running snapshot clears."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        # Single response carrying a cache read so we can assert cached flows
        # into the persisted Usage.
        resp = _make_response([_make_text_block("answer")], input_tokens=500, output_tokens=120)
        resp.usage.cache_read_input_tokens = 200
        model.anthropic_client.messages.create.return_value = resp

        stored: list = []

        async def _store_run_usage(result):
            stored.append(result.context_wrapper.usage)

        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock()
        session.store_run_usage = _store_run_usage

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
                session=session,
            ):
                pass

        assert len(stored) == 1, "durable turn usage must be persisted exactly once"
        usage = stored[0]
        # Anthropic's ``input_tokens`` (500) excludes the cache_read (200); the
        # native loop folds the cache components back in to match OpenAI's
        # "input includes cached" semantics, so the persisted input is 700.
        assert usage.input_tokens == 700
        assert usage.output_tokens == 120
        assert usage.total_tokens == 820
        # cached_tokens must survive into the durable schema.
        assert usage.input_tokens_details.cached_tokens == 200

    @pytest.mark.asyncio
    async def test_native_loop_persists_durable_usage_after_max_turn_seal(self):
        """When the loop exhausts max_turns mid-tool-call (no final text), the
        checkpointed messages are sealed into a valid turn, so cumulative usage
        should be committed against that durable user turn."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_block = _make_tool_use_block(name="read_query", block_id="loop")
        # Always returns a tool call → never produces final text → max_turns hit.
        looping = _make_response([tool_block])
        model.anthropic_client.messages.create.return_value = looping

        func_tool = MagicMock()
        func_tool.name = "read_query"
        func_tool.description = ""
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value="row")

        stored: list = []

        async def _store_run_usage(result):
            stored.append(result)

        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock()
        session.store_run_usage = _store_run_usage

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ahm,
                session=session,
                max_turns=2,
            ):
                pass

        assert len(stored) == 1
        assert session.add_items.await_count == 3


def _make_recorder_hooks():
    """A duck-typed AgentHooks recorder: every lifecycle method is an AsyncMock.

    The native loop calls ``getattr(hooks, name)`` and awaits it, so a plain
    MagicMock with AsyncMock attributes stands in for a composed hook without
    importing the real classes. ``emit_manual`` is set so tests can prove the
    native loop no longer uses the legacy manual-fan-in path.
    """
    rec = MagicMock()
    rec.on_start = AsyncMock()
    rec.on_tool_start = AsyncMock()
    rec.on_tool_end = AsyncMock()
    rec.on_llm_end = AsyncMock()
    rec.on_end = AsyncMock()
    rec.emit_manual = AsyncMock()
    return rec


class TestNativeLoopHooks:
    """The native Anthropic loop drives the full AgentHooks lifecycle itself
    (no SDK Runner), so permission / compact / KB-sync / token-usage hooks all
    fire exactly as they would on the SDK path."""

    @pytest.mark.asyncio
    async def test_invoke_hook_swallows_non_permission_errors(self):
        model = _make_claude_model(_make_model_config(use_native_api=True))
        hooks = MagicMock()
        hooks.on_tool_end = AsyncMock(side_effect=RuntimeError("boom"))
        # A best-effort hook raising must NOT propagate out of the loop driver.
        await model._invoke_hook(hooks, "on_tool_end", None, None, None)
        hooks.on_tool_end.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_invoke_hook_reraises_permission_denied(self):
        from datus.tools.permission.permission_hooks import PermissionDeniedException

        model = _make_claude_model(_make_model_config(use_native_api=True))
        hooks = MagicMock()
        hooks.on_tool_start = AsyncMock(side_effect=PermissionDeniedException("no"))
        with pytest.raises(PermissionDeniedException):
            await model._invoke_hook(hooks, "on_tool_start", None, None, None)

    @pytest.mark.asyncio
    async def test_invoke_hook_noop_when_method_absent(self):
        model = _make_claude_model(_make_model_config(use_native_api=True))
        # Bare object without the method, and None hooks: both no-op silently
        # (return None) rather than raising AttributeError / calling None(...).
        assert await model._invoke_hook(SimpleNamespace(), "on_tool_end", None) is None
        assert await model._invoke_hook(None, "on_tool_end", None) is None

        # A hooks object whose lifecycle attribute is explicitly None must hit
        # the ``method is None`` guard and never be awaited.
        hooks = MagicMock()
        hooks.on_tool_end = None
        assert await model._invoke_hook(hooks, "on_tool_end", None) is None

    @pytest.mark.asyncio
    async def test_tool_lifecycle_hooks_fired_for_func_tool(self):
        import json as _json

        from datus.schemas.action_history import ActionHistoryManager

        model = _make_claude_model(_make_model_config(use_native_api=True))
        tool_block = _make_tool_use_block(name="list_tables", block_id="call_1", input_data={"db": "main"})
        resp_tool = _make_response([tool_block])
        resp_final = _make_response([_make_text_block("done")])
        model.anthropic_client.messages.create.side_effect = [resp_tool, resp_final]

        func_tool = MagicMock()
        func_tool.name = "list_tables"
        func_tool.description = "List tables"
        func_tool.params_json_schema = {"type": "object"}
        func_tool.on_invoke_tool = AsyncMock(return_value='["t1", "t2"]')

        hooks = _make_recorder_hooks()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ActionHistoryManager(),
                hooks=hooks,
            ):
                pass

        # on_tool_start: context carries the real arguments; tool exposes .name.
        hooks.on_tool_start.assert_awaited_once()
        ts_ctx, _agent, ts_tool = hooks.on_tool_start.await_args.args
        assert _json.loads(ts_ctx.tool_arguments) == {"db": "main"}
        assert ts_tool.name == "list_tables"
        # on_tool_end: receives the func tool's raw structured return value.
        hooks.on_tool_end.assert_awaited_once()
        te_args = hooks.on_tool_end.await_args.args
        assert te_args[3] == '["t1", "t2"]'
        # on_tool_start fires BEFORE the tool actually runs.
        assert hooks.on_tool_start.await_args_list  # sanity
        func_tool.on_invoke_tool.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_tool_lifecycle_hooks_fired_for_mcp_tool(self):
        from datus.schemas.action_history import ActionHistoryManager

        model = _make_claude_model(_make_model_config(use_native_api=True))
        tool_block = _make_tool_use_block(name="read_data", block_id="call_m", input_data={"k": "v"})
        resp_tool = _make_response([tool_block])
        resp_final = _make_response([_make_text_block("done")])
        model.anthropic_client.messages.create.side_effect = [resp_tool, resp_final]

        mcp_tool = SimpleNamespace(
            name="read_data",
            description="d",
            inputSchema={"type": "object", "properties": {}},
            annotations=None,
        )
        tool_result = SimpleNamespace(content=[SimpleNamespace(text="rows")])
        connected_server = MagicMock()
        connected_server.list_tools = AsyncMock(return_value=[mcp_tool])
        connected_server.call_tool = AsyncMock(return_value=tool_result)

        hooks = _make_recorder_hooks()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={"srv": connected_server})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={"srv": MagicMock()},
                instruction="sys",
                output_type={},
                action_history_manager=ActionHistoryManager(),
                hooks=hooks,
            ):
                actions.append(action)

        hooks.on_tool_start.assert_awaited_once()
        _ctx, _agent, ts_tool = hooks.on_tool_start.await_args.args
        assert ts_tool.name == "read_data"  # the real MCP tool object, not a stub
        hooks.on_tool_end.assert_awaited_once()
        assert hooks.on_tool_end.await_args.args[3] == "rows"
        connected_server.call_tool.assert_awaited_once()
        completed = next(action for action in actions if action.action_id == "complete_call_m")
        assert completed.output["raw_output"] == "rows"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("entrypoint", ["stream", "nonstream"])
    @pytest.mark.parametrize("response", ["deny", "dismiss"])
    async def test_declined_tool_returns_result_in_native_loop(self, entrypoint, response):
        """A declined call stays blocked while the authorized sibling and the model continue."""
        from agents import function_tool

        from datus.schemas.action_history import ActionHistoryManager, ActionStatus
        from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule
        from datus.tools.permission.permission_hooks import CompositeHooks, PermissionHooks
        from datus.tools.permission.permission_manager import PermissionManager
        from datus.tools.registry.tool_registry import ToolRegistry

        model = _make_claude_model(_make_model_config(use_native_api=True))
        tool_calls = [
            _make_tool_use_block(name="write_project", block_id="call_write"),
            _make_tool_use_block(name="read_project", block_id="call_read"),
        ]
        responses = iter([_make_response(tool_calls), _make_response([_make_text_block("done")])])
        requests = []

        def respond(**kwargs):
            requests.append(json.loads(json.dumps(kwargs["messages"])))
            return next(responses)

        model.anthropic_client.messages.create.side_effect = respond
        executions = []

        @function_tool
        def write_project() -> str:
            executions.append("write")
            return "unexpected write"

        @function_tool
        def read_project() -> str:
            executions.append("read")
            return "authorized result"

        registry = ToolRegistry({"write_project": "project", "read_project": "project"})
        manager = PermissionManager(
            global_config=PermissionConfig(
                default_permission=PermissionLevel.ALLOW,
                rules=[PermissionRule(tool="project", pattern="write_project", permission=PermissionLevel.ASK)],
            )
        )
        broker = MagicMock()
        broker.request = AsyncMock(return_value=[["n" if response == "deny" else ""]])
        permission = PermissionHooks(
            broker=broker, permission_manager=manager, node_name="chat", tool_registry=registry
        )
        recorder = _make_recorder_hooks()
        hooks = CompositeHooks([permission, recorder])
        history = ActionHistoryManager()

        if entrypoint == "nonstream":
            await model.generate_with_mcp(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[write_project, read_project],
                hooks=hooks,
                action_history_manager=history,
            )
        else:
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[write_project, read_project],
                action_history_manager=history,
                hooks=hooks,
            ):
                pass

        assert executions == ["read"]
        broker.request.assert_awaited_once()
        assert len(requests) == 2
        results = [
            block
            for message in requests[1]
            if isinstance(message["content"], list)
            for block in message["content"]
            if block["type"] == "tool_result"
        ]
        assert sorted(block["tool_use_id"] for block in results) == ["call_read", "call_write"]
        outputs = {block["tool_use_id"]: block["content"] for block in results}
        refusal = json.loads(outputs["call_write"])
        assert refusal["success"] == 0
        assert "User rejected execution of 'write_project'" in refusal["error"]
        assert "Respect this decision" in refusal["error"]
        assert outputs["call_read"] == "authorized result"
        assert {action.action_id: action.status for action in history.get_actions()}["complete_call_write"] == (
            ActionStatus.FAILED
        )
        recorder.on_llm_end.assert_awaited()

    @pytest.mark.asyncio
    async def test_invalid_scope_argument_returns_failure_and_native_loop_continues(self, real_agent_config):
        from datus.agent.node.node_factory import create_interactive_node, create_node_input
        from datus.schemas.action_history import ActionHistoryManager, ActionStatus

        real_agent_config.agentic_nodes["reader"] = {
            "node_class": "configurable",
            "tools": ["filesystem_tools.grep"],
            "scoped_context": {"project_files": ["docs/**"]},
        }
        node = create_interactive_node("reader", real_agent_config, execution_mode="workflow")
        model = _make_claude_model(_make_model_config(use_native_api=True))
        responses = iter(
            [
                _make_response([_make_tool_use_block("grep", "call_grep", {"path": None, "pattern": "spec"})]),
                _make_response([_make_text_block("done")]),
            ]
        )
        requests = []

        def respond(**kwargs):
            requests.append(copy.deepcopy(kwargs["messages"]))
            return next(responses)

        model.anthropic_client.messages.create.side_effect = respond
        history = ActionHistoryManager()
        try:
            user_input = create_node_input("Search the docs.", node)
            await node._before_stream(SimpleNamespace(user_input=user_input))
            node._prepare_turn_tools()
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=node.tools,
                hooks=node._compose_hooks(),
                action_history_manager=history,
            ):
                pass
        finally:
            await node.aclose()

        assert len(requests) == 2
        result = next(
            block
            for message in requests[1]
            if isinstance(message["content"], list)
            for block in message["content"]
            if block["type"] == "tool_result" and block["tool_use_id"] == "call_grep"
        )
        failure = json.loads(result["content"])
        assert failure["success"] == 0
        assert "path" in failure["error"] and "string" in failure["error"]
        assert any(
            action.action_id == "complete_call_grep" and action.status == ActionStatus.FAILED
            for action in history.get_actions()
        )

    @pytest.mark.asyncio
    async def test_token_usage_via_standard_on_llm_end(self):
        """Token usage flows through the standard on_llm_end hook: the loop hands
        each response an SDK ``Usage`` snapshot via ``context.usage`` and never
        falls back to the legacy ``emit_manual`` path."""
        from datus.schemas.action_history import ActionHistoryManager

        model = _make_claude_model(_make_model_config(use_native_api=True))
        resp = _make_response([_make_text_block("hi")], input_tokens=120, output_tokens=30)
        resp.usage.cache_read_input_tokens = 20
        model.anthropic_client.messages.create.return_value = resp

        captured = {}

        async def _capture(ctx, agent, response):
            captured["info"] = model._extract_usage_info(ctx.usage)

        hooks = _make_recorder_hooks()
        hooks.on_llm_end = AsyncMock(side_effect=_capture)

        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ActionHistoryManager(),
                hooks=hooks,
            ):
                pass

        hooks.on_llm_end.assert_awaited_once()
        hooks.emit_manual.assert_not_called()
        info = captured["info"]
        # input_tokens folds the cache_read component back in (120 + 20).
        assert info["input_tokens"] == 140
        assert info["output_tokens"] == 30
        assert info["cached_tokens"] == 20
        assert info["last_call_input_tokens"] == 140
        assert info["last_call_output_tokens"] == 30
        assert info["requests"] == 1

    @pytest.mark.asyncio
    async def test_on_start_and_on_end_fired_once(self):
        from datus.schemas.action_history import ActionHistoryManager

        model = _make_claude_model(_make_model_config(use_native_api=True))
        model.anthropic_client.messages.create.return_value = _make_response([_make_text_block("hi")])

        hooks = _make_recorder_hooks()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ActionHistoryManager(),
                hooks=hooks,
            ):
                pass

        hooks.on_start.assert_awaited_once()
        hooks.on_end.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_preflight_error_terminates_native_loop(self):
        """Unexpected preflight errors prevent execution and stop model requests."""
        from agents import function_tool

        from datus.schemas.action_history import ActionHistoryManager

        model = _make_claude_model(_make_model_config(use_native_api=True))
        model.anthropic_client.messages.create.return_value = _make_response(
            [_make_tool_use_block(name="write_project", block_id="call_write")]
        )
        executions = []

        @function_tool
        def write_project() -> str:
            executions.append("write")
            return "unexpected write"

        hooks = _make_recorder_hooks()
        hooks.on_tool_start = AsyncMock(side_effect=RuntimeError("permission service unavailable"))

        with pytest.raises(RuntimeError, match="permission service unavailable"):
            async for _ in model._generate_with_mcp_stream(
                prompt="q",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[write_project],
                action_history_manager=ActionHistoryManager(),
                hooks=hooks,
            ):
                pass

        assert executions == []
        model.anthropic_client.messages.create.assert_called_once()


class TestStoreNativeTurnUsage:
    """Direct coverage of the durable-usage persistence helper used by the
    native Anthropic loop."""

    @pytest.mark.asyncio
    async def test_noop_when_session_is_none(self):
        model = _make_claude_model(_make_model_config(use_native_api=True))
        # No session → nothing to persist; the guard returns None without raising.
        result = await model._store_native_turn_usage(None, Usage(total_tokens=100))
        assert result is None

    @pytest.mark.asyncio
    async def test_noop_when_session_lacks_store_run_usage(self):
        model = _make_claude_model(_make_model_config(use_native_api=True))
        # A session object that does not expose ``store_run_usage`` (spec omits
        # it) must trip the guard and no-op rather than AttributeError.
        session = MagicMock(spec=["add_items"])
        assert not hasattr(session, "store_run_usage")
        result = await model._store_native_turn_usage(session, Usage(total_tokens=100))
        assert result is None

    @pytest.mark.asyncio
    async def test_passes_sdk_usage_to_store_run_usage(self):
        model = _make_claude_model(_make_model_config(use_native_api=True))
        stored = []

        async def _store(result):
            stored.append(result.context_wrapper.usage)

        session = MagicMock()
        session.store_run_usage = _store
        usage = model._build_sdk_usage(
            requests=3,
            cumulative_input_tokens=52499,
            cumulative_output_tokens=1932,
            cache_read_tokens=37747,
            cache_write_tokens=4096,
            last_call_input_tokens=18000,
            last_call_output_tokens=640,
            last_call_cache_read_tokens=12000,
            last_call_cache_write_tokens=2048,
        )
        await model._store_native_turn_usage(session, usage)
        assert len(stored) == 1
        stored_usage = stored[0]
        assert stored_usage is usage
        assert stored_usage.input_tokens == 52499
        assert stored_usage.output_tokens == 1932
        assert stored_usage.total_tokens == 54431
        assert stored_usage.input_tokens_details.cached_tokens == 37747
        assert stored_usage.input_tokens_details.cache_write_tokens == 4096
        assert stored_usage.request_usage_entries[-1].input_tokens_details.cache_write_tokens == 2048
        extracted = model._extract_usage_info(stored_usage)
        assert (extracted["last_call_input_tokens"], extracted["last_call_output_tokens"]) == (18000, 640)

    @pytest.mark.asyncio
    async def test_custom_endpoint_does_not_persist_cache_write_tokens(self):
        model = _make_claude_model(
            _make_model_config(
                use_native_api=True,
                base_url="https://proxy.example.com/anthropic",
            )
        )
        stored = []

        async def _store(result):
            stored.append(result.context_wrapper.usage)

        session = MagicMock()
        session.store_run_usage = _store
        usage = model._build_sdk_usage(
            requests=1,
            cumulative_input_tokens=5000,
            cumulative_output_tokens=100,
            cache_read_tokens=2000,
            cache_write_tokens=1000,
            last_call_input_tokens=5000,
            last_call_output_tokens=100,
            last_call_cache_read_tokens=2000,
            last_call_cache_write_tokens=1000,
        )

        await model._store_native_turn_usage(session, usage)

        [stored_usage] = stored
        assert stored_usage.input_tokens == 5000
        assert stored_usage.input_tokens_details.cached_tokens == 2000
        assert stored_usage.input_tokens_details.cache_write_tokens == 0
        assert stored_usage.request_usage_entries[-1].input_tokens_details.cache_write_tokens == 0

    @pytest.mark.asyncio
    async def test_swallows_store_run_usage_failure(self):
        model = _make_claude_model(_make_model_config(use_native_api=True))

        attempts = []

        async def _boom(result):
            attempts.append(result)
            raise RuntimeError("db down")

        session = MagicMock()
        session.store_run_usage = _boom
        # The warning path must not propagate the exception.
        await model._store_native_turn_usage(session, Usage(total_tokens=100))
        # Storage WAS attempted (and the raised error swallowed), confirming the
        # except branch ran rather than the call being skipped entirely.
        assert len(attempts) == 1


class TestGenerateWithMcpWrapper:
    @pytest.mark.asyncio
    async def test_returns_dict_with_content(self):
        """generate_with_mcp wrapper should return dict with content and sql_contexts."""
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        response = _make_response([_make_text_block("the answer")])
        model.anthropic_client.messages.create.return_value = response

        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            result = await model.generate_with_mcp(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ActionHistoryManager(),
            )

        assert isinstance(result, dict)
        assert result["content"] == "the answer"
        assert result["sql_contexts"] == []


class TestGenerateWithToolsRouting:
    @pytest.mark.asyncio
    async def test_oauth_token_routes_to_native(self):
        """When _is_oauth_token, generate_with_tools routes to generate_with_mcp."""
        cfg = _make_model_config(api_key="sk-ant-oat01-test", auth_type="subscription", use_native_api=True)
        model = _make_claude_model(cfg)

        mock_result = {"content": "ok", "sql_contexts": []}
        model.generate_with_mcp = AsyncMock(return_value=mock_result)

        result = await model.generate_with_tools(
            prompt="test",
            tools=[],
            mcp_servers={},
            instruction="sys",
        )
        assert result == mock_result
        model.generate_with_mcp.assert_called_once()

    @pytest.mark.asyncio
    async def test_oauth_stream_routes_to_native_stream(self):
        """When _is_oauth_token, generate_with_tools_stream routes to _generate_with_mcp_stream."""
        from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

        cfg = _make_model_config(api_key="sk-ant-oat01-test", auth_type="subscription", use_native_api=True)
        model = _make_claude_model(cfg)

        mock_action = ActionHistory(
            action_id="test",
            role=ActionRole.ASSISTANT,
            messages="ok",
            action_type="final_response",
            status=ActionStatus.SUCCESS,
            output={"raw_output": "ok", "sql_contexts": []},
        )

        async def mock_stream(**kwargs):
            yield mock_action

        model._generate_with_mcp_stream = mock_stream

        actions = []
        async for action in model.generate_with_tools_stream(
            prompt="test",
            tools=[],
            mcp_servers={},
            instruction="sys",
        ):
            actions.append(action)

        assert len(actions) == 1
        assert actions[0].role == ActionRole.ASSISTANT


# ---------------------------------------------------------------------------
# _count_session_tokens fallback
# ---------------------------------------------------------------------------


class TestInjectOAuthHeaders:
    def test_injects_headers_when_oauth(self):
        """_inject_oauth_headers should add bearer + client headers for OAuth tokens."""
        cfg = _make_model_config(auth_type="subscription")
        model = _make_claude_model(cfg)
        kwargs: dict = {}
        model._inject_oauth_headers(kwargs)
        headers = kwargs["extra_headers"]
        assert "anthropic-beta" in headers
        assert headers["Authorization"].startswith("Bearer ")
        assert headers["x-app"] == "cli"

    def test_no_headers_when_not_oauth(self):
        """_inject_oauth_headers should be a no-op for regular API keys."""
        cfg = _make_model_config(auth_type="api_key")
        model = _make_claude_model(cfg)
        kwargs: dict = {}
        model._inject_oauth_headers(kwargs)
        assert "extra_headers" not in kwargs


class TestNativeGenerateAuthError:
    def test_native_generate_auth_error_calls_diagnose(self):
        """Native generate() should call _diagnose_oauth_401 on AuthenticationError."""
        import anthropic as anthropic_mod

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        error = anthropic_mod.AuthenticationError(
            message="auth failed",
            response=MagicMock(status_code=401, headers={}, content=b""),
            body={"error": {"message": "auth failed"}},
        )
        model.anthropic_client.messages.create.side_effect = error
        model._diagnose_oauth_401 = MagicMock()

        with pytest.raises(anthropic_mod.AuthenticationError):
            model.generate(prompt="test", instruction="sys")

        model._diagnose_oauth_401.assert_called_once()

    @pytest.mark.asyncio
    async def test_stream_auth_error_calls_diagnose(self):
        """_generate_with_mcp_stream should call _diagnose_oauth_401 on AuthenticationError."""
        import anthropic as anthropic_mod

        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        error = anthropic_mod.AuthenticationError(
            message="auth failed",
            response=MagicMock(status_code=401, headers={}, content=b""),
            body={"error": {"message": "auth failed"}},
        )
        model.anthropic_client.messages.create.side_effect = error
        model._diagnose_oauth_401 = MagicMock()

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            with pytest.raises(anthropic_mod.AuthenticationError):
                async for _ in model._generate_with_mcp_stream(
                    prompt="test",
                    mcp_servers={},
                    instruction="sys",
                    output_type={},
                    action_history_manager=ahm,
                ):
                    pass

        model._diagnose_oauth_401.assert_called_once()


# ---------------------------------------------------------------------------
# generate_with_mcp: tool routing and duplicate tool names
# ---------------------------------------------------------------------------


class TestGenerateWithMcpToolRouting:
    """Tests for MCP tool_server_map construction and routing (Issue #2 + #6)."""

    def _make_mcp_tool(self, name):
        tool = MagicMock()
        tool.name = name
        return tool

    @pytest.mark.asyncio
    async def test_duplicate_tool_name_logs_warning(self):
        """When two MCP servers expose a tool with the same name, a warning should be logged."""
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_a = self._make_mcp_tool("shared_tool")
        tool_b = self._make_mcp_tool("shared_tool")

        server1 = AsyncMock()
        server1.list_tools = AsyncMock(return_value=[tool_a])
        server2 = AsyncMock()
        server2.list_tools = AsyncMock(return_value=[tool_b])

        connected_servers = {"server1": server1, "server2": server2}

        # Mock the context manager to yield our servers
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def mock_mcp_ctx(servers):
            yield connected_servers

        # Mock anthropic response with no tool calls (stop immediately)
        content_block = MagicMock()
        content_block.type = "text"
        content_block.text = "done"
        mock_usage = MagicMock()
        mock_usage.input_tokens = 10
        mock_usage.output_tokens = 5
        mock_usage.cache_creation_input_tokens = 0
        mock_usage.cache_read_input_tokens = 0
        mock_response = MagicMock()
        mock_response.content = [content_block]
        mock_response.usage = mock_usage
        model.anthropic_client.messages.create = MagicMock(return_value=mock_response)

        with (
            patch("datus.models.claude_model.multiple_mcp_servers", side_effect=mock_mcp_ctx),
            patch("datus.models.claude_model.convert_tools_for_anthropic", return_value=[]),
            patch("datus.models.claude_model.logger") as mock_logger,
        ):
            await model.generate_with_mcp(
                prompt="test",
                mcp_servers={"s1": MagicMock(), "s2": MagicMock()},
                instruction="instr",
                output_type=str,
            )

        # Verify warning was logged for the duplicate tool name
        warning_calls = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("shared_tool" in w for w in warning_calls), (
            f"Expected warning about duplicate tool 'shared_tool', got: {warning_calls}"
        )

    @pytest.mark.asyncio
    async def test_tool_call_uses_shallow_copy_of_input(self):
        """block.input should be shallow-copied before passing to call_tool."""
        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        tool_mock = self._make_mcp_tool("my_tool")
        server = AsyncMock()
        server.list_tools = AsyncMock(return_value=[tool_mock])
        tool_content = MagicMock()
        tool_content.text = "query result"
        tool_result_obj = MagicMock()
        tool_result_obj.content = [tool_content]
        server.call_tool = AsyncMock(return_value=tool_result_obj)
        connected_servers = {"server1": server}

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def mock_mcp_ctx(servers):
            yield connected_servers

        # First response: tool_use block, second response: text block (stop)
        tool_block = MagicMock()
        tool_block.type = "tool_use"
        tool_block.name = "my_tool"
        tool_block.id = "call_1"
        original_input = {"query": "SELECT 1"}
        tool_block.input = original_input

        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "done"

        mock_usage = MagicMock()
        mock_usage.input_tokens = 10
        mock_usage.output_tokens = 5
        mock_usage.cache_creation_input_tokens = 0
        mock_usage.cache_read_input_tokens = 0
        response1 = MagicMock()
        response1.content = [tool_block]
        response1.usage = mock_usage
        response2 = MagicMock()
        response2.content = [text_block]
        response2.usage = mock_usage

        model.anthropic_client.messages.create = MagicMock(side_effect=[response1, response2])

        with (
            patch("datus.models.claude_model.multiple_mcp_servers", side_effect=mock_mcp_ctx),
            patch("datus.models.claude_model.convert_tools_for_anthropic", return_value=[]),
        ):
            await model.generate_with_mcp(
                prompt="test",
                mcp_servers={"s1": MagicMock()},
                instruction="instr",
                output_type=str,
            )

        # Verify call_tool was called with a copy, not the original dict
        call_args = server.call_tool.call_args
        passed_args = call_args[1]["arguments"]
        assert passed_args == {"query": "SELECT 1"}
        assert passed_args is not original_input  # must be a different object


# ---------------------------------------------------------------------------
# Streaming text deltas (native Anthropic ``messages.stream`` path)
# ---------------------------------------------------------------------------


class _FakeStreamEvent:
    """Lightweight stand-in for the SDK's stream event objects."""

    def __init__(self, type_, delta=None, content_block=None):
        self.type = type_
        if delta is not None:
            self.delta = delta
        if content_block is not None:
            self.content_block = content_block


class _FakeAsyncStreamManager:
    """Async context manager that replays a fixed sequence of stream events.

    Mirrors the shape of ``anthropic.lib.streaming._messages.AsyncMessageStreamManager``
    just enough for ``_generate_with_mcp_stream``: ``async with`` enters, the
    body iterates via ``async for event in stream``, then awaits
    ``stream.get_final_message()`` to retrieve the assembled ``Message``.
    """

    def __init__(self, events, final_message):
        self._events = events
        self._final_message = final_message

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def __aiter__(self):
        events = list(self._events)

        async def gen():
            for ev in events:
                yield ev

        return gen()

    async def get_final_message(self):
        return self._final_message


class TestGenerateWithMcpStreamTextDeltas:
    @pytest.mark.asyncio
    async def test_closing_open_response_persists_only_reported_usage(self, tmp_path, request):
        from contextlib import aclosing

        from anthropic.lib.streaming import AsyncMessageStream
        from anthropic.types import (
            Message,
            RawContentBlockDeltaEvent,
            RawContentBlockStartEvent,
            RawMessageStartEvent,
            TextBlock,
            TextDelta,
        )
        from anthropic.types import (
            Usage as AnthropicUsage,
        )

        from datus.models.session_manager import SessionManager
        from datus.schemas.action_history import ActionHistoryManager

        class ProviderEvents:
            async def __aiter__(self):
                yield RawMessageStartEvent(
                    type="message_start",
                    message=Message(
                        id="msg_test",
                        role="assistant",
                        type="message",
                        model="claude-test",
                        content=[],
                        usage=AnthropicUsage(input_tokens=130, output_tokens=0),
                    ),
                )
                yield RawContentBlockStartEvent(
                    type="content_block_start", index=0, content_block=TextBlock(type="text", text="")
                )
                yield RawContentBlockDeltaEvent(
                    type="content_block_delta", index=0, delta=TextDelta(type="text_delta", text="Partial text")
                )

            async def close(self):
                pass

        manager = SessionManager(session_dir=str(tmp_path))
        request.addfinalizer(manager.close_all_sessions)
        session = manager.get_session("claude-open-response")
        model = _make_claude_model(_make_model_config(use_native_api=True))
        model.async_anthropic_client = MagicMock()
        with patch.object(model, "_anthropic_messages_stream", return_value=AsyncMessageStream(ProviderEvents())):
            async with aclosing(
                model._generate_with_mcp_stream(
                    prompt="Hello",
                    mcp_servers={},
                    instruction="test",
                    output_type=str,
                    action_history_manager=ActionHistoryManager(),
                    session=session,
                )
            ) as stream:
                async for action in stream:
                    if action.action_type == "thinking_delta":
                        break

        detailed = manager.get_detailed_usage(session.session_id)
        assert len(await session.get_items()) == 2
        assert [(turn["requests"], turn["total_tokens"]) for turn in detailed["turns"]] == [(1, 130)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens"])
    async def test_streams_text_deltas_as_thinking_delta_actions(self, stop_reason):
        """When async_anthropic_client is set, yield thinking_delta per text_delta event."""
        from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        # Build a fake stream: start text block, two text deltas, stop text block.
        text_block_start = MagicMock()
        text_block_start.type = "text"
        delta1 = MagicMock()
        delta1.type = "text_delta"
        delta1.text = "Hello, "
        delta2 = MagicMock()
        delta2.type = "text_delta"
        delta2.text = "world!"
        events = [
            _FakeStreamEvent("content_block_start", content_block=text_block_start),
            _FakeStreamEvent("content_block_delta", delta=delta1),
            _FakeStreamEvent("content_block_delta", delta=delta2),
            _FakeStreamEvent("content_block_stop"),
        ]
        final_msg = _make_response([_make_text_block("Hello, world!")])
        final_msg.stop_reason = stop_reason

        stream_manager = _FakeAsyncStreamManager(events, final_msg)

        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
            ):
                actions.append(action)

        # Stream invoked once
        async_client.messages.stream.assert_called_once()

        final = next(action for action in actions if action.action_type == "final_response")
        assert final.output.get("incomplete", False) is (stop_reason == "max_tokens")

        # Exactly two thinking_delta events with incremental accumulation, both transient.
        delta_actions = [a for a in actions if a.action_type == "thinking_delta"]
        assert len(delta_actions) == 2
        assert all(a.role == ActionRole.ASSISTANT for a in delta_actions)
        assert all(a.status == ActionStatus.PROCESSING for a in delta_actions)
        assert delta_actions[0].output == {"delta": "Hello, ", "accumulated": "Hello, "}
        assert delta_actions[1].output == {"delta": "world!", "accumulated": "Hello, world!"}
        # Delta actions share one stream id (incremental display in CLI groups them).
        assert delta_actions[0].action_id == delta_actions[1].action_id

        # Paired terminal ``response`` SUCCESS emitted at content_block_stop —
        # CLI ``_print_completed_action`` consumes this to finalize the
        # markdown stream and clear the pinned live region. Without it the
        # tail paragraph stays visible AND gets reflushed via ``__exit__``,
        # producing a visible duplicate.
        responses = [a for a in actions if a.action_type == "response"]
        assert len(responses) == 1
        assert responses[0].role == ActionRole.ASSISTANT
        assert responses[0].status == ActionStatus.SUCCESS
        assert responses[0].output["raw_output"] == "Hello, world!"
        # Shares stream id with deltas so CLI dedup matches the paired turn.
        assert responses[0].action_id == delta_actions[0].action_id
        assert responses[0].output["is_thinking"] is False

        # Final assistant action carries the assembled text.
        finals = [a for a in actions if a.action_type == "final_response"]
        assert len(finals) == 1
        assert finals[0].output["raw_output"] == "Hello, world!"
        assert finals[0].status == ActionStatus.SUCCESS

        # Transient deltas are NOT persisted into the action history manager;
        # only the final_response should land there. The paired ``response``
        # action is also transient (yield-only, like delta) so it should not
        # land in the manager either.
        persisted_types = {a.action_type for a in ahm.actions}
        assert "thinking_delta" not in persisted_types
        assert "response" not in persisted_types
        assert "final_response" in persisted_types

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False])
    @pytest.mark.parametrize("tail", [[], ["Conclusion", "Details"]])
    async def test_only_text_after_last_hosted_tool_is_final(self, streaming, tail):
        from datus.schemas.action_history import ActionHistoryManager

        model = _make_claude_model(_make_model_config(use_native_api=True))
        blocks = [
            _make_text_block("Searching"),
            _make_server_tool_use_block("srv_1"),
            _make_web_search_result_block("srv_1"),
            _make_text_block("Checking a second source"),
            _make_server_tool_use_block("srv_2", name="web_fetch", input_data={"url": "https://example.org"}),
            _make_text_block("Still fetching"),
            MagicMock(type="web_fetch_tool_result", tool_use_id="srv_2", content=[]),
            *map(_make_text_block, tail),
        ]
        response = _make_response(blocks)
        if streaming:
            events = [_FakeStreamEvent("content_block_start", content_block=block) for block in blocks]
            model.async_anthropic_client = MagicMock()
            model.async_anthropic_client.messages.stream.return_value = _FakeAsyncStreamManager(events, response)
        else:
            model.anthropic_client.messages.create.return_value = response

        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            finals = [
                action.output["raw_output"]
                async for action in model._generate_with_mcp_stream(
                    prompt="search the web",
                    mcp_servers={},
                    instruction="sys",
                    output_type={},
                    builtin_web_tools={"web_search": True},
                    action_history_manager=ActionHistoryManager(),
                )
                if action.action_type == "final_response"
            ]
        assert finals == ["\n".join(tail)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False])
    async def test_hosted_search_rate_limit_counts_as_first_failure(self, streaming):
        from anthropic.types import WebSearchToolResultBlock, WebSearchToolResultError

        from datus.api.services.turn_stats import TurnStatsCollector
        from datus.schemas.action_history import ActionHistoryManager, ActionStatus

        model = _make_claude_model(_make_model_config(use_native_api=True))
        blocks = [
            _make_server_tool_use_block("srv_1"),
            WebSearchToolResultBlock(
                type="web_search_tool_result",
                tool_use_id="srv_1",
                content=WebSearchToolResultError(type="web_search_tool_result_error", error_code="too_many_requests"),
            ),
            _make_server_tool_use_block("srv_2"),
            WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srv_2", content=[]),
        ]
        response = _make_response([*blocks, _make_text_block("done")])
        if streaming:
            events = [_FakeStreamEvent("content_block_start", content_block=block) for block in blocks]
            model.async_anthropic_client = MagicMock()
            model.async_anthropic_client.messages.stream.return_value = _FakeAsyncStreamManager(events, response)
        else:
            model.anthropic_client.messages.create.return_value = response

        collector = TurnStatsCollector(lambda name: (name, "builtin"))
        completions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="search the web",
                mcp_servers={},
                instruction="sys",
                output_type={},
                builtin_web_tools={"web_search": True},
                action_history_manager=ActionHistoryManager(),
            ):
                collector.observe(action)
                if action.action_id.startswith("complete_srv_"):
                    completions.append(action)

        failed, recovered = completions
        assert failed.status == ActionStatus.FAILED
        assert failed.output["raw_output"]["error"] == "too_many_requests"
        assert recovered.status == ActionStatus.SUCCESS

        _, tools = collector.finalize("completed", 100)
        [search] = tools
        assert (search.name, search.calls, search.success, search.failed) == ("web_search", 2, 1, 1)
        assert search.attempts.first.failed == 1
        assert search.attempts.second.success == 1
        assert search.attempts.after_first_failure.success == 1

    @pytest.mark.asyncio
    async def test_stream_null_id_server_tool_pairs_with_generated_id(self):
        """Regression: malformed proxies (kimi) stream ``server_tool_use`` /
        ``web_search_tool_result`` blocks with a null id. The completion must
        reuse the start's generated ``srv_*`` id instead of collapsing onto
        ``complete_None`` — otherwise ``ActionHistoryManager.add_action`` dedupes
        a second null-id search away and the pair never matches the start.
        """
        from datus.schemas.action_history import ActionHistoryManager, ActionRole

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        def _srv_start(name="web_search"):
            block = MagicMock()
            block.type = "server_tool_use"
            block.id = None  # provider omits the id
            block.name = name
            block.input = {"query": "datus"}
            return block

        def _srv_result():
            block = MagicMock()
            block.type = "web_search_tool_result"
            block.tool_use_id = None  # provider omits the id
            block.content = []
            return block

        # Two interleaved null-id server searches in one turn.
        events = [
            _FakeStreamEvent("content_block_start", content_block=_srv_start()),
            _FakeStreamEvent("content_block_start", content_block=_srv_result()),
            _FakeStreamEvent("content_block_start", content_block=_srv_start()),
            _FakeStreamEvent("content_block_start", content_block=_srv_result()),
        ]
        final_msg = _make_response([_make_text_block("done")])
        stream_manager = _FakeAsyncStreamManager(events, final_msg)

        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="search the web",
                mcp_servers={},
                instruction="sys",
                output_type={},
                builtin_web_tools={"web_search": True},
                action_history_manager=ahm,
            ):
                actions.append(action)

        tool_actions = [a for a in actions if a.role == ActionRole.TOOL]
        # Two starts (srv_*) + two completions (complete_srv_*) all surface.
        starts = [a for a in tool_actions if a.action_id.startswith("srv_")]
        completes = [a for a in tool_actions if a.action_id.startswith("complete_")]
        assert len(starts) == 2
        assert len(completes) == 2
        # No action_id is None or collapses onto the bare ``complete_None`` id.
        assert all(isinstance(a.action_id, str) and a.action_id for a in actions)
        assert all(a.action_id != "complete_None" for a in completes)
        # Each completion pairs with a distinct start's generated id.
        assert {c.action_id for c in completes} == {f"complete_{s.action_id}" for s in starts}

    @pytest.mark.asyncio
    async def test_stream_proxy_endpoint_does_not_inject_hosted_web_search(self):
        """A non-official Claude-compatible proxy (kimi) must NOT receive the
        hosted ``web_search_20250305`` tool even when ``web_search`` is requested
        — it falls back to the local Tavily backend instead.
        """
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True, base_url="https://api.kimi.com/coding")
        model = _make_claude_model(cfg)

        final_msg = _make_response([_make_text_block("done")])
        stream_manager = _FakeAsyncStreamManager([], final_msg)
        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="search the web",
                mcp_servers={},
                instruction="sys",
                output_type={},
                builtin_web_tools={"web_search": True},
                action_history_manager=ahm,
            ):
                pass

        captured_tools = async_client.messages.stream.call_args.kwargs.get("tools", [])
        tool_types = {t.get("type") for t in captured_tools if isinstance(t, dict)}
        assert "web_search_20250305" not in tool_types

    @pytest.mark.asyncio
    async def test_interrupt_during_stream_raises_execution_interrupted(self):
        """When ``interrupt_controller.is_interrupted`` is True during the stream
        loop, the generator must raise ``ExecutionInterrupted`` so the caller can
        unwind cleanly instead of yielding more delta events.
        """
        from datus.cli.execution_state import ExecutionInterrupted
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        delta = MagicMock()
        delta.type = "text_delta"
        delta.text = "ignored"
        events = [_FakeStreamEvent("content_block_delta", delta=delta)]
        final_msg = _make_response([_make_text_block("ignored")])
        stream_manager = _FakeAsyncStreamManager(events, final_msg)

        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        interrupt_ctrl = MagicMock()
        interrupt_ctrl.is_interrupted = True

        ahm = ActionHistoryManager()
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            with pytest.raises(ExecutionInterrupted):
                async for _ in model._generate_with_mcp_stream(
                    prompt="test",
                    mcp_servers={},
                    instruction="sys",
                    output_type={},
                    action_history_manager=ahm,
                    interrupt_controller=interrupt_ctrl,
                ):
                    pass

    @pytest.mark.asyncio
    async def test_non_text_delta_event_is_skipped(self):
        """A ``content_block_delta`` whose ``delta.type`` is not ``text_delta``
        (e.g. ``input_json_delta`` from tool argument streaming) must be ignored
        — no ``thinking_delta`` should be emitted for it.
        """
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        text_block_start = MagicMock()
        text_block_start.type = "text"
        json_delta = MagicMock()
        json_delta.type = "input_json_delta"
        json_delta.text = "{should-be-ignored}"
        real_delta = MagicMock()
        real_delta.type = "text_delta"
        real_delta.text = "kept"
        events = [
            _FakeStreamEvent("content_block_start", content_block=text_block_start),
            _FakeStreamEvent("content_block_delta", delta=json_delta),
            _FakeStreamEvent("content_block_delta", delta=real_delta),
            _FakeStreamEvent("content_block_stop"),
        ]
        final_msg = _make_response([_make_text_block("kept")])
        stream_manager = _FakeAsyncStreamManager(events, final_msg)

        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
            ):
                actions.append(action)

        delta_actions = [a for a in actions if a.action_type == "thinking_delta"]
        assert len(delta_actions) == 1
        assert delta_actions[0].output["delta"] == "kept"

    @pytest.mark.asyncio
    async def test_empty_text_delta_is_skipped(self):
        """A ``text_delta`` event with an empty ``text`` field carries no payload
        and must be silently skipped so the CLI never receives a no-op delta.
        """
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        text_block_start = MagicMock()
        text_block_start.type = "text"
        empty_delta = MagicMock()
        empty_delta.type = "text_delta"
        empty_delta.text = ""
        real_delta = MagicMock()
        real_delta.type = "text_delta"
        real_delta.text = "real"
        events = [
            _FakeStreamEvent("content_block_start", content_block=text_block_start),
            _FakeStreamEvent("content_block_delta", delta=empty_delta),
            _FakeStreamEvent("content_block_delta", delta=real_delta),
            _FakeStreamEvent("content_block_stop"),
        ]
        final_msg = _make_response([_make_text_block("real")])
        stream_manager = _FakeAsyncStreamManager(events, final_msg)

        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
            ):
                actions.append(action)

        delta_actions = [a for a in actions if a.action_type == "thinking_delta"]
        assert len(delta_actions) == 1
        assert delta_actions[0].output["delta"] == "real"

    @pytest.mark.asyncio
    async def test_text_delta_without_prior_block_start_gets_fresh_stream_id(self):
        """If a ``text_delta`` arrives before any ``content_block_start`` is seen,
        a stream id must be created inline so the CLI can still pair the deltas.
        """
        from datus.schemas.action_history import ActionHistoryManager

        cfg = _make_model_config(use_native_api=True)
        model = _make_claude_model(cfg)

        delta = MagicMock()
        delta.type = "text_delta"
        delta.text = "orphan"
        events = [_FakeStreamEvent("content_block_delta", delta=delta)]
        final_msg = _make_response([_make_text_block("orphan")])
        stream_manager = _FakeAsyncStreamManager(events, final_msg)

        async_client = MagicMock()
        async_client.messages.stream = MagicMock(return_value=stream_manager)
        model.async_anthropic_client = async_client

        ahm = ActionHistoryManager()
        actions = []
        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for action in model._generate_with_mcp_stream(
                prompt="test",
                mcp_servers={},
                instruction="sys",
                output_type={},
                action_history_manager=ahm,
            ):
                actions.append(action)

        delta_actions = [a for a in actions if a.action_type == "thinking_delta"]
        assert len(delta_actions) == 1
        # The stream id was minted on the delta path (no prior content_block_start
        # set one), proving the fallback at line 549 fired.
        assert delta_actions[0].action_id.startswith("thinking_stream_")


# ---------------------------------------------------------------------------
# Proxy client init via HTTP_PROXY / HTTPS_PROXY env vars
# ---------------------------------------------------------------------------


class TestProxyClientInit:
    def test_async_proxy_client_created_when_http_proxy_env_set(self):
        """When ``HTTP_PROXY`` is set, both sync and async proxy clients must be
        wired up — the async client backs the streaming code path, which would
        otherwise bypass the proxy and leak traffic.
        """
        cfg = _make_model_config(api_key="sk-ant-test")
        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter") as mock_adapter_cls,
            patch("anthropic.Anthropic"),
            patch("anthropic.AsyncAnthropic"),
            patch("langsmith.wrappers.wrap_anthropic", side_effect=lambda c: c),
            patch.dict(
                "os.environ",
                {"HTTP_PROXY": "http://proxy.example.com:8080", "ANTHROPIC_API_KEY": "sk-ant-test"},
                clear=True,
            ),
        ):
            mock_adapter = MagicMock()
            mock_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
            mock_adapter.provider = "anthropic"
            mock_adapter.is_thinking_model = False
            mock_adapter.get_agents_sdk_model.return_value = MagicMock()
            mock_adapter_cls.return_value = mock_adapter

            model = ClaudeModel(cfg)

        import httpx

        # Both sides of the client pair must be the matching httpx flavour —
        # an async-only or sync-only setup would still pass ``is not None`` but
        # would break the streaming path the test is meant to protect.
        assert isinstance(model.proxy_client, httpx.Client)
        assert isinstance(model.async_proxy_client, httpx.AsyncClient)


# ---------------------------------------------------------------------------
# Env credential fallback guard
# ---------------------------------------------------------------------------


class TestEnvCredentialFallbackGuard:
    """The Anthropic SDK silently falls back to ANTHROPIC_API_KEY /
    ANTHROPIC_AUTH_TOKEN env vars when the corresponding constructor arg is
    None, and ``auth_headers`` merges both credentials. A stale env var would
    make every request carry two auth headers and get rejected (401). These
    tests construct REAL SDK clients (no network) to pin the guard behaviour.
    """

    def _build_model(self, cfg, env):
        with (
            patch("datus.models.openai_compatible.LiteLLMAdapter") as mock_adapter_cls,
            patch("langsmith.wrappers.wrap_anthropic", side_effect=lambda c: c),
            patch(
                "datus.auth.claude_credential.get_claude_subscription_token",
                return_value=(cfg.api_key, "config (agent.yml)"),
            ),
            patch.dict("os.environ", env, clear=True),
        ):
            mock_adapter = MagicMock()
            mock_adapter.litellm_model_name = "anthropic/claude-sonnet-4-5"
            mock_adapter.provider = "anthropic"
            mock_adapter.is_thinking_model = False
            mock_adapter.get_agents_sdk_model.return_value = MagicMock()
            mock_adapter_cls.return_value = mock_adapter
            return ClaudeModel(cfg)

    def test_subscription_mode_ignores_env_api_key(self):
        """OAuth requests must carry ONLY the Bearer header even when the
        user's environment exports a (possibly stale) ANTHROPIC_API_KEY."""
        cfg = _make_model_config(api_key="sk-ant-oat01-sub-token", auth_type="subscription")
        model = self._build_model(cfg, {"ANTHROPIC_API_KEY": "sk-ant-stale-env-key"})

        for client in (model.anthropic_client, model.async_anthropic_client):
            assert client.api_key is None
            assert client.auth_token == "sk-ant-oat01-sub-token"
            assert client.auth_headers == {"Authorization": "Bearer sk-ant-oat01-sub-token"}

    def test_api_key_mode_ignores_env_auth_token(self):
        """API-key requests must carry ONLY X-Api-Key even when the user's
        environment exports a leftover ANTHROPIC_AUTH_TOKEN."""
        cfg = _make_model_config(api_key="sk-ant-real-key", auth_type="api_key")
        model = self._build_model(cfg, {"ANTHROPIC_AUTH_TOKEN": "leaked-bearer-token"})

        for client in (model.anthropic_client, model.async_anthropic_client):
            assert client.auth_token is None
            assert client.api_key == "sk-ant-real-key"
            assert client.auth_headers == {"X-Api-Key": "sk-ant-real-key"}


# ---------------------------------------------------------------------------
# _anthropic_messages_stream routing
# ---------------------------------------------------------------------------


class TestAnthropicMessagesStream:
    def test_raises_when_async_client_is_none(self):
        """Streaming without an initialised async client must raise
        ``MODEL_AUTHENTICATION_ERROR`` so callers can fall back to the
        non-streaming path instead of silently hanging.
        """
        from datus.utils.exceptions import DatusException, ErrorCode

        model = _make_claude_model()
        model.async_anthropic_client = None

        with pytest.raises(DatusException) as exc_info:
            model._anthropic_messages_stream(model="test", messages=[])
        assert exc_info.value.code == ErrorCode.MODEL_AUTHENTICATION_ERROR

    def test_routes_to_beta_stream_for_oauth_token(self):
        """OAuth subscription tokens require the OAuth beta endpoint —
        ``beta.messages.stream`` — because the standard endpoint rejects Bearer auth.
        """
        cfg = _make_model_config(api_key="sk-ant-oat01-token", auth_type="subscription")
        model = _make_claude_model(cfg)

        async_client = MagicMock()
        async_client.beta.messages.stream.return_value = "beta-stream-ctx"
        async_client.messages.stream.return_value = "standard-stream-ctx"
        model.async_anthropic_client = async_client

        result = model._anthropic_messages_stream(model="m", messages=[])

        assert hasattr(result, "__aenter__")
        async_client.beta.messages.stream.assert_called_once()
        async_client.messages.stream.assert_not_called()

    def test_routes_to_standard_stream_for_api_key(self):
        """Standard ``x-api-key`` auth must route to ``messages.stream`` —
        the beta endpoint is reserved for OAuth and would reject the request.
        """
        cfg = _make_model_config(api_key="sk-ant-regular", auth_type="api_key")
        model = _make_claude_model(cfg)

        async_client = MagicMock()
        async_client.beta.messages.stream.return_value = "beta-stream-ctx"
        async_client.messages.stream.return_value = "standard-stream-ctx"
        model.async_anthropic_client = async_client

        result = model._anthropic_messages_stream(model="m", messages=[])

        assert hasattr(result, "__aenter__")
        async_client.messages.stream.assert_called_once()
        async_client.beta.messages.stream.assert_not_called()


# ---------------------------------------------------------------------------
# aclose: async proxy + async anthropic client cleanup
# ---------------------------------------------------------------------------


class TestAcloseAsyncClients:
    @pytest.mark.asyncio
    async def test_aclose_closes_async_proxy_client(self):
        """A configured ``async_proxy_client`` must be awaited-closed on aclose."""
        model = _make_claude_model()
        async_proxy = MagicMock()
        async_proxy.aclose = AsyncMock()
        model.async_proxy_client = async_proxy

        await model.aclose()

        async_proxy.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aclose_logs_warning_on_async_proxy_close_failure(self):
        """Exceptions from ``async_proxy_client.aclose()`` must be swallowed and
        logged as a warning — cleanup failures must not propagate and abort shutdown.
        """
        model = _make_claude_model()
        async_proxy = MagicMock()
        async_proxy.aclose = AsyncMock(side_effect=RuntimeError("net error"))
        model.async_proxy_client = async_proxy

        with patch("datus.models.claude_model.logger") as mock_logger:
            await model.aclose()

        warned = [str(c.args[0]) for c in mock_logger.warning.call_args_list]
        assert any("async proxy client" in w.lower() and "net error" in w for w in warned), (
            f"Expected warning naming 'async proxy client' with the underlying error, got: {warned}"
        )

    @pytest.mark.asyncio
    async def test_aclose_closes_async_anthropic_client(self):
        """A configured ``async_anthropic_client`` must be awaited-closed on aclose."""
        model = _make_claude_model()
        async_client = MagicMock()
        async_client.close = AsyncMock()
        model.async_anthropic_client = async_client

        await model.aclose()

        async_client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aclose_logs_warning_on_async_anthropic_close_failure(self):
        """Exceptions from ``async_anthropic_client.close()`` must be swallowed
        and logged as a warning — keeping shutdown best-effort.
        """
        model = _make_claude_model()
        async_client = MagicMock()
        async_client.close = AsyncMock(side_effect=RuntimeError("already closed"))
        model.async_anthropic_client = async_client

        with patch("datus.models.claude_model.logger") as mock_logger:
            await model.aclose()

        warned = [str(c.args[0]) for c in mock_logger.warning.call_args_list]
        assert any("async anthropic client" in w.lower() and "already closed" in w for w in warned), (
            f"Expected warning naming 'async anthropic client' with the underlying error, got: {warned}"
        )


# ---------------------------------------------------------------------------
# ssl_verify (private/self-signed CA support)
# ---------------------------------------------------------------------------


class TestSslVerify:
    """``ssl_verify`` config wires into both the litellm path (SSL_VERIFY env
    materialization) and the native Anthropic client (custom httpx http_client)."""

    @pytest.fixture(autouse=True)
    def _restore_ssl_env(self):
        import os

        # Clear proxy vars too: a stray HTTP(S)_PROXY in CI/dev shells would make
        # the native path build a proxy transport and break the "no proxy" /
        # "no custom client" assertions below.
        keys = ("SSL_VERIFY", "SSL_CERT_FILE", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
        saved = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ.pop(k, None)
        yield
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_ca_path_builds_native_client_and_materializes_env(self):
        import os

        cfg = _make_model_config(base_url="https://internal.example.com")
        cfg.ssl_verify = "/etc/ssl/internal-ca.pem"
        # Patch the transports so we assert verify propagation without httpx
        # eagerly validating the (fake) CA path on the filesystem.
        with (
            patch("httpx.HTTPTransport") as sync_tx,
            patch("httpx.AsyncHTTPTransport") as async_tx,
        ):
            model = _make_claude_model(cfg)

        assert model.ssl_verify == "/etc/ssl/internal-ca.pem"
        # litellm path: materialized into the SSL_VERIFY env var.
        assert os.environ["SSL_VERIFY"] == "/etc/ssl/internal-ca.pem"
        # native path: a custom httpx client is built once with our verify value.
        assert sync_tx.call_count == 1
        assert async_tx.call_count == 1
        assert sync_tx.call_args.kwargs.get("verify") == "/etc/ssl/internal-ca.pem"
        assert async_tx.call_args.kwargs.get("verify") == "/etc/ssl/internal-ca.pem"
        # no proxy configured -> the transport carries no proxy.
        assert "proxy" not in sync_tx.call_args.kwargs

    def test_pem_content_builds_in_memory_context_and_materializes_file(self):
        import os
        import ssl

        from tests.unit_tests.utils.test_ssl_utils import _self_signed_ca_pem

        cfg = _make_model_config(base_url="https://internal.example.com")
        cfg.ssl_verify = _self_signed_ca_pem()
        with (
            patch("httpx.HTTPTransport") as sync_tx,
            patch("httpx.AsyncHTTPTransport"),
        ):
            model = _make_claude_model(cfg)

        # native path: inline PEM -> in-memory SSLContext (no file), passed to httpx.
        assert isinstance(model.ssl_verify, ssl.SSLContext)
        assert isinstance(sync_tx.call_args.kwargs.get("verify"), ssl.SSLContext)
        # litellm path: PEM content spilled to a real CA bundle file on disk.
        ca_path = os.environ["SSL_VERIFY"]
        try:
            assert os.path.exists(ca_path)
            with open(ca_path, encoding="utf-8") as f:
                assert f.read() == cfg.ssl_verify
        finally:
            os.remove(ca_path)

    def test_ssl_verify_false_materializes_false(self):
        import os

        cfg = _make_model_config()
        cfg.ssl_verify = False
        with (
            patch("httpx.HTTPTransport") as sync_tx,
            patch("httpx.AsyncHTTPTransport"),
        ):
            model = _make_claude_model(cfg)

        assert model.ssl_verify is False
        assert os.environ["SSL_VERIFY"] == "false"
        # verify=False still needs an explicit client carrying verify=False.
        assert sync_tx.call_count == 1
        assert sync_tx.call_args.kwargs.get("verify") is False

    def test_unset_preserves_default_behavior(self):
        import os

        cfg = _make_model_config()
        cfg.ssl_verify = None
        model = _make_claude_model(cfg)

        assert model.ssl_verify is None
        # No proxy + no ssl_verify -> no custom client, env untouched.
        assert model.proxy_client is None
        assert model.async_proxy_client is None
        assert "SSL_VERIFY" not in os.environ


class TestNativeMidRunInsert:
    """Mid-run message insertion on the native Anthropic loop.

    Every Claude model pointed at the official ``api.anthropic.com`` endpoint
    runs here — ``supports_builtin_web_search()`` is true for that host, which
    routes ``generate_with_tools_stream`` to the native path for API-key and
    subscription auth alike. The native loop is not driven by the agents-SDK
    Runner, so it gets no ``call_model_input_filter``; without an explicit
    drain, a message typed mid-run stayed queued for the whole run and only
    landed afterwards through the chat layer's auto-continuation.
    """

    @staticmethod
    async def _run_two_turns(model, queue, push_during_tool: bool = True):
        """Drive turn 1 (tool_use) → turn 2 (text), recording each turn's messages."""
        from unittest.mock import AsyncMock

        from datus.schemas.action_history import ActionHistoryManager

        seen_messages = []
        responses = [
            _make_response([_make_tool_use_block(name="probe_tool", block_id="tu_1", input_data={})]),
            _make_response([_make_text_block("done")]),
        ]

        def _create(**request_kwargs):
            seen_messages.append(copy.deepcopy(request_kwargs.get("messages")))
            return responses[len(seen_messages) - 1]

        func_tool = MagicMock()
        func_tool.name = "probe_tool"
        func_tool.description = "Probe tool"
        func_tool.params_json_schema = {"type": "object"}

        async def _invoke(ctx, input_json):
            # The user types while the tool is executing.
            if push_during_tool:
                queue.push("STOP_AND_CHECK")
            return "tool finished"

        func_tool.on_invoke_tool = _invoke

        with (
            patch.object(type(model), "_anthropic_messages_create", lambda self, **kw: _create(**kw)),
            patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp,
        ):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="start",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ActionHistoryManager(),
                pending_input_queue=queue,
            ):
                pass

        return seen_messages

    @pytest.mark.asyncio
    async def test_insert_during_tool_call_reaches_the_next_model_call(self):
        from datus.cli.execution_state import PendingInputQueue

        model = _make_claude_model()
        queue = PendingInputQueue()

        seen = await self._run_two_turns(model, queue)

        assert len(seen) == 2
        assert "STOP_AND_CHECK" not in json.dumps(seen[0], default=str)
        assert "STOP_AND_CHECK" in json.dumps(seen[1], default=str)
        assert len(queue) == 0

    @pytest.mark.asyncio
    async def test_insert_is_appended_as_a_user_text_message(self):
        """Anthropic shape check: a user message with a plain ``text`` block.

        The native path speaks the Messages API, not the Responses API, so the
        item shape differs from the SDK filter's ``input_text`` block. Getting
        this wrong yields a 400 from Anthropic rather than a silent no-op.
        """
        from datus.cli.execution_state import PendingInputQueue

        model = _make_claude_model()
        queue = PendingInputQueue()

        seen = await self._run_two_turns(model, queue)

        inserted = [
            m
            for m in seen[1]
            if m.get("role") == "user" and "STOP_AND_CHECK" in json.dumps(m.get("content"), default=str)
        ]
        assert len(inserted) == 1
        # A plain ``text`` block, not the Responses API's ``input_text``.
        # ``cache_control`` may be attached by ``wrap_prompt_cache`` — being the
        # newest message, the insert legitimately becomes the cache breakpoint.
        (block,) = inserted[0]["content"]
        assert block["type"] == "text"
        assert block["text"] == "STOP_AND_CHECK"
        # It must trail the tool_result, never replace or precede it: Anthropic
        # requires the tool_use to be answered by its tool_result.
        assert json.dumps(seen[1][-1], default=str) == json.dumps(inserted[0], default=str)
        assert any("tool_result" in json.dumps(m.get("content"), default=str) for m in seen[1])

    @pytest.mark.asyncio
    async def test_interrupted_run_does_not_consume_the_queue(self):
        """An aborting native run must leave staged text for the next run."""
        from datus.cli.execution_state import ExecutionInterrupted, InterruptController, PendingInputQueue
        from datus.schemas.action_history import ActionHistoryManager

        model = _make_claude_model()
        queue = PendingInputQueue()
        queue.push("STOP_AND_CHECK")
        controller = InterruptController()
        controller.interrupt()

        with patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp:
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            with pytest.raises(ExecutionInterrupted):
                async for _ in model._generate_with_mcp_stream(
                    prompt="start",
                    mcp_servers={},
                    instruction="sys",
                    output_type={},
                    func_tools=[],
                    action_history_manager=ActionHistoryManager(),
                    interrupt_controller=controller,
                    pending_input_queue=queue,
                ):
                    pass

        assert queue.snapshot() == ["STOP_AND_CHECK"]

    @pytest.mark.asyncio
    async def test_idle_queue_adds_no_message(self):
        from datus.cli.execution_state import PendingInputQueue

        model = _make_claude_model()
        queue = PendingInputQueue()

        seen = await self._run_two_turns(model, queue, push_during_tool=False)

        # Turn 2 = initial user prompt + assistant tool_use + tool_result.
        assert len(seen[1]) == 3


# ---------------------------------------------------------------------------
# Mid-turn compaction on the native loop
# ---------------------------------------------------------------------------


class TestNativeMidTurnCompaction:
    """The native Anthropic loop consults the per-run context rewriter before
    every model call — the equivalent of the SDK's ``call_model_input_filter``
    boundary — and continues from the rewritten ``messages`` in place."""

    @staticmethod
    def _view():
        return [
            {"role": "user", "content": [{"type": "text", "text": "start"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "SUMMARY of the work so far"}]},
            {"role": "user", "content": [{"type": "text", "text": "[DATUS_COMPACT_RESUME] continue"}]},
        ]

    async def _run(self, model, rewriter, session, queue=None, inserted_text=None):
        from unittest.mock import AsyncMock

        from datus.schemas.action_history import ActionHistoryManager

        seen_messages = []
        responses = [
            _make_response([_make_tool_use_block(name="probe_tool", block_id="tu_1", input_data={})]),
            _make_response([_make_text_block("done")]),
        ]

        def _create(**request_kwargs):
            seen_messages.append(copy.deepcopy(request_kwargs.get("messages")))
            return responses[len(seen_messages) - 1]

        func_tool = MagicMock()
        func_tool.name = "probe_tool"
        func_tool.description = "Probe tool"
        func_tool.params_json_schema = {"type": "object"}

        async def _invoke(ctx, input_json):
            if queue is not None and inserted_text:
                queue.push(inserted_text)
            return "tool finished " + "x" * 200

        func_tool.on_invoke_tool = _invoke

        with (
            patch.object(type(model), "_anthropic_messages_create", lambda self, **kw: _create(**kw)),
            patch("datus.models.claude_model.multiple_mcp_servers") as mock_mcp,
        ):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            async for _ in model._generate_with_mcp_stream(
                prompt="start",
                mcp_servers={},
                instruction="sys",
                output_type={},
                func_tools=[func_tool],
                action_history_manager=ActionHistoryManager(),
                session=session,
                context_rewriter=rewriter,
                pending_input_queue=queue,
            ):
                pass
        return seen_messages

    @pytest.mark.asyncio
    async def test_second_request_sends_the_rewritten_messages(self):
        from unittest.mock import AsyncMock

        model = _make_claude_model()
        view = self._view()
        rewriter_calls = []

        async def _rewrite(messages):
            rewriter_calls.append(copy.deepcopy(messages))
            if len(rewriter_calls) == 2:
                rewriter.compactions += 1
            # A fresh list, like the real compactor: the loop appends to it.
            return list(view) if len(rewriter_calls) == 2 else None

        rewriter = MagicMock()
        rewriter.compactions = 0
        rewriter.rewrite_native_messages = _rewrite
        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock()

        seen = await self._run(model, rewriter, session)

        assert len(seen) == 2
        # Consulted before every model call, with the pre-rewrite transcript on
        # the second call: prompt, assistant tool_use, tool_result.
        assert len(rewriter_calls) == 2
        assert rewriter_calls[0] == [{"role": "user", "content": [{"type": "text", "text": "start"}]}]
        assert any("tool_result" in json.dumps(m, default=str) for m in rewriter_calls[1])
        # The second request is exactly the rewritten view (plus the cache marker).
        assert seen[1] == wrap_prompt_cache(view)
        assert "tool_result" not in json.dumps(seen[1], default=str)
        assert "tool_use" not in json.dumps(seen[1], default=str)

    @pytest.mark.asyncio
    async def test_only_the_post_rewrite_delta_is_persisted(self):
        """The compactor already persisted the view; the loop must not re-add
        it, and must not replay the compacted prefix either."""
        from unittest.mock import AsyncMock

        model = _make_claude_model()
        view = self._view()
        calls = {"n": 0}

        async def _rewrite(messages):
            calls["n"] += 1
            if calls["n"] == 2:
                rewriter.compactions += 1
            return list(view) if calls["n"] == 2 else None

        rewriter = MagicMock()
        rewriter.compactions = 0
        rewriter.rewrite_native_messages = _rewrite
        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock()

        await self._run(model, rewriter, session)

        batches = [call.args[0] for call in session.add_items.await_args_list]
        # Checkpoint after tool round 1 (before the rewrite): prompt + tool round.
        assert batches[0][0] == {"role": "user", "content": [{"type": "text", "text": "start"}]}
        assert any("tool_result" in json.dumps(m, default=str) for m in batches[0])
        # After the rewrite only the final assistant message is appended.
        assert len(batches[-1]) == 1
        assert batches[-1][0]["role"] == "assistant"
        assert "done" in json.dumps(batches[-1][0], default=str)
        assert not any("SUMMARY" in json.dumps(b, default=str) for b in batches)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("block_content", [False, True])
    async def test_tool_history_is_not_generically_projected(self, tmp_path, block_content):
        from agents import SQLiteSession

        from datus.agent.node.context_rewriter import MidTurnCompactor
        from datus.cli.execution_state import PendingInputQueue
        from datus.utils.tool_archive import ToolArchive
        from datus.utils.tool_result_store import ACTIVE_RESULT_STORE, ToolResultStore
        from tests.unit_tests.agent.node.test_context_rewriter import _FakeNode

        raw = "large historical result " * 5000
        history = [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "old", "name": "probe_tool", "input": {}}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "old",
                        "content": [{"type": "text", "text": raw}] if block_content else raw,
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Previous work saved"}]},
        ]
        session = SQLiteSession("native-projection", db_path=str(tmp_path / "session.db"))
        await session.add_items(history)
        node = _FakeNode(context_length=200000)
        store = ToolResultStore(ToolArchive("project", "native-projection", base_dir=tmp_path))
        node._get_tool_result_store = lambda: store
        rewriter = MidTurnCompactor(node)
        queue = PendingInputQueue()
        token = ACTIVE_RESULT_STORE.set(None)
        try:
            seen = await self._run(_make_claude_model(), rewriter, session, queue, "CHECK_REFUNDS")
            persisted = await session.get_items()
        finally:
            ACTIVE_RESULT_STORE.reset(token)
            session.close()

        assert rewriter.compactions == 0
        assert all(raw in json.dumps(view) for view in seen)
        assert not store.root.exists()
        assert persisted[: len(history)] == history
        user_texts = [
            part["text"]
            for item in persisted
            if item.get("role") == "user"
            for part in item["content"]
            if part.get("type") == "text"
        ]
        assert user_texts == ["start", "CHECK_REFUNDS"]
        assert "tool finished" in json.dumps(persisted) and "done" in json.dumps(persisted)

    @pytest.mark.asyncio
    async def test_no_rewriter_leaves_the_loop_unchanged(self):
        from unittest.mock import AsyncMock

        model = _make_claude_model()
        session = MagicMock()
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock()

        seen = await self._run(model, None, session)

        assert len(seen) == 2
        assert any("tool_result" in json.dumps(m, default=str) for m in seen[1])


class TestClaudeSummarizeItems:
    """``ClaudeModel.summarize_items`` on Anthropic-format transcripts."""

    @staticmethod
    def _transcript():
        return [
            {"role": "user", "content": [{"type": "text", "text": "analyse refunds"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "running"},
                    {"type": "tool_use", "id": "t1", "name": "execute_sql", "input": {"sql": "select 1"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1 row"}]},
        ]

    @pytest.mark.asyncio
    async def test_native_summary_sends_tool_stubs_and_returns_text(self):
        model = _make_claude_model()
        captured = {}

        def _create(**kw):
            captured.update(kw)
            return _make_response([_make_text_block("## Summary\nprogress")], input_tokens=50, output_tokens=7)

        with patch.object(type(model), "_anthropic_messages_create", lambda self, **kw: _create(**kw)):
            result = await model.summarize_items(
                self._transcript(), instruction="sys", prompt="SUMMARIZE", item_format="anthropic"
            )

        assert result["content"] == "## Summary\nprogress"
        assert result["usage"]["output_tokens"] == 7
        assert result["usage"]["input_tokens"] == 50
        messages = captured["messages"]
        # The prompt is folded into the trailing user (tool_result) message so
        # user/assistant alternation is preserved.
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"][0]["type"] == "tool_result"
        assert messages[-1]["content"][-1]["text"] == "SUMMARIZE"
        assert len(messages) == 3
        # tool_use/tool_result blocks in the history require tool definitions;
        # stubs are sent, and tool_choice forbids calling them.
        assert [t["name"] for t in captured["tools"]] == ["execute_sql"]
        assert captured["tool_choice"] == {"type": "none"}
        assert captured["max_tokens"] == 4000
        assert "system" in captured

    @pytest.mark.asyncio
    async def test_text_only_transcript_sends_no_tools_and_appends_the_prompt(self):
        model = _make_claude_model()
        captured = {}

        def _create(**kw):
            captured.update(kw)
            return _make_response([_make_text_block("S")])

        transcript = [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        ]
        with patch.object(type(model), "_anthropic_messages_create", lambda self, **kw: _create(**kw)):
            result = await model.summarize_items(
                transcript, instruction="sys", prompt="SUMMARIZE", item_format="anthropic"
            )

        assert result["content"] == "S"
        assert "tools" not in captured and "tool_choice" not in captured
        assert captured["messages"][-1]["role"] == "user"
        assert captured["messages"][-1]["content"][0]["text"] == "SUMMARIZE"
        assert len(captured["messages"]) == 3
        # The caller's list is not mutated.
        assert len(transcript) == 2

    @pytest.mark.asyncio
    async def test_non_text_response_yields_empty_summary(self):
        model = _make_claude_model()
        with patch.object(
            type(model),
            "_anthropic_messages_create",
            lambda self, **kw: _make_response([_make_tool_use_block(name="execute_sql", block_id="t9")]),
        ):
            result = await model.summarize_items(
                self._transcript(), instruction="", prompt="P", item_format="anthropic"
            )
        assert result["content"] == ""

    @pytest.mark.asyncio
    async def test_responses_transcript_uses_the_litellm_path(self):
        from unittest.mock import AsyncMock

        model = _make_claude_model()
        items = [{"role": "user", "content": "hi"}]
        with patch(
            "datus.models.openai_compatible.OpenAICompatibleModel.summarize_items",
            new=AsyncMock(return_value={"content": "via litellm", "usage": {}}),
        ) as base:
            result = await model.summarize_items(items, instruction="sys", prompt="P", item_format="responses")
        assert result["content"] == "via litellm"
        assert base.await_args.args[0] == items
        assert base.await_args.kwargs["item_format"] == "responses"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("oauth", [False, True])
    @pytest.mark.parametrize("transport", ["sync", "stream"])
    async def test_chunked_native_summary_fits_the_actual_transport(self, oauth, transport):
        from contextlib import asynccontextmanager

        from datus.models.summary_chunks import bounded_summary

        model = _make_claude_model()
        model.model_config.context_length = 8192
        model.model_config.max_tokens = 1024
        model._is_oauth_token = oauth
        model.use_native_api = True
        response = _make_response([_make_text_block("short summary")], input_tokens=50, output_tokens=7)
        sent = []

        def create(**kwargs):
            sent.append(kwargs)
            return response

        @asynccontextmanager
        async def stream(**kwargs):
            sent.append(kwargs)
            yield SimpleNamespace(get_final_message=AsyncMock(return_value=response), current_message_snapshot=response)

        if transport == "stream":
            model.async_anthropic_client = MagicMock()
        items = [{"role": "user", "content": [{"type": "text", "text": "project rule " * 600}]}]
        original = copy.deepcopy(items)
        # Replace only the external transports: real summary planning, chunking,
        # request construction and the mandatory transport guard all execute.
        with (
            patch.object(model, "_raw_anthropic_messages_create", side_effect=create),
            patch.object(model, "_raw_anthropic_messages_stream", side_effect=stream),
        ):
            text, used = await bounded_summary(
                model,
                items,
                instruction="Keep current goals",
                prompt="Summarize",
                item_format="anthropic",
                agent_name="test",
            )
        assert text == "short summary" and used == len(sent) * 7
        assert 2 < len(sent) <= 8
        assert all(request["max_tokens"] == 4000 for request in sent)
        assert items == original

    @pytest.mark.asyncio
    @pytest.mark.parametrize("oauth", [False, True])
    async def test_native_summary_preflight_counts_tool_stubs_and_system_framing(self, oauth):
        from datus.models.request_capacity import guard_request

        model = _make_claude_model()
        model._is_oauth_token = oauth
        items = self._transcript()
        expected = model.summary_capacity_checker("sys", "SUMMARIZE", "anthropic", 4000)(items)
        with patch.object(
            model, "_raw_anthropic_messages_create", return_value=_make_response([_make_text_block("summary")])
        ) as send:
            result = await model.summarize_items(items, instruction="sys", prompt="SUMMARIZE", item_format="anthropic")
        assert result["content"] == "summary"
        request = send.call_args.kwargs
        assert [tool["name"] for tool in request["tools"]] == ["execute_sql"]
        assert request["tool_choice"] == {"type": "none"}
        assert expected == guard_request(model.request_capacity(), request)

    @pytest.mark.asyncio
    async def test_oauth_only_model_cannot_summarize_responses_transcripts(self):
        from datus.utils.exceptions import DatusException

        model = _make_claude_model()
        model.use_native_api = True
        model._is_oauth_token = True
        with pytest.raises(DatusException):
            await model.summarize_items([{"role": "user", "content": "hi"}], instruction="", prompt="P")


@pytest.mark.asyncio
async def test_native_first_request_and_inserts_use_unified_compaction(tmp_path):
    """Native requests compact before the first call and include inserts before checking."""
    from datus.agent.node.context_rewriter import MidTurnCompactor, extract_user_text
    from datus.cli.execution_state import PendingInputQueue
    from tests.unit_tests.agent.node.test_compact_helpers import TestMeasuredContextContracts

    node = TestMeasuredContextContracts._node(tmp_path)
    await node._session.add_items(
        [
            {"role": "user", "content": [{"type": "text", "text": "old"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "OLD_HISTORY " * 40000}]},
        ]
    )
    queue = PendingInputQueue()
    queue.push("FIRST_INSERT")
    rewriter = MidTurnCompactor(node, refresh_instruction=lambda: "FRESH_SYSTEM")
    seen = await TestNativeMidTurnCompaction()._run(
        _make_claude_model(),
        rewriter,
        node._session,
        queue=queue,
        inserted_text="LATER_INSERT",
    )
    assert all("OLD_HISTORY" not in json.dumps(items) for items in seen)
    assert [extract_user_text(item) for item in seen[0][:3]] == ["old", "start", "FIRST_INSERT"]
    assert "LATER_INSERT" in json.dumps(seen[1])
    stored = await node._session.get_items()
    assert [extract_user_text(item) for item in stored[:3]] == ["old", "start", "FIRST_INSERT"]
    assert sum(extract_user_text(item) == "start" for item in stored) == 1
    assert "LATER_INSERT" in json.dumps(stored)
    assert rewriter.system_instruction == "FRESH_SYSTEM"
    node._session.close()
