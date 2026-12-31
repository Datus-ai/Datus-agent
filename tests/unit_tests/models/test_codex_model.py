# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for Codex model."""

import asyncio
import base64
import copy
import json
import threading
from dataclasses import asdict
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest
from pydantic import ValidationError

from datus.auth.codex_token_provider import clear_codex_token_provider_factory, register_codex_token_provider_factory
from datus.configuration.agent_config import AgentConfig, ModelConfig, load_model_config
from datus.utils.exceptions import DatusException, ErrorCode


def _jwt(account: str) -> str:
    data = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
    payload = base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
    return f"h.{payload}.s"


@pytest.fixture
def external_provider():
    from datus.models.base import LLMBaseModel

    provider = MagicMock(spec=["get_access_token", "refresh_access_token"])
    provider.lock = threading.Lock()
    register_codex_token_provider_factory(lambda config, extra: provider if extra.get("llm_connection_id") else None)
    try:
        yield provider
    finally:
        clear_codex_token_provider_factory()
        LLMBaseModel._MODEL_CACHE.clear()


def _mock_stream(output_text: str):
    """Create a mock stream that yields a response.completed event."""
    event = MagicMock()
    event.type = "response.completed"
    event.response.output_text = output_text
    return [event]


def _mock_streamed_result(final_output, turn_count=0):
    """Create a mock streaming result that appears already complete."""
    mock = MagicMock()
    mock.is_complete = True
    mock.final_output = final_output
    mock.turn_count = turn_count
    return mock


@pytest.fixture
def model_config():
    return ModelConfig(
        type="codex",
        api_key="",
        model="gpt-5.3-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        auth_type="oauth",
    )


@pytest.fixture
def mock_oauth():
    with patch("datus.models.codex_model.OAuthManager") as mock_cls:
        mock_instance = MagicMock()
        mock_instance.get_access_token.return_value = "test_oauth_token"
        mock_instance.refresh_tokens.return_value = {"access_token": "refreshed_token"}
        mock_cls.return_value = mock_instance
        yield mock_instance


class TestCodexModelInit:
    def test_init(self, model_config, mock_oauth):
        from datus.models.codex_model import CodexModel

        model = CodexModel(model_config=model_config)
        assert model.model_name == "gpt-5.3-codex"
        assert model._client is None  # lazy init

    def test_default_constants_present(self, model_config, mock_oauth):
        """Defaults are used when providers.yml / cache do not cover the slug."""
        from datus.models.codex_model import _CODEX_DEFAULT_CONTEXT_LENGTH, _CODEX_DEFAULT_MAX_TOKENS

        assert _CODEX_DEFAULT_CONTEXT_LENGTH == 192000
        assert _CODEX_DEFAULT_MAX_TOKENS == 16384


class TestCodexExternalProvider:
    @pytest.mark.parametrize(
        "error",
        [RuntimeError("factory unavailable"), DatusException(ErrorCode.OAUTH_AUTH_FAILED), asyncio.CancelledError()],
    )
    def test_factory_error_handling(self, model_config, error):
        from datus.models.codex_model import CodexModel

        register_codex_token_provider_factory(MagicMock(side_effect=error))
        try:
            with pytest.raises((DatusException, asyncio.CancelledError)) as exc:
                CodexModel(model_config, model_extra={"llm_connection_id": "remote"})
        finally:
            clear_codex_token_provider_factory()

        if isinstance(error, RuntimeError):
            assert exc.value.code == ErrorCode.MODEL_REQUEST_FAILED
            assert exc.value.__cause__ is error
        else:
            assert exc.value is error

    def test_connection_cache_and_serialization(self, external_provider, tmp_path, model_config):
        from datus.models.base import LLMBaseModel

        model_config.api_key = "initial"
        metadata = {"llm_connection_id": "a", "has_oauth_refresh_token": True, "oauth_expires_at": 123}
        cfg = AgentConfig(
            nodes={},
            home=str(tmp_path),
            target="team/primary",
            models={"team/primary": asdict(model_config), "default": asdict(model_config)},
            model_extras={"team/primary": metadata, "default": {**metadata, "llm_connection_id": "b"}},
            services={"datasources": {}},
            skip_init_dirs=True,
        )
        external_provider.get_access_token.return_value = "current"
        first = LLMBaseModel.create_model(cfg, "default")
        assert first._get_access_token() == "current"
        assert cfg.get_model_extra("team/primary") == {}
        assert cfg.get_model_extra("custom/team/primary") == metadata
        for alias in [None, "  default ", "team/primary", "custom/team/primary"]:
            assert LLMBaseModel.create_model(cfg, alias) is first
        assert LLMBaseModel.create_model(cfg, "custom/default") is not first
        assert asdict(copy.deepcopy(cfg))["model_extras"]["team/primary"] == metadata

        previous = first
        for key, value in [("has_oauth_refresh_token", False), ("oauth_expires_at", 456)]:
            cfg.model_extras[cfg.target][key] = value
            current = LLMBaseModel.create_model(cfg)
            assert current is not previous
            previous = current
        cfg.models[cfg.target].api_key = "changed"
        changed = LLMBaseModel.create_model(cfg)
        assert changed is not previous
        clear_codex_token_provider_factory()
        assert LLMBaseModel.create_model(cfg)._get_access_token() == "changed"
        cfg.set_active_provider_model("codex", model_config.model, persist=False)
        assert cfg.get_model_extra("default") == {}
        assert cfg.get_model_extra(None) == {}
        assert cfg.get_model_extra("custom/team/primary")["llm_connection_id"] == "a"

    @pytest.mark.asyncio
    async def test_concurrent_requests_keep_their_own_credentials(self, external_provider, model_config):
        from agents import ModelSettings
        from openai import AsyncOpenAI

        from datus.models.codex_model import CodexModel

        model = CodexModel(model_config, model_extra={"llm_connection_id": "remote"})
        external_provider.aget_access_token = AsyncMock(side_effect=[_jwt("a"), _jwt("b")])
        external_provider.arefresh_access_token = AsyncMock(return_value="opaque")
        settings = ModelSettings(extra_headers={"ChatGPT-Account-Id": "stale"})
        first_started, second_started = asyncio.Event(), asyncio.Event()
        sent = []

        async def respond(request):
            sent.append((request.headers["authorization"], request.headers.get("chatgpt-account-id")))
            if len(sent) == 1:
                first_started.set()
                await second_started.wait()
                return httpx.Response(401, json={"error": {"message": "expired"}})
            second_started.set()
            return httpx.Response(200, json={"id": "resp_ok", "object": "response", "output": []})

        async with AsyncOpenAI(
            api_key="unused", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
        ) as client:
            model._async_client = client
            sdk = model._get_responses_model()
            async with asyncio.timeout(5):
                first = asyncio.create_task(sdk._fetch_response("", "first", settings, [], None, []))
                await first_started.wait()
                await sdk._fetch_response("", "second", settings, [], None, [])
                await first
        assert sent == [(f"Bearer {_jwt('a')}", "a"), (f"Bearer {_jwt('b')}", "b"), ("Bearer opaque", None)]
        external_provider.arefresh_access_token.assert_awaited_once_with(failed_token=_jwt("a"))
        assert settings.extra_headers == {"ChatGPT-Account-Id": "stale"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("native_async", [False, True])
    async def test_preflight_failure_leaves_session_unchanged(
        self, model_config, external_provider, tmp_path, streaming, native_async
    ):
        from agents import Runner, SQLiteSession

        from datus.models.codex_model import CodexModel

        error = RuntimeError("provider unavailable")
        if native_async:
            external_provider.aget_access_token = AsyncMock(side_effect=error)
        else:
            external_provider.get_access_token.side_effect = error
        model = CodexModel(model_config, model_extra={"llm_connection_id": "remote"})
        session = SQLiteSession("preflight", tmp_path / "session.db")
        try:
            with patch.object(Runner, "run_streamed", wraps=Runner.run_streamed) as run:
                with pytest.raises(DatusException) as exc:
                    if streaming:
                        async for _ in model.generate_with_tools_stream("unsent", session=session):
                            pytest.fail("No action should be emitted")
                    else:
                        await model.generate_with_tools("unsent", session=session)
                assert exc.value.code == ErrorCode.MODEL_REQUEST_FAILED
                assert await session.get_items() == []
                run.assert_not_called()
        finally:
            session.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [DatusException(ErrorCode.OAUTH_AUTH_FAILED), asyncio.CancelledError()])
    async def test_provider_preserves_known_errors(self, model_config, external_provider, error):
        from datus.models.codex_model import CodexModel

        external_provider.aget_access_token = AsyncMock(side_effect=error)
        model = CodexModel(model_config, model_extra={"llm_connection_id": "remote"})
        with pytest.raises(type(error)) as exc:
            await model._aget_access_token()
        assert exc.value is error

    @pytest.mark.parametrize("method", ["generate", "generate_with_json_output"])
    @pytest.mark.parametrize("failure", ["get", "empty", "refresh"])
    @patch("datus.models.codex_model.OAuthManager")
    def test_provider_failure_never_falls_back(self, oauth, external_provider, model_config, failure, method):
        from openai import AuthenticationError

        from datus.models.codex_model import CodexModel

        model_config.api_key = "stale"
        model = CodexModel(model_config, model_extra={"llm_connection_id": "a"})
        model._client = MagicMock()
        model._client.responses.create.side_effect = AuthenticationError(
            "Unauthorized", response=MagicMock(status_code=401, headers={}), body=None
        )
        if failure == "get":
            external_provider.get_access_token.side_effect = RuntimeError("unavailable")
        else:
            external_provider.get_access_token.return_value = "" if failure == "empty" else "issued"
            external_provider.refresh_access_token.side_effect = RuntimeError("unavailable")
        with pytest.raises(DatusException) as exc:
            getattr(model, method)("hello")
        expected = ErrorCode.MODEL_AUTHENTICATION_ERROR if failure == "empty" else ErrorCode.MODEL_REQUEST_FAILED
        assert exc.value.code == expected
        oauth.assert_not_called()
        if failure == "refresh":
            external_provider.refresh_access_token.assert_called_once_with(failed_token="issued")
            model._client.responses.create.assert_called_once()
        else:
            model._client.responses.create.assert_not_called()

    @pytest.mark.parametrize("method", ["generate", "generate_with_json_output"])
    @pytest.mark.parametrize("second_401", [False, True])
    def test_direct_request_snapshot(self, model_config, external_provider, method, second_401):
        from openai import OpenAI

        from datus.models.codex_model import CodexModel

        model_config.api_key = "stale"
        model = CodexModel(model_config, model_extra={"llm_connection_id": "remote"})
        external_provider.get_access_token.return_value = _jwt("current")
        external_provider.refresh_access_token.return_value = _jwt("fresh")
        sent = []

        def respond(request):
            sent.append((request.headers["authorization"], request.headers["chatgpt-account-id"]))
            model._client.api_key = "another-request"
            if len(sent) == 1 or second_401:
                return httpx.Response(401, json={"error": {"message": "expired"}})
            delta = {"type": "response.output_text.delta", "delta": '{"ok":true}'}
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(delta)}\n\n"
            )

        with OpenAI(api_key="unused", http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
            model._client = client
            if second_401:
                with pytest.raises(DatusException) as exc:
                    getattr(model, method)("test")
                assert exc.value.code == ErrorCode.MODEL_AUTHENTICATION_ERROR
            else:
                expected = '{"ok":true}' if method == "generate" else {"ok": True}
                assert getattr(model, method)("test") == expected
        assert sent == [(f"Bearer {_jwt(account)}", account) for account in ("current", "fresh")]
        external_provider.get_access_token.assert_called_once()
        external_provider.refresh_access_token.assert_called_once_with(failed_token=_jwt("current"))


class TestCodexReasoningEffort:
    @pytest.mark.parametrize(
        "options, expected",
        [
            ({"reasoning_effort": "high"}, "high"),
            ({"reasoning_effort": "off", "enable_thinking": True}, None),
            ({"enable_thinking": True}, "medium"),
            ({"enable_thinking": False}, None),
        ],
        ids=["explicit", "off", "thinking", "default"],
    )
    def test_model_settings(self, mock_oauth, options, expected):
        from datus.models.codex_model import CodexModel

        config = load_model_config({"type": "codex", "model": "gpt-5.3-codex", **options})
        model = CodexModel(model_config=config)
        reasoning = model._codex_model_settings(None, None).reasoning
        assert (reasoning.effort if reasoning else None) == expected

    @pytest.mark.parametrize("path", ["agentic", "direct"])
    def test_invalid_effort(self, mock_oauth, model_config, path):
        from datus.models.codex_model import CodexModel

        model_config.reasoning_effort = "hihg"
        model = CodexModel(model_config=model_config)
        model._client = MagicMock()
        model._client.responses.create.return_value = _mock_stream("ok")
        with pytest.raises(ValidationError, match="hihg"):
            if path == "agentic":
                model._codex_model_settings(None, None)
            else:
                model._generate_direct_response({"input": "hello"})


class TestCodexModelGenerate:
    @pytest.mark.parametrize("method", ["generate", "generate_with_json_output"])
    @patch("datus.models.codex_model.OAuthManager")
    def test_static_401_does_not_use_local_oauth(self, oauth, model_config, method):
        from openai import AuthenticationError

        from datus.models.codex_model import CodexModel

        model_config.api_key = "static"
        model = CodexModel(model_config)
        model._client = MagicMock()
        model._client.responses.create.side_effect = AuthenticationError(
            "Unauthorized", response=MagicMock(status_code=401, headers={}), body=None
        )
        with pytest.raises(DatusException) as exc:
            getattr(model, method)("hello")
        assert exc.value.code == ErrorCode.MODEL_AUTHENTICATION_ERROR
        oauth.assert_not_called()
        model._client.responses.create.assert_called_once()

    @pytest.mark.parametrize(
        "key, extra",
        [
            ("", {"llm_connection_id": "remote"}),
            ("  ", {"llm_connection_id": "remote"}),
            ("${TOKEN}", {"llm_connection_id": "remote"}),
            ("<MISSING:TOKEN>", {"llm_connection_id": "remote"}),
            ("", {"has_oauth_refresh_token": True}),
            ("", {"oauth_expires_at": 100}),
        ],
    )
    @patch("datus.models.codex_model.OAuthManager")
    def test_external_connection_without_credentials(self, oauth, model_config, key, extra):
        from datus.models.codex_model import CodexModel

        model_config.api_key = key
        with pytest.raises(DatusException) as exc:
            CodexModel(model_config, model_extra=extra)._get_access_token()
        assert exc.value.code == ErrorCode.MODEL_AUTHENTICATION_ERROR
        oauth.assert_not_called()

    @pytest.mark.parametrize(
        "effort, extra",
        [(None, {}), ("off", {}), ("high", {"reasoning": {"effort": "high"}})],
        ids=["unset", "off", "high"],
    )
    @patch("datus.models.codex_model.OAuthManager")
    def test_generate_string_prompt(self, mock_oauth_cls, model_config, effort, extra):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model_config.reasoning_effort = effort
        model = CodexModel(model_config=model_config)

        mock_client = MagicMock()
        mock_client.responses.create.return_value = _mock_stream("Hello from Codex!")
        model._client = mock_client

        result = model.generate("Say hello")
        assert result == "Hello from Codex!"
        mock_client.responses.create.assert_called_once_with(
            model="gpt-5.3-codex",
            input=[{"role": "user", "content": "Say hello"}],
            store=False,
            stream=True,
            extra_headers={"Authorization": "Bearer tok"},
            **extra,
        )

    @patch("datus.models.codex_model.OAuthManager")
    def test_generate_list_prompt(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)

        mock_client = MagicMock()
        mock_client.responses.create.return_value = _mock_stream("Result")
        model._client = mock_client

        messages = [{"role": "user", "content": "Hi"}]
        result = model.generate(messages)
        assert result == "Result"

    @patch("datus.models.codex_model.OAuthManager")
    def test_generate_401_retry(self, mock_oauth_cls, model_config):
        from openai import AuthenticationError

        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth.refresh_tokens.return_value = {"access_token": "new"}
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)

        mock_client = MagicMock()

        # First call raises AuthenticationError, second succeeds
        auth_error = AuthenticationError(
            message="Unauthorized",
            response=MagicMock(status_code=401, headers={}),
            body=None,
        )
        mock_client.responses.create.side_effect = [
            auth_error,
            _mock_stream("Retried result"),
        ]
        model._client = mock_client

        result = model.generate("test")
        assert result == "Retried result"
        mock_oauth.refresh_tokens.assert_called_once_with(failed_token="tok")
        assert mock_client.responses.create.call_args.kwargs["extra_headers"]["Authorization"] == "Bearer new"


class TestCodexModelJsonOutput:
    @patch("datus.models.codex_model.OAuthManager")
    def test_generate_with_json_output(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)

        mock_client = MagicMock()
        mock_client.responses.create.return_value = _mock_stream(json.dumps({"sql": "SELECT 1"}))
        model._client = mock_client

        result = model.generate_with_json_output("Generate SQL")
        assert result == {"sql": "SELECT 1"}

    @pytest.mark.parametrize("effort", [None, "off", "low"], ids=["unset", "off", "low"])
    @patch("datus.models.codex_model.OAuthManager")
    def test_generate_with_schema(self, mock_oauth_cls, model_config, effort):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model_config.reasoning_effort = effort
        model = CodexModel(model_config=model_config)

        mock_client = MagicMock()
        mock_client.responses.create.return_value = _mock_stream(json.dumps({"answer": 42}))
        model._client = mock_client

        schema = {"type": "object", "properties": {"answer": {"type": "integer"}}}
        result = model.generate_with_json_output("test", output_schema=schema)
        assert result["answer"] == 42

        # Verify schema was passed
        call_kwargs = mock_client.responses.create.call_args[1]
        assert call_kwargs["text"]["format"]["type"] == "json_schema"
        if effort == "low":
            assert call_kwargs["reasoning"] == {"effort": "low"}
        else:
            assert "reasoning" not in call_kwargs

    @pytest.mark.parametrize(
        "schema_extra, explicit_name, expected_name",
        [
            # Pydantic's model_json_schema() always sets ``title``.
            ({"title": "AutoReviewVerdict"}, None, "AutoReviewVerdict"),
            # An explicit caller name wins over the schema title.
            ({"title": "AutoReviewVerdict"}, "review_verdict", "review_verdict"),
            # Illegal characters collapse; the API accepts only [a-zA-Z0-9_-].
            ({"title": "My Model (v2).final"}, None, "My_Model__v2__final"),
            # No title and no explicit name still yields a legal name.
            ({}, None, "structured_response"),
            # A title made entirely of illegal characters degrades to the fallback.
            ({"title": "!!!"}, None, "structured_response"),
        ],
    )
    @patch("datus.models.codex_model.OAuthManager")
    def test_json_schema_format_always_carries_a_legal_name(
        self, mock_oauth_cls, model_config, schema_extra, explicit_name, expected_name
    ):
        """The Responses API rejects a ``json_schema`` format without ``name``.

        Omitting it fails the whole request with HTTP 400 "Missing required
        parameter: 'text.format.name'", which silently disables every
        structured-output caller (e.g. the bash/SQL permission auto reviewer).
        """
        import re

        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        mock_client = MagicMock()
        mock_client.responses.create.return_value = _mock_stream(json.dumps({"answer": 42}))
        model._client = mock_client

        schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, **schema_extra}
        kwargs = {"output_schema": schema}
        if explicit_name is not None:
            kwargs["output_schema_name"] = explicit_name

        model.generate_with_json_output("test", **kwargs)

        fmt = mock_client.responses.create.call_args[1]["text"]["format"]
        assert fmt["name"] == expected_name
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", fmt["name"])
        assert len(fmt["name"]) <= 64
        assert fmt["schema"] == schema

    @patch("datus.models.codex_model.OAuthManager")
    def test_json_object_format_carries_no_schema_name(self, mock_oauth_cls, model_config):
        """Without a schema the request stays in plain JSON-object mode."""
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        mock_client = MagicMock()
        mock_client.responses.create.return_value = _mock_stream(json.dumps({"answer": 42}))
        model._client = mock_client

        model.generate_with_json_output("test")

        assert mock_client.responses.create.call_args[1]["text"] == {"format": {"type": "json_object"}}

    @patch("datus.models.codex_model.OAuthManager")
    def test_long_schema_title_is_truncated_to_the_api_limit(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        mock_client = MagicMock()
        mock_client.responses.create.return_value = _mock_stream(json.dumps({"answer": 42}))
        model._client = mock_client

        model.generate_with_json_output("test", output_schema={"type": "object", "title": "N" * 200})

        assert mock_client.responses.create.call_args[1]["text"]["format"]["name"] == "N" * 64


class TestCodexModelUtils:
    @patch("datus.models.codex_model.OAuthManager")
    def test_token_count(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        model = CodexModel(model_config=model_config)
        assert model.token_count("Hello World!") == 5

    @patch("datus.models.codex_model.OAuthManager")
    def test_context_length_known_model(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        model = CodexModel(model_config=model_config)
        assert model.context_length() == 192000

    @patch("datus.models.codex_model.OAuthManager")
    def test_context_length_unknown_model(self, mock_oauth_cls):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(type="codex", api_key="", model="unknown-codex-model", auth_type="oauth")
        model = CodexModel(model_config=config)
        assert model.context_length() == 192000  # default

    @patch("datus.models.codex_model.OAuthManager")
    def test_context_length_prefix_match_codex_mini_latest(self, mock_oauth_cls):
        """``codex-mini-latest`` should inherit ``codex-mini``'s 192K window from providers.yml."""
        import datus.models.openai_compatible as oc
        from datus.models.codex_model import CodexModel

        original_cache = oc._MODEL_SPECS_CACHE
        oc._MODEL_SPECS_CACHE = None  # force reload from providers.yml
        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(type="codex", api_key="", model="codex-mini-latest", auth_type="oauth")
        model = CodexModel(model_config=config)
        try:
            assert model.context_length() == 192000
            assert model.max_tokens() == 16384
        finally:
            oc._MODEL_SPECS_CACHE = original_cache

    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.cli.provider_model_catalog.load_cached_model_details", return_value=None)
    def test_codex_model_uses_openai_spec_via_prefix(self, _mock_cache, mock_oauth_cls):
        """A Codex slug like ``gpt-5.4-codex`` uses the OpenAI ``gpt-5`` spec via prefix matching."""
        import datus.models.openai_compatible as oc
        from datus.models.codex_model import CodexModel

        original_cache = oc._MODEL_SPECS_CACHE
        oc._MODEL_SPECS_CACHE = None
        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(type="codex", api_key="", model="gpt-5.4-codex", auth_type="oauth")
        model = CodexModel(model_config=config)
        try:
            assert model.context_length() == 1050000
        finally:
            oc._MODEL_SPECS_CACHE = original_cache

    @patch("datus.models.codex_model.OAuthManager")
    def test_o3_codex_uses_its_larger_max_tokens(self, mock_oauth_cls):
        """Direct match for ``o3-codex`` in providers.yml should yield its 100K max_tokens."""
        import datus.models.openai_compatible as oc
        from datus.models.codex_model import CodexModel

        original_cache = oc._MODEL_SPECS_CACHE
        oc._MODEL_SPECS_CACHE = None
        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(type="codex", api_key="", model="o3-codex", auth_type="oauth")
        model = CodexModel(model_config=config)
        try:
            assert model.context_length() == 200000
            assert model.max_tokens() == 100000
        finally:
            oc._MODEL_SPECS_CACHE = original_cache

    @patch("datus.models.codex_model.OAuthManager")
    def test_convert_prompt_to_input(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        assert CodexModel._convert_prompt_to_input("hello") == [{"role": "user", "content": "hello"}]
        assert CodexModel._convert_prompt_to_input([{"role": "user"}]) == [{"role": "user"}]
        assert CodexModel._convert_prompt_to_input(123) == [{"role": "user", "content": "123"}]


class TestCodexModelClientInit:
    @patch("datus.models.codex_model.OAuthManager")
    def test_get_client_lazy_init(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        assert model._client is None

        with patch("openai.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            client = model._get_client()
            assert client is mock_openai.return_value
            assert model._client is client
            # Second call returns cached client
            client2 = model._get_client()
            assert client2 is client

    @patch("datus.models.codex_model.OAuthManager")
    def test_get_async_client_lazy_init(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        assert model._async_client is None

        with patch("openai.AsyncOpenAI") as mock_async:
            mock_async.return_value = MagicMock()
            client = model._get_async_client()
            assert client is mock_async.return_value
            assert model._async_client is client
            # Second call returns cached
            client2 = model._get_async_client()
            assert client2 is client

    @patch("datus.models.codex_model.OAuthManager")
    def test_get_responses_model(self, mock_oauth_cls, model_config):
        from agents.models.openai_responses import OpenAIResponsesModel

        from datus.models.codex_model import CodexModel, _CodexResponsesModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)

        with patch("openai.AsyncOpenAI") as mock_async:
            mock_async.return_value = MagicMock()
            resp_model = model._get_responses_model()
            assert isinstance(resp_model, _CodexResponsesModel)
            assert isinstance(resp_model, OpenAIResponsesModel)
            assert resp_model.model == model_config.model


class TestCodexModelGenerateNonAuthError:
    @patch("datus.models.codex_model.OAuthManager")
    def test_generate_reraises_non_auth_error(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        mock_client = MagicMock()
        mock_client.responses.create.side_effect = ValueError("some other error")
        model._client = mock_client

        with pytest.raises(DatusException, match="Codex generate failed"):
            model.generate("test")


class TestCodexModelGenerateWithTools:
    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    @patch("datus.models.codex_model.extract_sql_contexts")
    async def test_generate_with_tools_basic(
        self, mock_extract, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        # Mock the responses model
        with patch("agents.models.openai_responses.OpenAIResponsesModel") as mock_resp:
            mock_resp.return_value = MagicMock()

            # Mock MCP context manager
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            # Mock Runner.run_streamed result (Codex requires streaming)
            mock_runner.run_streamed.return_value = _mock_streamed_result("SQL result", 2)
            mock_extract.return_value = [{"sql": "SELECT 1"}]

            result = await model.generate_with_tools(prompt="Generate SQL", instruction="You are a SQL expert")

            assert result["content"] == "SQL result"
            assert result["model"] == "gpt-5.3-codex"
            assert result["sql_contexts"] == [{"sql": "SELECT 1"}]

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    async def test_generate_with_tools_max_turns_exceeded(
        self, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        from agents.exceptions import MaxTurnsExceeded

        from datus.models.codex_model import CodexModel
        from datus.utils.exceptions import DatusException

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with patch("agents.models.openai_responses.OpenAIResponsesModel"):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_runner.run_streamed.side_effect = MaxTurnsExceeded("exceeded")

            with pytest.raises(DatusException, match="Maximum turns"):
                await model.generate_with_tools(prompt="test", max_turns=5)

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    async def test_generate_with_tools_with_mcp_and_tools(
        self, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with (
            patch("agents.models.openai_responses.OpenAIResponsesModel"),
            patch("datus.models.codex_model.extract_sql_contexts", return_value=[]),
        ):
            mock_server = MagicMock()
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={"db": mock_server})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            mock_runner.run_streamed.return_value = _mock_streamed_result("done", 1)

            mock_tool = MagicMock()
            result = await model.generate_with_tools(
                prompt="test", tools=[mock_tool], mcp_servers={"db": MagicMock()}, hooks=MagicMock()
            )
            assert result["content"] == "done"


class TestCodexModelGenerateWithToolsStream:
    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    @patch("datus.models.codex_model.extract_sql_contexts")
    async def test_stream_basic_final_output(
        self, mock_extract, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with patch("agents.models.openai_responses.OpenAIResponsesModel"):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            # Mock streamed result - already complete, no events
            mock_result = MagicMock()
            mock_result.is_complete = True
            mock_result.final_output = "Final answer"
            mock_runner.run_streamed.return_value = mock_result
            mock_extract.return_value = []

            actions = []
            async for action in model.generate_with_tools_stream(prompt="test"):
                actions.append(action)

            assert len(actions) == 1  # final action only
            assert actions[0].action_type == "final_response"
            assert "Final answer" in actions[0].output["raw_output"]

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    @patch("datus.models.codex_model.extract_sql_contexts")
    async def test_stream_with_tool_call_events(
        self, mock_extract, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with patch("agents.models.openai_responses.OpenAIResponsesModel"):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            # Build mock events
            tool_call_event = MagicMock()
            tool_call_event.type = "run_item_stream_event"
            tool_call_event.item.type = "tool_call_item"
            tool_call_event.item.raw_item.name = "execute_sql"
            tool_call_event.item.raw_item.call_id = "call_123"
            tool_call_event.item.raw_item.arguments = '{"sql": "SELECT 1"}'

            tool_output_event = MagicMock()
            tool_output_event.type = "run_item_stream_event"
            tool_output_event.item.type = "tool_call_output_item"
            tool_output_event.item.output = "1 row returned"
            tool_output_event.item.raw_item = {"call_id": "call_123"}

            mock_result = MagicMock()
            mock_result.final_output = "Done"

            # Use PropertyMock to control is_complete across iterations
            is_complete_values = iter([False, True])
            type(mock_result).is_complete = property(lambda self: next(is_complete_values))

            async def stream_events():
                yield tool_call_event
                yield tool_output_event

            mock_result.stream_events = stream_events

            mock_runner.run_streamed.return_value = mock_result
            mock_extract.return_value = []

            actions = []
            async for action in model.generate_with_tools_stream(prompt="test"):
                actions.append(action)

            # Should have: tool_call, tool_output, final
            assert len(actions) == 3
            assert actions[0].action_type == "execute_sql"
            assert str(actions[0].status) == "processing"
            assert actions[1].action_type == "execute_sql"
            assert str(actions[1].status) == "success"
            assert actions[2].action_type == "final_response"

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    @patch("datus.models.codex_model.extract_sql_contexts")
    async def test_stream_hosted_web_search_completes_in_stream(
        self, mock_extract, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        """Hosted web_search emits no tool_call_output_item; its SUCCESS completion
        must be yielded immediately in-stream (from action.sources) so the CLI
        spinner clears rather than staying pinned until the turn ends."""
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with patch("agents.models.openai_responses.OpenAIResponsesModel"):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            # Hosted web_search_call item (dict form): no name/output, results
            # live in action.sources.
            hosted_event = MagicMock()
            hosted_event.type = "run_item_stream_event"
            hosted_event.item.type = "tool_call_item"
            hosted_event.item.raw_item = {
                "type": "web_search_call",
                "id": "ws_1",
                "action": {"type": "search", "query": "duckdb latest", "sources": [{"url": "https://duckdb.org"}]},
            }

            mock_result = MagicMock()
            mock_result.final_output = "Done"
            is_complete_values = iter([False, True])
            type(mock_result).is_complete = property(lambda self: next(is_complete_values))

            async def stream_events():
                yield hosted_event

            mock_result.stream_events = stream_events
            mock_runner.run_streamed.return_value = mock_result
            mock_extract.return_value = []

            actions = []
            async for action in model.generate_with_tools_stream(prompt="test"):
                actions.append(action)

            # PROCESSING (search dispatched) -> SUCCESS (in-stream, not deferred) -> final
            assert actions[0].action_type == "web_search"
            assert str(actions[0].status) == "processing"
            assert actions[1].action_id == "complete_ws_1"
            assert actions[1].action_type == "web_search"
            assert str(actions[1].status) == "success"
            canonical = actions[1].output["raw_output"]["result"]
            assert canonical["query"] == "duckdb latest"
            assert canonical["results"] == [{"title": "", "url": "https://duckdb.org", "snippet": "", "age": None}]
            assert actions[2].action_type == "final_response"

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    @patch("datus.models.codex_model.extract_sql_contexts")
    async def test_stream_with_raw_response_text(
        self, mock_extract, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with patch("agents.models.openai_responses.OpenAIResponsesModel"):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            # Build a raw_response_event with message text
            text_part = MagicMock()
            text_part.text = "Here is the answer"
            raw_item = MagicMock()
            raw_item.type = "message"
            raw_item.content = [text_part]
            raw_data = MagicMock()
            raw_data.type = "response.output_item.done"
            raw_data.item = raw_item
            raw_event = MagicMock()
            raw_event.type = "raw_response_event"
            raw_event.data = raw_data

            mock_result = MagicMock()
            mock_result.final_output = "Here is the answer"

            is_complete_values = iter([False, True])
            type(mock_result).is_complete = property(lambda self: next(is_complete_values))

            async def stream_events():
                yield raw_event

            mock_result.stream_events = stream_events
            mock_runner.run_streamed.return_value = mock_result
            mock_extract.return_value = []

            actions = []
            async for action in model.generate_with_tools_stream(prompt="test"):
                actions.append(action)

            # Should have: assistant text + final
            assert len(actions) == 2
            assert str(actions[0].role) == "assistant"
            assert "Here is the answer" in actions[0].output["raw_output"]

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    @pytest.mark.parametrize("with_delegate", [False, True])
    async def test_stream_with_tools_and_hooks(
        self, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config, with_delegate
    ):
        from types import SimpleNamespace

        import structlog
        from structlog.testing import capture_logs

        from datus.models.codex_model import CodexModel
        from datus.observability.tool_calls import ToolObservationHooks

        delegate = SimpleNamespace(on_tool_start=AsyncMock(), on_tool_end=AsyncMock())
        supplied_hooks = delegate if with_delegate else None

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with (
            patch("agents.models.openai_responses.OpenAIResponsesModel"),
            patch("datus.models.codex_model.extract_sql_contexts", return_value=[]),
        ):
            mock_server = MagicMock()
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={"db": mock_server})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)

            mock_result = MagicMock()
            mock_result.is_complete = True
            mock_result.final_output = "done"
            mock_runner.run_streamed.return_value = mock_result

            actions = []
            async for action in model.generate_with_tools_stream(
                prompt="test",
                tools=[MagicMock()],
                mcp_servers={"db": MagicMock()},
                hooks=supplied_hooks,
            ):
                actions.append(action)

            assert len(actions) == 1
            # Verify agent was created with mcp_servers and tools
            agent_kwargs = mock_agent_cls.call_args[1]
            assert "mcp_servers" in agent_kwargs
            assert "tools" in agent_kwargs
            hooks = agent_kwargs["hooks"]
            assert isinstance(hooks, ToolObservationHooks)
            assert hooks.delegate is supplied_hooks
            context = SimpleNamespace(tool_call_id="codex-call")
            tool = SimpleNamespace(name="lookup")
            # Earlier tests may cache this module logger before reconfiguring
            # structlog. A fresh proxy observes capture_logs' active processors.
            with (
                capture_logs() as records,
                patch("datus.observability.tool_calls.logger", structlog.get_logger("datus.observability.tool_calls")),
            ):
                await hooks.on_tool_start(context, None, tool)
                await hooks.on_tool_end(context, None, tool, '{"success": true}')
            assert [record["event"] for record in records] == ["tool.started", "tool.finished"]
            finished = records[1]
            assert finished["tool_call_id"] == "codex-call"
            assert finished["status"] == "success"
            assert delegate.on_tool_start.await_args_list == ([call(context, None, tool)] if with_delegate else [])
            assert delegate.on_tool_end.await_args_list == (
                [call(context, None, tool, '{"success": true}')] if with_delegate else []
            )


class TestCodexModelBaseUrl:
    @patch("datus.models.codex_model.OAuthManager")
    def test_base_url_from_config(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        model = CodexModel(model_config=model_config)
        assert model._base_url == "https://chatgpt.com/backend-api/codex"

    @patch("datus.models.codex_model.OAuthManager")
    def test_base_url_defaults_when_not_set(self, mock_oauth_cls):
        from datus.models.codex_model import CODEX_API_BASE_URL, CodexModel

        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(type="codex", api_key="", model="gpt-5.3-codex", auth_type="oauth")
        model = CodexModel(model_config=config)
        assert model._base_url == CODEX_API_BASE_URL

    @patch("datus.models.codex_model.OAuthManager")
    def test_custom_base_url(self, mock_oauth_cls):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(
            type="codex",
            api_key="",
            model="gpt-5.3-codex",
            base_url="https://my-proxy.example.com/codex",
            auth_type="oauth",
        )
        model = CodexModel(model_config=config)
        assert model._base_url == "https://my-proxy.example.com/codex"


class TestCodexSupportsBuiltinWebSearch:
    """Hosted ``web_search`` is gated on the official ChatGPT Codex host.

    A custom ``base_url`` points at a third-party relay that may not support the
    hosted tool, so it must fall back to the local Tavily backend.
    """

    @patch("datus.models.codex_model.OAuthManager")
    def test_official_codex_enables_web_search(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        model = CodexModel(model_config=model_config)
        assert model.supports_builtin_web_search() is True

    @patch("datus.models.codex_model.OAuthManager")
    def test_default_base_url_enables_web_search(self, mock_oauth_cls):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(type="codex", api_key="", model="gpt-5.3-codex", auth_type="oauth")
        model = CodexModel(model_config=config)
        assert model.supports_builtin_web_search() is True

    @patch("datus.models.codex_model.OAuthManager")
    def test_custom_proxy_disables_web_search(self, mock_oauth_cls):
        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value = MagicMock()
        config = ModelConfig(
            type="codex",
            api_key="",
            model="gpt-5.3-codex",
            base_url="https://my-proxy.example.com/codex",
            auth_type="oauth",
        )
        model = CodexModel(model_config=config)
        assert model.supports_builtin_web_search() is False


class TestCodexBuiltinWebSearchInjection:
    """The hosted ``WebSearchTool`` must only be injected when
    ``supports_builtin_web_search()`` is True — i.e. on the official ChatGPT
    Codex host. Custom relay hosts fall back to the local Tavily backend.
    """

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    async def test_official_host_injects_web_search_tool(
        self, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls, model_config
    ):
        from agents import WebSearchTool

        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value.get_access_token.return_value = "test"
        model = CodexModel(model_config=model_config)
        model._async_client = MagicMock()

        with (
            patch("agents.models.openai_responses.OpenAIResponsesModel"),
            patch("datus.models.codex_model.extract_sql_contexts", return_value=[]),
        ):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_runner.run_streamed.return_value = _mock_streamed_result("done", 1)

            await model.generate_with_tools(prompt="test", builtin_web_tools={"web_search": True})

        injected = mock_agent_cls.call_args.kwargs.get("tools") or []
        assert any(isinstance(t, WebSearchTool) for t in injected)

    @pytest.mark.asyncio
    @patch("datus.models.codex_model.OAuthManager")
    @patch("datus.models.codex_model.multiple_mcp_servers")
    @patch("datus.models.codex_model.Runner")
    @patch("datus.models.codex_model.Agent")
    async def test_custom_proxy_does_not_inject_web_search_tool(
        self, mock_agent_cls, mock_runner, mock_mcp, mock_oauth_cls
    ):
        from agents import WebSearchTool

        from datus.models.codex_model import CodexModel

        mock_oauth_cls.return_value.get_access_token.return_value = "test"
        config = ModelConfig(
            type="codex",
            api_key="",
            model="gpt-5.3-codex",
            base_url="https://my-proxy.example.com/codex",
            auth_type="oauth",
        )
        model = CodexModel(model_config=config)
        model._async_client = MagicMock()

        with (
            patch("agents.models.openai_responses.OpenAIResponsesModel"),
            patch("datus.models.codex_model.extract_sql_contexts", return_value=[]),
        ):
            mock_mcp.return_value.__aenter__ = AsyncMock(return_value={})
            mock_mcp.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_runner.run_streamed.return_value = _mock_streamed_result("done", 1)

            await model.generate_with_tools(prompt="test", builtin_web_tools={"web_search": True})

        injected = mock_agent_cls.call_args.kwargs.get("tools") or []
        assert not any(isinstance(t, WebSearchTool) for t in injected)


class TestCodexModelJsonOutput401Retry:
    @patch("datus.models.codex_model.OAuthManager")
    def test_json_output_401_retry(self, mock_oauth_cls, model_config):
        from openai import AuthenticationError

        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth.refresh_tokens.return_value = {"access_token": "new"}
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)

        mock_client = MagicMock()

        auth_error = AuthenticationError(
            message="Unauthorized",
            response=MagicMock(status_code=401, headers={}),
            body=None,
        )
        mock_client.responses.create.side_effect = [auth_error, _mock_stream(json.dumps({"sql": "SELECT 1"}))]
        model._client = mock_client

        result = model.generate_with_json_output("test")
        assert result == {"sql": "SELECT 1"}
        mock_oauth.refresh_tokens.assert_called_once_with(failed_token="tok")
        assert mock_client.responses.create.call_args.kwargs["extra_headers"]["Authorization"] == "Bearer new"

    @patch("datus.models.codex_model.OAuthManager")
    def test_json_output_reraises_non_auth_error(self, mock_oauth_cls, model_config):
        from datus.models.codex_model import CodexModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        model = CodexModel(model_config=model_config)
        mock_client = MagicMock()
        mock_client.responses.create.side_effect = ValueError("some error")
        model._client = mock_client

        with pytest.raises(DatusException, match="Codex generate_with_json_output failed"):
            model.generate_with_json_output("test")


class TestCodexModelToolsAuth401Retry:
    @pytest.mark.asyncio
    @patch("datus.models.codex_model.Runner.run_streamed")
    async def test_runner_error_does_not_replay_or_refresh(self, run, model_config, mock_oauth):
        from openai import AuthenticationError

        from datus.models.codex_model import CodexModel

        model = CodexModel(model_config)
        run.side_effect = AuthenticationError(
            "Unauthorized", response=MagicMock(status_code=401, headers={}), body=None
        )
        with pytest.raises(DatusException) as exc:
            await model.generate_with_tools(prompt="test")
        assert exc.value.code == ErrorCode.MODEL_AUTHENTICATION_ERROR
        run.assert_called_once()
        mock_oauth.refresh_tokens.assert_not_called()


class TestCodexResponsesModelPatch:
    """Tests for _CodexResponsesModel.stream_response output-injection patch."""

    @pytest.mark.asyncio
    async def test_stream_response_injects_output_items(self, model_config):
        """Items from ResponseOutputItemDoneEvent are injected into ResponseCompletedEvent.output."""
        # Create a real function_call item
        from openai.types.responses import ResponseCompletedEvent, ResponseFunctionToolCall, ResponseOutputItemDoneEvent

        from datus.models.codex_model import _CodexResponsesModel

        tool_item = ResponseFunctionToolCall(
            id="fc_abc",
            call_id="call_abc",
            name="glob",
            arguments='{"pattern":"*"}',
            type="function_call",
            status="completed",
        )
        done_event = ResponseOutputItemDoneEvent(
            type="response.output_item.done",
            item=tool_item,
            output_index=0,
            sequence_number=0,
        )

        # Build a completed event with empty output
        from openai.types.responses import Response

        mock_response = MagicMock(spec=Response)
        mock_response.output = []

        def _copy_response(update=None, **kw):
            new = MagicMock(spec=Response)
            new.output = (update or {}).get("output", mock_response.output)
            return new

        mock_response.model_copy = _copy_response

        mock_completed_event = MagicMock(spec=ResponseCompletedEvent)
        mock_completed_event.__class__ = ResponseCompletedEvent
        mock_completed_event.response = mock_response

        patched_events = []

        def _copy_event(update=None, **kw):
            new_evt = MagicMock(spec=ResponseCompletedEvent)
            new_evt.__class__ = ResponseCompletedEvent
            new_evt.response = (update or {}).get("response", mock_completed_event.response)
            patched_events.append(new_evt)
            return new_evt

        mock_completed_event.model_copy = _copy_event

        async def _fake_parent_stream(*args, **kwargs):
            yield done_event
            yield mock_completed_event

        instance = MagicMock(spec=_CodexResponsesModel)
        instance.__class__ = _CodexResponsesModel

        with patch.object(_CodexResponsesModel, "stream_response", new=_CodexResponsesModel.stream_response):
            with patch(
                "agents.models.openai_responses.OpenAIResponsesModel.stream_response",
                new=_fake_parent_stream,
            ):
                collected_yielded = []
                async for evt in _CodexResponsesModel.stream_response(instance, None, "question"):
                    collected_yielded.append(evt)

        # Should have yielded 2 events
        assert len(collected_yielded) == 2
        # First event: unchanged ResponseOutputItemDoneEvent
        assert isinstance(collected_yielded[0], ResponseOutputItemDoneEvent)
        # Second event: patched ResponseCompletedEvent with injected output
        assert isinstance(collected_yielded[1], ResponseCompletedEvent)
        assert len(patched_events) == 1
        assert patched_events[0].response.output == [tool_item]

    @pytest.mark.asyncio
    async def test_stream_response_excludes_reasoning_items(self, model_config):
        """Reference-only reasoning items (no ``encrypted_content``) are NOT
        injected into ResponseCompletedEvent.output — replaying them under
        store=False would be rejected by the server."""
        from openai.types.responses import (
            Response,
            ResponseCompletedEvent,
            ResponseFunctionToolCall,
            ResponseOutputItemDoneEvent,
            ResponseReasoningItem,
        )

        from datus.models.codex_model import _CodexResponsesModel

        reasoning_item = ResponseReasoningItem(
            id="rs_abc",
            type="reasoning",
            summary=[],
        )
        tool_item = ResponseFunctionToolCall(
            id="fc_abc",
            call_id="call_abc",
            name="glob",
            arguments="{}",
            type="function_call",
            status="completed",
        )
        done_reasoning = ResponseOutputItemDoneEvent(
            type="response.output_item.done",
            item=reasoning_item,
            output_index=0,
            sequence_number=0,
        )
        done_tool = ResponseOutputItemDoneEvent(
            type="response.output_item.done",
            item=tool_item,
            output_index=1,
            sequence_number=1,
        )

        mock_response = MagicMock(spec=Response)
        mock_response.output = []

        injected_outputs = []

        def _copy_response(update=None, **kw):
            new = MagicMock(spec=Response)
            new.output = (update or {}).get("output", [])
            injected_outputs.extend(new.output)
            return new

        mock_response.model_copy = _copy_response

        mock_completed = MagicMock(spec=ResponseCompletedEvent)
        mock_completed.__class__ = ResponseCompletedEvent
        mock_completed.response = mock_response
        mock_completed.model_copy = lambda update=None, **kw: MagicMock(
            spec=ResponseCompletedEvent, response=(update or {}).get("response", mock_response)
        )

        async def _fake_parent_stream(*args, **kwargs):
            yield done_reasoning
            yield done_tool
            yield mock_completed

        instance = MagicMock(spec=_CodexResponsesModel)
        instance.__class__ = _CodexResponsesModel

        with patch(
            "agents.models.openai_responses.OpenAIResponsesModel.stream_response",
            new=_fake_parent_stream,
        ):
            async for _ in _CodexResponsesModel.stream_response(instance, None, "question"):
                pass

        # Only the tool_item should be injected; reasoning_item must be excluded
        assert injected_outputs == [tool_item]
        assert reasoning_item not in injected_outputs

    @pytest.mark.asyncio
    async def test_stream_response_leaves_nonempty_output_unchanged(self, model_config):
        """ResponseCompletedEvent with existing output is not modified."""
        from openai.types.responses import ResponseCompletedEvent, ResponseFunctionToolCall, ResponseOutputItemDoneEvent

        from datus.models.codex_model import _CodexResponsesModel

        tool_item = ResponseFunctionToolCall(
            id="fc_xyz",
            call_id="call_xyz",
            name="grep",
            arguments="{}",
            type="function_call",
            status="completed",
        )

        from openai.types.responses import Response

        mock_response = MagicMock(spec=Response)
        mock_response.output = [tool_item]  # Already populated
        mock_response.model_copy = MagicMock(side_effect=AssertionError("should not be called"))

        mock_completed_event = MagicMock(spec=ResponseCompletedEvent)
        mock_completed_event.__class__ = ResponseCompletedEvent
        mock_completed_event.response = mock_response
        mock_completed_event.model_copy = MagicMock(side_effect=AssertionError("should not be called"))

        done_event = ResponseOutputItemDoneEvent(
            type="response.output_item.done",
            item=tool_item,
            output_index=0,
            sequence_number=0,
        )

        async def _fake_parent_stream(*args, **kwargs):
            yield done_event
            yield mock_completed_event

        instance = MagicMock(spec=_CodexResponsesModel)
        instance.__class__ = _CodexResponsesModel

        with patch(
            "agents.models.openai_responses.OpenAIResponsesModel.stream_response",
            new=_fake_parent_stream,
        ):
            yielded = []
            async for evt in _CodexResponsesModel.stream_response(instance, None, "question"):
                yielded.append(evt)

        assert len(yielded) == 2
        # Completed event must be the exact same object (no copy made)
        assert yielded[1] is mock_completed_event

    @patch("datus.models.codex_model.OAuthManager")
    def test_get_responses_model_returns_codex_subclass(self, mock_oauth_cls, model_config):
        """_get_responses_model() returns _CodexResponsesModel, not plain OpenAIResponsesModel."""
        from agents.models.openai_responses import OpenAIResponsesModel

        from datus.models.codex_model import CodexModel, _CodexResponsesModel

        mock_oauth = MagicMock()
        mock_oauth.get_access_token.return_value = "tok"
        mock_oauth_cls.return_value = mock_oauth

        with patch("openai.AsyncOpenAI"):
            model = CodexModel(model_config=model_config)
            responses_model = model._get_responses_model()

        assert type(responses_model) is _CodexResponsesModel
        assert issubclass(_CodexResponsesModel, OpenAIResponsesModel)
        assert responses_model.model == model_config.model


class TestCodexCacheIdentity:
    """Codex prompt caching is only honoured by the backend when the request
    mimics the official client: a real-timestamp UUIDv7 prompt_cache_key reused
    across the conversation, plus codex identity headers (originator /
    session_id / thread_id / chatgpt-account-id). Packet capture confirmed that
    with these the backend echoes our key (accepted) and caches ~84%, vs 0%
    without."""

    def _model(self, model_config, mock_oauth):
        from datus.models.codex_model import CodexModel

        m = CodexModel(model_config=model_config)
        m.current_node = None
        return m

    def test_generate_uuid7_is_v7_with_recent_timestamp(self, model_config, mock_oauth):
        import time
        import uuid

        from datus.models.codex_model import CodexModel

        key = CodexModel._generate_uuid7()
        u = uuid.UUID(key)
        assert u.version == 7
        embedded_ms = int.from_bytes(u.bytes[:6], "big")
        now_ms = int(time.time() * 1000)
        # Embedded timestamp must be sane/recent (within ~1 day), else the
        # backend rejects it as a malformed v7.
        assert abs(now_ms - embedded_ms) < 24 * 3600 * 1000

    def test_prompt_cache_key_stable_and_distinct(self, model_config, mock_oauth):
        model = self._model(model_config, mock_oauth)

        class _S1:
            session_id = "sess-1"

        class _S2:
            session_id = "sess-2"

        k1 = model._stable_prompt_cache_key("chat", _S1())
        # Same conversation → identical key reused for every call.
        assert k1 == model._stable_prompt_cache_key("chat", _S1())
        # Distinct conversation/agent → distinct key.
        assert k1 != model._stable_prompt_cache_key("chat", _S2())
        assert k1 != model._stable_prompt_cache_key("explore", _S1())

    @pytest.mark.parametrize("token, account", [(_jwt("acct-xyz"), "acct-xyz"), ("not-a-jwt", None)])
    def test_chatgpt_account_id(self, model_config, mock_oauth, token, account):
        model = self._model(model_config, mock_oauth)
        assert model._chatgpt_account_id(token) == account

    def test_model_settings_carry_identity_headers_and_key(self, model_config, mock_oauth):
        model = self._model(model_config, mock_oauth)

        class _Session:
            session_id = "sess-a"

        ms = model._codex_model_settings("chat", _Session())
        key = ms.extra_args["prompt_cache_key"]
        h = ms.extra_headers
        # The key is reused as session_id / thread_id / x-client-request-id.
        assert h["originator"] == "codex_exec"
        assert h["session_id"] == key
        assert h["thread_id"] == key
        assert h["x-client-request-id"] == key
        # client_metadata (installation id) is intentionally NOT sent — a live
        # capture confirmed the backend honours the key and caches ~93% without
        # it, so we keep the request minimal.
        assert ms.extra_body is None
        assert ms.store is False and ms.include_usage is True

        mock_oauth.get_access_token.assert_not_called()


def _delta_event(text: str):
    event = MagicMock()
    event.type = "response.output_text.delta"
    event.delta = text
    return event


def _completed_event(output_text):
    event = MagicMock()
    event.type = "response.completed"
    event.response.output_text = output_text
    return event


class TestConsumeStreamText:
    """The terminal event is preferred, but never trusted when it is empty.

    Regression: a ChatGPT-account Codex endpoint streams the full answer over
    ``response.output_text.delta`` and then reports ``output_text == ""`` on
    ``response.completed``. Returning that empty value threw away the whole
    response, which surfaced as a JSONDecodeError from
    ``generate_with_json_output`` and made every structured call fail.
    """

    @staticmethod
    def _consume(events):
        from datus.models.codex_model import CodexModel

        return CodexModel._consume_stream_text(events)

    def test_empty_completed_falls_back_to_deltas(self):
        events = [_delta_event('{"ok":'), _delta_event(" true}"), _completed_event("")]
        assert self._consume(events) == '{"ok": true}'

    def test_missing_output_text_falls_back_to_deltas(self):
        events = [_delta_event("hello"), _completed_event(None)]
        assert self._consume(events) == "hello"

    def test_completed_text_wins_when_present(self):
        """The terminal value stays authoritative — it may be normalized."""
        events = [_delta_event("partial"), _completed_event("full answer")]
        assert self._consume(events) == "full answer"

    def test_empty_completed_with_no_deltas_returns_empty(self):
        assert self._consume([_completed_event("")]) == ""

    def test_stream_without_completed_event_joins_deltas(self):
        assert self._consume([_delta_event("a"), _delta_event("b")]) == "ab"

    def test_completed_without_response_falls_back_to_deltas(self):
        event = MagicMock()
        event.type = "response.completed"
        event.response = None
        assert self._consume([_delta_event("kept"), event]) == "kept"

    def test_json_output_survives_an_empty_terminal_event(self, model_config, mock_oauth):
        """End-to-end: the reviewer's structured call must not raise."""
        import json

        from datus.models.codex_model import CodexModel

        payload = {"risk_level": "low", "decision": "allow"}
        events = [_delta_event(json.dumps(payload)), _completed_event("")]
        model = CodexModel(model_config=model_config)
        with patch.object(model, "_get_client") as client:
            client.return_value.responses.create.return_value = events
            assert model.generate_with_json_output("judge this", output_schema={"type": "object"}) == payload


class TestCodexMidRunInsert:
    """Mid-run message insertion on the Codex streaming path.

    ``CodexModel`` builds its own ``Runner.run_streamed`` call, and its
    ``RunConfig`` used to carry only trace kwargs — the ``pending_input_queue``
    handed down by ``AgenticNode`` was swallowed by ``**kwargs``, so a message
    typed mid-run never reached the model until the run had finished and the
    chat layer's auto-continuation started a fresh one.
    """

    @staticmethod
    async def _run_two_turns(model, stub, queue, push_during_tool: bool = True):
        from agents import function_tool

        @function_tool
        def probe_tool() -> str:
            """Probe tool; the user types while it runs."""
            if push_during_tool:
                queue.push("STOP_AND_CHECK")
            return "tool finished"

        with (
            patch.object(type(model), "_get_responses_model", lambda self, initial_token: stub),
        ):
            async for _ in model.generate_with_tools_stream(
                prompt="start",
                tools=[probe_tool],
                mcp_servers={},
                instruction="",
                max_turns=5,
                session=None,
                pending_input_queue=queue,
            ):
                pass

    @pytest.mark.asyncio
    async def test_insert_during_tool_call_reaches_the_next_turn(self, model_config, mock_oauth, two_turn_agents_model):
        from datus.cli.execution_state import PendingInputQueue
        from datus.models.codex_model import CodexModel

        model = CodexModel(model_config=model_config)
        stub = two_turn_agents_model()
        queue = PendingInputQueue()

        await self._run_two_turns(model, stub, queue)

        assert stub.turn == 2
        assert not stub.saw_on_turn(0, "STOP_AND_CHECK")
        assert stub.saw_on_turn(1, "STOP_AND_CHECK")
        assert len(queue) == 0

    @pytest.mark.asyncio
    async def test_idle_queue_leaves_the_run_unchanged(self, model_config, mock_oauth, two_turn_agents_model):
        from datus.cli.execution_state import PendingInputQueue
        from datus.models.codex_model import CodexModel

        model = CodexModel(model_config=model_config)
        stub = two_turn_agents_model()
        queue = PendingInputQueue()

        await self._run_two_turns(model, stub, queue, push_during_tool=False)

        assert stub.turn == 2
        assert not stub.saw_on_turn(1, "STOP_AND_CHECK")

    @pytest.mark.asyncio
    async def test_interrupted_run_does_not_consume_the_queue(self, model_config, mock_oauth, two_turn_agents_model):
        """Text staged while an interrupt is in flight survives for the next run."""
        from datus.cli.execution_state import ExecutionInterrupted, InterruptController, PendingInputQueue
        from datus.models.codex_model import CodexModel

        model = CodexModel(model_config=model_config)
        stub = two_turn_agents_model()
        queue = PendingInputQueue()
        controller = InterruptController()

        from agents import function_tool

        @function_tool
        def probe_tool() -> str:
            """Probe tool; the user types, then interrupts."""
            queue.push("STOP_AND_CHECK")
            controller.interrupt()
            return "tool finished"

        with (
            patch.object(type(model), "_get_responses_model", lambda self, initial_token: stub),
        ):
            # The interrupt aborts the run, as it should.
            with pytest.raises(ExecutionInterrupted):
                async for _ in model.generate_with_tools_stream(
                    prompt="start",
                    tools=[probe_tool],
                    mcp_servers={},
                    instruction="",
                    max_turns=5,
                    session=None,
                    pending_input_queue=queue,
                    interrupt_controller=controller,
                ):
                    pass

        assert not stub.saw_on_turn(1, "STOP_AND_CHECK")
        assert queue.snapshot() == ["STOP_AND_CHECK"]


class TestCodexContextRewriterPlumbing:
    """``context_rewriter`` must reach ``_build_run_config`` on the Codex path.

    Compaction is a per-model-call rewrite installed through the SDK
    ``RunConfig``; a provider that forgets to forward the rewriter silently
    keeps sending the uncompacted history for the rest of the run.
    """

    @pytest.mark.asyncio
    async def test_rewriter_is_forwarded_to_build_run_config(self, model_config, mock_oauth, two_turn_agents_model):
        from datus.models.codex_model import CodexModel

        model = CodexModel(model_config=model_config)
        stub = two_turn_agents_model()
        rewriter = MagicMock()
        rewriter.rewrite_sdk_input = AsyncMock(side_effect=lambda raw: list(raw))
        rewriter.pin_insert = MagicMock()

        from agents import function_tool

        @function_tool
        def probe_tool() -> str:
            """Probe tool."""
            return "tool finished"

        with (
            patch.object(type(model), "_get_responses_model", lambda self, initial_token: stub),
            patch.object(type(model), "_build_run_config", wraps=model._build_run_config) as build,
        ):
            async for _ in model.generate_with_tools_stream(
                prompt="start",
                tools=[probe_tool],
                mcp_servers={},
                instruction="",
                max_turns=3,
                session=None,
                context_rewriter=rewriter,
            ):
                pass

        assert build.call_args.kwargs["context_rewriter"] is rewriter
        # The rewriter was consulted before every model call of the run.
        assert rewriter.rewrite_sdk_input.await_count == stub.turn


class TestCodexUsageExtraction:
    def test_reads_standard_sdk_cache_write_tokens(self, model_config, mock_oauth):
        from agents import Usage
        from agents.usage import InputTokensDetails, OutputTokensDetails, RequestUsage

        from datus.models.codex_model import CodexModel

        usage = Usage(
            requests=2,
            input_tokens=100,
            input_tokens_details=InputTokensDetails(cached_tokens=20, cache_write_tokens=15),
            output_tokens=40,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=3),
            total_tokens=140,
            request_usage_entries=[
                RequestUsage(
                    input_tokens=60,
                    input_tokens_details=InputTokensDetails(cached_tokens=10, cache_write_tokens=5),
                    output_tokens=20,
                    output_tokens_details=OutputTokensDetails(reasoning_tokens=1),
                    total_tokens=80,
                )
            ],
        )

        info = CodexModel(model_config=model_config)._extract_usage_info(usage)

        assert info["cache_write_tokens"] == 15
        assert info["cached_tokens"] == 20
        assert info["last_call_input_tokens"] == 60
        assert info["last_call_output_tokens"] == 20

    def test_ignores_cache_write_tokens_from_custom_endpoint(self, mock_oauth):
        from agents import Usage
        from agents.usage import InputTokensDetails

        from datus.models.codex_model import CodexModel

        config = ModelConfig(
            type="codex",
            api_key="",
            model="gpt-5.3-codex",
            base_url="https://proxy.example.com/codex",
            auth_type="oauth",
        )
        usage = Usage(
            requests=1,
            input_tokens=100,
            input_tokens_details=InputTokensDetails(cached_tokens=20, cache_write_tokens=15),
            output_tokens=40,
            total_tokens=140,
        )

        info = CodexModel(model_config=config)._extract_usage_info(usage)

        assert info["cached_tokens"] == 20
        assert info["cache_write_tokens"] == 0


class TestCodexSystemPromptPlacement:
    """Exercise the real SDK turn loop with a local Responses transport."""

    @staticmethod
    def _model(model_config, bodies, *, model_extra=None, intercept=None):
        """A Codex model on a fake transport: the first request calls a tool, later ones answer."""
        import httpx
        from openai import AsyncOpenAI

        from datus.models.codex_model import CodexModel

        def respond(request):
            body = json.loads(request.content)
            bodies.append(body)
            number = len(bodies)
            if intercept and (response := intercept(request, number)) is not None:
                return response
            item = {
                "id": f"msg_{number}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": f"answer {number}", "annotations": []}],
            }
            if number == 1:
                item = {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "probe",
                    "arguments": "{}",
                    "status": "completed",
                }
            response = {
                "id": f"resp_{number}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": body["model"],
                "tools": [],
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "output": [item],
            }
            if not body.get("stream"):
                return httpx.Response(200, json=response)
            events = [
                {"type": "response.output_item.done", "sequence_number": 0, "output_index": 0, "item": item},
                {"type": "response.completed", "sequence_number": 1, "response": {**response, "output": []}},
            ]
            content = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content.encode())

        model = CodexModel(model_config=model_config, model_extra=model_extra)
        model._async_client = AsyncOpenAI(
            api_key="test",
            base_url=model_config.base_url,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        return model

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("native_async", [False, True])
    async def test_refresh_only_failed_turn(self, model_config, external_provider, streaming, native_async):
        from agents import function_tool

        model_config.api_key = "stale"
        bodies, sent, executed = [], [], []
        loop_thread = threading.get_ident()

        @function_tool
        def probe() -> str:
            """Record a side effect."""
            executed.append("called")
            return "tool finished"

        def intercept(request, number):
            sent.append((request.headers["authorization"], request.headers["chatgpt-account-id"]))
            if number == 2:
                model._async_client.api_key = "another-request"
                return httpx.Response(401, json={"error": {"message": "expired"}})

        tokens = iter([_jwt("first"), _jwt("second")])

        def get():
            assert threading.get_ident() != loop_thread
            return next(tokens)

        def refresh(failed_token):
            assert threading.get_ident() != loop_thread
            return _jwt("fresh")

        if native_async:
            external_provider.aget_access_token = AsyncMock(side_effect=tokens)
            external_provider.arefresh_access_token = AsyncMock(return_value=_jwt("fresh"))
        else:
            external_provider.get_access_token.side_effect = get
            external_provider.refresh_access_token.side_effect = refresh

        model = self._model(model_config, bodies, model_extra={"llm_connection_id": "remote"}, intercept=intercept)
        async with model._async_client:
            if streaming:
                actions = [action async for action in model.generate_with_tools_stream("hello", tools=[probe])]
                assert actions[-1].output["raw_output"] == "answer 3"
            else:
                result = await model.generate_with_tools("hello", tools=[probe])
                assert result["content"] == "answer 3"
        assert executed == ["called"]
        assert bodies[1] == bodies[2]
        assert sent == [(f"Bearer {_jwt(account)}", account) for account in ("first", "second", "fresh")]
        if native_async:
            external_provider.arefresh_access_token.assert_awaited_once_with(failed_token=_jwt("second"))
        else:
            external_provider.refresh_access_token.assert_called_once_with(failed_token=_jwt("second"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("native_async", [True, False])
    async def test_provider_refresh_failure_stops_request(self, model_config, external_provider, native_async):
        external_provider.get_access_token.return_value = "issued"
        error = RuntimeError("provider unavailable")
        if native_async:
            external_provider.arefresh_access_token = AsyncMock(side_effect=error)
        else:
            external_provider.refresh_access_token.side_effect = error
        bodies = []
        model = self._model(
            model_config,
            bodies,
            model_extra={"llm_connection_id": "remote"},
            intercept=lambda request, number: httpx.Response(401, json={"error": {"message": "expired"}}),
        )
        async with model._async_client:
            with pytest.raises(DatusException) as exc:
                await model.generate_with_tools("hello")
        assert exc.value.code == ErrorCode.MODEL_REQUEST_FAILED
        assert exc.value.__cause__ is error
        assert len(bodies) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["static", "external", "local"])
    @patch("datus.models.codex_model.OAuthManager")
    async def test_persistent_401_is_bounded(self, oauth, model_config, external_provider, mode):
        model_config.api_key = "" if mode == "local" else "static"
        extra = {"llm_connection_id": "remote"} if mode == "external" else {}
        oauth.return_value.get_access_token.return_value = "local"
        oauth.return_value.refresh_tokens.return_value = {"access_token": "fresh"}
        external_provider.get_access_token.return_value = "remote"
        external_provider.refresh_access_token.return_value = "fresh"
        bodies = []
        model = self._model(
            model_config,
            bodies,
            model_extra=extra,
            intercept=lambda request, number: httpx.Response(401, json={"error": {"message": "expired"}}),
        )
        async with model._async_client:
            with pytest.raises(DatusException) as exc:
                async for _ in model.generate_with_tools_stream("hello"):
                    pytest.fail("No output should precede authentication")
        assert exc.value.code == ErrorCode.MODEL_AUTHENTICATION_ERROR
        assert len(bodies) == (1 if mode == "static" else 2)
        if mode == "local":
            oauth.return_value.refresh_tokens.assert_called_once_with(failed_token="local")
        else:
            oauth.assert_not_called()
        expected = [call(failed_token="remote")] if mode == "external" else []
        assert external_provider.refresh_access_token.call_args_list == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False])
    async def test_every_request_extends_the_one_before(self, model_config, mock_oauth, tmp_path, streaming):
        from agents import Agent, Runner, SQLiteSession, function_tool

        from datus.models import request_capacity

        @function_tool
        def probe() -> str:
            """Return a fixed result."""
            return "tool finished"

        bodies, measured = [], []
        model = self._model(model_config, bodies)
        session = SQLiteSession("s1", tmp_path / "session.db")

        def guard(capacity, params, **kwargs):
            measured.append(params)
            return guard_request(capacity, params, **kwargs)

        async def ask(question):
            if streaming:
                async for _ in model.generate_with_tools_stream(
                    prompt=question, tools=[probe], mcp_servers={}, instruction="RULES", session=session
                ):
                    pass
            else:
                agent = Agent(name="test", instructions="RULES", tools=[probe], model=model._get_responses_model())
                await Runner.run(agent, question, session=session)

        guard_request = request_capacity.guard_request
        with patch.object(request_capacity, "guard_request", guard):
            await ask("first question")
            await ask("second question")
        stored = await session.get_items()
        session.close()

        inputs = [body["input"] for body in bodies]
        assert [len(items) for items in inputs] == [2, 4, 6]
        assert [body["instructions"] for body in bodies] == ["", "", ""]
        assert inputs[0] == [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "RULES"}]},
            {"role": "user", "content": "first question"},
        ]
        assert inputs[1][:2] == inputs[0]
        assert inputs[2][:4] == inputs[1]
        # The capacity check measures what is sent; the session holds the conversation only.
        assert [params["input"] for params in measured] == inputs
        assert [item.get("role") or item["type"] for item in stored] == [
            "user",
            "function_call",
            "function_call_output",
            "assistant",
            "user",
            "assistant",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("construction", [True, False])
async def test_stream_turn_limit_has_structured_error(model_config, mock_oauth, monkeypatch, construction):
    from agents.exceptions import MaxTurnsExceeded

    from datus.models.codex_model import CodexModel

    model = CodexModel(model_config=model_config)
    error = MaxTurnsExceeded("exhausted")
    runner = MagicMock()
    if construction:
        runner.side_effect = error
    else:
        runner.return_value.is_complete = False
        runner.return_value.stream_events.side_effect = error
    monkeypatch.setattr("datus.models.codex_model.Runner.run_streamed", runner)
    with pytest.raises(DatusException) as caught:
        async for _ in model.generate_with_tools_stream(prompt="test", tools=[], max_turns=4):
            pass
    assert caught.value.code == ErrorCode.MODEL_MAX_TURNS_EXCEEDED
    assert caught.value.message_args == {"max_turns": 4}
    assert runner.call_count == 1
