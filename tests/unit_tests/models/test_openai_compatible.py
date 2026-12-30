# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/models/openai_compatible.py.

CI-level: zero external dependencies. All LiteLLM / OpenAI SDK calls mocked.
"""

import json
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from agents import Usage
from agents.exceptions import ModelBehaviorError
from agents.usage import InputTokensDetails
from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError
from opentelemetry.sdk.trace import TracerProvider

from datus.models.litellm_adapter import LiteLLMAdapter
from datus.models.openai_compatible import (
    OpenAICompatibleModel,
    _agents_trace_baggage,
    _detect_tool_failure,
    classify_openai_compatible_error,
)
from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.trace_context import TraceContext, trace_context

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model_config(
    model="gpt-4",
    model_type="openai",
    api_key="sk-test",
    base_url=None,
    temperature=None,
    top_p=None,
    enable_thinking=False,
    default_headers=None,
    save_llm_trace=False,
):
    cfg = MagicMock()
    cfg.model = model
    cfg.type = model_type
    cfg.api_key = api_key
    cfg.base_url = base_url
    cfg.temperature = temperature
    cfg.top_p = top_p
    cfg.enable_thinking = enable_thinking
    cfg.default_headers = default_headers or {}
    cfg.max_retry = 3
    cfg.retry_interval = 0.0
    cfg.strict_json_schema = True
    cfg.save_llm_trace = save_llm_trace
    cfg.context_length = None
    cfg.max_tokens = None
    return cfg


def _make_model(model_config=None):
    """Create OpenAICompatibleModel with all I/O components mocked."""
    if model_config is None:
        model_config = _make_model_config()

    mock_litellm_adapter = MagicMock()
    mock_litellm_adapter.litellm_model_name = "openai/gpt-4"
    mock_litellm_adapter.provider = "openai"
    mock_litellm_adapter.is_thinking_model = False
    mock_litellm_adapter.reasoning_effort_level = None
    mock_litellm_adapter.get_agents_sdk_model.return_value = MagicMock()

    with (
        patch("datus.models.openai_compatible.LiteLLMAdapter", return_value=mock_litellm_adapter),
    ):
        # Subclass to implement the abstract _get_api_key
        class _ConcreteModel(OpenAICompatibleModel):
            def _get_api_key(self):
                return self.model_config.api_key or "test-key"

        model = _ConcreteModel(model_config)
        model.litellm_adapter = mock_litellm_adapter
        return model


@pytest.fixture
def catalog_unavailable_model(monkeypatch):
    import litellm

    from datus.configuration.agent_config import ModelConfig
    from datus.models.openai_model import OpenAIModel

    model = OpenAIModel(ModelConfig(type="openai", model="gpt-4o", api_key="test"))

    def unavailable(_model):
        raise OSError("catalog unavailable")

    monkeypatch.setattr(OpenAICompatibleModel, "model_specs", property(unavailable))
    monkeypatch.setattr(litellm, "model_cost", {"gpt-4o": {"max_input_tokens": 128000, "max_output_tokens": 16384}})
    return model


def test_catalog_failure_preserves_available_context_metadata(catalog_unavailable_model, monkeypatch):
    import litellm

    model = catalog_unavailable_model
    monkeypatch.setattr(litellm, "model_cost", {"gpt-4o": {"max_input_tokens": 8192, "max_output_tokens": 1024}})
    model.model_config.max_tokens = 1024
    assert model.check_request({"input": "word " * 20000})["max_tokens"] == 1024
    assert model.request_capacity().context_length == 8192
    assert model.request_capacity().input_limit() == 8192 - 1024 - 2048


def test_catalog_failure_keeps_automatic_output_within_known_ceiling(catalog_unavailable_model):
    model = catalog_unavailable_model
    request = model.check_request({"input": "hello"})
    assert 0 < request["max_tokens"] <= model.request_capacity().output_ceiling


def test_catalog_failure_getters_use_surviving_capacity_metadata(catalog_unavailable_model):
    assert catalog_unavailable_model.context_length() == 128000
    assert catalog_unavailable_model.max_tokens() == 16384


@pytest.mark.parametrize("output", [None, 512])
def test_direct_generation_uses_surviving_capacity_metadata(catalog_unavailable_model, monkeypatch, output):
    import litellm

    response = litellm.ModelResponse(
        model="gpt-4o",
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    )
    completion = MagicMock(return_value=response)
    monkeypatch.setattr(litellm, "completion", completion)
    kwargs = {} if output is None else {"max_tokens": output}
    assert catalog_unavailable_model.generate("hello", **kwargs) == "ok"
    assert completion.call_args.kwargs["max_tokens"] == (16384 if output is None else output)
    completion.assert_called_once()


def test_catalog_failure_preserves_smaller_output_default(catalog_unavailable_model, monkeypatch):
    model = catalog_unavailable_model
    monkeypatch.setattr(model, "max_tokens", lambda: 512)
    assert model.check_request({"input": "hello"})["max_tokens"] == 512


def test_catalog_failure_does_not_clamp_explicit_output(catalog_unavailable_model):
    from datus.models.request_capacity import ContextCapacityError

    model = catalog_unavailable_model
    model.model_config.max_tokens = 32768
    with pytest.raises(ContextCapacityError, match="OUTPUT_LIMIT_EXCEEDED"):
        model.check_request({"input": "hello"})


def test_catalog_failure_keeps_custom_output_ceiling_advisory(catalog_unavailable_model):
    model = catalog_unavailable_model
    model.litellm_adapter.base_url = "https://private.example/v1"
    model.model_config.max_tokens = 32768
    assert model.check_request({"input": "hello"})["max_tokens"] == 32768


class _FakeObservabilityManager:
    def __init__(self, enabled_fields=None):
        self.enabled_fields = set(enabled_fields or [])
        self.span_calls = []
        self.trace_baggage_calls = []
        self.span_obj = None

    def content_enabled(self, field_name):
        return field_name in self.enabled_fields

    def redact(self, value):
        return value

    @contextmanager
    def span(self, name, attributes=None):
        self.span_calls.append((name, attributes or {}))
        provider = TracerProvider()
        try:
            with provider.get_tracer(__name__).start_as_current_span(name, attributes=attributes or {}) as span:
                self.span_obj = span
                yield span
        finally:
            provider.shutdown()

    @contextmanager
    def trace_baggage(self, name, attributes=None):
        self.trace_baggage_calls.append((name, attributes or {}))
        yield


# ---------------------------------------------------------------------------
# classify_openai_compatible_error
# ---------------------------------------------------------------------------


class TestClassifyOpenAICompatibleError:
    def _make_api_error(self, message, status_code=400):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: message
        err.status_code = status_code
        return err

    def test_401_returns_authentication_error(self):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: "401 unauthorized"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_AUTHENTICATION_ERROR
        assert retryable is False

    def test_ssl_cert_error_detected_and_not_retryable(self):
        # The litellm SSL message contains "internal" (InternalServerError) and would
        # otherwise be misclassified as retryable MODEL_API_ERROR — SSL must win first.
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: (
            "litellm.InternalServerError: AnthropicException - Cannot connect to host "
            "ai.staging.example:443 ssl:True [SSLCertVerificationError: [SSL: "
            "CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate "
            "in certificate chain]"
        )
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_SSL_CERT_ERROR
        assert retryable is False

    def test_403_returns_permission_error(self):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: "403 forbidden"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_PERMISSION_ERROR
        assert retryable is False

    def test_404_returns_not_found(self):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: "404 not found"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_NOT_FOUND
        assert retryable is False

    def test_429_rate_limit_retryable(self):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: "429 rate limit exceeded"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_RATE_LIMIT
        assert retryable is True

    def test_quota_exceeded_not_retryable(self):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: "429 quota exceeded"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_QUOTA_EXCEEDED
        assert retryable is False

    def test_500_server_error_retryable(self):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: "500 internal server error"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_API_ERROR
        assert retryable is True

    def test_502_overloaded_retryable(self):
        err = MagicMock(spec=APIError)
        err.__str__ = lambda self: "502 overloaded"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_OVERLOADED
        assert retryable is True

    def test_rate_limit_error_class(self):
        err = MagicMock(spec=RateLimitError)
        err.__str__ = lambda self: "rate limit"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_RATE_LIMIT
        assert retryable is True

    def test_timeout_error_class(self):
        err = MagicMock(spec=APITimeoutError)
        err.__str__ = lambda self: "timeout"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_TIMEOUT_ERROR
        assert retryable is True

    def test_connection_error_class(self):
        err = MagicMock(spec=APIConnectionError)
        err.__str__ = lambda self: "connection error"
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_CONNECTION_ERROR
        assert retryable is True

    def test_unknown_exception_returns_request_failed(self):
        err = Exception("something weird")
        code, retryable = classify_openai_compatible_error(err)
        assert code == ErrorCode.MODEL_REQUEST_FAILED
        assert retryable is False


# ---------------------------------------------------------------------------
# OpenAICompatibleModel.__init__ / basic properties
# ---------------------------------------------------------------------------


class TestOpenAICompatibleModelInit:
    def test_model_name_set(self):
        model = _make_model()
        assert model.model_name == "gpt-4"

    def test_api_key_set(self):
        model = _make_model()
        assert model.api_key == "sk-test"

    def test_base_url_defaults_to_config(self):
        cfg = _make_model_config(base_url="https://custom.api.com/v1")
        model = _make_model(cfg)
        assert model.base_url == "https://custom.api.com/v1"

    def test_current_node_initially_none(self):
        model = _make_model()
        assert model.current_node is None

    def test_model_info_cache_initially_none(self):
        model = _make_model()
        assert model._model_info is None


# ---------------------------------------------------------------------------
# _setup_custom_json_encoder
# ---------------------------------------------------------------------------


class TestSetupCustomJsonEncoder:
    def test_does_not_raise(self):
        OpenAICompatibleModel._setup_custom_json_encoder()
        # Verify the encoder is installed: json._default_encoder should be our CustomJSONEncoder
        assert type(json._default_encoder).__name__ == "CustomJSONEncoder"

    def test_anyurl_serializable_after_setup(self):
        from pydantic import AnyUrl

        OpenAICompatibleModel._setup_custom_json_encoder()
        url = AnyUrl("https://example.com")
        # json.dumps must succeed directly — no try/except, that would hide failures
        encoded = json.dumps(url)
        assert "example.com" in encoded


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


class TestGenerate:
    def _mock_litellm_response(self, content="Hello world"):
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = content
        resp.choices[0].message.reasoning_content = None
        resp.choices[0].finish_reason = "stop"
        resp.model = "gpt-4"
        resp.usage = MagicMock()
        resp.usage.prompt_tokens = 10
        resp.usage.completion_tokens = 5
        resp.usage.total_tokens = 15
        return resp

    def test_basic_generate_returns_content(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("Hello world")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp):
            result = model.generate("Say hello")
        assert result == "Hello world"

    def test_generate_with_list_prompt(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("Response")
        messages = [{"role": "user", "content": "test"}]
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            result = model.generate(messages)
        assert result == "Response"
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["messages"] == messages

    def test_temperature_from_kwargs(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt", temperature=0.5)
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["temperature"] == 0.5

    def test_temperature_from_model_config(self):
        cfg = _make_model_config(temperature=0.3)
        model = _make_model(cfg)
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["temperature"] == 0.3

    def test_top_p_from_kwargs(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt", top_p=0.9)
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["top_p"] == 0.9

    def test_top_p_explicit_none_drops_from_litellm_call(self):
        """``kwargs['top_p'] = None`` is the caller's "drop this parameter"
        signal — used by ClaudeModel.generate to honour Anthropic's
        "temperature and top_p cannot both be specified" rule. The parent
        must omit top_p from the final litellm payload entirely, NOT
        forward ``top_p=None`` and rely on the downstream library to
        filter it (which has been observed to leak through to Anthropic
        and trigger HTTP 400 / invalid_request_error).
        """
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt", top_p=None)
        call_kwargs = mock_lit.call_args[1]
        assert "top_p" not in call_kwargs, (
            f"Explicit None in kwargs must suppress top_p; observed in call_kwargs as {call_kwargs.get('top_p')!r}."
        )

    def test_temperature_explicit_none_drops_from_litellm_call(self):
        """Same suppression contract for temperature, kept symmetric so
        callers can drop either knob the same way."""
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt", temperature=None)
        call_kwargs = mock_lit.call_args[1]
        assert "temperature" not in call_kwargs

    def test_top_p_explicit_none_wins_over_model_config(self):
        """An explicit ``None`` from the caller must win over a
        ``model_config.top_p`` value — otherwise ClaudeModel's
        suppression would silently break on configs that carry a
        non-default top_p (e.g. anything provider-tuned)."""
        cfg = _make_model_config(top_p=0.95)
        model = _make_model(cfg)
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt", top_p=None)
        call_kwargs = mock_lit.call_args[1]
        assert "top_p" not in call_kwargs

    # ------------------------------------------------------------------
    # Provider-gated top_p suppression — Anthropic rejects requests with
    # BOTH ``temperature`` and ``top_p`` set, so the suppression has to
    # ride on the **routed** provider (``litellm_adapter.provider``), not
    # on the model class. These tests run against a vanilla
    # ``OpenAICompatibleModel`` (NOT ``ClaudeModel``) with the adapter's
    # provider forced to ``"claude"`` — i.e. the dev configuration that
    # broke prod: ``model_config.type='openai'`` plus a Claude model
    # name auto-routed to Anthropic. The fix must trigger here too.
    # ------------------------------------------------------------------

    def test_top_p_suppressed_when_litellm_provider_is_claude_default_path(self):
        """No kwargs, no model_config — the non-reasoning defaults would
        normally set ``top_p=1.0`` and ``temperature=0.7``. Provider routing to
        Claude must veto both and leave them absent from the payload."""
        model = _make_model()
        model.litellm_adapter.provider = "claude"
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert "top_p" not in call_kwargs
        # ``temperature`` used to be sent alone (Anthropic only rejected the
        # pair), but the claude-*-5 family rejects it outright, so neither
        # sampling knob goes to Anthropic any more.
        assert "temperature" not in call_kwargs

    def test_top_p_suppressed_when_provider_is_claude_kwargs_value(self):
        """An explicit non-None ``top_p`` in kwargs still loses to the
        provider-level suppression — callers shouldn't be able to
        accidentally re-enable a parameter Anthropic will 400 on."""
        model = _make_model()
        model.litellm_adapter.provider = "claude"
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt", top_p=0.9)
        call_kwargs = mock_lit.call_args[1]
        assert "top_p" not in call_kwargs

    def test_top_p_suppressed_when_provider_is_claude_config_value(self):
        """A ``model_config.top_p`` value (e.g. inherited from a provider
        preset) likewise loses to the suppression — the runtime contract
        is "never send top_p to Anthropic", full stop."""
        cfg = _make_model_config(top_p=0.95)
        model = _make_model(cfg)
        model.litellm_adapter.provider = "claude"
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert "top_p" not in call_kwargs

    def test_top_p_preserved_when_litellm_provider_is_not_claude(self):
        """Suppression must NOT bleed into other providers. OpenAI,
        DeepSeek, Kimi, etc. retain the historical default
        ``top_p=1.0`` for non-reasoning paths."""
        model = _make_model()
        # Default provider in the fixture is already "openai", but pin it
        # explicitly so the test reads unambiguously.
        model.litellm_adapter.provider = "openai"
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs.get("top_p") == 1.0

    def test_max_tokens_passed_through(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt", max_tokens=512)
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["max_tokens"] == 512

    def test_max_tokens_fallback_from_model_specs(self):
        """A model-spec output default still leaves input headroom."""
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        with (
            patch.object(model, "max_tokens", return_value=4096),
            patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit,
        ):
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["max_tokens"] == 3072
        assert "max_completion_tokens" not in call_kwargs

    def test_max_tokens_falls_back_to_registered_provider_limit(self):
        """A provider fallback leaves half the post-margin window for input."""
        model = _make_model()
        model.model_config.context_length = 8192
        mock_resp = self._mock_litellm_response("ok")
        with (
            patch.object(model, "max_tokens", return_value=None),
            patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit,
        ):
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["max_tokens"] == 3072  # (8192 context - 2048 margin) // 2
        assert "max_completion_tokens" not in call_kwargs

    def test_explicit_kwargs_override_fallback(self):
        """Explicit max_tokens in kwargs wins over model_specs fallback."""
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        with (
            patch.object(model, "max_tokens", return_value=4096),
            patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit,
        ):
            model.generate("prompt", max_tokens=100)
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["max_tokens"] == 100

    def test_max_tokens_fallback_routes_to_completion_tokens_for_reasoning(self):
        """Reasoning models (o-series) must receive max_completion_tokens, not max_tokens."""
        model = _make_model()
        mock_resp = self._mock_litellm_response("ok")
        model._uses_completion_tokens_parameter = lambda: True
        with (
            patch.object(model, "max_tokens", return_value=2048),
            patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit,
        ):
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["max_completion_tokens"] == 2048
        assert "max_tokens" not in call_kwargs

    def test_base_url_added_when_set(self):
        cfg = _make_model_config(base_url="https://myapi.com/v1")
        model = _make_model(cfg)
        mock_resp = self._mock_litellm_response("ok")
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp) as mock_lit:
            model.generate("prompt")
        call_kwargs = mock_lit.call_args[1]
        assert call_kwargs["api_base"] == "https://myapi.com/v1"

    def test_empty_content_returns_empty_string(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("")
        mock_resp.choices[0].message.content = None
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp):
            result = model.generate("prompt")
        assert result == ""

    def test_enable_thinking_uses_reasoning_content(self):
        cfg = _make_model_config(enable_thinking=True)
        model = _make_model(cfg)
        mock_resp = self._mock_litellm_response("")
        mock_resp.choices[0].message.content = ""
        mock_resp.choices[0].message.reasoning_content = "step by step reasoning"
        with patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp):
            result = model.generate("prompt")
        assert result == "step by step reasoning"

    def test_observability_span_records_content_when_capture_enabled(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("")
        mock_resp.choices[0].message.content = ""
        mock_resp.choices[0].message.reasoning_content = "step by step reasoning"
        mock_resp._response_headers = {"x-request-id": "raw-model-request"}
        observability = _FakeObservabilityManager({"prompts", "responses", "reasoning"})

        with (
            patch("datus.models.openai_compatible.get_observability_manager", return_value=observability),
            patch("datus.observability.model_call.get_observability_manager", return_value=observability),
            patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp),
        ):
            result = model.generate("Explain", enable_thinking=True)

        assert result == "step by step reasoning"
        span_name, start_attrs = observability.span_calls[0]
        assert span_name == "llm.generate"
        assert start_attrs["llm.model_name"] == "gpt-4"
        assert start_attrs["llm.provider"] == "openai"
        assert start_attrs["llm.system"] == "openai"
        assert start_attrs["datus.model.litellm_name"] == "openai/gpt-4"
        assert start_attrs["openinference.span.kind"] == "LLM"
        assert start_attrs["input.mime_type"] == "application/json"
        assert json.loads(start_attrs["input.value"]) == [{"role": "user", "content": "Explain"}]
        assert observability.span_obj.attributes["output.value"] == "step by step reasoning"
        assert observability.span_obj.attributes["output.mime_type"] == "text/plain"
        assert observability.span_obj.attributes["datus.llm.reasoning"] == "step by step reasoning"
        assert observability.span_obj.attributes["llm.token_count.prompt"] == 10
        assert observability.span_obj.attributes["llm.token_count.completion"] == 5
        assert observability.span_obj.attributes["llm.token_count.total"] == 15
        assert observability.span_obj.attributes["llm.finish_reason"] == "stop"
        assert observability.span_obj.attributes["llm.model_name"] == "gpt-4"
        assert not any(key.startswith("gen_ai.") for key in start_attrs)
        assert not any(key.startswith("gen_ai.") for key in observability.span_obj.attributes)
        assert observability.span_obj.attributes["datus.llm.remote_correlation_id"] == "raw-model-request"
        assert observability.span_obj.attributes["datus.llm.remote_correlation_source"] == "header:x-request-id"
        assert observability.span_obj.attributes["datus.llm.status"] == "success"

    def test_observability_span_omits_content_when_capture_disabled(self):
        model = _make_model()
        mock_resp = self._mock_litellm_response("secret answer")
        mock_resp._response_headers = {"x-request-id": "raw-model-request"}
        observability = _FakeObservabilityManager()

        with (
            patch("datus.models.openai_compatible.get_observability_manager", return_value=observability),
            patch("datus.observability.model_call.get_observability_manager", return_value=observability),
            patch("datus.models.openai_compatible.litellm.completion", return_value=mock_resp),
        ):
            result = model.generate("secret prompt")

        assert result == "secret answer"
        _, start_attrs = observability.span_calls[0]
        assert "input.value" not in start_attrs
        assert "output.value" not in observability.span_obj.attributes
        assert "secret" not in json.dumps(dict(observability.span_obj.attributes))
        assert observability.span_obj.attributes["llm.finish_reason"] == "stop"
        assert observability.span_obj.attributes["llm.model_name"] == "gpt-4"
        assert not any(key.startswith("gen_ai.") for key in start_attrs)
        assert not any(key.startswith("gen_ai.") for key in observability.span_obj.attributes)
        assert observability.span_obj.attributes["datus.llm.remote_correlation_id"] == "raw-model-request"
        assert observability.span_obj.attributes["datus.llm.remote_correlation_status"] == "captured"
        assert observability.span_obj.attributes["datus.llm.status"] == "success"


# ---------------------------------------------------------------------------
# generate_with_json_output
# ---------------------------------------------------------------------------


class TestGenerateWithJsonOutput:
    @pytest.mark.parametrize(
        "base_url, model_name",
        [
            ("https://api.openai.com/v1", "gpt-6-luna"),
            ("https://api.openai.com/v1", "gpt-6.1-terra"),
            ("https://proxy.example.com/v1", "team/chart-model"),
        ],
    )
    def test_json_completion_routes_models_outside_the_bundled_catalog(self, base_url: str, model_name: str) -> None:
        from datus.configuration.agent_config import ModelConfig
        from datus.models.openai_model import OpenAIModel

        model = OpenAIModel(ModelConfig(type="openai", model=model_name, api_key="test", base_url=base_url))
        response = httpx.Response(
            200,
            json={
                "id": "chatcmpl-chart",
                "object": "chat.completion",
                "created": 1,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"chart_type":"bar"}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
        # Exercise LiteLLM's real provider resolution and request serialization.
        with patch.object(httpx.HTTPTransport, "handle_request", return_value=response) as send:
            result = model.generate_with_json_output("Recommend a chart as JSON")

        assert result == {"chart_type": "bar"}
        send.assert_called_once()
        request = send.call_args.args[0]
        assert str(request.url) == f"{base_url}/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == model_name
        assert body["response_format"] == {"type": "json_object"}

    def test_valid_json_parsed(self):
        model = _make_model()
        with patch.object(model, "generate", return_value='{"key": "value"}'):
            result = model.generate_with_json_output("prompt")
        assert result == {"key": "value"}

    def test_json_in_response_extracted(self):
        model = _make_model()
        with patch.object(model, "generate", return_value='Here is the result: {"x": 1}'):
            result = model.generate_with_json_output("prompt")
        assert result == {"x": 1}

    def test_invalid_json_returns_error_dict(self):
        model = _make_model()
        with patch.object(model, "generate", return_value="not json at all"):
            result = model.generate_with_json_output("prompt")
        assert "error" in result
        assert "raw_response" in result

    def test_response_format_set_to_json(self):
        model = _make_model()
        with patch.object(model, "generate", return_value="{}") as mock_gen:
            model.generate_with_json_output("prompt")
        call_kwargs = mock_gen.call_args[1]
        assert call_kwargs.get("response_format") == {"type": "json_object"}

    def test_output_schema_is_not_forwarded_as_litellm_parameter(self):
        model = _make_model()
        with patch.object(model, "generate", return_value="{}") as mock_gen:
            model.generate_with_json_output("prompt", output_schema={"type": "object"})
        assert "output_schema" not in mock_gen.call_args.kwargs

    def test_timeout_reaches_the_provider_request(self):
        """A caller-supplied transport timeout must bound the actual request.

        ``LLMAutoReviewer`` relies on this to cap a review: cancelling the
        awaiting task cannot stop a blocking request already in flight.
        """
        model = _make_model()
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = "{}"
        resp.usage = None
        with patch("datus.models.openai_compatible.litellm.completion", return_value=resp) as mock_lit:
            model.generate_with_json_output("prompt", output_schema={"type": "object"}, timeout=7)
        assert mock_lit.call_args[1]["timeout"] == 7

    def test_enable_thinking_passed_through(self):
        model = _make_model()
        with patch.object(model, "generate", return_value='{"a": 1}') as mock_gen:
            model.generate_with_json_output("prompt", enable_thinking=True)
        # generate_with_json_output pops enable_thinking from kwargs and passes it as
        # the keyword argument enable_thinking to self.generate (see openai_compatible.py:406)
        call_kwargs = mock_gen.call_args[1]
        assert call_kwargs.get("enable_thinking") is True


# ---------------------------------------------------------------------------
# _with_retry (sync)
# ---------------------------------------------------------------------------


class TestWithRetry:
    def test_succeeds_on_first_attempt(self):
        model = _make_model()
        result = model._with_retry(lambda: "ok", max_retries=2)
        assert result == "ok"

    def test_raises_datus_exception_on_non_retryable_api_error(self):
        model = _make_model()

        class _FakeAPIError(APIError):
            def __init__(self):
                pass  # avoid complex constructor

            def __str__(self):
                return "401 unauthorized"

        err = _FakeAPIError()

        def raise_it():
            raise err

        with pytest.raises(DatusException):
            model._with_retry(raise_it, max_retries=1)

    def test_raises_original_exception_on_unexpected_error(self):
        model = _make_model()

        def raise_it():
            raise ValueError("unexpected")

        with pytest.raises(ValueError, match="unexpected"):
            model._with_retry(raise_it, max_retries=1)

    def test_retry_on_retryable_error_succeeds(self):
        model = _make_model()
        call_count = [0]

        class _FakeRateLimit(RateLimitError):
            def __init__(self):
                pass

            def __str__(self):
                return "rate limit"

        def flaky():
            call_count[0] += 1
            if call_count[0] == 1:
                raise _FakeRateLimit()
            return "success"

        with patch("time.sleep"):
            result = model._with_retry(flaky, max_retries=2, base_delay=0.01)
        assert result == "success"
        assert call_count[0] == 2


# ---------------------------------------------------------------------------
# generate_with_tools (routing / basic)
# ---------------------------------------------------------------------------


class TestGenerateWithTools:
    @pytest.mark.asyncio
    async def test_returns_dict_with_content(self):
        model = _make_model()

        fake_internal_result = {
            "content": "done",
            "sql_contexts": [],
            "usage": {},
            "model": "gpt-4",
            "turns_used": 1,
            "final_output_length": 4,
        }

        with patch.object(
            model, "_generate_with_tools_internal", new_callable=AsyncMock, return_value=fake_internal_result
        ):
            result = await model.generate_with_tools(prompt="test", instruction="do something")

        assert result["content"] == "done"
        assert "model" in result
        assert result["model"] == "gpt-4"

    @pytest.mark.asyncio
    async def test_metadata_fields_added(self):
        model = _make_model()

        fake_result = {"content": "x", "sql_contexts": []}

        with patch.object(model, "_generate_with_tools_internal", new_callable=AsyncMock, return_value=fake_result):
            result = await model.generate_with_tools(
                prompt="query",
                instruction="system",
                max_turns=5,
            )

        assert result["max_turns"] == 5
        assert "tool_count" in result
        assert "mcp_server_count" in result


# --- Merged from test_openai_compatible_extended ---


# ---------------------------------------------------------------------------
# _with_retry_async
# ---------------------------------------------------------------------------


class TestWithRetryAsync:
    @pytest.mark.asyncio
    async def test_succeeds_on_first_attempt(self):
        model = _make_model()

        async def op():
            return "result"

        result = await model._with_retry_async(op, max_retries=2)
        assert result == "result"

    @pytest.mark.asyncio
    async def test_model_behavior_error_retried(self):
        model = _make_model()
        call_count = [0]

        async def op():
            call_count[0] += 1
            if call_count[0] == 1:
                raise ModelBehaviorError("hallucinated tool")
            return "ok"

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await model._with_retry_async(op, max_retries=2, base_delay=0.0)

        assert result == "ok"
        assert call_count[0] == 2

    @pytest.mark.asyncio
    async def test_model_behavior_error_exhausted_raises(self):
        model = _make_model()

        async def op():
            raise ModelBehaviorError("always fails")

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ModelBehaviorError):
                await model._with_retry_async(op, max_retries=1, base_delay=0.0)

    @pytest.mark.asyncio
    async def test_retryable_api_error_retried(self):
        model = _make_model()
        call_count = [0]

        class _FakeRateLimitError(RateLimitError):
            def __init__(self):
                pass

            def __str__(self):
                return "429 rate limit"

        async def op():
            call_count[0] += 1
            if call_count[0] == 1:
                raise _FakeRateLimitError()
            return "success"

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await model._with_retry_async(op, max_retries=2, base_delay=0.0)

        assert result == "success"

    @pytest.mark.asyncio
    async def test_non_retryable_api_error_raises_datus_exception(self):
        model = _make_model()

        class _FakeAPIError(APIError):
            def __init__(self):
                pass

            def __str__(self):
                return "401 unauthorized"

        async def op():
            raise _FakeAPIError()

        with pytest.raises(DatusException):
            await model._with_retry_async(op, max_retries=2, base_delay=0.0)

    @pytest.mark.asyncio
    async def test_unexpected_exception_propagates(self):
        model = _make_model()

        async def op():
            raise ValueError("unexpected")

        with pytest.raises(ValueError, match="unexpected"):
            await model._with_retry_async(op, max_retries=2, base_delay=0.0)


# ---------------------------------------------------------------------------
# _add_usage_to_action
# ---------------------------------------------------------------------------


class TestAddUsageToAction:
    def test_adds_usage_to_action_with_dict_output(self):
        model = _make_model()
        action = MagicMock(spec=ActionHistory)
        action.output = {"existing_key": "value"}
        usage = {"total_tokens": 100, "input_tokens": 80, "output_tokens": 20}
        model._add_usage_to_action(action, usage)
        assert action.output["usage"] == usage

    def test_adds_usage_when_output_is_none(self):
        model = _make_model()
        action = MagicMock(spec=ActionHistory)
        action.output = None
        usage = {"total_tokens": 50}
        model._add_usage_to_action(action, usage)
        assert action.output["usage"] == usage

    def test_adds_usage_when_output_is_non_dict(self):
        model = _make_model()
        action = MagicMock(spec=ActionHistory)
        action.output = "raw string output"
        usage = {"total_tokens": 30}
        model._add_usage_to_action(action, usage)
        assert action.output["usage"] == usage
        assert action.output["raw_output"] == "raw string output"


# ---------------------------------------------------------------------------
# _distribute_token_usage_to_actions
# ---------------------------------------------------------------------------


class TestDistributeTokenUsageToActions:
    def test_no_actions_does_nothing(self):
        model = _make_model()
        manager = ActionHistoryManager()
        usage = {"total_tokens": 100}
        model._distribute_token_usage_to_actions(manager, usage)
        assert manager.actions == []

    def test_distributes_to_last_assistant_action(self):
        model = _make_model()
        manager = ActionHistoryManager()

        action1 = ActionHistory(
            action_id="a1",
            role=ActionRole.ASSISTANT,
            messages="first",
            action_type="response",
            status=ActionStatus.SUCCESS,
        )
        action2 = ActionHistory(
            action_id="a2",
            role=ActionRole.ASSISTANT,
            messages="second",
            action_type="response",
            status=ActionStatus.SUCCESS,
        )
        manager.add_action(action1)
        manager.add_action(action2)

        usage = {"total_tokens": 200, "input_tokens": 150, "output_tokens": 50}
        model._distribute_token_usage_to_actions(manager, usage)

        # Only the last assistant action should have usage
        assert isinstance(action2.output, dict)
        assert action2.output.get("usage") == usage

    def test_tool_actions_not_modified(self):
        model = _make_model()
        manager = ActionHistoryManager()

        tool_action = ActionHistory(
            action_id="t1",
            role=ActionRole.TOOL,
            messages="tool call",
            action_type="query",
            status=ActionStatus.SUCCESS,
            output={"result": "data"},
        )
        manager.add_action(tool_action)

        usage = {"total_tokens": 100}
        model._distribute_token_usage_to_actions(manager, usage)

        # Tool action should not be modified (no assistant action to add to)
        assert "usage" not in (tool_action.output or {})


# ---------------------------------------------------------------------------
# _extract_and_distribute_token_usage
# ---------------------------------------------------------------------------


class TestExtractAndDistributeTokenUsage:
    @pytest.mark.asyncio
    async def test_no_context_wrapper_logs_warning(self):
        model = _make_model()
        result = MagicMock(spec=[])  # no context_wrapper attribute
        manager = ActionHistoryManager()
        await model._extract_and_distribute_token_usage(result, manager)
        assert not hasattr(result, "context_wrapper")

    @pytest.mark.asyncio
    async def test_extracts_usage_from_context_wrapper(self):
        model = _make_model()

        usage = MagicMock()
        usage.requests = 1
        usage.input_tokens = 100
        usage.output_tokens = 50
        usage.total_tokens = 150
        usage.input_tokens_details = MagicMock()
        usage.input_tokens_details.cached_tokens = 10
        usage.output_tokens_details = MagicMock()
        usage.output_tokens_details.reasoning_tokens = 5

        context_wrapper = MagicMock()
        context_wrapper.usage = usage

        result = MagicMock()
        result.context_wrapper = context_wrapper

        manager = ActionHistoryManager()
        action = ActionHistory(
            action_id="a1",
            role=ActionRole.ASSISTANT,
            messages="text",
            action_type="response",
            status=ActionStatus.SUCCESS,
        )
        manager.add_action(action)

        with patch.object(model, "context_length", return_value=128000):
            await model._extract_and_distribute_token_usage(result, manager)

        assert isinstance(action.output, dict)
        assert action.output["usage"]["total_tokens"] == 150

    @pytest.mark.asyncio
    async def test_handles_exception_gracefully(self):
        model = _make_model()
        result = MagicMock()
        result.context_wrapper = MagicMock()

        def raise_usage_error(_self):
            raise RuntimeError("bad")

        # Make usage access raise
        type(result.context_wrapper).usage = property(raise_usage_error)

        manager = ActionHistoryManager()
        await model._extract_and_distribute_token_usage(result, manager)
        for action in manager.actions:
            assert "usage" not in (action.output or {})


# ---------------------------------------------------------------------------
# _format_tool_result_from_dict
# ---------------------------------------------------------------------------


class TestFormatToolResultFromDict:
    def setup_method(self):
        self.model = _make_model()

    # --- Generic result shapes ---------------------------------------------

    def test_result_is_list(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": [1, 2, 3]}) == "3 items"

    def test_result_is_single_item_list_uses_singular(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": [1]}) == "1 item"

    def test_result_is_int(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": 42}) == "42 rows"

    def test_result_is_dict_with_count(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": {"count": 7}}) == "7 items"

    def test_result_is_dict_without_recognised_keys(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": {"key": "val"}}) == "OK"

    def test_result_is_string(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": "string"}) == "string"

    def test_rows_field_int(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "rows": 10}) == "10 rows"

    def test_items_field(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "items": ["a", "b"]}) == "2 items"

    def test_func_tool_list_envelope(self):
        data = {"success": 1, "result": {"items": [{}, {}, {}], "total": 12, "has_more": True}}
        assert self.model._format_tool_result_from_dict(data) == "3/12 items+"

    def test_func_tool_list_envelope_no_total(self):
        data = {"success": 1, "result": {"items": [{}, {}], "total": None, "has_more": False}}
        assert self.model._format_tool_result_from_dict(data) == "2 items"

    def test_func_tool_list_envelope_total_equal_items(self):
        # Single page: total matches items length; avoid redundant " of N".
        data = {"success": 1, "result": {"items": [{}, {}], "total": 2, "has_more": False}}
        assert self.model._format_tool_result_from_dict(data) == "2 items"

    def test_success_field_only_true(self):
        # success-only dict becomes an OK signal (not a failure).
        assert self.model._format_tool_result_from_dict({"success": True}) == "OK"

    def test_success_field_only_false_is_failure(self):
        assert self.model._format_tool_result_from_dict({"success": False}) == "Failed"

    def test_count_field(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "count": 99}) == "99 items"

    def test_generic_dict(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "anything": "value"}) == "OK"

    # --- Failure prioritisation --------------------------------------------

    def test_failure_with_success_flag_zero(self):
        # Error is clipped to SUMMARY_ERROR_MAX_CHARS (19) chars after "Failed: ".
        data = {"success": 0, "error": "syntax error near SELECT", "result": None}
        assert self.model._format_tool_result_from_dict(data) == "Failed: syntax err…"

    def test_failure_without_error_message(self):
        assert self.model._format_tool_result_from_dict({"success": 0, "result": None}) == "Failed"

    def test_failure_error_truncated(self):
        long_error = "detail: " + ("x" * 300)
        summary = self.model._format_tool_result_from_dict({"success": 0, "error": long_error})
        assert summary.startswith("Failed: ")
        # Error body capped at SUMMARY_ERROR_MAX_CHARS (19) plus the ellipsis marker.
        assert len(summary) <= len("Failed: ") + 20

    def test_failure_takes_priority_over_result_items(self):
        # Even if a "result" with items exists, success=0 forces the failure branch.
        data = {"success": 0, "error": "x", "result": {"items": [1, 2]}}
        assert self.model._format_tool_result_from_dict(data) == "Failed: x"

    def test_empty_result_dict(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": {}}) == "Empty result"

    def test_empty_result_list(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": []}) == "Empty result"

    def test_null_result(self):
        assert self.model._format_tool_result_from_dict({"success": 1, "result": None}) == "Empty result"

    # --- Tool-specific formatters ------------------------------------------

    def test_read_query_uses_original_rows(self):
        # When only ``original_rows`` is present the formatter falls back
        # to the simple "N rows" wording.
        data = {
            "success": 1,
            "result": {"original_rows": 42, "is_compressed": False},
        }
        assert self.model._format_tool_result_from_dict(data, tool_name="read_query") == "42 rows"

    def test_read_query_with_columns_uses_rows_x_cols(self):
        # When columns are inferable the formatter shows ``"rows×cols rows"``
        # to match the CLI compact display so SSE and CLI render identically.
        data = {
            "success": 1,
            "result": {
                "original_rows": 42,
                "column_count": 3,
                "compressed_data": "...",
            },
        }
        assert self.model._format_tool_result_from_dict(data, tool_name="read_query") == "42×3 rows"

    def test_execute_write_uses_row_count(self):
        data = {"success": 1, "result": {"row_count": 5, "sql": "UPDATE t SET x=1"}}
        assert self.model._format_tool_result_from_dict(data, tool_name="execute_write") == "+5 rows"

    def test_execute_ddl_success_message(self):
        data = {"success": 1, "result": {"message": "DDL executed successfully", "sql": "CREATE TABLE t(x INT)"}}
        assert self.model._format_tool_result_from_dict(data, tool_name="execute_ddl") == "DDL OK"

    def test_describe_table_columns(self):
        data = {"success": 1, "result": {"columns": [{"name": "c"}] * 8}}
        assert self.model._format_tool_result_from_dict(data, tool_name="describe_table") == "8 cols"

    def test_load_skill_metadata_name(self):
        # Compact format: "+<skill_name>" clipped to SUMMARY_TEXT_MAX_CHARS.
        data = {"success": 1, "result": {"content": "...", "metadata": {"name": "sql-best-practices"}}}
        assert self.model._format_tool_result_from_dict(data, tool_name="load_skill") == "+sql-best-practices"

    def test_ask_user_content_truncated(self):
        # ask_user wraps the answer in quotes; long content gets clipped at the
        # registry exit, dropping the closing quote.
        data = {"success": 1, "result": {"content": "  How many rows should we keep in the dashboard?  "}}
        summary = self.model._format_tool_result_from_dict(data, tool_name="ask_user")
        assert summary.startswith('"')
        assert len(summary) <= 19

    def test_tool_specific_formatter_falls_back_on_missing_fields(self):
        # read_query without original_rows should degrade gracefully instead of crashing.
        data = {"success": 1, "result": {"compressed_data": "..."}}
        summary = self.model._format_tool_result_from_dict(data, tool_name="read_query")
        assert summary == "OK"


# ---------------------------------------------------------------------------
# _format_tool_result (string version)
# ---------------------------------------------------------------------------


class TestFormatToolResult:
    def setup_method(self):
        self.model = _make_model()

    def test_empty_string_returns_empty_result(self):
        assert self.model._format_tool_result("") == "Empty result"

    def test_none_content_returns_empty_result(self):
        assert self.model._format_tool_result(None) == "Empty result"

    def test_json_dict_delegates_to_from_dict(self):
        result = self.model._format_tool_result('{"success": 1, "result": [1, 2]}')
        assert result == "2 items"

    def test_json_list(self):
        result = self.model._format_tool_result("[1, 2, 3]")
        assert result == "3 items"

    def test_json_scalar_string(self):
        result = self.model._format_tool_result('"hello"')
        assert result == "hello"

    def test_plain_text_short(self):
        result = self.model._format_tool_result("short text")
        assert result == "short text"

    def test_plain_text_long_truncated_to_first_line(self):
        long_text = "x" * 200
        result = self.model._format_tool_result(long_text)
        assert result.endswith("…")
        # First-line cap is 80 chars plus the ellipsis.
        assert len(result) <= 81

    def test_plain_text_multiline_keeps_first_non_empty_line(self):
        assert self.model._format_tool_result("\n  first line  \nsecond line\n") == "first line"

    def test_failure_json_payload(self):
        payload = json.dumps({"success": 0, "error": "bad query", "result": None})
        assert self.model._format_tool_result(payload) == "Failed: bad query"


class TestDetectToolFailure:
    """``_detect_tool_failure`` decides whether the tool output means FAILED/✗.

    Without this, ``read_query('SELECT * FROM does_not_exist')`` still shows a
    green ✓ in the CLI — the Agents SDK does not raise for FuncToolResult
    payloads that report ``success=0`` internally.
    """

    def test_dict_with_success_zero_is_failure(self):
        assert _detect_tool_failure({"success": 0, "error": "no such table", "result": None}) is True

    def test_dict_with_success_false_is_failure(self):
        assert _detect_tool_failure({"success": False, "error": "boom"}) is True

    def test_dict_with_non_empty_error_is_failure(self):
        # Some tools forget to flip ``success``; the error field alone should trip detection.
        assert _detect_tool_failure({"error": "connection refused"}) is True

    def test_dict_with_success_one_is_not_failure(self):
        assert _detect_tool_failure({"success": 1, "result": [1, 2]}) is False

    def test_dict_with_blank_error_is_not_failure(self):
        assert _detect_tool_failure({"success": 1, "error": "  "}) is False

    def test_json_string_failure(self):
        payload = json.dumps({"success": 0, "error": "x"})
        assert _detect_tool_failure(payload) is True

    def test_json_string_success(self):
        payload = json.dumps({"success": 1, "result": {"items": []}})
        assert _detect_tool_failure(payload) is False

    def test_non_json_string_defaults_to_not_failure(self):
        # Plain-text tool outputs are treated as success; we only flip on a
        # structured failure signal.
        assert _detect_tool_failure("ok") is False

    def test_list_payload_ignored(self):
        assert _detect_tool_failure([{"success": 0}]) is False

    def test_empty_inputs_are_not_failure(self):
        assert _detect_tool_failure("") is False
        assert _detect_tool_failure(None) is False


# ---------------------------------------------------------------------------
# model_specs / max_tokens / context_length
# ---------------------------------------------------------------------------


class TestModelSpecsAndTokenLimits:
    @pytest.fixture(autouse=True)
    def _yaml_specs_only(self):
        """Resolve specs from providers.yml alone.

        ``_load_model_specs`` also merges exact IDs from the user's OpenRouter
        cache file, so a developer cache could turn a prefix-match assertion
        into an exact match. Wipe the module-level cache and hide the file.
        """
        import datus.models.openai_compatible as oc

        original = oc._MODEL_SPECS_CACHE
        oc._MODEL_SPECS_CACHE = None
        try:
            with patch("datus.cli.provider_model_catalog.load_cached_model_details", return_value={}):
                yield
        finally:
            oc._MODEL_SPECS_CACHE = original

    def test_exact_match_max_tokens(self):
        cfg = _make_model_config(model="gpt-4o")
        model = _make_model(cfg)
        assert model.max_tokens() == 16384

    @pytest.mark.parametrize("name", ["o3", "o4-mini", "deepseek-reasoner", "deepseek-r1"])
    def test_output_defaults_leave_room_for_requests(self, name):
        from datus.models.request_capacity import ContextCapacityError

        cfg = _make_model_config(model=name)
        model = _make_model(cfg)
        request = {"messages": [{"role": "user", "content": "hello"}]}
        capacity = model.request_capacity()
        assert capacity.input_limit() > 0
        assert model.check_request(request)["max_tokens"] == model.max_tokens()
        assert model.check_request({**request, "max_tokens": 4096})["max_tokens"] == 4096
        expected_error = (
            "OUTPUT_LIMIT_EXCEEDED"
            if capacity.output_ceiling and model.context_length() > capacity.output_ceiling
            else "CONTEXT_LIMIT_EXCEEDED"
        )
        with pytest.raises(ContextCapacityError, match=expected_error):
            model.check_request({**request, "max_tokens": model.context_length()})
        cfg.max_tokens = 4096
        assert model.max_tokens() == 4096 and model.request_capacity().default_output == 4096
        cfg.max_tokens = model.context_length()
        with pytest.raises(ContextCapacityError, match=expected_error):
            model.check_request(request)

    def test_exact_match_context_length(self):
        cfg = _make_model_config(model="gpt-4o")
        model = _make_model(cfg)
        assert model.context_length() == 128000

    def test_prefix_match_max_tokens(self):
        # gpt-4o-mini should match gpt-4o prefix
        cfg = _make_model_config(model="gpt-4o-mini")
        model = _make_model(cfg)
        assert model.max_tokens() == 16384

    def test_prefix_match_context_length(self):
        cfg = _make_model_config(model="kimi-k3-0716-preview")
        model = _make_model(cfg)
        # Should match "kimi-k3" prefix
        assert model.context_length() == 1000000

    def test_unknown_model_has_default_max_tokens(self):
        cfg = _make_model_config(model="unknown-model-xyz")
        model = _make_model(cfg)
        assert model.max_tokens() == 384000

    def test_unknown_model_has_default_context_length(self):
        cfg = _make_model_config(model="unknown-model-xyz")
        model = _make_model(cfg)
        assert model.context_length() == 1048576

    def test_deepseek_chat_specs(self):
        cfg = _make_model_config(model="deepseek-chat")
        model = _make_model(cfg)
        assert model.max_tokens() == 8192
        assert model.context_length() == 65535

    def test_gemini_flash_specs(self):
        cfg = _make_model_config(model="gemini-2.5-flash")
        model = _make_model(cfg)
        assert model.context_length() == 1048576


class TestModelSpecsOpenRouterCacheMerge:
    """Verify resolved metadata supplies both capacity limits."""

    @pytest.fixture(autouse=True)
    def _clear_specs_cache(self):
        """Wipe the module-level spec cache so each test re-executes the loader."""
        import datus.models.openai_compatible as oc

        original = oc._MODEL_SPECS_CACHE
        oc._MODEL_SPECS_CACHE = None
        try:
            yield
        finally:
            oc._MODEL_SPECS_CACHE = original

    def test_cache_context_length_used_when_yaml_has_no_entry(self):
        """Unknown slug in YAML but present in cache — context_length comes from cache."""
        import datus.models.openai_compatible as oc

        with patch(
            "datus.cli.provider_model_catalog.load_cached_model_details",
            return_value={"openai": [{"id": "brand-new-model", "context_length": 777000}]},
        ):
            cfg = _make_model_config(model="brand-new-model")
            model = _make_model(cfg)
            assert model.context_length() == 777000
            # Unknown output limits use the fallback while leaving input headroom.
            assert model.max_tokens() == (777000 - model.request_capacity().margin) // 2
        assert "brand-new-model" in oc._MODEL_SPECS_CACHE
        assert oc._MODEL_SPECS_CACHE["brand-new-model"]["context_length"] == 777000

    def test_catalog_metadata_supersedes_yaml_on_shared_slug(self):
        """Automatically fetched exact metadata supersedes offline defaults."""
        with patch(
            "datus.cli.provider_model_catalog.load_cached_model_details",
            return_value={"openai": [{"id": "gpt-4o", "context_length": 256000, "max_tokens": 8192}]},
        ):
            cfg = _make_model_config(model="gpt-4o")
            model = _make_model(cfg)
            assert model.context_length() == 256000
            assert model.max_tokens() == 8192

    def test_cache_read_error_does_not_break_loader(self):
        """A broken cache layer must not prevent YAML specs from loading."""
        with patch(
            "datus.cli.provider_model_catalog.load_cached_model_details",
            side_effect=RuntimeError("boom"),
        ):
            cfg = _make_model_config(model="gpt-4o")
            model = _make_model(cfg)
            assert model.context_length() == 128000

    def test_cache_entry_without_context_length_is_skipped(self):
        with patch(
            "datus.cli.provider_model_catalog.load_cached_model_details",
            return_value={"openai": [{"id": "only-id-no-ctx"}]},
        ):
            cfg = _make_model_config(model="only-id-no-ctx")
            model = _make_model(cfg)
            assert model.context_length() == 1048576

    def test_lookup_uses_longest_prefix_match(self):
        """A short generic prefix must not preempt a more specific one on the same slug."""
        # Cache injects a deliberately mismatched narrow entry (shorter key wins
        # via insertion order in the old impl; longest-prefix must prefer the
        # longer match).
        with patch(
            "datus.cli.provider_model_catalog.load_cached_model_details",
            return_value={
                "openai": [
                    {"id": "gpt-4o-short", "context_length": 1},
                    {"id": "gpt-4o-short-very-specific", "context_length": 99},
                ]
            },
        ):
            cfg = _make_model_config(model="gpt-4o-short-very-specific-tail")
            model = _make_model(cfg)
            # Must prefer the longer prefix key (99), not the shorter one (1).
            assert model.context_length() == 99


# ---------------------------------------------------------------------------
# token_count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["gpt-4o", "claude-sonnet-4-5", "private-deployment"])
def test_token_count_is_the_same_estimate_for_every_model(name):
    assert _make_model(_make_model_config(model=name)).token_count("hello world") == 4


# ---------------------------------------------------------------------------
# _save_llm_trace
# ---------------------------------------------------------------------------


class TestSaveLlmTrace:
    def test_does_nothing_when_disabled(self, tmp_path):
        cfg = _make_model_config(save_llm_trace=False)
        model = _make_model(cfg)
        with patch("builtins.open") as mock_open:
            model._save_llm_trace("prompt", "response")
        # No file should have been opened — early return before any I/O
        mock_open.assert_not_called()

    def test_does_nothing_when_no_workflow_context(self, tmp_path):
        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)
        # No workflow/current_node attributes on the model
        with patch("builtins.open") as mock_open:
            model._save_llm_trace("prompt", "response")
        mock_open.assert_not_called()

    def test_does_nothing_when_workflow_is_none(self):
        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)
        model.workflow = None
        model.current_node = MagicMock()
        with patch("builtins.open") as mock_open:
            model._save_llm_trace("prompt", "response")
        mock_open.assert_not_called()

    def test_does_nothing_when_current_node_is_none(self):
        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)
        model.workflow = MagicMock()
        model.current_node = None
        with patch("builtins.open") as mock_open:
            model._save_llm_trace("prompt", "response")
        mock_open.assert_not_called()

    def test_saves_trace_file(self, tmp_path):
        import yaml as pyyaml

        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)

        mock_node = MagicMock()
        mock_node.id = "node_001"

        mock_task = MagicMock()
        mock_task.id = "task_001"

        mock_workflow = MagicMock()
        mock_workflow.global_config.trajectory_dir = str(tmp_path)
        mock_workflow.task = mock_task

        model.workflow = mock_workflow
        model.current_node = mock_node

        model._save_llm_trace(
            [
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "user question"},
            ],
            "SELECT 1",
            "reasoning here",
        )

        trace_file = tmp_path / "task_001" / "node_001.yml"
        assert trace_file.exists()

        with open(trace_file, "r") as f:
            data = pyyaml.safe_load(f)

        assert data["system_prompt"] == "system prompt"
        assert data["user_prompt"] == "user question"
        assert data["output_content"] == "SELECT 1"
        assert data["reason_content"] == "reasoning here"

    def test_saves_trace_with_string_prompt(self, tmp_path):
        import yaml as pyyaml

        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)

        mock_node = MagicMock()
        mock_node.id = "node_002"

        mock_task = MagicMock()
        mock_task.id = "task_002"

        mock_workflow = MagicMock()
        mock_workflow.global_config.trajectory_dir = str(tmp_path)
        mock_workflow.task = mock_task

        model.workflow = mock_workflow
        model.current_node = mock_node

        model._save_llm_trace("direct string prompt", "answer")

        trace_file = tmp_path / "task_002" / "node_002.yml"
        assert trace_file.exists()

        with open(trace_file, "r") as f:
            data = pyyaml.safe_load(f)

        assert data["user_prompt"] == "direct string prompt"

    def test_handles_write_error_gracefully(self, tmp_path):
        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)

        mock_node = MagicMock()
        mock_node.id = "node_err"

        mock_task = MagicMock()
        mock_task.id = "task_err"

        mock_workflow = MagicMock()
        mock_workflow.global_config.trajectory_dir = str(tmp_path)
        mock_workflow.task = mock_task

        model.workflow = mock_workflow
        model.current_node = mock_node

        with (
            patch("builtins.open", side_effect=OSError("permission denied")),
            patch("datus.models.openai_compatible.logger") as mock_logger,
        ):
            # Should not raise
            model._save_llm_trace("prompt", "response")

        # The error must be logged (logger.error is called in the except block)
        mock_logger.error.assert_called_once()
        logged_msg = mock_logger.error.call_args[0][0]
        assert "permission denied" in logged_msg

    def test_saves_trace_with_other_prompt_type(self, tmp_path):
        import yaml as pyyaml

        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)

        mock_node = MagicMock()
        mock_node.id = "node_003"

        mock_task = MagicMock()
        mock_task.id = "task_003"

        mock_workflow = MagicMock()
        mock_workflow.global_config.trajectory_dir = str(tmp_path)
        mock_workflow.task = mock_task

        model.workflow = mock_workflow
        model.current_node = mock_node

        # Pass a non-string, non-list prompt
        model._save_llm_trace(12345, "response")

        trace_file = tmp_path / "task_003" / "node_003.yml"
        assert trace_file.exists()

        with open(trace_file, "r") as f:
            data = pyyaml.safe_load(f)
        assert data["user_prompt"] == "12345"

    def test_saves_trace_with_multiple_messages_same_role(self, tmp_path):
        import yaml as pyyaml

        cfg = _make_model_config(save_llm_trace=True)
        model = _make_model(cfg)

        mock_node = MagicMock()
        mock_node.id = "node_004"

        mock_task = MagicMock()
        mock_task.id = "task_004"

        mock_workflow = MagicMock()
        mock_workflow.global_config.trajectory_dir = str(tmp_path)
        mock_workflow.task = mock_task

        model.workflow = mock_workflow
        model.current_node = mock_node

        # Multiple user and system messages
        model._save_llm_trace(
            [
                {"role": "system", "content": "sys1"},
                {"role": "system", "content": "sys2"},
                {"role": "user", "content": "user1"},
                {"role": "assistant", "content": "asst"},  # should be skipped
                {"role": "user", "content": "user2"},
            ],
            "output",
        )

        trace_file = tmp_path / "task_004" / "node_004.yml"
        with open(trace_file, "r") as f:
            data = pyyaml.safe_load(f)

        assert "sys1" in data["system_prompt"]
        assert "sys2" in data["system_prompt"]
        assert "user1" in data["user_prompt"]
        assert "user2" in data["user_prompt"]


# ---------------------------------------------------------------------------
# generate_with_tools_stream (public method routing)
# ---------------------------------------------------------------------------


class TestGenerateWithToolsStream:
    @pytest.mark.asyncio
    async def test_yields_actions_from_internal(self):
        model = _make_model()

        async def _fake_internal(*args, **kwargs):
            yield ActionHistory(
                action_id="s1",
                role=ActionRole.ASSISTANT,
                messages="thinking",
                action_type="response",
                status=ActionStatus.SUCCESS,
            )

        with patch.object(model, "_generate_with_tools_stream_internal", side_effect=_fake_internal):
            actions = []
            async for a in model.generate_with_tools_stream(prompt="test"):
                actions.append(a)

        assert len(actions) == 1
        assert actions[0].action_id == "s1"

    @pytest.mark.asyncio
    async def test_closing_node_stream_waits_for_provider_cleanup(self):
        model = _make_model()
        closed = []

        async def internal(*args, **kwargs):
            try:
                yield ActionHistory.create_action(
                    role=ActionRole.TOOL, action_type="validate_semantic", messages="Repeated failure", input_data={}
                )
            finally:
                closed.append("provider closed")

        with patch.object(model, "_generate_with_tools_stream_internal", side_effect=internal):
            stream = model.generate_with_tools_stream(prompt="test")
            await anext(stream)
            await stream.aclose()
            assert closed == ["provider closed"]

    @pytest.mark.asyncio
    async def test_creates_action_history_manager_if_none(self):
        model = _make_model()

        captured_manager = []

        async def _fake_internal(
            prompt,
            mcp,
            tools,
            instr,
            output_type,
            strict,
            max_turns,
            session,
            ahm,
            hooks,
            interrupt_controller,
            **kwargs,
        ):
            captured_manager.append(ahm)
            return
            yield  # make it an async generator

        with patch.object(model, "_generate_with_tools_stream_internal", side_effect=_fake_internal):
            async for _ in model.generate_with_tools_stream(prompt="test", action_history_manager=None):
                pass

        assert len(captured_manager) == 1
        assert isinstance(captured_manager[0], ActionHistoryManager)


# ---------------------------------------------------------------------------
# _build_agent
# ---------------------------------------------------------------------------


class TestBuildAgent:
    """Tests for _build_agent. We patch Agent to capture kwargs without SDK validation."""

    @pytest.fixture(autouse=True)
    def _permissive_supports_reasoning(self):
        """Default LiteLLM capability check to True so the reasoning-effort
        tests in this class exercise the injection path without depending on
        LiteLLM's built-in model catalog. Individual tests override as needed."""
        with patch("datus.models.openai_compatible.litellm.supports_reasoning", return_value=True):
            yield

    def _call_build_agent(self, model, **kwargs):
        defaults = {
            "instruction": "test",
            "output_type": str,
            "strict_json_schema": True,
            "connected_servers": {},
            "tools": None,
        }
        defaults.update(kwargs)
        with patch("datus.models.openai_compatible.Agent") as MockAgent:
            MockAgent.return_value = MagicMock()
            model._build_agent(**defaults)
            return MockAgent, MockAgent.call_args

    def test_str_output_type_no_schema_wrapping(self):
        model = _make_model()
        _, call_args = self._call_build_agent(model, output_type=str)
        assert call_args[1]["output_type"] is str

    def test_structured_output_wraps_with_schema(self):
        from pydantic import BaseModel

        class MyOutput(BaseModel):
            sql: str

        model = _make_model()
        _, call_args = self._call_build_agent(model, output_type=MyOutput)
        # Should be wrapped in AgentOutputSchema, not the raw type
        assert call_args[1]["output_type"] is not MyOutput

    def test_deepseek_adds_json_keyword_for_structured_output(self):
        from pydantic import BaseModel

        class Out(BaseModel):
            x: int

        cfg = _make_model_config(model="deepseek-chat", model_type="deepseek")
        model = _make_model(cfg)
        model.litellm_adapter.provider = "deepseek"

        _, call_args = self._call_build_agent(model, instruction="Generate output", output_type=Out)
        assert "json" in call_args[1]["instructions"].lower()

    def test_deepseek_no_duplicate_json_keyword(self):
        from pydantic import BaseModel

        class Out(BaseModel):
            x: int

        cfg = _make_model_config(model="deepseek-chat", model_type="deepseek")
        model = _make_model(cfg)
        model.litellm_adapter.provider = "deepseek"

        _, call_args = self._call_build_agent(model, instruction="Return valid JSON output", output_type=Out)
        assert call_args[1]["instructions"] == "Return valid JSON output"

    def test_default_headers_set_as_extra_headers(self):
        cfg = _make_model_config(default_headers={"X-Custom": "value"})
        model = _make_model(cfg)
        _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.extra_headers == {"X-Custom": "value"}

    @pytest.mark.parametrize("provider", ["claude", "anthropic"])
    def test_anthropic_providers_enable_litellm_prompt_caching(self, provider):
        cfg = _make_model_config(model="claude-sonnet-4-6", model_type=provider)
        model = _make_model(cfg)
        model.litellm_adapter.provider = provider
        _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.extra_args["enable_prompt_caching"] is True

    # ``configured_base_url`` rather than ``base_url``: the pytest-base-url plugin (pulled in by
    # pytest-playwright in the nightly environment) owns a session-scoped ``base_url`` fixture, and a
    # parametrized argument of the same name collides with it.
    @pytest.mark.parametrize(
        "model_name,provider,configured_base_url,expected_retention,expected_cache_key",
        [
            ("gpt-6-astra", "openai", None, "24h", True),
            ("gpt-6-astra", "openai", "https://api.openai.com/v1", "24h", True),
            ("gpt-6-astra-2026-09-01", "openai", None, "24h", True),
            ("gpt-5.5", "openai", None, "24h", True),
            ("gpt-4o", "openai", None, None, True),
            ("gpt-7-test", "openai", None, None, True),
            ("gpt-7-test", "openai", "https://api.openai.com/v1", None, True),
            ("future-model", "openai", None, None, True),
            ("gpt-6-astra", "openai", "https://proxy.example.com/v1", None, False),
            ("openai/gpt-6-astra", "openrouter", None, None, False),
        ],
    )
    def test_prompt_cache_settings(
        self, model_name, provider, configured_base_url, expected_retention, expected_cache_key
    ):
        cfg = _make_model_config(model=model_name, model_type=provider, base_url=configured_base_url)
        cfg.max_tokens = 8192
        cfg.context_length = 262144
        model = _make_model(cfg)
        model.litellm_adapter.provider = provider
        _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.prompt_cache_retention == expected_retention
        assert bool((ms.extra_args or {}).get("prompt_cache_key")) == expected_cache_key

    def test_max_tokens_from_model_specs_applied_to_model_settings(self):
        """Streaming/tool path: a model default is bounded by usable context."""
        model = _make_model()
        model.model_config.context_length = 8192
        with patch.object(model, "max_tokens", return_value=4096):
            _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.max_tokens == 3072  # (8192 context - 2048 margin) // 2

    def test_model_settings_use_registered_provider_limit(self):
        """The known provider output limit is explicitly sent and budgeted."""
        model = _make_model()
        model.model_config.context_length = 8192
        with patch.object(model, "max_tokens", return_value=None):
            _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.max_tokens == 3072  # (8192 context - 2048 margin) // 2

    def test_thinking_model_gets_reasoning(self):
        model = _make_model()
        model.litellm_adapter.is_thinking_model = True
        model.litellm_adapter.reasoning_effort_level = "medium"
        _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.reasoning.effort == "medium"

    @pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high"])
    def test_reasoning_effort_level_passthrough(self, effort):
        model = _make_model()
        model.litellm_adapter.is_thinking_model = True
        model.litellm_adapter.reasoning_effort_level = effort
        _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.reasoning.effort == effort

    def test_no_reasoning_when_effort_level_is_none(self):
        model = _make_model()
        model.litellm_adapter.is_thinking_model = False
        model.litellm_adapter.reasoning_effort_level = None
        _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.reasoning is None

    def test_reasoning_injected_when_litellm_reports_true(self):
        model = _make_model()
        model.litellm_adapter.reasoning_effort_level = "high"
        with patch("datus.models.openai_compatible.litellm.supports_reasoning", return_value=True):
            _, call_args = self._call_build_agent(model)
        assert call_args[1]["model_settings"].reasoning.effort == "high"

    def test_reasoning_defaults_to_permissive_when_litellm_raises(self):
        """Unknown providers (e.g. self-hosted proxies) make ``supports_reasoning``
        raise. The gate falls back to permissive so newly released models or
        custom backends are not blocked from trying /effort."""
        model = _make_model()
        model.litellm_adapter.reasoning_effort_level = "medium"
        with patch(
            "datus.models.openai_compatible.litellm.supports_reasoning",
            side_effect=RuntimeError("provider unknown"),
        ):
            _, call_args = self._call_build_agent(model)
        assert call_args[1]["model_settings"].reasoning.effort == "medium"

    def test_temperature_and_top_p_from_config(self):
        cfg = _make_model_config(temperature=0.5, top_p=0.9)
        model = _make_model(cfg)
        _, call_args = self._call_build_agent(model)
        ms = call_args[1]["model_settings"]
        assert ms.temperature == 0.5
        assert ms.top_p == 0.9

    def test_connected_servers_set_as_mcp_servers(self):
        model = _make_model()
        server1 = MagicMock()
        server2 = MagicMock()
        servers = {"s1": server1, "s2": server2}
        _, call_args = self._call_build_agent(model, connected_servers=servers)
        assert call_args[1]["mcp_servers"] == [server1, server2]

    def test_tools_passed_through(self):
        model = _make_model()
        mock_tool = MagicMock()
        _, call_args = self._call_build_agent(model, tools=[mock_tool])
        assert call_args[1]["tools"] == [mock_tool]


# ---------------------------------------------------------------------------
# _extract_usage_info
# ---------------------------------------------------------------------------


class TestExtractUsageInfo:
    def test_uses_sdk_aggregated_cache_write_tokens(self):
        model = _make_model()
        usage = Usage(
            requests=1,
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            input_tokens_details=InputTokensDetails(cached_tokens=11, cache_write_tokens=13),
        )
        usage.add(
            Usage(
                requests=1,
                input_tokens=200,
                output_tokens=20,
                total_tokens=220,
                input_tokens_details=InputTokensDetails(cached_tokens=17, cache_write_tokens=19),
            )
        )

        info = model._extract_usage_info(usage)

        assert info["cache_write_tokens"] == 32
        assert info["cached_tokens"] == 28

    def test_uses_cache_write_tokens_for_official_anthropic(self):
        model = _make_model(_make_model_config(model_type="claude"))
        model.litellm_adapter.provider = "claude"
        usage = Usage(
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            input_tokens_details=InputTokensDetails(cached_tokens=11, cache_write_tokens=13),
        )

        assert model._extract_usage_info(usage)["cache_write_tokens"] == 13

    @pytest.mark.parametrize("configured_base_url", [None, "https://api.anthropic.com"])
    def test_uses_cache_write_tokens_when_openai_config_auto_routes_to_anthropic(self, configured_base_url):
        config = _make_model_config(
            model="claude-sonnet-4-6",
            model_type="openai",
            base_url=configured_base_url,
        )
        model = _make_model(config)
        model.litellm_adapter = LiteLLMAdapter(
            provider=config.type,
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
        )
        usage = Usage(
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            input_tokens_details=InputTokensDetails(cached_tokens=11, cache_write_tokens=13),
        )

        assert model.litellm_adapter.provider == "claude"
        assert model._extract_usage_info(usage)["cache_write_tokens"] == 13

    @pytest.mark.parametrize(
        ("model_type", "configured_base_url"),
        [
            ("glm", "https://open.bigmodel.cn/api/paas/v4"),
            ("kimi", "https://api.moonshot.cn/v1"),
            ("deepseek", "https://api.deepseek.com"),
            ("openai", "https://openrouter.ai/api/v1"),
            ("claude", "https://api.kimi.com/coding"),
        ],
    )
    def test_ignores_cache_write_tokens_from_other_compatible_providers(self, model_type, configured_base_url):
        model = _make_model(_make_model_config(model_type=model_type, base_url=configured_base_url))
        model.litellm_adapter.provider = model_type
        usage = Usage(
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            input_tokens_details=InputTokensDetails(cached_tokens=11, cache_write_tokens=13),
        )

        info = model._extract_usage_info(usage)

        assert info["cache_write_tokens"] == 0
        assert info["cached_tokens"] == 11

    def test_normal_usage(self):
        model = _make_model()
        usage = MagicMock()
        usage.requests = 2
        usage.input_tokens = 100
        usage.output_tokens = 50
        usage.total_tokens = 150
        usage.input_tokens_details = MagicMock()
        usage.input_tokens_details.cached_tokens = 20
        usage.input_tokens_details.cache_write_tokens = 30
        usage.output_tokens_details = MagicMock()
        usage.output_tokens_details.reasoning_tokens = 10
        usage.request_usage_entries = None

        with patch.object(model, "context_length", return_value=128000):
            info = model._extract_usage_info(usage)

        assert info["requests"] == 2
        assert info["input_tokens"] == 100
        assert info["output_tokens"] == 50
        assert info["total_tokens"] == 150
        assert info["cached_tokens"] == 20
        assert info["cache_write_tokens"] == 30
        assert info["reasoning_tokens"] == 10
        assert info["cache_hit_rate"] == round(20 / 100, 3)
        assert info["context_usage_ratio"] == 0
        assert info["last_call_input_tokens"] == 0

    def test_zero_input_tokens_no_division_error(self):
        model = _make_model()
        usage = MagicMock()
        usage.requests = 0
        usage.input_tokens = 0
        usage.output_tokens = 0
        usage.total_tokens = 0
        usage.input_tokens_details = None
        usage.output_tokens_details = None

        with patch.object(model, "context_length", return_value=128000):
            info = model._extract_usage_info(usage)

        assert info["cache_hit_rate"] == 0
        assert info["cached_tokens"] == 0
        assert info["cache_write_tokens"] == 0
        assert info["reasoning_tokens"] == 0

    def test_missing_details_attributes(self):
        model = _make_model()
        usage = MagicMock(spec=["requests", "input_tokens", "output_tokens", "total_tokens"])
        usage.requests = 1
        usage.input_tokens = 50
        usage.output_tokens = 25
        usage.total_tokens = 75

        with patch.object(model, "context_length", return_value=128000):
            info = model._extract_usage_info(usage)

        assert info["cached_tokens"] == 0
        assert info["cache_write_tokens"] == 0
        assert info["reasoning_tokens"] == 0

    def test_unknown_model_context_length_none(self):
        cfg = _make_model_config(model="unknown-model-xyz")
        model = _make_model(cfg)
        usage = MagicMock()
        usage.requests = 1
        usage.input_tokens = 100
        usage.output_tokens = 50
        usage.total_tokens = 150
        usage.input_tokens_details = None
        usage.output_tokens_details = None

        with patch.object(model, "context_length", return_value=None):
            info = model._extract_usage_info(usage)

        assert info["context_usage_ratio"] == 0

    def test_last_call_tokens_from_request_usage_entries(self):
        """The last call's input and output come from the last request_usage_entry."""
        model = _make_model()
        usage = MagicMock()
        usage.requests = 3
        usage.input_tokens = 3000  # Cumulative across all calls
        usage.output_tokens = 500
        usage.total_tokens = 3500
        usage.input_tokens_details = None
        usage.output_tokens_details = None

        # Simulate 3 model calls with increasing input_tokens (context grows)
        entry1 = MagicMock()
        entry1.input_tokens = 800
        entry2 = MagicMock()
        entry2.input_tokens = 1000
        entry3 = MagicMock()
        entry3.input_tokens = 1200  # Last call = real context window usage
        entry3.output_tokens = 90
        usage.request_usage_entries = [entry1, entry2, entry3]

        with patch.object(model, "context_length", return_value=128000):
            info = model._extract_usage_info(usage)

        assert info["last_call_input_tokens"] == 1200
        assert info["last_call_output_tokens"] == 90
        assert info["input_tokens"] == 3000  # Cumulative is unchanged

    def test_last_call_input_tokens_empty_entries(self):
        """last_call_input_tokens should be 0 when request_usage_entries is empty."""
        model = _make_model()
        usage = MagicMock()
        usage.requests = 1
        usage.input_tokens = 500
        usage.output_tokens = 100
        usage.total_tokens = 600
        usage.input_tokens_details = None
        usage.output_tokens_details = None
        usage.request_usage_entries = []

        with patch.object(model, "context_length", return_value=128000):
            info = model._extract_usage_info(usage)

        assert info["last_call_input_tokens"] == 0


# ===========================================================================
# Mid-run input filter (call_model_input_filter) tests
# ===========================================================================


class TestBuildRunConfigInputFilter:
    """Behavioural contract for :meth:`OpenAICompatibleModel._build_run_config`.

    The filter is the load-bearing piece of the mid-run user-insert
    feature: when the user types into the TUI or POSTs to the API while
    the agent is streaming, the filter is what injects that text into the
    next LLM turn within the running ``Runner.run_streamed`` invocation.
    """

    @staticmethod
    def _make_call_data():
        """Build a CallModelData stand-in mirroring what the SDK passes."""
        from agents.run import CallModelData, ModelInputData

        baseline = ModelInputData(
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}],
            instructions="be helpful",
        )
        # CallModelData also carries agent + context; the filter does not
        # read them, so MagicMocks are sufficient.
        return CallModelData(model_data=baseline, agent=MagicMock(), context=None)

    def test_no_queue_still_returns_tool_feedback_config(self):
        """Tool feedback also applies to runs without insertion or compaction."""
        model = _make_model()
        config = model._build_run_config(pending_input_queue=None)
        assert config.tool_not_found_behavior == "return_error_to_model"
        assert config.call_model_input_filter is None

    def test_returns_trace_config_when_trace_context_is_active(self):
        """TraceContext should turn into Agents SDK workflow/group metadata."""
        model = _make_model()
        ctx = TraceContext(
            name="benchmark/baisheng/semantic_model/task-1",
            session_id="benchmark:semantic_model_20260520_054027",
            tags=("benchmark", "task:1"),
            metadata={"task_id": "1"},
        )

        with trace_context(ctx, replace=True):
            rc = model._build_run_config(pending_input_queue=None, agent_name="gen_sql")

        assert rc.workflow_name == "benchmark/baisheng/semantic_model/task-1/gen_sql"
        assert rc.group_id == "benchmark:semantic_model_20260520_054027"
        assert rc.trace_metadata["task_id"] == "1"
        assert rc.trace_metadata["agent_name"] == "gen_sql"

    def test_agents_trace_baggage_uses_current_trace_context(self):
        """Agents SDK traces should receive OTel baggage for exporter processors."""
        observability = _FakeObservabilityManager()
        ctx = TraceContext(
            name="agent/gen_sql_summary",
            session_id="gen_sql_summary_session_ab12cd34",
            user_id="user-1",
            metadata={"source": "cli"},
        )

        with (
            patch("datus.models.openai_compatible.get_observability_manager", return_value=observability),
            trace_context(ctx, replace=True),
            _agents_trace_baggage("gen_sql_summary"),
        ):
            pass

        assert observability.trace_baggage_calls == [
            (
                "agent/gen_sql_summary",
                {
                    "datus.operation": "gen_sql_summary",
                    "datus.run_type": "llm",
                    "datus.trace.name": "agent/gen_sql_summary",
                    "datus.session_id": "gen_sql_summary_session_ab12cd34",
                    "datus.user_id": "user-1",
                    "datus.metadata.source": "cli",
                },
            )
        ]

    @pytest.mark.asyncio
    async def test_filter_appends_queued_items_and_persists_to_session(self):
        """Persist queued user messages in one ordered batch.

        Each drained item also emits a USER ``user_insert`` ActionHistory so
        the TUI and API SSE see the injection live.
        """
        from datus.cli.execution_state import InteractionBroker, PendingInputQueue
        from datus.schemas.action_history import ActionRole

        model = _make_model()
        queue = PendingInputQueue()
        queue.push("Follow-up 1")
        queue.push("Follow-up 2")
        session = MagicMock()
        session.add_items = AsyncMock()
        broker = InteractionBroker()
        broker.reset_queue()

        rc = model._build_run_config(pending_input_queue=queue, session=session, interaction_broker=broker)
        assert rc is not None and rc.call_model_input_filter is not None

        result = await rc.call_model_input_filter(self._make_call_data())

        # Original message preserved; two structured user items appended.
        assert len(result.input) == 3
        for injected, expected in zip(result.input[1:], ["Follow-up 1", "Follow-up 2"]):
            assert injected["type"] == "message"
            assert injected["role"] == "user"
            assert injected["content"][0]["type"] == "input_text"
            assert injected["content"][0]["text"] == expected

        session.add_items.assert_awaited_once_with(result.input[1:])
        # Queue drained.
        assert len(queue) == 0
        # Instructions passed through untouched.
        assert result.instructions == "be helpful"

        # Broker emission: each drained item becomes a USER user_insert
        # ActionHistory in the broker's output queue, in original order.
        emitted = [broker._output_queue.get_nowait() for _ in range(2)]
        assert [a.messages for a in emitted] == ["Follow-up 1", "Follow-up 2"]
        for action in emitted:
            assert action.role == ActionRole.USER
            assert action.action_type == "user_insert"

    @pytest.mark.asyncio
    async def test_filter_returns_unchanged_when_queue_empty(self):
        """Empty queue → filter returns the original model_data verbatim."""
        from datus.cli.execution_state import PendingInputQueue

        model = _make_model()
        queue = PendingInputQueue()
        rc = model._build_run_config(pending_input_queue=queue, session=MagicMock())

        data = self._make_call_data()
        result = await rc.call_model_input_filter(data)

        assert result is data.model_data
        assert len(result.input) == 1

    @pytest.mark.asyncio
    async def test_filter_short_circuits_when_interrupted(self):
        """An interrupted run must not inject pending text — the user
        explicitly cancelled, so leaking the queue into the model would
        contradict intent. ESC also clears the queue elsewhere, but this
        is the safety net inside the filter itself."""
        from datus.cli.execution_state import InterruptController, PendingInputQueue

        model = _make_model()
        queue = PendingInputQueue()
        queue.push("should-not-be-sent")
        controller = InterruptController()
        controller.interrupt()
        session = MagicMock()
        session.add_items = AsyncMock()

        rc = model._build_run_config(
            pending_input_queue=queue,
            session=session,
            interrupt_controller=controller,
        )
        result = await rc.call_model_input_filter(self._make_call_data())

        # Original input unchanged, queue NOT drained, session NOT written.
        assert len(result.input) == 1
        assert len(queue) == 1
        session.add_items.assert_not_called()

    @pytest.mark.asyncio
    async def test_filter_session_write_failure_does_not_abort_run(self):
        """If ``session.add_items`` raises, the filter logs and continues
        — a sqlite hiccup must never kill the entire agent run. The
        in-memory injection still lands so the model sees the message."""
        from datus.cli.execution_state import PendingInputQueue

        model = _make_model()
        queue = PendingInputQueue()
        queue.push("persist me")
        session = MagicMock()
        session.add_items = AsyncMock(side_effect=RuntimeError("disk full"))

        rc = model._build_run_config(pending_input_queue=queue, session=session)
        result = await rc.call_model_input_filter(self._make_call_data())

        # Message still reached the model layer despite session failure.
        assert len(result.input) == 2
        assert result.input[-1]["content"][0]["text"] == "persist me"

    @pytest.mark.asyncio
    async def test_filter_top_level_exception_returns_original(self):
        """A bug inside the filter body must never propagate out of the
        callback — the SDK re-raises filter exceptions and aborts the
        run. We catch-and-return the original model_data so the agent
        continues."""
        model = _make_model()
        # A queue stub whose drain() raises will trigger the outer
        # except, exercising the safety net without monkey-patching the
        # real class.
        broken_queue = MagicMock()
        broken_queue.drain.side_effect = RuntimeError("queue corrupted")

        rc = model._build_run_config(pending_input_queue=broken_queue, session=MagicMock())
        data = self._make_call_data()
        result = await rc.call_model_input_filter(data)

        assert result is data.model_data


class TestClaudeTemperatureSuppression:
    """``temperature`` is never sent to Anthropic, for the whole Claude family.

    Regression: the claude-*-5 family rejects the request outright with
    "`temperature` is deprecated for this model.", so the non-reasoning default
    of 0.7 made those models unusable for EVERY call — plain generation and
    structured output alike. The gate is the routed provider rather than a
    per-model flag so a newly released Claude model works on day one instead of
    400ing until the catalog catches up.
    """

    @staticmethod
    def _mock_resp(content="ok"):
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = content
        resp.choices[0].message.reasoning_content = None
        resp.choices[0].finish_reason = "stop"
        resp.model = "m"
        resp.usage = MagicMock()
        resp.usage.prompt_tokens = 1
        resp.usage.completion_tokens = 1
        resp.usage.total_tokens = 2
        return resp

    def _generate_kwargs(self, provider, model_config=None, **gen_kwargs):
        model = _make_model(model_config)
        model.litellm_adapter.provider = provider
        with patch("datus.models.openai_compatible.litellm.completion", return_value=self._mock_resp()) as mock_lit:
            model.generate("prompt", **gen_kwargs)
        return mock_lit.call_args[1]

    def test_default_is_suppressed_for_claude(self):
        assert "temperature" not in self._generate_kwargs("claude")

    def test_explicit_kwarg_is_suppressed_for_claude(self):
        """No caller-supplied value can make the request valid, so kwargs lose."""
        assert "temperature" not in self._generate_kwargs("claude", temperature=0.5)

    def test_model_config_value_is_suppressed_for_claude(self):
        kwargs = self._generate_kwargs("claude", _make_model_config(temperature=0.3))
        assert "temperature" not in kwargs

    @pytest.mark.parametrize(
        "model_name", ["claude-sonnet-5", "claude-opus-5", "claude-sonnet-4-6", "claude-3-7-sonnet"]
    )
    def test_suppressed_for_every_claude_model(self, model_name):
        """4.x rejects temperature alongside top_p, 5.x rejects it outright —
        the whole family is treated the same."""
        kwargs = self._generate_kwargs("claude", _make_model_config(model=model_name))
        assert "temperature" not in kwargs

    def test_other_providers_keep_the_default(self):
        """Suppression must not bleed into OpenAI/DeepSeek/Kimi/..."""
        assert self._generate_kwargs("openai")["temperature"] == 0.7

    def test_other_providers_keep_an_explicit_value(self):
        assert self._generate_kwargs("deepseek", temperature=0.5)["temperature"] == 0.5

    def test_anthropic_routed_provider_is_suppressed_too(self):
        """``anthropic`` is the documented alias of ``claude`` in
        :class:`LLMProvider`; a request routed under that spelling reaches the
        same endpoint and must lose the same knob."""
        kwargs = self._generate_kwargs("anthropic", _make_model_config(temperature=0.3))
        assert "temperature" not in kwargs
        assert "top_p" not in kwargs

    def test_claude_5_models_are_selectable_from_the_catalog(self):
        """The fix is unreachable through ``/model`` if the catalog omits them."""
        import yaml

        from datus.utils.resource_utils import read_data_file_text

        catalog = yaml.safe_load(read_data_file_text("conf/providers.yml"))
        models = catalog["providers"]["claude"]["models"]
        assert "claude-sonnet-5" in models
        assert "claude-opus-5" in models


class TestAgentSamplingParamSuppression:
    """The Agents-SDK path drops the same knobs the completion path drops.

    Regression: the suppression lived only in ``generate``, so a configured
    ``temperature``/``top_p`` still reached Anthropic through ``ModelSettings``
    on every tool call and streaming request — a claude-*-5 tool call 400ed on
    a parameter the completion path had already learned to drop.
    """

    def _model_settings(self, provider, **config_kwargs):
        model = _make_model(_make_model_config(**config_kwargs))
        model.litellm_adapter.provider = provider
        with patch("datus.models.openai_compatible.Agent") as MockAgent:
            MockAgent.return_value = MagicMock()
            model._build_agent(
                instruction="test",
                output_type=str,
                strict_json_schema=True,
                connected_servers={},
                tools=None,
            )
        return MockAgent.call_args[1]["model_settings"]

    def test_configured_temperature_is_suppressed_for_claude(self):
        assert self._model_settings("claude", temperature=0.3).temperature is None

    def test_configured_top_p_is_suppressed_for_claude(self):
        assert self._model_settings("claude", top_p=0.8).top_p is None

    def test_both_knobs_suppressed_together_for_claude(self):
        settings = self._model_settings("claude", temperature=0.3, top_p=0.8)
        assert settings.temperature is None
        assert settings.top_p is None

    def test_suppressed_for_anthropic_routed_provider(self):
        settings = self._model_settings("anthropic", temperature=0.3, top_p=0.8)
        assert settings.temperature is None
        assert settings.top_p is None

    @pytest.mark.parametrize("model_name", ["claude-sonnet-5", "claude-opus-5", "claude-sonnet-4-6"])
    def test_suppressed_for_every_claude_model(self, model_name):
        settings = self._model_settings("claude", model=model_name, temperature=0.3)
        assert settings.temperature is None

    def test_other_providers_keep_both_knobs(self):
        """Suppression must not bleed into OpenAI/DeepSeek/Kimi/..."""
        settings = self._model_settings("openai", temperature=0.3, top_p=0.8)
        assert settings.temperature == 0.3
        assert settings.top_p == 0.8


@pytest.mark.asyncio
async def test_streamed_tool_error_is_yielded_while_sdk_batch_is_pending(monkeypatch):
    """A completed tool must not wait for the SDK's batched tool-output event."""
    import asyncio
    from types import SimpleNamespace

    from agents import Agent, RunItemStreamEvent, ToolCallItem
    from openai.types.responses import ResponseFunctionToolCall

    model = _make_model()
    agent = Agent(name="test")
    release = asyncio.Event()
    result = SimpleNamespace(is_complete=False, cancel=MagicMock(), final_output="")
    raw_call = ResponseFunctionToolCall(
        type="function_call", name="execute_sql", call_id="sql-fast-error", arguments='{"sql":"SELECT missing"}'
    )
    error = "Unknown column 'missing' in 'on clause'"

    async def sdk_events():
        yield RunItemStreamEvent(name="tool_called", item=ToolCallItem(agent=agent, raw_item=raw_call))
        await agent.hooks.on_tool_end(
            SimpleNamespace(tool_call_id=raw_call.call_id),
            agent,
            SimpleNamespace(name="execute_sql"),
            {"success": 0, "error": error, "result": None},
        )
        await release.wait()
        result.is_complete = True

    result.stream_events = sdk_events
    monkeypatch.setattr(model, "_build_agent", lambda **kwargs: agent)
    monkeypatch.setattr(model, "_build_run_config", lambda **kwargs: None)
    monkeypatch.setattr("datus.models.openai_compatible.Runner.run_streamed", lambda *args, **kwargs: result)
    actions = ActionHistoryManager()
    stream = model._generate_with_tools_stream_internal(
        prompt="test",
        mcp_servers=None,
        tools=None,
        output_type=str,
        strict_json_schema=True,
        instruction="test",
        max_turns=1,
        action_history_manager=actions,
        session=None,
    )
    try:
        start = await asyncio.wait_for(anext(stream), timeout=1)
        assert start.status == ActionStatus.PROCESSING
        completed = await asyncio.wait_for(anext(stream), timeout=1)
        assert completed.status == ActionStatus.FAILED
        assert completed.output["raw_output"]["error"] == error
        assert not release.is_set()
    finally:
        try:
            await stream.aclose()
            result.cancel.assert_called_once()
        finally:
            release.set()
