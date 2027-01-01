# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for OpenAIModel, QwenModel, KimiModel, GeminiModel.

CI-level: zero external deps, zero network, zero API keys.
"""

import json
from importlib.resources import files
from unittest.mock import Mock, patch

import httpx
import litellm
import pytest
import yaml
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from datus.configuration.agent_config import AgentConfig, ModelConfig
from datus.models.base import LLMBaseModel
from datus.models.openai_model import OpenAIModel
from datus.models.request_capacity import ContextCapacityError
from datus.observability.config import TracingConfig
from datus.observability.manager import get_observability_manager
from datus.utils.exceptions import DatusException, ErrorCode


def _make_model_config(model="gpt-4o", api_key="test-key", base_url=None):
    return ModelConfig(
        type="openai",
        api_key=api_key,
        model=model,
        base_url=base_url,
    )


# ---------------------------------------------------------------------------
# OpenAIModel
# ---------------------------------------------------------------------------


def _response(text="ok", *, refusal=None, **fields):
    part = {"type": "output_text", "text": text, "annotations": []}
    if refusal is not None:
        part = {"type": "refusal", "refusal": refusal}
    return httpx.Response(
        200,
        headers={"x-request-id": "req-native"},
        json={
            "id": "resp-1",
            "object": "response",
            "status": "completed",
            "model": "resolved-model",
            "output": [{"type": "message", "role": "assistant", "content": [part]}],
            "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
            **fields,
        },
    )


@pytest.fixture
def transport(monkeypatch):
    # Keep the SDK, headers, timeout handling and client ownership intact.
    handler = Mock(side_effect=lambda request: _response())
    clients = []
    original_init = httpx.Client.__init__

    def init(client, *args, **kwargs):
        clients.append((client, kwargs.get("verify")))
        original_init(client, *args, **kwargs, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx.Client, "__init__", init)
    handler.clients = clients
    return handler


@pytest.fixture
def generations(monkeypatch):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(get_observability_manager(), "_adapters", [object()])
    yield exporter
    provider.shutdown()


class TestOpenAIModel:
    @pytest.fixture(autouse=True)
    def offline(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr("datus.models.openai_compatible._load_model_specs", lambda: {})
        monkeypatch.setattr(litellm, "model_cost", {})
        monkeypatch.setattr(
            litellm,
            "completion",
            Mock(
                return_value=litellm.ModelResponse(
                    model="legacy", choices=[{"message": {"role": "assistant", "content": "legacy"}}]
                )
            ),
        )

    def _make(self, model_name="gpt-4o", api_key="test-key", **config):
        return OpenAIModel(ModelConfig(type="openai", model=model_name, api_key=api_key, **config))

    def test_get_api_key_from_config(self):
        assert self._make(api_key="my-openai-key").api_key == "my-openai-key"

    def test_get_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        assert self._make(api_key="").api_key == "env-key"

    @pytest.mark.parametrize("key", ["", "   "])
    def test_named_gateway_does_not_borrow_openai_credentials(self, monkeypatch, chat_http, key):
        monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
        with pytest.raises(ValueError, match="gateway"):
            self._make(api_key=key, provider_name="gateway", base_url="https://gateway.example/v1")
        assert not chat_http.requests

    def test_get_api_key_raises_when_missing(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            self._make(api_key="")

    @pytest.mark.parametrize("name", ["gpt-6.3-astra", "claude-opus-5-6", "gemini-4-argon"])
    def test_xindu_catalog_uses_dedicated_key_and_chat(self, tmp_path, monkeypatch, chat_http, name):
        catalog = yaml.safe_load(files("datus").joinpath("conf/providers.yml").read_text(encoding="utf-8"))
        assert name in catalog["providers"]["xindu"]["models"]
        cfg = AgentConfig(nodes={}, home=str(tmp_path), project_root=str(tmp_path), skip_init_dirs=True)
        cfg.set_provider_catalog(catalog)
        monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
        monkeypatch.delenv("XINDU_API_KEY", raising=False)
        assert not cfg.provider_available("xindu")
        with pytest.raises(ValueError, match="xindu"):
            LLMBaseModel.from_config(cfg.resolve_model_ref(f"xindu/{name}"))
        assert not chat_http.requests

        monkeypatch.setenv("XINDU_API_KEY", "dedicated")
        assert cfg.provider_available("xindu")
        model = LLMBaseModel.from_config(cfg.resolve_model_ref(f"xindu/{name}"))
        assert model.generate("prompt", max_tokens=1000) == "done"
        assert len(chat_http.requests) == 1
        request = chat_http.requests[0]
        assert request.url == "https://xindu.xyz/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer dedicated"
        assert chat_http.bodies[0]["model"] == name
        assert cfg.resolve_model_ref("openai/gpt-5.4").api_key == "unrelated"

    @pytest.mark.parametrize("name", ["gpt-6-luna", "gpt-6.1-terra", "openai/gpt-6-luna"])
    def test_native_json(self, transport, name):
        transport.side_effect = [_response('{"answer":42}')]
        result = self._make(name).generate_with_json_output("Give JSON", output_schema={"type": "object"})
        assert result == {"answer": 42}
        transport.assert_called_once()
        request = transport.call_args.args[0]
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert json.loads(request.content) == {
            "model": name.removeprefix("openai/"),
            "input": [{"role": "user", "content": "Give JSON"}],
            "store": False,
            "text": {"format": {"type": "json_object"}},
        }

    def test_visualization_preserves_model_context(self, transport):
        from datus.schemas.visualization import VisualizationInput
        from datus.tools.llms_tools.visualization_tool import VisualizationTool

        chart = {
            "chart_type": "Bar",
            "x_col": "city",
            "y_cols": ["sales"],
            "period": "2026 Q2",
            "filters": ["region = west"],
            "insight": "Reno accounted for exactly 75% of western sales.",
        }
        transport.side_effect = [_response(json.dumps(chart))]
        data = VisualizationInput(data=[{"city": "Reno", "sales": 75}, {"city": "Boise", "sales": 25}])
        result = VisualizationTool(model=self._make("gpt-6-luna")).execute_with_context(
            data, user_question="Compare western city sales for 2026 Q2"
        )
        assert (result.success, result.x_col, result.y_cols) == (True, "city", ["sales"])
        assert (result.period, result.filters, result.insight) == ("2026 Q2", ["region = west"], chart["insight"])
        transport.assert_called_once()
        assert transport.call_args.args[0].url.path == "/v1/responses"

    @pytest.mark.parametrize("model_name", ["o1-mini", "o3-mini", "o4-mini", "gpt-o4-mini"])
    def test_uses_completion_tokens_for_reasoning_models(self, model_name):
        node = self._make(model_name=model_name)
        assert node._uses_completion_tokens_parameter() is True

    def test_does_not_use_completion_tokens_gpt4(self):
        node = self._make(model_name="gpt-4o")
        assert node._uses_completion_tokens_parameter() is False

    @pytest.mark.parametrize("name", ["o1-mini", "gpt-5-turbo", "kimi-k3", "Qwen3.5-397B"])
    def test_custom_endpoint_uses_native_parameters(self, chat_http, name):
        url = "https://vllm.example.com/v1"
        model = self._make(name, base_url=url)
        assert model.generate("prompt", max_tokens=1000, temperature=0.5) == "done"
        params = chat_http.bodies[0]
        assert params["model"] == name
        assert chat_http.requests[0].url == url + "/chat/completions"
        if name in ("o1-mini", "gpt-5-turbo"):
            assert params["max_completion_tokens"] == 1000
            assert "max_tokens" not in params
            assert "temperature" not in params and "top_p" not in params
        else:
            assert params["max_tokens"] == 1000
            assert params["temperature"] == 0.5

    @pytest.mark.parametrize("variable", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
    def test_proxy_environment_selects_chat(self, chat_http, monkeypatch, variable):
        monkeypatch.setenv(variable, "https://relay.example.com/v1")
        model = self._make("gpt-5")
        assert model.generate("prompt") == "done"
        assert chat_http.requests[0].url == "https://relay.example.com/v1/chat/completions"
        assert not model.supports_builtin_web_search()
        assert model._default_prompt_cache_key("chat") is None
        assert model._default_prompt_cache_retention() is None

    @pytest.mark.parametrize("name", ["gemini/gemini-2.5-pro", "anthropic/claude-sonnet-4"])
    @pytest.mark.parametrize("endpoint", [None, "https://relay.example.com/v1"])
    def test_other_providers_preserve_litellm(self, transport, name, endpoint):
        model = self._make(name, enable_thinking=True, base_url=endpoint)
        assert model.generate("prompt") == "legacy"
        assert litellm.completion.call_args.kwargs["model"] == name
        assert litellm.completion.call_args.kwargs.get("api_base") == endpoint
        transport.assert_not_called()

    def test_generate_defers_thinking_default_to_model_config(self):
        node = self._make("kimi-k3", enable_thinking=True)
        with patch(
            "datus.models.openai_compatible.OpenAICompatibleModel.generate", return_value="reasoning"
        ) as mock_gen:
            node.generate("prompt")
        assert mock_gen.call_args.args[1] is None

    @pytest.mark.parametrize("alias", ["max_tokens", "max_completion_tokens", "max_output_tokens"])
    def test_native_output_override(self, transport, alias):
        model = self._make("gpt-6-luna", max_tokens=10)
        model.generate("hi", **{alias: 16})
        body = json.loads(transport.call_args.args[0].content)
        assert body["max_output_tokens"] == 16
        assert "max_tokens" not in body and "max_completion_tokens" not in body

    def test_configured_and_matching_limits(self, transport):
        model = self._make(max_tokens=72)
        model.generate("hi", max_tokens=None)
        model.generate("hi", max_tokens=48, max_output_tokens=48, max_completion_tokens=None)
        assert [json.loads(call.args[0].content)["max_output_tokens"] for call in transport.call_args_list] == [72, 48]

    @pytest.mark.parametrize("limit", [True, False, 0, -1, 15])
    @pytest.mark.parametrize("configured", [True, False])
    def test_reject_invalid_output_before_http(self, transport, configured, limit):
        model = self._make()
        if configured:
            model.model_config.max_tokens = limit
        with pytest.raises(DatusException) as exc:
            model.generate("hi", max_output_tokens=None if configured else limit)
        assert exc.value.code == ErrorCode.MODEL_INVALID_RESPONSE
        transport.assert_not_called()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_tokens": 32, "max_completion_tokens": 64},
            {"max_output_tokens": 64, "max_tokens": 32},
            {"max_tokens": 32, "extra_body": {"max_output_tokens": 15}},
            {"response_format": {"type": "json_schema"}},
            {"response_format": {"type": "json_object"}, "text": {"format": {"type": "text"}}},
        ],
    )
    def test_invalid_native_arguments(self, transport, kwargs):
        with pytest.raises(DatusException) as exc:
            self._make().generate("hi", **kwargs)
        assert exc.value.code == ErrorCode.MODEL_INVALID_RESPONSE
        transport.assert_not_called()

    def test_catalog_limit_below_minimum(self, transport, monkeypatch):
        monkeypatch.setattr(litellm, "model_cost", {"gpt-4o": {"max_output_tokens": 8}})
        with pytest.raises(DatusException) as exc:
            self._make().generate("hi")
        assert exc.value.code == ErrorCode.MODEL_INVALID_RESPONSE
        transport.assert_not_called()

    @pytest.mark.asyncio
    async def test_official_probe(self, transport):
        transport.side_effect = [_response("hello"), _response("  ")]
        model = self._make("o3")
        assert await model.test_connection(timeout=3.5) == (True, "")
        request = transport.call_args.args[0]
        body = json.loads(request.content)
        assert body["input"] == [{"role": "user", "content": "hi"}]
        assert body["max_output_tokens"] == 256
        assert request.extensions["timeout"]["read"] == 3.5
        assert await model.test_connection() == (False, "Empty response from model")

    @pytest.mark.asyncio
    async def test_custom_connection_probe(self, chat_http):
        model = self._make(base_url="https://vllm.example.com")
        assert await model.test_connection() == (True, "")
        assert chat_http.bodies[0]["max_tokens"] == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "detail"), [(TimeoutError(), "Timed out after 2.0s"), (ValueError("bad"), "bad")]
    )
    async def test_probe_errors(self, error, detail):
        model = self._make()
        with patch.object(model, "generate", side_effect=error):
            assert await model.test_connection(2.0) == (False, detail)

    @pytest.mark.parametrize(
        "name", ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4.1-mini", "chatgpt-4o-latest"]
    )
    def test_legacy_sampling_precedence(self, transport, name):
        model = self._make(name, temperature=0.4, top_p=0.8)
        model.generate("hi")
        model.generate("hi", temperature=0, top_p=0.5)
        model.generate("hi", temperature=None, top_p=None)
        configured, explicit, omitted = [json.loads(call.args[0].content) for call in transport.call_args_list]
        assert (configured["temperature"], configured["top_p"]) == (0.4, 0.8)
        assert (explicit["temperature"], explicit["top_p"]) == (0, 0.5)
        assert "temperature" not in omitted and "top_p" not in omitted

    @pytest.mark.parametrize("name", ["gpt-5-mini", "gpt-6-luna", "o3", "gpt-o4-mini", "future-model"])
    def test_sampling_suppressed(self, transport, name):
        self._make(name).generate("hi")
        self._make(name, temperature=0.8).generate("hi", top_p=0.5, temperature=0.3)
        for call in transport.call_args_list:
            body = json.loads(call.args[0].content)
            assert "temperature" not in body and "top_p" not in body

    @pytest.mark.parametrize(
        "name", ["presence_penalty", "frequency_penalty", "logprobs", "top_logprobs", "logit_bias", "n", "seed", "stop"]
    )
    def test_unsupported_native_kwargs(self, transport, name):
        with pytest.raises(DatusException, match=name) as exc:
            self._make("o3").generate("hi", **{name: 0})
        assert exc.value.code == ErrorCode.MODEL_INVALID_RESPONSE
        transport.assert_not_called()

    def test_request_options_and_client_lifecycle(self, transport, monkeypatch):
        monkeypatch.setenv("SSL_VERIFY", "true")
        model = self._make(base_url="https://api.openai.com/v1", ssl_verify=False, default_headers={"X-App": "datus"})
        messages = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "hi"}]
        options = dict(
            instructions="reply",
            reasoning={"effort": "low"},
            store=True,
            metadata={"tag": "a"},
            service_tier="auto",
            safety_identifier="s",
            prompt_cache_key="key",
            prompt_cache_retention="24h",
            user="tester",
        )
        model.generate(
            messages,
            timeout=4,
            extra_headers={"X-Call": "sync"},
            extra_query={"trace": "1"},
            extra_body={"custom": True},
            verbosity="low",
            text={"format": {"type": "text"}},
            stop=None,
            **options,
        )
        request = transport.call_args.args[0]
        assert request.headers["X-App"] == "datus" and request.headers["X-Call"] == "sync"
        assert request.url.params["trace"] == "1"
        assert request.extensions["timeout"]["read"] == 4
        assert json.loads(request.content) == {
            "model": "gpt-4o",
            "input": messages,
            "text": {"format": {"type": "text"}, "verbosity": "low"},
            "custom": True,
            **options,
        }
        ((client, verify),) = transport.clients
        assert verify is False and client.is_closed

    def test_rate_limit_retries_once_per_model_call(self, transport, generations):
        transport.side_effect = [
            httpx.Response(429, headers={"x-request-id": "req-busy"}, json={"error": {"message": "Rate limit"}}),
            _response(),
        ]
        with patch("datus.models.openai_compatible.time.sleep") as sleep:
            assert self._make().generate("hi") == "ok"
        sleep.assert_called_once()
        assert transport.call_count == 2
        ((client, _),) = transport.clients
        assert client.is_closed
        first, second = [span.attributes for span in generations.get_finished_spans()]
        assert first["datus.llm.model_call_id"] != second["datus.llm.model_call_id"]
        assert first["datus.llm.status"] == "error" and second["datus.llm.status"] == "success"
        assert first["datus.llm.remote_correlation_id"] == "req-busy"
        assert second["datus.llm.remote_correlation_id"] == "req-native"

    @pytest.mark.parametrize("code", ["server_error", "rate_limit_exceeded"])
    def test_failed_response_retries_with_distinct_model_calls(self, transport, generations, monkeypatch, code):
        config = TracingConfig.from_dict({"capture_content": True})
        monkeypatch.setattr(get_observability_manager(), "_tracing_config", config)
        transport.side_effect = [
            _response("", status="failed", error={"code": code, "message": "upstream glitch"}),
            _response(),
        ]
        with patch("datus.models.openai_compatible.time.sleep") as sleep:
            assert self._make().generate("hi") == "ok"
        sleep.assert_called_once()
        assert transport.call_count == 2
        first, second = [span.attributes for span in generations.get_finished_spans()]
        assert first["datus.llm.model_call_id"] != second["datus.llm.model_call_id"]
        assert first["datus.llm.status"] == "error" and second["datus.llm.status"] == "success"
        assert first["llm.finish_reason"] == "failed" and second["llm.finish_reason"] == "stop"
        assert first["llm.model_name"] == "resolved-model"
        assert first["llm.token_count.prompt"] == 11 and first["llm.token_count.completion"] == 4
        assert first["llm.token_count.total"] == 15
        assert first["output.value"] == "" and second["output.value"] == "ok"

    @pytest.mark.parametrize("detail", ["upstream glitch", "upstream glitch (request req_401a)"])
    @pytest.mark.parametrize(
        ("code", "expected"),
        [("server_error", ErrorCode.MODEL_API_ERROR), ("rate_limit_exceeded", ErrorCode.MODEL_RATE_LIMIT)],
    )
    def test_failed_response_exhausts_retry_budget(self, transport, code, expected, detail):
        transport.side_effect = [
            _response("", status="failed", error={"code": code, "message": detail}) for _ in range(4)
        ]
        with patch("datus.models.openai_compatible.time.sleep") as sleep, pytest.raises(DatusException) as exc:
            self._make().generate("hi")
        assert exc.value.code == expected
        assert transport.call_count == 4 and sleep.call_count == 3
        ((client, _),) = transport.clients
        assert client.is_closed

    @pytest.mark.parametrize(
        ("failure", "code"),
        [
            (httpx.Response(401, json={"error": {"message": "Unauthorized"}}), ErrorCode.MODEL_AUTHENTICATION_ERROR),
            (httpx.Response(429, json={"error": {"message": "insufficient_quota"}}), ErrorCode.MODEL_QUOTA_EXCEEDED),
            (httpx.ConnectError("CERTIFICATE_VERIFY_FAILED"), ErrorCode.MODEL_SSL_CERT_ERROR),
        ],
    )
    def test_terminal_failure_closes_client(self, transport, generations, failure, code):
        transport.side_effect = [failure]
        with pytest.raises(DatusException) as exc:
            self._make().generate("hi")
        assert exc.value.code == code
        transport.assert_called_once()
        ((client, _),) = transport.clients
        assert client.is_closed
        (span,) = generations.get_finished_spans()
        assert span.attributes["datus.llm.status"] == "error"

    @pytest.mark.parametrize("output", [None, 1024])
    def test_no_room_for_input_is_terminal(self, transport, generations, output):
        with pytest.raises(ContextCapacityError, match="CONTEXT_LIMIT_EXCEEDED"):
            self._make(context_length=2048).generate("hi", max_tokens=output)
        transport.assert_not_called()
        (span,) = generations.get_finished_spans()
        assert span.attributes["datus.llm.error_type"] == "ContextCapacityError"

    @pytest.mark.parametrize(
        ("reason", "finish"),
        [("max_output_tokens", "length"), ("content_filter", "content_filter"), (None, "incomplete")],
    )
    def test_incomplete_preserves_partial_text(self, transport, generations, reason, finish):
        transport.side_effect = [_response("partial", status="incomplete", incomplete_details={"reason": reason})]
        assert self._make().generate("hi") == "partial"
        (span,) = generations.get_finished_spans()
        assert span.attributes["llm.finish_reason"] == finish

    @pytest.mark.parametrize(
        ("response", "finish", "code"),
        [
            (
                _response("", status="failed", error={"message": "invalid input", "code": "invalid_prompt"}),
                "failed",
                ErrorCode.MODEL_API_ERROR,
            ),
            (
                _response("", status="failed", error={"message": "quota exhausted", "code": "rate_limit_exceeded"}),
                "failed",
                ErrorCode.MODEL_QUOTA_EXCEEDED,
            ),
            (
                _response("", status="failed", error={"message": "Check billing", "code": "rate_limit_exceeded"}),
                "failed",
                ErrorCode.MODEL_QUOTA_EXCEEDED,
            ),
            (_response("", status="failed", error={"message": "server error"}), "failed", ErrorCode.MODEL_API_ERROR),
            (_response(refusal="Cannot comply"), "content_filter", ErrorCode.MODEL_INVALID_RESPONSE),
        ],
    )
    def test_response_error_records_finish_before_raising(self, transport, generations, response, finish, code):
        transport.side_effect = [response]
        with patch("datus.models.openai_compatible.time.sleep") as sleep, pytest.raises(DatusException) as exc:
            self._make().generate("hi")
        assert exc.value.code == code
        sleep.assert_not_called()
        transport.assert_called_once()
        (span,) = generations.get_finished_spans()
        assert span.attributes["llm.finish_reason"] == finish
        assert span.attributes["llm.model_name"] == "resolved-model"
        assert span.attributes["llm.token_count.total"] == 15
        assert span.attributes["datus.llm.status"] == "error"

    @pytest.mark.parametrize("capture", [False, True])
    def test_refusal_text_respects_capture_including_exception_events(
        self, transport, generations, monkeypatch, capture
    ):
        config = TracingConfig.from_dict({"capture_content": capture, "redact": {"patterns": ["sensitive"]}})
        monkeypatch.setattr(get_observability_manager(), "_tracing_config", config)
        transport.side_effect = [_response(refusal="Declined sensitive question")]
        with pytest.raises(DatusException) as exc:
            self._make().generate("hi")
        assert exc.value.code == ErrorCode.MODEL_INVALID_RESPONSE
        (span,) = generations.get_finished_spans()
        assert "Declined sensitive question" not in span.to_json()
        if capture:
            assert span.attributes["output.value"] == "Declined [REDACTED] question"
        else:
            assert "output.value" not in span.attributes

    @pytest.mark.parametrize(("prompts", "responses"), [(True, False), (False, True), (False, False)])
    def test_generation_metadata_and_redaction(self, transport, generations, monkeypatch, prompts, responses):
        config = TracingConfig.from_dict(
            {"capture": {"prompts": prompts, "responses": responses}, "redact": {"patterns": ["private"]}}
        )
        monkeypatch.setattr(get_observability_manager(), "_tracing_config", config)
        transport.side_effect = [_response("private output")]
        model = self._make("gpt-6-luna")
        with patch.object(model, "_save_llm_trace") as save:
            assert model.generate("private input", store=None) == "private output"
        save.assert_called_once_with([{"role": "user", "content": "private input"}], "private output", None)
        body = json.loads(transport.call_args.args[0].content)
        assert "max_output_tokens" not in body and body["store"] is False
        (span,) = generations.get_finished_spans()
        assert span.name == "llm.generate"
        attrs = span.attributes
        assert attrs["llm.finish_reason"] == "stop"
        assert attrs["llm.provider"] == attrs["llm.system"] == "openai"
        assert attrs["datus.llm.model_impl"] == "openai_responses"
        assert attrs["datus.llm.protocol"] == "responses"
        assert attrs["datus.llm.remote_correlation_id"] == "req-native"
        assert attrs["datus.llm.capacity_output_source"] == "default"
        assert attrs["datus.llm.capacity_max_output_tokens"] == 384000
        assert [attrs[f"llm.token_count.{field}"] for field in ("prompt", "completion", "total")] == [11, 4, 15]
        assert [attrs[f"datus.llm.{field}_tokens"] for field in ("input", "output", "total")] == [11, 4, 15]
        assert "private" not in span.to_json()
        if prompts:
            assert json.loads(attrs["input.value"])[0]["content"] == "[REDACTED] input"
            assert attrs["input.mime_type"] == "application/json"
        else:
            assert "input.value" not in attrs and "input.mime_type" not in attrs
        if responses:
            assert attrs["output.value"] == "[REDACTED] output"
            assert attrs["output.mime_type"] == "text/plain"
        else:
            assert "output.value" not in attrs and "output.mime_type" not in attrs


# ---------------------------------------------------------------------------
# QwenModel
# ---------------------------------------------------------------------------


class TestQwenModel:
    def _make(self, api_key="test-qwen-key", base_url=None):
        from datus.models.qwen_model import QwenModel

        config = _make_model_config(model="qwen-max", api_key=api_key, base_url=base_url)
        with patch("datus.models.openai_compatible.OpenAICompatibleModel.__init__", return_value=None):
            instance = QwenModel.__new__(QwenModel)
            instance.model_config = config
        return instance

    def test_get_api_key_from_config(self):
        node = self._make(api_key="my-qwen-key")
        assert node._get_api_key() == "my-qwen-key"

    def test_get_api_key_from_env(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.setenv("QWEN_API_KEY", "env-qwen-key")
        assert node._get_api_key() == "env-qwen-key"

    def test_get_api_key_raises_when_missing(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.delenv("QWEN_API_KEY", raising=False)
        with pytest.raises(ValueError, match="QWEN_API_KEY"):
            node._get_api_key()

    def test_get_base_url_default(self):
        node = self._make(base_url=None)
        url = node._get_base_url()
        assert "aliyuncs.com" in url

    def test_get_base_url_custom(self):
        node = self._make(base_url="https://custom.api.example.com/v1")
        assert node._get_base_url() == "https://custom.api.example.com/v1"


# ---------------------------------------------------------------------------
# KimiModel
# ---------------------------------------------------------------------------


class TestKimiModel:
    def _make(self, api_key="test-kimi-key", base_url=None):
        from datus.models.kimi_model import KimiModel

        config = _make_model_config(model="moonshot-v1", api_key=api_key, base_url=base_url)
        with patch("datus.models.openai_compatible.OpenAICompatibleModel.__init__", return_value=None):
            instance = KimiModel.__new__(KimiModel)
            instance.model_config = config
            instance.model_name = "moonshot-v1"
            instance.base_url = None
        return instance

    def test_get_api_key_from_config(self):
        node = self._make(api_key="my-kimi-key")
        assert node._get_api_key() == "my-kimi-key"

    def test_get_api_key_from_env(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.setenv("KIMI_API_KEY", "env-kimi-key")
        assert node._get_api_key() == "env-kimi-key"

    def test_get_api_key_raises_when_missing(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.delenv("KIMI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="Kimi API key"):
            node._get_api_key()

    def test_get_base_url_default(self, monkeypatch):
        node = self._make(base_url=None)
        monkeypatch.delenv("KIMI_API_BASE", raising=False)
        url = node._get_base_url()
        assert "moonshot.cn" in url

    def test_get_base_url_from_env(self, monkeypatch):
        node = self._make(base_url=None)
        monkeypatch.setenv("KIMI_API_BASE", "https://custom-kimi.example.com/v1")
        url = node._get_base_url()
        assert "custom-kimi" in url

    def test_get_base_url_custom(self):
        node = self._make(base_url="https://my-kimi.example.com/v1")
        assert node._get_base_url() == "https://my-kimi.example.com/v1"


# ---------------------------------------------------------------------------
# GeminiModel
# ---------------------------------------------------------------------------


class TestGeminiModel:
    def _make(self, api_key="test-gemini-key", base_url=None):
        from datus.models.gemini_model import GeminiModel

        config = _make_model_config(model="gemini-2.0-flash", api_key=api_key, base_url=base_url)
        with patch("datus.models.openai_compatible.OpenAICompatibleModel.__init__", return_value=None):
            instance = GeminiModel.__new__(GeminiModel)
            instance.model_config = config
            instance.model_name = "gemini-2.0-flash"
        return instance

    def test_get_api_key_from_config(self):
        node = self._make(api_key="my-gemini-key")
        assert node._get_api_key() == "my-gemini-key"

    def test_get_api_key_from_env(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
        assert node._get_api_key() == "env-gemini-key"

    def test_get_api_key_raises_when_missing(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="Gemini API key"):
            node._get_api_key()

    def test_get_base_url_returns_config_value(self):
        node = self._make(base_url="https://my-gemini.example.com/v1")
        assert node._get_base_url() == "https://my-gemini.example.com/v1"

    def test_get_base_url_returns_none_when_not_configured(self):
        node = self._make(base_url=None)
        assert node._get_base_url() is None

    def test_model_specs_contains_gemini_models(self):
        node = self._make()
        specs = node.model_specs
        assert "gemini-2.0-flash" in specs
        assert "gemini-2.5-pro" in specs
        assert "context_length" in specs["gemini-2.0-flash"]
        assert "max_tokens" in specs["gemini-2.0-flash"]


# ---------------------------------------------------------------------------
# OpenRouterModel
# ---------------------------------------------------------------------------


class TestOpenRouterModel:
    def _make(self, api_key="test-openrouter-key", base_url=None):
        from datus.models.openrouter_model import OpenRouterModel

        config = ModelConfig(
            type="openrouter",
            api_key=api_key,
            model="anthropic/claude-sonnet-4",
            base_url=base_url,
        )
        with patch("datus.models.openai_compatible.OpenAICompatibleModel.__init__", return_value=None):
            instance = OpenRouterModel.__new__(OpenRouterModel)
            instance.model_config = config
            instance.model_name = "anthropic/claude-sonnet-4"
        return instance

    def test_get_api_key_from_config(self):
        node = self._make(api_key="sk-or-config-key")
        assert node._get_api_key() == "sk-or-config-key"

    def test_get_api_key_from_env(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env-key")
        assert node._get_api_key() == "sk-or-env-key"

    def test_get_api_key_raises_when_missing(self, monkeypatch):
        from datus.utils.exceptions import DatusException, ErrorCode

        node = self._make(api_key="")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(DatusException) as exc_info:
            node._get_api_key()
        assert exc_info.value.code == ErrorCode.COMMON_ENV

    def test_get_base_url_returns_config_value(self):
        node = self._make(base_url="https://custom.openrouter.ai/api/v1")
        assert node._get_base_url() == "https://custom.openrouter.ai/api/v1"

    def test_get_base_url_defaults_to_openrouter(self):
        node = self._make(base_url=None)
        assert node._get_base_url() == "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------------------
# MiniMaxModel
# ---------------------------------------------------------------------------


class TestMiniMaxModel:
    def _make(self, api_key="test-minimax-key", base_url=None):
        from datus.models.minimax_model import MiniMaxModel

        config = _make_model_config(model="MiniMax-M2.7", api_key=api_key, base_url=base_url)
        with patch("datus.models.openai_compatible.OpenAICompatibleModel.__init__", return_value=None):
            instance = MiniMaxModel.__new__(MiniMaxModel)
            instance.model_config = config
            instance.model_name = "MiniMax-M2.7"
        return instance

    def test_get_api_key_from_config(self):
        node = self._make(api_key="my-minimax-key")
        assert node._get_api_key() == "my-minimax-key"

    def test_get_api_key_from_env(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.setenv("MINIMAX_API_KEY", "env-minimax-key")
        assert node._get_api_key() == "env-minimax-key"

    def test_get_api_key_raises_when_missing(self, monkeypatch):
        from datus.utils.exceptions import DatusException, ErrorCode

        node = self._make(api_key="")
        monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
        with pytest.raises(DatusException) as exc_info:
            node._get_api_key()
        assert exc_info.value.code == ErrorCode.COMMON_ENV

    def test_get_base_url_default(self, monkeypatch):
        node = self._make(base_url=None)
        monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
        assert "minimaxi.com" in node._get_base_url()

    def test_get_base_url_custom(self):
        node = self._make(base_url="https://my-minimax.example.com/v1")
        assert node._get_base_url() == "https://my-minimax.example.com/v1"


# ---------------------------------------------------------------------------
# GLMModel
# ---------------------------------------------------------------------------


class TestGLMModel:
    def _make(self, api_key="test-glm-key", base_url=None):
        from datus.models.glm_model import GLMModel

        config = _make_model_config(model="glm-5", api_key=api_key, base_url=base_url)
        with patch("datus.models.openai_compatible.OpenAICompatibleModel.__init__", return_value=None):
            instance = GLMModel.__new__(GLMModel)
            instance.model_config = config
            instance.model_name = "glm-5"
        return instance

    def test_get_api_key_from_config(self):
        node = self._make(api_key="my-glm-key")
        assert node._get_api_key() == "my-glm-key"

    def test_get_api_key_from_env(self, monkeypatch):
        node = self._make(api_key="")
        monkeypatch.setenv("GLM_API_KEY", "env-glm-key")
        assert node._get_api_key() == "env-glm-key"

    def test_get_api_key_raises_when_missing(self, monkeypatch):
        from datus.utils.exceptions import DatusException, ErrorCode

        node = self._make(api_key="")
        monkeypatch.delenv("GLM_API_KEY", raising=False)
        with pytest.raises(DatusException) as exc_info:
            node._get_api_key()
        assert exc_info.value.code == ErrorCode.COMMON_ENV

    def test_get_base_url_default(self, monkeypatch):
        node = self._make(base_url=None)
        monkeypatch.delenv("GLM_API_BASE", raising=False)
        assert "bigmodel.cn" in node._get_base_url()

    def test_get_base_url_custom(self):
        node = self._make(base_url="https://my-glm.example.com/v4")
        assert node._get_base_url() == "https://my-glm.example.com/v4"
