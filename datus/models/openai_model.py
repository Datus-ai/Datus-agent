# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import asyncio
import json
import os
from typing import Any, Tuple

import httpx
import openai
from openai.types.responses import Response

from datus.configuration.agent_config import ModelConfig
from datus.models.openai_compatible import OpenAICompatibleModel, _set_observability_span_attribute
from datus.models.request_capacity import effective_request, guard_request
from datus.observability.manager import get_observability_manager
from datus.observability.model_call import ModelCall
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


_RESPONSE_PARAMS = {
    "instructions",
    "text",
    "reasoning",
    "store",
    "metadata",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "user",
}
_TRANSPORT_PARAMS = {"timeout", "extra_headers", "extra_query"}
_OUTPUT_ALIASES = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def _invalid_response(detail: str) -> DatusException:
    return DatusException(ErrorCode.MODEL_INVALID_RESPONSE, message_args={"error_detail": detail})


def _validate_output_limit(limit: Any) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 16:
        raise _invalid_response("OpenAI Responses requires max_output_tokens to be an integer >= 16")


def _pop_output_limit(*sources: dict[str, Any]) -> int | None:
    limit = None
    for source in sources:
        for key in _OUTPUT_ALIASES:
            value = source.pop(key, None)
            if value is None:
                continue
            _validate_output_limit(value)
            if limit is not None and limit != value:
                raise _invalid_response("Conflicting max_tokens, max_completion_tokens or max_output_tokens")
            limit = value
    return limit


class OpenAIModel(OpenAICompatibleModel):
    """
    Implementation of the BaseModel for OpenAI's API.
    """

    def __init__(self, model_config: ModelConfig, **kwargs):
        """
        Initialize the OpenAI model.

        Args:
            model_config: Model configuration object
            **kwargs: Additional parameters for the OpenAI API
        """
        super().__init__(model_config, **kwargs)

    def supports_builtin_web_search(self) -> bool:
        # The hosted ``web_search`` tool is ONLY accepted by the OpenAI Responses
        # API. ``get_agents_sdk_model`` routes through ``OpenAIResponsesModel``
        # solely for the canonical ``api.openai.com`` endpoint; a custom base_url
        # (vLLM, OpenRouter relay, Coding Plan proxy, …) uses the
        # ChatCompletions path, which rejects hosted tools with a ``UserError``.
        # Gate on the real route so we never inject ``WebSearchTool`` into a
        # ChatCompletions request — those endpoints use the local Tavily backend.
        return self.litellm_adapter._is_official_openai()

    def supports_builtin_web_fetch(self) -> bool:
        # OpenAI Responses has no hosted fetch tool; web_fetch uses the local backend.
        return False

    def _get_api_key(self) -> str:
        """Get OpenAI API key from config or environment."""
        # A named catalog gateway has already resolved its own credential in AgentConfig.
        provider = self.model_config.provider_name
        if provider and provider != "openai" and not (self.model_config.api_key or "").strip():
            raise ValueError(f"API key required for provider '{provider}'")
        api_key = self.model_config.api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key must be provided or set as OPENAI_API_KEY environment variable")
        return api_key

    def _uses_native_official_openai(self) -> bool:
        return self._is_official_openai_api()

    def _native_openai_model_name(self) -> str:
        return self.model_name.removeprefix("openai/")

    def _build_sync_openai_client(self) -> openai.OpenAI:
        options: dict[str, Any] = {}
        if self.base_url:
            options["base_url"] = self.base_url
        if self.default_headers:
            options["default_headers"] = self.default_headers
        if self.ssl_verify is not None:
            options["http_client"] = httpx.Client(verify=self.ssl_verify)
        return openai.OpenAI(api_key=self.api_key, max_retries=0, **options)

    async def test_connection(self, timeout: float = 10.0) -> Tuple[bool, str]:
        if not self._uses_native_official_openai():
            return await super().test_connection(timeout=timeout)
        try:
            # Leave room for reasoning tokens before the first visible token.
            probe = asyncio.to_thread(self.generate, "hi", max_tokens=256, timeout=timeout)
            response = await asyncio.wait_for(probe, timeout=timeout)
            if not response or not response.strip():
                return False, "Empty response from model"
            return True, ""
        except asyncio.TimeoutError:
            return False, f"Timed out after {timeout}s"
        except Exception as exc:
            return False, str(exc)

    def _native_request(self, messages: list, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        model = self._native_openai_model_name()
        payload: dict[str, Any] = {"model": model, "input": messages, "store": False}
        transport = {key: kwargs.pop(key) for key in _TRANSPORT_PARAMS if kwargs.get(key) is not None}

        # The SDK merges extra_body last. Keep it visible to guard_request and normalize its limits too.
        extra_body = dict(kwargs.pop("extra_body", None) or {})
        limit = _pop_output_limit(kwargs, extra_body)
        if extra_body:
            payload["extra_body"] = extra_body
        if limit is not None:
            payload["max_output_tokens"] = limit
        elif self.model_config.max_tokens is not None:
            _validate_output_limit(self.model_config.max_tokens)

        name = model.lower()
        supports_sampling = name == "gpt-4" or name.startswith(("gpt-3.5", "gpt-4-", "gpt-4o", "gpt-4.1", "chatgpt-4o"))
        for key in ("temperature", "top_p"):
            value = kwargs.pop(key, getattr(self.model_config, key))
            if value is None:
                continue
            if supports_sampling:
                payload[key] = value
            else:
                logger.debug("Suppressing %s for OpenAI Responses model %s", key, model)

        response_format = kwargs.pop("response_format", None)
        if response_format is not None:
            if response_format != {"type": "json_object"} or kwargs.get("text") is not None:
                raise _invalid_response("Only response_format={'type': 'json_object'} without text is supported")
            kwargs["text"] = {"format": response_format}
        verbosity = kwargs.pop("verbosity", None)
        if verbosity is not None:
            kwargs["text"] = {**(kwargs.get("text") or {}), "verbosity": verbosity}

        for key, value in kwargs.items():
            if value is None:
                continue
            if key not in _RESPONSE_PARAMS:
                raise _invalid_response(f"{key} is unsupported by this native OpenAI Responses sync adapter")
            payload[key] = value
        return payload, transport

    def _checked_native_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "max_output_tokens" not in payload:
            capacity = self.request_capacity()
            if capacity.output_source == "default":
                # The synthetic reservation is a local budget, not a published server limit.
                guard_request(capacity, payload)
                return payload
        request = self.check_request(payload, "max_output_tokens")
        _validate_output_limit(request.get("max_output_tokens"))
        return request

    def _native_response_text(self, response: Response, span: Any, endpoint: httpx.URL) -> str:
        status = getattr(response, "status", None)
        content = "" if status == "failed" else getattr(response, "output_text", None) or ""
        refusal = next(
            (
                part.refusal
                for item in getattr(response, "output", None) or []
                if item.type == "message"
                for part in item.content
                if part.type == "refusal" and part.refusal
            ),
            None,
        )
        failure: Exception | None = None
        if status == "failed":
            finish_reason = "failed"
            error = getattr(response, "error", None)
            code = getattr(error, "code", None)
            detail = getattr(error, "message", None) or code or "OpenAI response failed"
            if code in ("server_error", "rate_limit_exceeded"):
                # The retry classifier scans the message for HTTP codes. Keep arbitrary detail
                # in the body so a request ID containing e.g. "401" cannot override the code.
                reason = "server error" if code == "server_error" else "rate limit"
                if code == "rate_limit_exceeded" and any(word in detail.lower() for word in ("quota", "billing")):
                    reason = "rate limit, quota or billing"
                failure = openai.APIError(
                    f"OpenAI response failed ({reason})",
                    request=httpx.Request("POST", str(endpoint)),
                    body=error.model_dump() if hasattr(error, "model_dump") else None,
                )
            else:
                failure = DatusException(ErrorCode.MODEL_API_ERROR, message_args={"error_detail": detail})
        elif status == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
            finish_reason = "length" if reason == "max_output_tokens" else reason or "incomplete"
        elif not content and refusal:
            finish_reason = "content_filter"
            # Exception events are exported even with response capture disabled.
            failure = _invalid_response("OpenAI refused the request")
        else:
            finish_reason = "stop"

        usage = getattr(response, "usage", None)
        _set_observability_span_attribute(span, "llm.finish_reason", finish_reason)
        _set_observability_span_attribute(span, "llm.model_name", getattr(response, "model", None) or self.model_name)
        _set_observability_span_attribute(span, "llm.token_count.prompt", getattr(usage, "input_tokens", None))
        _set_observability_span_attribute(span, "llm.token_count.completion", getattr(usage, "output_tokens", None))
        _set_observability_span_attribute(span, "llm.token_count.total", getattr(usage, "total_tokens", None))
        observability = get_observability_manager()
        if observability.content_enabled("responses"):
            _set_observability_span_attribute(span, "output.value", observability.redact(content or refusal or ""))
            _set_observability_span_attribute(span, "output.mime_type", "text/plain")

        if failure is not None:
            raise failure
        return content

    def _generate_native(self, prompt: Any, kwargs: dict[str, Any]) -> str:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        payload, transport = self._native_request(messages, kwargs)
        observability = get_observability_manager()
        attributes = {
            "datus.operation": "llm.generate",
            "langfuse.observation.type": "generation",
            "openinference.span.kind": "LLM",
            "llm.model_name": self.model_name,
            "llm.provider": "openai",
            "llm.system": "openai",
        }
        if observability.content_enabled("prompts"):
            attributes["input.value"] = json.dumps(observability.redact(messages), default=str)
            attributes["input.mime_type"] = "application/json"

        def generate_once() -> str:
            with (
                observability.span("llm.generate", attributes) as span,
                ModelCall(
                    model=self.model_name, model_impl="openai_responses", protocol="responses", endpoint=client.base_url
                ) as call,
            ):
                call.bind_span(span)
                request = self._checked_native_request(payload)
                call.request(effective_request(request))
                response = client.responses.create(**request, **transport)
                call.response(response)
                content = self._native_response_text(response, span, client.base_url.join("responses"))
                self._save_llm_trace(messages, content, None)
                return content

        with self._build_sync_openai_client() as client:
            return self._with_retry(generate_once, "text generation")

    def _uses_completion_tokens_parameter(self) -> bool:
        """Check if this model uses max_completion_tokens instead of max_tokens.

        OpenAI's reasoning models (o-series) require max_completion_tokens parameter
        instead of the traditional max_tokens parameter.

        Returns:
            True if model uses max_completion_tokens, False if it uses max_tokens
        """
        # O-series reasoning models use max_completion_tokens
        reasoning_model_patterns = ["o1", "o1-", "o2", "o2-", "o3", "o3-", "o4", "o4-"]

        # Also check for gpt-o4 pattern (like gpt-o4-mini)
        if self.model_name.startswith("gpt-o"):
            return True

        return any(self.model_name.startswith(pattern) for pattern in reasoning_model_patterns)

    def generate(self, prompt: Any, enable_thinking: bool | None = None, **kwargs) -> str:
        """Generate response with OpenAI-specific parameter handling.

        Use Responses for official OpenAI calls. Native Chat Completions
        handles reasoning parameters in the shared request dialect.

        Args:
            prompt: The input prompt to send to the model
            enable_thinking: Enable thinking mode for hybrid models (default: uses model_config)
            **kwargs: Additional generation parameters

        Returns:
            The generated text response
        """
        if self._uses_native_official_openai():
            return self._generate_native(prompt, kwargs)

        if self.litellm_adapter.uses_native_chat_completions():
            return super().generate(prompt, enable_thinking, **kwargs)

        # Handle reasoning models (o1, o3, o4-mini, etc.)
        if self._uses_completion_tokens_parameter():
            # Transform max_tokens to max_completion_tokens
            if "max_tokens" in kwargs:
                kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                logger.debug(f"Transformed max_tokens to max_completion_tokens for model {self.model_name}")

            # Remove unsupported parameters for reasoning models
            unsupported_params = [
                "temperature",
                "top_p",
                "presence_penalty",
                "frequency_penalty",
                "logprobs",
                "top_logprobs",
                "logit_bias",
            ]

            removed_params = []
            for param in unsupported_params:
                if param in kwargs:
                    kwargs.pop(param)
                    removed_params.append(param)

            if removed_params:
                logger.debug(f"Removed unsupported parameters for reasoning model {self.model_name}: {removed_params}")

        if self.model_name.startswith("gpt-5"):
            kwargs["temperature"] = 1

        return super().generate(prompt, enable_thinking, **kwargs)
