# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Datus compatibility transport for LiteLLM Chat Completions models."""

from copy import deepcopy
from dataclasses import replace
from typing import Any

import httpx
import litellm
from agents.models.chatcmpl_converter import Converter
from agents.util._json import _to_dump_compatible
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from openai import AsyncOpenAI

from datus.models.chat_completions_model import (
    ChatCompletionsMixin,
    _item_value,
    _stamp_reasoning_endpoint,
    _stamp_reasoning_event,
    normalize_kimi_tool_replay_items,
)
from datus.models.observed_model import ObservedLitellmModel
from datus.models.reasoning_replay import is_kimi_model
from datus.utils.image_content import is_tool_image_user_message, tool_images_as_user_input

__all__ = [
    "DatusLitellmModel",
    "normalize_kimi_tool_replay_items",
    "_stamp_reasoning_endpoint",
    "_stamp_reasoning_event",
]


class _TLSHTTPHandler(AsyncHTTPHandler):
    """Keep an endpoint's TLS policy when LiteLLM recreates its HTTP client."""

    def create_client(self, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["ssl_verify"] = self.ssl_verify
        return super().create_client(**kwargs)


class DatusLitellmModel(ChatCompletionsMixin, ObservedLitellmModel):
    """LiteLLM model with Datus image, reasoning, and provider compatibility."""

    request_ssl_verify: Any = None
    request_max_retries: int | None = None
    _request_handler: Any = None

    async def aclose(self) -> None:
        """Release only the request-local client, never LiteLLM's shared pool."""
        if self._request_handler is not None:
            await self._request_handler.close()
            self._request_handler = None

    async def _fetch_response(
        self,
        system_instructions: Any,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        span: Any,
        tracing: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Fetch through LiteLLM with capacity checks, local options and truncation handling."""
        if is_kimi_model(self.model):
            input = normalize_kimi_tool_replay_items(input)
        after_tool = (
            isinstance(input, (list, tuple))
            and bool(input)
            and _item_value(input[-1], "type") == "function_call_output"
        )
        input = tool_images_as_user_input(input)
        if capacity := getattr(self, "_datus_capacity", None):
            from datus.models.request_capacity import guard_request

            guard_request(
                capacity,
                self.capacity_payload(system_instructions, input, model_settings, tools, output_schema, handoffs),
            )
        # Resolve request policy at the shared HTTP boundary, after capacity
        # and trace serialization. Chat and background callers use this path.
        options = {}
        if tracing.is_disabled():
            options.update({"no-log": True, "success_callback": [], "failure_callback": []})
        if self.request_max_retries is not None:
            options.update(num_retries=self.request_max_retries, max_retries=self.request_max_retries)
        if self.request_ssl_verify is not None:
            timeout = (model_settings.extra_args or {}).get("timeout", 60)
            if self._request_handler is None:
                self._request_handler = _TLSHTTPHandler(timeout=timeout, ssl_verify=self.request_ssl_verify)
            provider = litellm.get_llm_provider(model=self.model)[1]
            client = self._request_handler
            if provider not in {"anthropic", "gemini", "deepseek", "openrouter"}:
                client = AsyncOpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    http_client=self._request_handler.client,
                    max_retries=self.request_max_retries if self.request_max_retries is not None else 2,
                    timeout=timeout,
                )
            options["client"] = client
        if options:
            model_settings = replace(model_settings, extra_args={**(model_settings.extra_args or {}), **options})
        result = await super()._fetch_response(
            system_instructions, input, model_settings, tools, output_schema, handoffs, span, tracing, *args, **kwargs
        )
        return self._observe_stream(result, after_tool)

    def capacity_payload(
        self, system_instructions: Any, input: Any, model_settings: Any, tools: Any, output_schema: Any, handoffs: Any
    ) -> dict:
        """Prepare the same countable request for planning and final validation."""
        messages = Converter.items_to_messages(
            deepcopy(input),
            base_url=self.base_url,
            preserve_thinking_blocks=bool(model_settings.reasoning and model_settings.reasoning.effort),
            preserve_tool_output_all_content=True,
            model=self.model,
            should_replay_reasoning_content=self.should_replay_reasoning_content,
        )
        if any(name in self.model.lower() for name in ("anthropic", "claude", "gemini")):
            messages = self._fix_tool_message_ordering(messages)
        if "gemini" in self.model.lower():
            messages = self._convert_gemini_extra_content_to_provider_specific_fields(messages)
        if system_instructions:
            messages.insert(0, {"role": "system", "content": system_instructions})
        return {
            "messages": _to_dump_compatible(messages),
            "tools": _to_dump_compatible(
                [Converter.tool_to_openai(tool) for tool in tools]
                + [Converter.convert_handoff_tool(handoff) for handoff in handoffs]
            ),
            "response_format": Converter.convert_response_format(output_schema),
            "tool_choice": Converter.convert_tool_choice(model_settings.tool_choice),
            "max_tokens": model_settings.max_tokens,
            "extra_args": model_settings.extra_args,
            "extra_body": model_settings.extra_body,
        }

    def _convert_gemini_extra_content_to_provider_specific_fields(self, messages: list[Any]) -> list[Any]:
        # An image returned by a tool is transported as user content, but does
        # not start a new turn. The SDK otherwise skips the preceding tool
        # call's thought signature when it searches for the last user message.
        conversation = [message for message in messages if not is_tool_image_user_message(message)]
        super()._convert_gemini_extra_content_to_provider_specific_fields(conversation)
        return messages
