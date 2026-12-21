# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Datus compatibility transport for LiteLLM Chat Completions models."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from copy import deepcopy
from dataclasses import replace
from typing import Any

import httpx
import litellm
from agents.exceptions import ModelBehaviorError
from agents.models.chatcmpl_converter import Converter
from agents.usage import Usage
from agents.util._json import _to_dump_compatible
from litellm.exceptions import MidStreamFallbackError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from openai import APIConnectionError, AsyncOpenAI

from datus.models.observed_model import ObservedLitellmModel
from datus.models.output_truncation import EmptyToolFollowupError, observed_chat_completion_stream
from datus.models.reasoning_replay import REASONING_ENDPOINT_KEY, is_kimi_model, reasoning_endpoint_identity
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.image_content import is_tool_image_user_message, tool_images_as_user_input
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


class _TLSHTTPHandler(AsyncHTTPHandler):
    """Keep an endpoint's TLS policy when LiteLLM recreates its HTTP client."""

    def create_client(self, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["ssl_verify"] = self.ssl_verify
        return super().create_client(**kwargs)


def register_image_model_capabilities(model: str) -> None:
    """Correct LiteLLM metadata for provider models verified to accept images."""
    if model in {
        "deepseek/deepseek-flash",
        "deepseek/deepseek-v4-flash",
    }:
        litellm.register_model(
            {
                model: {
                    "litellm_provider": "deepseek",
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                }
            }
        )


def _stamp_reasoning_endpoint(item: Any, endpoint_identity: str | None) -> None:
    """Attach endpoint provenance to an SDK reasoning item."""
    if endpoint_identity is None:
        return
    item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
    if item_type != "reasoning":
        return
    if isinstance(item, dict):
        provider_data = dict(item.get("provider_data") or {})
        provider_data[REASONING_ENDPOINT_KEY] = endpoint_identity
        item["provider_data"] = provider_data
        return
    provider_data = dict(getattr(item, "provider_data", None) or {})
    provider_data[REASONING_ENDPOINT_KEY] = endpoint_identity
    item.provider_data = provider_data


def _stamp_reasoning_event(event: Any, endpoint_identity: str | None) -> None:
    """Attach endpoint provenance to reasoning items in a streaming event."""
    _stamp_reasoning_endpoint(getattr(event, "item", None), endpoint_identity)
    response = getattr(event, "response", None)
    for item in getattr(response, "output", None) or []:
        _stamp_reasoning_endpoint(item, endpoint_identity)


def _item_value(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _is_empty_assistant_message(item: Any) -> bool:
    if _item_value(item, "type") != "message" or _item_value(item, "role") != "assistant":
        return False

    content = _item_value(item, "content")
    if not content:
        return True
    if not isinstance(content, (list, tuple)):
        return False

    for part in content:
        part_type = _item_value(part, "type")
        if part_type == "output_text":
            if _item_value(part, "text"):
                return False
        elif part_type == "refusal":
            if _item_value(part, "refusal"):
                return False
        else:
            return False
    return True


def normalize_kimi_tool_replay_items(items: Any) -> Any:
    """Keep Kimi's assistant content and parallel calls in one replay turn.

    openai-agents 0.18.1 preserves Chat Completions stream output ordering. Kimi
    can emit its ``content`` delta after one tool-call delta and before another.
    This becomes a Responses ``message`` between ``function_call`` items.
    Replaying that history through the SDK converter creates two assistant
    messages, so Moonshot rejects the first call because the next message is not
    its tool result.

    Move assistant messages observed while calls are pending immediately before
    that call group. The converter can then attach every call to the same
    assistant message. Empty messages inside the call group are redundant and
    are dropped. Messages already outside a pending call group are untouched.
    """
    if not isinstance(items, (list, tuple)):
        return items

    pending_call_ids: set[str] = set()
    pending_call_index: int | None = None
    normalized: list[Any] = []
    changed = False
    for item in items:
        item_type = _item_value(item, "type")
        if item_type == "function_call":
            if not pending_call_ids:
                pending_call_index = len(normalized)
            call_id = _item_value(item, "call_id")
            if isinstance(call_id, str) and call_id:
                pending_call_ids.add(call_id)
        elif item_type == "function_call_output":
            call_id = _item_value(item, "call_id")
            if isinstance(call_id, str):
                pending_call_ids.discard(call_id)
            if not pending_call_ids:
                pending_call_index = None
        elif pending_call_ids and item_type == "message" and _item_value(item, "role") == "assistant":
            changed = True
            if not _is_empty_assistant_message(item):
                assert pending_call_index is not None
                normalized.insert(pending_call_index, item)
                pending_call_index += 1
            continue
        normalized.append(item)

    if not changed:
        return items
    return tuple(normalized) if isinstance(items, tuple) else normalized


class DatusLitellmModel(ObservedLitellmModel):
    """LiteLLM model with Datus image, reasoning, and provider compatibility."""

    request_ssl_verify: Any = None
    request_max_retries: int | None = None
    run_usage: Usage | None = None
    empty_stream_attempts: int = 1
    empty_stream_retry_interval: float = 0
    _request_handler: Any = None

    async def aclose(self) -> None:
        """Release only the request-local client, never LiteLLM's shared pool."""
        if self._request_handler is not None:
            await self._request_handler.close()
            self._request_handler = None

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        """Return a response whose reasoning items record their source endpoint."""
        response = await super().get_response(*args, **kwargs)
        endpoint_identity = reasoning_endpoint_identity(self.base_url)
        for item in response.output:
            _stamp_reasoning_endpoint(item, endpoint_identity)
        return response

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        """Stream events after recording endpoint provenance on reasoning items."""
        endpoint_identity = reasoning_endpoint_identity(self.base_url)
        # Retry within this SDK model call. Restarting Runner could execute completed tools again.
        created = False
        attempts = max(1, self.empty_stream_attempts)
        for attempt in range(1, attempts + 1):
            try:
                async with aclosing(super().stream_response(*args, **kwargs)) as stream:
                    async for event in stream:
                        if event.type == "response.created":
                            if created:
                                continue
                            created = True
                        _stamp_reasoning_event(event, endpoint_identity)
                        yield event
                return
            except EmptyToolFollowupError as exc:
                # The SDK adds only the completed response. Record each discarded request
                # separately so the last request still measures the actual context window.
                if self.run_usage is not None:
                    self.run_usage.add(exc.usage)
                if attempt == attempts:
                    raise DatusException(
                        ErrorCode.MODEL_INVALID_RESPONSE,
                        message="The model returned an empty response after tool execution. Please continue the task.",
                    ) from exc
                logger.warning("Empty response after tool execution, retrying model call", attempt=attempt)
                await asyncio.sleep(self.empty_stream_retry_interval)
            except (httpx.RemoteProtocolError, APIConnectionError, MidStreamFallbackError, ModelBehaviorError) as exc:
                if attempt == 1:
                    raise
                # These errors normally restart the entire agent run in generate_with_tools_stream.
                raise DatusException(
                    ErrorCode.MODEL_REQUEST_FAILED,
                    message=f"Retry after an empty model response failed ({type(exc).__name__}).",
                ) from exc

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
        if isinstance(result, tuple):
            response, stream = result

            def on_usage(usage):
                """Expose actual provider usage to standard on_llm_end hooks."""
                self.provider_reported_usage = usage

            return response, observed_chat_completion_stream(stream, on_usage=on_usage, check_empty_followup=after_tool)
        return result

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
