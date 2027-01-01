# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Native Chat Completions transport and shared session and streaming behavior."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import Any

import httpx
import litellm
import openai
from agents import ModelSettings
from agents.exceptions import ModelBehaviorError
from agents.models._retry_runtime import should_disable_provider_managed_retries
from agents.models.chatcmpl_converter import Converter
from agents.usage import Usage
from agents.util._json import _to_dump_compatible
from litellm.exceptions import MidStreamFallbackError
from openai import APIConnectionError

from datus.models.litellm_adapter import LiteLLMAdapter, is_known_non_thinking_model
from datus.models.observed_model import ObservedChatCompletionsModel
from datus.models.output_truncation import EmptyToolFollowupError, observed_chat_completion_stream
from datus.models.reasoning_replay import (
    REASONING_ENDPOINT_KEY,
    reasoning_endpoint_identity,
    should_replay_reasoning_content,
)
from datus.models.request_capacity import guard_request
from datus.observability.model_call import current_model_call
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.image_content import tool_images_as_user_input
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


def _stamp_reasoning_endpoint(item: Any, endpoint_identity: str | None, session_model: str | None = None) -> None:
    """Attach endpoint provenance to an SDK reasoning item."""
    if endpoint_identity is None:
        return
    item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
    if item_type != "reasoning":
        return
    provider_data = dict(_item_value(item, "provider_data") or {})
    provider_data[REASONING_ENDPOINT_KEY] = endpoint_identity
    if session_model:
        provider_data["model"] = session_model
    if isinstance(item, dict):
        item["provider_data"] = provider_data
    else:
        item.provider_data = provider_data


def _stamp_reasoning_event(event: Any, endpoint_identity: str | None, session_model: str | None = None) -> None:
    """Attach endpoint provenance to reasoning items in a streaming event."""
    _stamp_reasoning_endpoint(getattr(event, "item", None), endpoint_identity, session_model)
    response = getattr(event, "response", None)
    for item in getattr(response, "output", None) or []:
        _stamp_reasoning_endpoint(item, endpoint_identity, session_model)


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
    """Keep assistant content and tool calls in one Chat Completions replay turn.

    The Agents SDK turns even an empty content delta after a tool call into
    a separate assistant message. Replaying it would split the call from its
    tool result.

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


class ChatCompletionsMixin:
    """Keep session provenance and post-tool retries identical across transports."""

    session_model: str | None = None
    run_usage: Usage | None = None
    empty_stream_attempts: int = 1
    empty_stream_retry_interval: float = 0

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        """Return a response whose reasoning items record their source endpoint."""
        response = await super().get_response(*args, **kwargs)
        endpoint_identity = reasoning_endpoint_identity(self.base_url)
        for item in response.output:
            _stamp_reasoning_endpoint(item, endpoint_identity, self.session_model)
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
                        _stamp_reasoning_event(event, endpoint_identity, self.session_model)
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

    def _observe_stream(self, result: Any, after_tool: bool) -> Any:
        if not isinstance(result, tuple):
            return result
        response, stream = result

        def on_usage(usage: Usage | None) -> None:
            self.provider_reported_usage = usage

        return response, observed_chat_completion_stream(stream, on_usage=on_usage, check_empty_followup=after_tool)


def isolate_chat_headers(client: openai.OpenAI | openai.AsyncOpenAI, headers: dict[str, str] | None = None) -> None:
    """Discard OpenAI account defaults on this owned third-party client only."""
    # The SDK reads the environment even for explicit None, and merges
    # OPENAI_CUSTOM_HEADERS into the constructor's default_headers.
    client.organization = client.project = None
    client._custom_headers = dict(headers or {})


@dataclass(frozen=True)
class ChatCompletionsDialect:
    provider: str
    model: str
    session_model: str
    base_url: str
    router_reasoning: bool = False

    @classmethod
    def from_adapter(cls, adapter: LiteLLMAdapter) -> "ChatCompletionsDialect":
        router_reasoning = False
        if adapter.provider == "openrouter":
            try:
                router_reasoning = bool(litellm.supports_reasoning(model=adapter.litellm_model_name))
            except Exception:
                logger.debug("No reasoning metadata for %s", adapter.litellm_model_name)
        return cls(
            adapter.provider,
            adapter.native_chat_model_name(),
            adapter.litellm_model_name,
            str(adapter.native_chat_base_url()),
            router_reasoning,
        )

    @property
    def uses_completion_tokens(self) -> bool:
        return self.provider == "openai" and self.model.lower().startswith(
            ("o1", "o2", "o3", "o4", "gpt-o", "gpt-5", "gpt-6")
        )

    def prepare_request(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Finalize SDK kwargs without modifying settings or stored messages."""
        params = {
            k: v for k, v in kwargs.items() if v is not None and not isinstance(v, (openai.Omit, openai.NotGiven))
        }
        body = dict(params.pop("extra_body", {}) or {})
        if "thinking" in params:
            body.setdefault("thinking", params.pop("thinking"))
        params["model"] = self.model
        body.pop("model", None)
        # Resolve aliases before the SDK merges extra_body last.
        limit = params.pop("max_tokens", None)
        completion = params.pop("max_completion_tokens", None)
        if "max_tokens" in body:
            limit, completion = body.pop("max_tokens"), None
        if "max_completion_tokens" in body:
            completion = body.pop("max_completion_tokens")
        if completion is not None:
            params["max_completion_tokens"] = completion
        elif limit is not None:
            params["max_completion_tokens" if self.uses_completion_tokens else "max_tokens"] = limit

        effort = params.pop("reasoning_effort", None)
        explicit_effort = "reasoning_effort" in body
        if self.provider in {"deepseek", "kimi", "openrouter"}:
            effort = body.pop("reasoning_effort", effort)
        if effort == "off":
            effort = None
        name = self.model.lower()
        pad = False
        if self.provider == "deepseek":
            if not is_known_non_thinking_model(self.provider, name):
                if effort == "none":
                    body.update(thinking={"type": "disabled"}, reasoning_effort="none")
                elif effort:
                    body["thinking"] = {"type": "enabled"}
                    # Preserve explicit gateway overrides. Ordinary SDK reasoning
                    # settings still map only to DeepSeek's thinking switch.
                    if explicit_effort:
                        body["reasoning_effort"] = effort
                pad = body.get("thinking") == {"type": "enabled"} or (
                    "thinking" not in body and name.startswith(("deepseek-reasoner", "deepseek-v4"))
                )
        elif self.provider == "kimi":
            disabled = body.pop("thinking", None) == {"type": "disabled"}
            if is_known_non_thinking_model(self.provider, name):
                for source in (params, body):
                    if source.get("temperature") is not None:
                        source["temperature"] = min(source["temperature"], 1)
            else:
                for source in (params, body):
                    source.pop("temperature", None)
                    source.pop("top_p", None)
                if name.startswith("kimi-k3"):
                    effort = {"minimal": "low", "medium": "high"}.get(effort, effort)
                    if effort in {"low", "high", "max"}:
                        params["reasoning_effort"] = effort
                elif effort == "none" or (disabled and not effort):
                    body["thinking"] = {"type": "disabled"}
                pad = "thinking" not in body
        elif self.provider == "openrouter" and self.router_reasoning and effort:
            params["reasoning_effort"] = "xhigh" if effort == "max" else effort
        elif self.uses_completion_tokens:
            if effort and "reasoning_effort" not in body:
                params["reasoning_effort"] = effort
            for key in (
                "temperature",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
                "logit_bias",
                "logprobs",
                "top_logprobs",
            ):
                params.pop(key, None)

        if pad:
            source = body if "messages" in body else params
            source["messages"] = [
                {**message, "reasoning_content": " "}
                if message.get("role") == "assistant"
                and not message.get("reasoning_content")
                and (self.provider == "deepseek" or message.get("tool_calls"))
                else message
                for message in source["messages"]
            ]
        if body:
            params["extra_body"] = body
        return params

    def replay_reasoning(self, context: Any) -> bool:
        """Only the wire name and its own session name are interchangeable."""
        return context.model == self.model and should_replay_reasoning_content(
            context, session_model=self.session_model
        )

    def prepare_input(self, items: Any) -> Any:
        return tool_images_as_user_input(normalize_kimi_tool_replay_items(items))

    def capacity_payload(
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any,
        tools: list,
        output_schema: Any,
        handoffs: list,
    ) -> dict[str, Any]:
        """Mirror the SDK's countable fields without allocating an HTTP client."""
        messages = Converter.items_to_messages(
            self.prepare_input(input),
            model=self.model,
            base_url=self.base_url,
            should_replay_reasoning_content=self.replay_reasoning,
        )
        if system_instructions:
            messages.insert(0, {"role": "system", "content": system_instructions})
        definitions = [Converter.tool_to_openai(tool) for tool in tools] + [
            Converter.convert_handoff_tool(handoff) for handoff in handoffs
        ]
        return self.prepare_request(
            {
                "messages": _to_dump_compatible(messages),
                "tools": _to_dump_compatible(definitions) if definitions else None,
                "response_format": Converter.convert_response_format(output_schema),
                "tool_choice": Converter.convert_tool_choice(model_settings.tool_choice),
                "max_tokens": model_settings.max_tokens,
                "reasoning_effort": model_settings.reasoning.effort if model_settings.reasoning else None,
                "temperature": model_settings.temperature,
                "top_p": model_settings.top_p,
                "extra_body": model_settings.extra_body,
                **(model_settings.extra_args or {}),
            }
        )


class _DialectCompletions:
    """Intercept only the owned client's resource, after SDK conversion."""

    def __init__(self, resource: Any, dialect: ChatCompletionsDialect):
        self.resource = resource
        self.dialect = dialect

    async def create(self, **kwargs: Any) -> Any:
        prepared = self.dialect.prepare_request(kwargs)
        if prepared.get("stream"):
            return await self.resource.create(**prepared)
        raw = await self.resource.with_raw_response.create(**prepared)
        if call := current_model_call():
            call.response(raw)
        return raw.parse()


class DatusChatCompletionsModel(ChatCompletionsMixin, ObservedChatCompletionsModel):
    def __init__(
        self,
        dialect: ChatCompletionsDialect,
        openai_client: openai.AsyncOpenAI,
        default_headers: dict[str, str] | None = None,
    ):
        self.dialect = dialect
        self._default_headers = dict(default_headers or {})
        self.session_model = dialect.session_model
        self.base_url = str(openai_client.base_url)
        super().__init__(
            model=dialect.model,
            openai_client=openai_client,
            should_replay_reasoning_content=dialect.replay_reasoning,
        )
        self._configure_client(openai_client)

    def _configure_client(self, client: openai.AsyncOpenAI) -> None:
        isolate_chat_headers(client, self._default_headers)
        client.chat.completions = _DialectCompletions(client.chat.completions, self.dialect)

    def _merge_headers(self, model_settings: ModelSettings) -> dict[str, Any]:
        # The Agents SDK supplies its own User-Agent ahead of client defaults.
        headers = {**self._default_headers, **(model_settings.extra_headers or {})}
        if not self._client.api_key:
            headers.setdefault("Authorization", openai.omit)
        return super()._merge_headers(replace(model_settings, extra_headers=headers))

    def _get_client(self) -> openai.AsyncOpenAI:
        # SDK retry clones reset _enforce_credentials to True by default.
        if not self._client.api_key and should_disable_provider_managed_retries():
            client = self._client.with_options(max_retries=0, _enforce_credentials=False)
        else:
            client = super()._get_client()
        if client is not self._client:
            self._configure_client(client)
        return client

    def capacity_payload(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.dialect.capacity_payload(*args, **kwargs)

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
        after_tool = (
            isinstance(input, (list, tuple))
            and bool(input)
            and _item_value(input[-1], "type") == "function_call_output"
        )
        if capacity := getattr(self, "_datus_capacity", None):
            guard_request(
                capacity,
                self.capacity_payload(system_instructions, input, model_settings, tools, output_schema, handoffs),
            )
        result = await super()._fetch_response(
            system_instructions,
            self.dialect.prepare_input(input),
            model_settings,
            tools,
            output_schema,
            handoffs,
            span,
            tracing,
            *args,
            **kwargs,
        )
        return self._observe_stream(result, after_tool)
