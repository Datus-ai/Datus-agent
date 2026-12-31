# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Codex model implementation using OAuth authentication and Responses API."""

import asyncio
import base64
import json
import os
import re
import time
import uuid
from contextlib import aclosing, contextmanager, nullcontext
from dataclasses import replace
from inspect import iscoroutinefunction
from typing import Any, AsyncGenerator, Dict, Iterator, List, Optional, Union
from urllib.parse import urlparse

from agents import ItemHelpers, ModelSettings, Runner, SQLiteSession, Tool, WebSearchTool
from agents.exceptions import MaxTurnsExceeded
from agents.mcp import MCPServerStdio
from agents.run import RunConfig
from openai import AuthenticationError
from openai.types.shared import Reasoning

from datus.auth.codex_token_provider import resolve_codex_token_provider
from datus.auth.oauth_config import CODEX_API_BASE_URL
from datus.auth.oauth_manager import OAuthManager
from datus.configuration.agent_config import ModelConfig
from datus.models.base import LLMBaseModel
from datus.models.mcp_result_extractors import extract_sql_contexts
from datus.models.mcp_utils import multiple_mcp_servers
from datus.models.observed_model import ObservedResponsesModel
from datus.models.tool_preflight import ToolPreflightAgent as Agent
from datus.observability.manager import get_observability_manager
from datus.observability.model_call import current_model_call, native_model_call
from datus.observability.tool_calls import observe_tool_hooks
from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.tool_summary import detect_tool_failure
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.image_content import image_result_for_display
from datus.utils.loggings import get_logger
from datus.utils.trace_context import build_agents_run_config_kwargs, build_trace_span_attributes

logger = get_logger(__name__)

# Fallback values when providers.yml / OpenRouter cache do not cover a codex slug.
_CODEX_DEFAULT_CONTEXT_LENGTH = 192000
_CODEX_DEFAULT_MAX_TOKENS = 16384

# The Responses API requires a ``name`` alongside a ``json_schema`` text format
# and accepts only ``[a-zA-Z0-9_-]`` in it, capped at 64 characters.
_SCHEMA_NAME_ALLOWED = re.compile(r"[^a-zA-Z0-9_-]")
_SCHEMA_NAME_MAX_LENGTH = 64
_SCHEMA_NAME_FALLBACK = "structured_response"


def _json_schema_format_name(output_schema: Dict[str, Any], explicit: Optional[str] = None) -> str:
    """Derive a Responses-API-legal ``text.format.name`` for a JSON schema.

    Prefers an explicit caller-supplied name, then the schema's ``title``
    (Pydantic's ``model_json_schema()`` always sets it to the model class
    name), then a generic fallback. Illegal characters collapse to ``_``
    because omitting the field — or sending an unsanitized one — makes the
    provider reject the whole request with HTTP 400.
    """
    candidate = explicit or (output_schema.get("title") if isinstance(output_schema, dict) else None)
    sanitized = _SCHEMA_NAME_ALLOWED.sub("_", str(candidate)).strip("_") if candidate else ""
    return (sanitized or _SCHEMA_NAME_FALLBACK)[:_SCHEMA_NAME_MAX_LENGTH]


def _agents_trace_baggage(agent_name: Optional[str]):
    attrs = build_trace_span_attributes(operation=agent_name or "codex_agent", run_type="llm")
    trace_name = attrs.get("datus.trace.name")
    if not trace_name:
        return nullcontext()
    return get_observability_manager().trace_baggage(str(trace_name), attrs)


async def _stream_events_with_trace_baggage(result, agent_name: Optional[str]):
    events = result.stream_events().__aiter__()
    try:
        while True:
            with _agents_trace_baggage(agent_name):
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    return
            yield event
    finally:
        if close := getattr(events, "aclose", None):
            await close()


def _system_prompt_first(system_instructions, input):
    """Move the system prompt into the first message, so the prompt cache covers it.

    Some Codex models place the ``instructions`` field after the
    conversation, where it is never part of the cached prefix. Only the
    request changes; the message is not part of the run's items or session.
    """
    if not system_instructions:
        return system_instructions, input
    content = [{"type": "input_text", "text": system_instructions}]
    message = {"type": "message", "role": "developer", "content": content}
    return "", [message, *ItemHelpers.input_to_new_input_list(input)]


@contextmanager
def _provider_errors() -> Iterator[None]:
    """Keep provider internals out of user-facing errors while preserving the cause."""
    try:
        yield
    except DatusException:
        raise
    except Exception as exc:
        raise DatusException(ErrorCode.MODEL_REQUEST_FAILED, message="Codex token provider failed") from exc


class _CodexResponsesModel(ObservedResponsesModel):
    """OpenAIResponsesModel subclass that fixes Codex returning output:[] in response.completed.

    Codex streams correct items via response.output_item.done events but sends an empty
    output array in response.completed. The Agents SDK builds final_response from the
    completed event, so without this patch the session receives no items and multi-turn
    conversation and tool chaining break.

    Fix: collect items from ResponseOutputItemDoneEvent during streaming; when
    ResponseCompletedEvent arrives with empty output, inject the collected items before
    yielding so the SDK run loop can persist them to the session.
    """

    _datus_impl = "codex"

    def __init__(self, codex: "CodexModel", initial_token: str | None = None):
        super().__init__(model=codex.model_name, openai_client=codex._get_async_client())
        self._codex = codex
        self._initial_token = initial_token
        self._datus_capacity = codex.request_capacity()

    async def _fetch_response(self, system_instructions, input, model_settings, *args, **kwargs):
        """Retry only response acquisition, before the SDK consumes any stream events."""
        base_headers = {
            key: value
            for key, value in (model_settings.extra_headers or {}).items()
            if key.lower() not in {"authorization", "chatgpt-account-id"}
        }
        # Each runner owns this adapter. Consume the preflight token only once.
        token, self._initial_token = self._initial_token, None
        if token is None:
            token = await self._codex._aget_access_token()
        for attempt in range(2):
            headers = {**base_headers, **self._codex._auth_headers(token)}
            settings = replace(model_settings, extra_headers=headers)
            try:
                return await super()._fetch_response(system_instructions, input, settings, *args, **kwargs)
            except AuthenticationError:
                if attempt or self._codex.auth_mode == "static_api_key":
                    # Preserve HTTP metadata until the observed model finishes the call.
                    raise
                token = await self._codex._aget_access_token(failed_token=token)

    async def get_response(self, system_instructions, input, *args, **kwargs):
        system_instructions, input = _system_prompt_first(system_instructions, input)
        return await super().get_response(system_instructions, input, *args, **kwargs)

    async def stream_response(self, system_instructions, input, *args, **kwargs):
        from openai.types.responses import ResponseCompletedEvent, ResponseOutputItemDoneEvent, ResponseReasoningItem

        collected: list = []
        system_instructions, input = _system_prompt_first(system_instructions, input)
        async with aclosing(super().stream_response(system_instructions, input, *args, **kwargs)) as stream:
            async for event in stream:
                if isinstance(event, ResponseOutputItemDoneEvent):
                    # Reasoning items are reference-only ({type, id}) and cannot be replayed
                    # when store=False — the server never persisted them. Exclude from the
                    # injected output so they are not written to the SQLite session, while
                    # still yielding the raw event for streaming display.
                    #
                    # We do NOT request/replay encrypted reasoning here: cache reuse is
                    # driven by an accepted prompt_cache_key (see _codex_model_settings),
                    # and replaying reasoning would only enlarge each resent request.
                    if not isinstance(event.item, ResponseReasoningItem):
                        collected.append(event.item)
                elif isinstance(event, ResponseCompletedEvent) and not event.response.output and collected:
                    patched_response = event.response.model_copy(update={"output": list(collected)})
                    event = event.model_copy(update={"response": patched_response})
                    if call := current_model_call():
                        call.record_tool_calls(patched_response.output)
                yield event


class CodexModel(LLMBaseModel):
    """Access OpenAI Codex models via OAuth tokens and the Responses API.

    Unlike standard OpenAI models, Codex uses:
    - OAuth token authentication (ChatGPT subscription) instead of API keys
    - The Responses API format (POST /responses) instead of Chat Completions
    - A different base URL (chatgpt.com/backend-api/codex)
    """

    # The subscription protocol has no output-limit field. Reserve the known
    # model ceiling without introducing unsupported wire parameters.
    supports_output_limit = False

    def __init__(self, model_config: ModelConfig, *, model_extra: dict[str, Any] | None = None, **kwargs):
        super().__init__(model_config)
        self.model_name = model_config.model
        self._base_url = model_config.base_url or CODEX_API_BASE_URL
        model_extra = model_extra or {}
        with _provider_errors():
            self._token_provider = resolve_codex_token_provider(model_config, model_extra)
        self._config_api_key = self._resolve_config_api_key(model_config.api_key)
        self.oauth_manager = None
        if self._token_provider is not None:
            self.auth_mode = "external_provider"
        elif self._config_api_key:
            self.auth_mode = "static_api_key"
        elif {"llm_connection_id", "has_oauth_refresh_token", "oauth_expires_at"}.intersection(model_extra):
            raise DatusException(ErrorCode.MODEL_AUTHENTICATION_ERROR, message="Missing Codex connection credentials")
        else:
            self.auth_mode = "local_cli_oauth"
            self.oauth_manager = OAuthManager()
        self._client = None
        self._async_client = None
        # Cache of conversation -> UUIDv7 prompt_cache_key. Generated once per
        # conversation (with a real timestamp) and reused for every LLM call so
        # the backend routes them to one cache node. See _stable_prompt_cache_key.
        self._prompt_cache_keys: Dict[str, str] = {}

    def _is_official_chatgpt_host(self) -> bool:
        """Return whether this model targets the official ChatGPT Codex host."""
        try:
            hostname = (urlparse(self._base_url).hostname or "").lower() if self._base_url else ""
        except Exception:
            return False
        return hostname == "chatgpt.com"

    def supports_builtin_web_search(self) -> bool:
        # OpenAI Responses API exposes a hosted ``web_search`` tool, but only the
        # official ChatGPT Codex backend (``chatgpt.com/backend-api/codex``) honors
        # it. A custom ``base_url`` points at a third-party relay that may not
        # support the hosted tool, so gate on the official host and fall back to
        # the local Tavily backend otherwise.
        return self._is_official_chatgpt_host()

    def supports_builtin_web_fetch(self) -> bool:
        # OpenAI Responses has no hosted fetch tool; web_fetch uses the local backend.
        return False

    @staticmethod
    def _resolve_config_api_key(api_key: str | None) -> str | None:
        """Return the config api_key if it looks like a real token, else None."""
        if not isinstance(api_key, str) or not api_key.strip():
            return None
        api_key = api_key.strip()
        # Skip unresolved env-var placeholders like ${CODEX_OAUTH_TOKEN}
        if api_key.startswith("${") and api_key.endswith("}"):
            return None
        if api_key.startswith("<MISSING:"):
            return None
        return api_key

    @staticmethod
    def _validated_token(token: str) -> str:
        if not isinstance(token, str) or not token.strip():
            raise DatusException(ErrorCode.MODEL_AUTHENTICATION_ERROR, message="Missing Codex access token")
        return token

    def _get_access_token(self) -> str:
        if self._token_provider is not None:
            with _provider_errors():
                return self._validated_token(self._token_provider.get_access_token())
        if self.oauth_manager is not None:
            return self._validated_token(self.oauth_manager.get_access_token())
        return self._config_api_key

    def _refresh_client_token(self, failed_token: str) -> str:
        """Return the replacement for this request without mutating shared clients."""
        if self._token_provider is not None:
            with _provider_errors():
                return self._validated_token(self._token_provider.refresh_access_token(failed_token=failed_token))
        if self.oauth_manager is None:
            raise DatusException(ErrorCode.MODEL_AUTHENTICATION_ERROR)
        tokens = self.oauth_manager.refresh_tokens(failed_token=failed_token)
        return self._validated_token(tokens.get("access_token"))

    async def _aget_access_token(self, failed_token: str | None = None) -> str:
        if failed_token is None:
            get_token = getattr(self._token_provider, "aget_access_token", None)
            if iscoroutinefunction(get_token):
                with _provider_errors():
                    return self._validated_token(await get_token())
            return await asyncio.to_thread(self._get_access_token)
        refresh = getattr(self._token_provider, "arefresh_access_token", None)
        if iscoroutinefunction(refresh):
            with _provider_errors():
                return self._validated_token(await refresh(failed_token=failed_token))
        return await asyncio.to_thread(self._refresh_client_token, failed_token)

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            # Credentials are supplied via per-request headers on both transports.
            self._client = OpenAI(api_key="request-scoped", base_url=self._base_url)
        return self._client

    def _get_async_client(self):
        if self._async_client is None:
            from openai import AsyncOpenAI

            self._async_client = AsyncOpenAI(api_key="request-scoped", base_url=self._base_url)
        return self._async_client

    def _get_responses_model(self, initial_token: str | None = None) -> _CodexResponsesModel:
        return _CodexResponsesModel(self, initial_token)

    @staticmethod
    def _generate_uuid7() -> str:
        """Generate a real UUIDv7 (48-bit current-ms timestamp + random).

        The Codex backend validates that ``prompt_cache_key`` is a genuine
        UUIDv7 whose embedded timestamp is sane: a hash-derived "v7-shaped"
        value (bogus timestamp) is rejected and replaced by a server UUID,
        collapsing caching. So we mint one with the actual current time, just
        like the official client does at thread creation.
        """
        unix_ms = int(time.time() * 1000)
        b = bytearray(unix_ms.to_bytes(6, "big") + os.urandom(10))
        b[6] = (b[6] & 0x0F) | 0x70  # version 7
        b[8] = (b[8] & 0x3F) | 0x80  # RFC 4122 variant
        return str(uuid.UUID(bytes=bytes(b)))

    def _stable_prompt_cache_key(self, agent_name: Optional[str], session: Any) -> str:
        """Return a conversation-stable UUIDv7 ``prompt_cache_key``.

        The official Codex client uses one per-thread UUIDv7 (e.g.
        ``019e730f-4449-77a2-...``) for every call in a turn and the backend
        accepts it verbatim, routing the shared prefix to one cache node. We
        mirror that: mint a real UUIDv7 once per conversation and reuse it for
        all subsequent LLM calls (distinct per agent/session). Regenerated per
        process — matching the official CLI, which uses a fresh thread id per
        ``codex exec`` invocation.
        """
        session_id = getattr(session, "session_id", None)
        parts = [self.model_name, agent_name or ""]
        if session_id:
            parts.append(str(session_id))
        else:
            node = getattr(self, "current_node", None)
            if node is not None:
                try:
                    parts.append(node.get_node_name())
                except Exception:  # noqa: BLE001
                    pass
                cfg = getattr(node, "agent_config", None)
                if cfg is not None:
                    parts.append(getattr(cfg, "current_datasource", "") or "")
        seed = "|".join(parts)
        cache = getattr(self, "_prompt_cache_keys", None)
        if cache is None:  # tolerate test doubles bypassing __init__
            cache = {}
            self._prompt_cache_keys = cache
        if seed not in cache:
            cache[seed] = self._generate_uuid7()
        return cache[seed]

    def _auth_headers(self, token: str) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {token}"}
        if account_id := self._chatgpt_account_id(token):
            headers["chatgpt-account-id"] = account_id
        return headers

    @staticmethod
    def _chatgpt_account_id(token: str) -> Optional[str]:
        """Extract the ChatGPT account id from the OAuth access-token JWT.

        The official Codex client sends it as the ``chatgpt-account-id`` header;
        the backend uses the codex identity headers to decide whether to honour
        the client ``prompt_cache_key``.
        """
        try:
            payload = token.split(".")[1]
            payload += "=" * (-len(payload) % 4)
            data = json.loads(base64.urlsafe_b64decode(payload))
            auth = data.get("https://api.openai.com/auth", {}) or {}
            return auth.get("chatgpt_account_id")
        except Exception:  # noqa: BLE001
            return None

    def _resolve_reasoning(self) -> Optional[Reasoning]:
        effort = self.model_config.reasoning_effort
        if isinstance(effort, str):
            effort = effort.strip().lower()
            if effort == "off":
                return None
            if effort:
                return Reasoning(effort=effort)
        return Reasoning(effort="medium") if self.model_config.enable_thinking else None

    def _codex_model_settings(self, agent_name: Optional[str], session: Any) -> ModelSettings:
        """Build Codex ``ModelSettings`` that mirror the official client so the
        backend honours our ``prompt_cache_key`` (→ high prompt-cache hit rate).

        Packet analysis showed the backend only accepts a client-supplied key
        when the request also carries the codex *identity headers*
        (``originator``/``session_id``/``thread_id``/``chatgpt-account-id``) and
        a real-timestamp UUIDv7 key. Without them it replaces the key with a
        random server UUID and caching collapses. The session headers and
        ``prompt_cache_key`` reuse one stable UUIDv7 per conversation. The
        account header is added alongside the bearer token at request time.
        """
        key = self._stable_prompt_cache_key(agent_name, session)

        extra_headers: Dict[str, str] = {
            "originator": "codex_exec",
            "session_id": key,
            "thread_id": key,
            "x-client-request-id": key,
        }

        return ModelSettings(
            reasoning=self._resolve_reasoning(),
            store=False,
            include_usage=True,
            # Mirror the OpenAI Responses path: when the hosted web_search tool
            # runs, echo the per-call source URLs (``action.sources``) so they are
            # available as a fallback for the richer url_citation results.
            response_include=["web_search_call.action.sources"],
            extra_args={"prompt_cache_key": key},
            extra_headers=extra_headers,
        )

    @staticmethod
    def _consume_stream_text(stream) -> str:
        """Consume a streaming response and return the full output text.

        The terminal ``response.completed`` event is preferred when it actually
        carries text, but it is NOT trusted blindly: against a ChatGPT-account
        Codex endpoint that event arrives with ``output_text == ""`` and
        ``output == []`` even after the model streamed a complete answer over
        ``response.output_text.delta``. Returning the empty terminal value there
        discarded the whole response — callers saw an empty string, and
        ``generate_with_json_output`` turned that into a ``JSONDecodeError``
        (surfaced as a bogus "HTTP 400"), so every structured call against such
        an endpoint failed. Fall back to the accumulated deltas instead.
        """
        collected = []
        for event in stream:
            if call := current_model_call():
                call.stream_event()
                response = getattr(event, "response", None)
                if response is not None:
                    call.usage(getattr(response, "usage", None))
                    call.record_tool_calls(getattr(response, "output", None))
            event_type = getattr(event, "type", None)
            if event_type == "response.completed":
                response = getattr(event, "response", None)
                final_text = getattr(response, "output_text", "") if response else ""
                return final_text or "".join(collected)
            elif event_type == "response.output_text.delta":
                collected.append(getattr(event, "delta", ""))
        return "".join(collected)

    @staticmethod
    def _convert_prompt_to_input(prompt: Any) -> list:
        """Convert prompt to Responses API input format.

        The Codex Responses API requires input as a list of message dicts
        with 'role' and 'content' keys.
        """
        if isinstance(prompt, list):
            return prompt
        # Wrap string/other types into a user message list
        return [{"role": "user", "content": str(prompt)}]

    def _generate_direct_response(self, create_kwargs, *, json_output=False):
        create_kwargs = self.check_request(create_kwargs, "max_output_tokens")
        if "reasoning" not in create_kwargs and (reasoning := self._resolve_reasoning()) is not None:
            create_kwargs["reasoning"] = reasoning.model_dump(exclude_none=True)
        token = self._get_access_token()
        retry_of = None
        for attempt in range(2):
            try:
                return self._send_direct_response(create_kwargs, token, json_output, retry_of)
            except AuthenticationError as exc:
                if attempt or self.auth_mode == "static_api_key":
                    raise DatusException(ErrorCode.MODEL_AUTHENTICATION_ERROR) from exc
                retry_of = getattr(exc, "_datus_model_call_id", None)
                token = self._refresh_client_token(token)

    def _send_direct_response(self, create_kwargs: dict, token: str, json_output: bool, retry_of: str | None):
        client = self._get_client()
        with native_model_call(
            model=self.model_name,
            model_impl="codex",
            protocol="responses",
            endpoint=getattr(client, "base_url", None),
            params=create_kwargs,
        ) as call:
            if retry_of:
                call.fields["retry_of"] = retry_of
            stream = client.responses.create(**create_kwargs, extra_headers=self._auth_headers(token))
            call.response(stream, streaming=True)
            try:
                text = self._consume_stream_text(stream)
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            result = json.loads(text) if json_output else text
            call.output(result)
            return result

    def generate(self, prompt: Any, enable_thinking: bool = False, **kwargs) -> str:
        """Generate a response via the Codex Responses API.

        Args:
            prompt: Input prompt (string or messages list)
            enable_thinking: Not supported for Codex models (ignored)
            **kwargs: Additional parameters

        Returns:
            Generated text response
        """
        input_data = self._convert_prompt_to_input(prompt)

        create_kwargs = {
            "model": self.model_name,
            "input": input_data,
            "store": False,
            "stream": True,
        }
        instructions = kwargs.get("instructions")
        if instructions:
            create_kwargs["instructions"] = instructions

        try:
            return self._generate_direct_response(create_kwargs)
        except DatusException:
            raise
        except Exception as e:
            raise DatusException(
                ErrorCode.MODEL_REQUEST_FAILED,
                message=f"Codex generate failed: {e}",
            ) from e

    def generate_with_json_output(self, prompt: Any, **kwargs) -> Dict:
        """Generate a JSON-structured response via the Codex Responses API.

        Args:
            prompt: Input prompt (string or messages list)
            **kwargs: May contain 'output_schema' for structured output

        Returns:
            Parsed JSON response as a dictionary
        """
        input_data = self._convert_prompt_to_input(prompt)

        create_kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "input": input_data,
            "store": False,
            "stream": True,
        }

        instructions = kwargs.get("instructions")
        if instructions:
            create_kwargs["instructions"] = instructions

        output_schema = kwargs.get("output_schema")
        if output_schema:
            create_kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    # Required by the Responses API: without it every
                    # schema-mode request fails with HTTP 400
                    # "Missing required parameter: 'text.format.name'".
                    "name": _json_schema_format_name(output_schema, kwargs.get("output_schema_name")),
                    "schema": output_schema,
                }
            }
        else:
            create_kwargs["text"] = {"format": {"type": "json_object"}}

        try:
            return self._generate_direct_response(create_kwargs, json_output=True)
        except DatusException:
            raise
        except json.JSONDecodeError as e:
            raise DatusException(
                ErrorCode.MODEL_INVALID_RESPONSE,
                message_args={"error_detail": f"Invalid JSON from Codex: {e}"},
            ) from e
        except Exception as e:
            raise DatusException(
                ErrorCode.MODEL_REQUEST_FAILED,
                message=f"Codex generate_with_json_output failed: {e}",
            ) from e

    async def generate_with_tools(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        tools: Optional[List[Tool]] = None,
        mcp_servers: Optional[Dict[str, MCPServerStdio]] = None,
        instruction: str = "",
        output_type: type = str,
        max_turns: int = 10,
        session: Optional[SQLiteSession] = None,
        **kwargs,
    ) -> Dict:
        """Generate response with tool support via the Codex Responses API."""
        from datus.cli.provider_model_catalog import resolve_model_details

        await asyncio.to_thread(resolve_model_details)
        responses_model = self._get_responses_model(initial_token=await self._aget_access_token())

        async with multiple_mcp_servers(mcp_servers or {}) as connected_servers:
            agent_name = kwargs.get("agent_name", "codex_agent")
            agent_kwargs: Dict[str, Any] = {
                "name": agent_name,
                "instructions": instruction,
                "output_type": output_type,
                "model": responses_model,
                "model_settings": self._codex_model_settings(agent_name, session),
            }
            if connected_servers:
                agent_kwargs["mcp_servers"] = list(connected_servers.values())
            if tools:
                agent_kwargs["tools"] = tools
            if (kwargs.get("builtin_web_tools") or {}).get("web_search") and self.supports_builtin_web_search():
                agent_kwargs["tools"] = [*(agent_kwargs.get("tools") or []), WebSearchTool()]
            agent_kwargs["hooks"] = observe_tool_hooks(kwargs.get("hooks"))

            agent = Agent(**agent_kwargs)

            run_config_kwargs = build_agents_run_config_kwargs(agent_name=agent_kwargs["name"])
            run_config = RunConfig(**run_config_kwargs) if run_config_kwargs else None

            async def _run_streamed_to_completion(a, p):
                """Run agent via streaming (Codex API requires stream=True) and return the result."""
                with _agents_trace_baggage(agent_kwargs["name"]):
                    result = Runner.run_streamed(
                        a, input=p, max_turns=max_turns, session=session, run_config=run_config
                    )
                    while not result.is_complete:
                        async for _ in result.stream_events():
                            pass
                return result

            try:
                result = await _run_streamed_to_completion(agent, prompt)
            except MaxTurnsExceeded as e:
                raise DatusException(ErrorCode.MODEL_MAX_TURNS_EXCEEDED, message_args={"max_turns": max_turns}) from e
            except AuthenticationError as exc:
                raise DatusException(ErrorCode.MODEL_AUTHENTICATION_ERROR) from exc

            if session and hasattr(session, "store_run_usage"):
                try:
                    await session.store_run_usage(result)
                except Exception as e:
                    logger.warning(f"Failed to store run usage: {e}")

            usage_info = self._extract_usage_info(result)

            return {
                "content": result.final_output,
                "sql_contexts": extract_sql_contexts(result),
                "usage": usage_info,
                "model": self.model_name,
                "turns_used": getattr(result, "turn_count", 0),
            }

    async def generate_with_tools_stream(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        tools: Optional[List[Tool]] = None,
        mcp_servers: Optional[Dict[str, MCPServerStdio]] = None,
        instruction: str = "",
        output_type: type = str,
        max_turns: int = 10,
        session: Optional[SQLiteSession] = None,
        action_history_manager: Optional[ActionHistoryManager] = None,
        hooks=None,
        interrupt_controller=None,
        pending_input_queue=None,
        interaction_broker=None,
        context_rewriter=None,
        **kwargs,
    ) -> AsyncGenerator[ActionHistory, None]:
        """Generate response with streaming and tool support via the Codex Responses API.

        ``pending_input_queue`` and ``interaction_broker`` are named explicitly
        rather than read out of ``**kwargs``: the base signature ends in
        ``**kwargs``, so a provider that forgets to forward them loses mid-run
        message insertion without any error — the queue then only drains at the
        run boundary via the chat layer's auto-continuation.
        """
        from datus.cli.provider_model_catalog import resolve_model_details

        await asyncio.to_thread(resolve_model_details)
        if action_history_manager is None:
            action_history_manager = ActionHistoryManager()

        responses_model = self._get_responses_model(initial_token=await self._aget_access_token())

        async with multiple_mcp_servers(mcp_servers or {}) as connected_servers:
            agent_name = kwargs.get("agent_name", "codex_agent")
            agent_kwargs: Dict[str, Any] = {
                "name": agent_name,
                "instructions": instruction,
                "output_type": output_type,
                "model": responses_model,
                "model_settings": self._codex_model_settings(agent_name, session),
            }
            if connected_servers:
                agent_kwargs["mcp_servers"] = list(connected_servers.values())
            if tools:
                agent_kwargs["tools"] = tools
            if (kwargs.get("builtin_web_tools") or {}).get("web_search") and self.supports_builtin_web_search():
                agent_kwargs["tools"] = [*(agent_kwargs.get("tools") or []), WebSearchTool()]
            agent_kwargs["hooks"] = observe_tool_hooks(hooks)

            agent = Agent(**agent_kwargs)

            # Carries the mid-run input filter as well as the trace kwargs, so a
            # message typed while this run is streaming reaches the model at the
            # next turn boundary instead of waiting for the whole run to finish.
            run_config = self._build_run_config(
                pending_input_queue=pending_input_queue,
                session=session,
                interrupt_controller=interrupt_controller,
                interaction_broker=interaction_broker,
                agent_name=agent_kwargs["name"],
                context_rewriter=context_rewriter,
            )
            # Stream events and yield ActionHistory objects
            temp_tool_calls = {}  # {call_id: {"tool_name": ..., "arguments": ...}}
            early_assistant_yielded = False
            thinking_stream_id: Optional[str] = None
            thinking_accumulated = ""
            events = None

            try:
                with _agents_trace_baggage(agent_kwargs["name"]):
                    result = Runner.run_streamed(
                        agent, input=prompt, max_turns=max_turns, session=session, run_config=run_config
                    )

                while not result.is_complete:
                    if interrupt_controller and interrupt_controller.is_interrupted:
                        from datus.cli.execution_state import ExecutionInterrupted

                        raise ExecutionInterrupted("Interrupted by user")

                    events = _stream_events_with_trace_baggage(result, agent_kwargs["name"])
                    async for event in events:
                        if interrupt_controller and interrupt_controller.is_interrupted:
                            from datus.cli.execution_state import ExecutionInterrupted

                            raise ExecutionInterrupted("Interrupted by user")

                        # Handle assistant text from raw response events (streaming)
                        if hasattr(event, "type") and event.type == "raw_response_event":
                            raw_data = getattr(event, "data", None)
                            raw_type = getattr(raw_data, "type", None) if raw_data else None

                            # Stream text delta
                            if raw_type == "response.output_text.delta":
                                delta_text = getattr(raw_data, "delta", None)
                                if delta_text:
                                    if thinking_stream_id is None:
                                        thinking_stream_id = f"thinking_stream_{uuid.uuid4().hex[:8]}"
                                    thinking_accumulated += delta_text
                                    delta_action = ActionHistory(
                                        action_id=thinking_stream_id,
                                        role=ActionRole.ASSISTANT,
                                        messages="",
                                        action_type="thinking_delta",
                                        input={},
                                        output={"delta": delta_text, "accumulated": thinking_accumulated},
                                        status=ActionStatus.PROCESSING,
                                    )
                                    yield delta_action
                                continue

                            # Content part done: emit completed thinking action
                            if raw_type == "response.content_part.done":
                                if thinking_accumulated.strip():
                                    full_text = thinking_accumulated.strip()
                                    text_split = full_text if len(full_text) <= 200 else f"{full_text[:200]}..."
                                    action = ActionHistory(
                                        action_id=thinking_stream_id or f"assistant_{uuid.uuid4().hex[:8]}",
                                        role=ActionRole.ASSISTANT,
                                        messages=f"Thinking: {text_split}",
                                        action_type="response",
                                        input={},
                                        output={"raw_output": full_text, "is_thinking": len(temp_tool_calls) > 0},
                                        status=ActionStatus.SUCCESS,
                                    )
                                    action_history_manager.add_action(action)
                                    yield action
                                    early_assistant_yielded = True
                                thinking_stream_id = None
                                thinking_accumulated = ""
                                continue

                            # Fallback: response.output_item.done type="message"
                            if raw_type == "response.output_item.done":
                                raw_item = getattr(raw_data, "item", None)
                                if raw_item and getattr(raw_item, "type", None) == "message":
                                    if not early_assistant_yielded:
                                        content_list = getattr(raw_item, "content", [])
                                        text_parts = [
                                            getattr(p, "text", "")
                                            for p in (content_list or [])
                                            if getattr(p, "text", None)
                                        ]
                                        full_text = "\n".join(text_parts).strip()
                                        if full_text:
                                            action = ActionHistory(
                                                action_id=f"assistant_{uuid.uuid4().hex[:8]}",
                                                role=ActionRole.ASSISTANT,
                                                messages=full_text[:200] + ("..." if len(full_text) > 200 else ""),
                                                action_type="response",
                                                input={},
                                                output={"raw_output": full_text},
                                                status=ActionStatus.SUCCESS,
                                            )
                                            action_history_manager.add_action(action)
                                            yield action
                                            early_assistant_yielded = True
                            continue

                        if not hasattr(event, "type") or event.type != "run_item_stream_event":
                            continue
                        if not (hasattr(event, "item") and hasattr(event.item, "type")):
                            continue

                        item_type = event.item.type

                        # Handle tool call events
                        if item_type == "tool_call_item":
                            raw_item = getattr(event.item, "raw_item", None)
                            if raw_item:
                                # Normalize access: raw_item can be dict (Responses API) or object
                                if isinstance(raw_item, dict):
                                    tool_name = raw_item.get("name")
                                    call_id = raw_item.get("call_id")
                                    arguments = raw_item.get("arguments", "{}")
                                else:
                                    tool_name = getattr(raw_item, "name", None)
                                    call_id = getattr(raw_item, "call_id", None)
                                    arguments = getattr(raw_item, "arguments", "{}")
                                is_hosted = False
                                if not tool_name:
                                    # Server-side hosted tools (web_search_call, …) carry no
                                    # name/arguments; resolve a friendly label + query.
                                    from datus.models.openai_compatible import describe_hosted_tool_item

                                    hosted = describe_hosted_tool_item(raw_item)
                                    if hosted:
                                        tool_name, call_id, arguments = hosted
                                        is_hosted = True
                                    else:
                                        tool_name = "unknown"
                                if not call_id:
                                    call_id = f"tool_{uuid.uuid4().hex[:8]}"
                                args_str = str(arguments)[:80]

                                temp_tool_calls[call_id] = {
                                    "tool_name": tool_name,
                                    "arguments": arguments,
                                    "args_display": args_str,
                                }

                                action = ActionHistory(
                                    action_id=call_id,
                                    role=ActionRole.TOOL,
                                    messages=f"Tool call: {tool_name}('{args_str}...')",
                                    action_type=tool_name,
                                    input={"function_name": tool_name, "arguments": arguments},
                                    output={},
                                    status=ActionStatus.PROCESSING,
                                )
                                action_history_manager.add_action(action)
                                yield action

                                # Hosted tools run server-side with no separate
                                # output item. Emit the completion immediately —
                                # keyed off the call's own ``action.sources`` — so
                                # the CLI stops the in-progress spinner as soon as
                                # the server-side search returns, instead of
                                # leaving it pinned until stream end. The richer
                                # ``url_citation`` titles still surface inline in
                                # the assistant answer text.
                                if is_hosted:
                                    temp_tool_calls.pop(call_id, None)
                                    from datus.schemas.web_result import extract_action_sources, hosted_action_query

                                    raw_action = (
                                        raw_item.get("action")
                                        if isinstance(raw_item, dict)
                                        else getattr(raw_item, "action", None)
                                    )
                                    hosted_done = self._build_hosted_search_completion(
                                        call_id=call_id,
                                        tool_name=tool_name,
                                        arguments=arguments,
                                        args_str=args_str,
                                        query=str(hosted_action_query(raw_action) or ""),
                                        sources=extract_action_sources(raw_action),
                                    )
                                    action_history_manager.add_action(hosted_done)
                                    yield hosted_done

                        elif item_type == "tool_call_output_item":
                            raw_item = getattr(event.item, "raw_item", None)
                            output_content = image_result_for_display(getattr(event.item, "output", ""))
                            if raw_item:
                                # raw_item can be a dict (Responses API) or Pydantic model (Chat Completions)
                                if isinstance(raw_item, dict):
                                    call_id = raw_item.get("call_id")
                                else:
                                    call_id = getattr(raw_item, "call_id", None)
                                if not call_id:
                                    call_id = f"tool_{uuid.uuid4().hex[:8]}"

                                # Match back to stored tool call for name
                                tool_info = temp_tool_calls.pop(call_id, None)
                                tool_name = tool_info["tool_name"] if tool_info else "unknown"
                                args_display = tool_info["args_display"] if tool_info else ""
                                arguments = tool_info["arguments"] if tool_info else "{}"

                                # FuncToolResult(success=0) returns normally rather than
                                # raising, so inspect the payload instead of hardcoding
                                # SUCCESS — otherwise a rejected write renders a green ✓.
                                tool_failed = detect_tool_failure(output_content)
                                action = ActionHistory(
                                    action_id=f"complete_{call_id}",
                                    role=ActionRole.TOOL,
                                    messages=f"Tool call: {tool_name}('{args_display}...')",
                                    action_type=tool_name,
                                    input={"function_name": tool_name, "arguments": arguments},
                                    output={"success": not tool_failed, "raw_output": output_content},
                                    status=ActionStatus.FAILED if tool_failed else ActionStatus.SUCCESS,
                                )
                                action_history_manager.add_action(action)
                                yield action

            except DatusException:
                raise
            except MaxTurnsExceeded as e:
                raise DatusException(ErrorCode.MODEL_MAX_TURNS_EXCEEDED, message_args={"max_turns": max_turns}) from e
            except AuthenticationError as exc:
                raise DatusException(ErrorCode.MODEL_AUTHENTICATION_ERROR) from exc
            except Exception as e:
                from datus.cli.execution_state import ExecutionInterrupted

                if isinstance(e, ExecutionInterrupted):
                    raise
                raise DatusException(
                    ErrorCode.MODEL_REQUEST_FAILED,
                    message=f"Codex streaming failed: {e}",
                ) from e
            except GeneratorExit:
                if not result.is_complete:
                    result.cancel()
                if events is not None:
                    await events.aclose()
                raise

            # Store per-turn usage in turn_usage table
            if session and hasattr(session, "store_run_usage"):
                try:
                    await session.store_run_usage(result)
                except Exception as e:
                    logger.warning(f"Failed to store run usage: {e}")

            # Final summary after streaming completes
            has_final_output = hasattr(result, "final_output")
            final_output = result.final_output if has_final_output else None
            usage_info = self._extract_usage_info(result)
            final_action = ActionHistory(
                action_id=f"final_{uuid.uuid4().hex[:8]}",
                role=ActionRole.ASSISTANT,
                messages=str(final_output)[:200] if final_output is not None else "",
                action_type="final_response",
                input={},
                output={
                    "raw_output": str(final_output) if final_output is not None else "",
                    "sql_contexts": extract_sql_contexts(result) if has_final_output else [],
                    "usage": usage_info,
                },
                status=ActionStatus.SUCCESS,
            )
            action_history_manager.add_action(final_action)
            yield final_action

    @staticmethod
    def _build_hosted_search_completion(
        call_id: str,
        tool_name: str,
        arguments: str,
        args_str: str,
        query: str,
        sources: List[dict],
    ) -> ActionHistory:
        """Build the completion for a single hosted ``web_search`` call.

        The hosted call item carries no results; the only per-call metadata
        available in-stream is ``action.sources`` (URLs, no titles). We use those
        as the canonical result and emit the completion immediately so the CLI
        stops the in-progress spinner as soon as the server-side search returns.
        The richer ``url_citation`` titles still surface inline in the assistant
        answer text.
        """
        from datus.schemas.web_result import normalize_search_results, web_search_short_summary

        canonical = normalize_search_results(query, sources or [])
        summary = web_search_short_summary(canonical)
        return ActionHistory(
            action_id=f"complete_{call_id}",
            role=ActionRole.TOOL,
            messages=f"Tool call: {tool_name}('{args_str}...')",
            action_type=tool_name,
            input={"function_name": tool_name, "arguments": arguments},
            output={
                "success": True,
                "raw_output": {"success": True, "result": canonical},
                "summary": summary,
                "status_message": summary,
            },
            status=ActionStatus.SUCCESS,
        )

    def _extract_usage_info(self, source) -> dict:
        """Extract usage info from an SDK ``RunResult`` or ``Usage`` object.

        Accepts both shapes so :class:`TokenUsageHook` (which gets a
        :class:`RunContextWrapper` and passes ``context.usage``) and the
        existing callers (which pass a completed ``result``) share the
        same extraction pipeline. Returns ``{}`` when neither shape
        carries a usable usage attribute.
        """
        usage = None
        if hasattr(source, "context_wrapper") and hasattr(source.context_wrapper, "usage"):
            usage = source.context_wrapper.usage
        elif source is not None and (
            hasattr(source, "input_tokens") or hasattr(source, "output_tokens") or hasattr(source, "total_tokens")
        ):
            usage = source
        if usage is None:
            return {}

        def _int(val, default=0):
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        input_tokens = _int(getattr(usage, "input_tokens", 0))
        output_tokens = _int(getattr(usage, "output_tokens", 0))
        total_tokens = _int(getattr(usage, "total_tokens", 0))

        cached_tokens = 0
        cache_write_tokens = 0
        if hasattr(usage, "input_tokens_details") and usage.input_tokens_details:
            cached_tokens = _int(getattr(usage.input_tokens_details, "cached_tokens", 0))
            if self._is_official_chatgpt_host():
                cache_write_tokens = _int(getattr(usage.input_tokens_details, "cache_write_tokens", 0))

        reasoning_tokens = 0
        if hasattr(usage, "output_tokens_details") and usage.output_tokens_details:
            reasoning_tokens = _int(getattr(usage.output_tokens_details, "reasoning_tokens", 0))

        last_call_input_tokens = 0
        last_call_output_tokens = 0
        try:
            if hasattr(usage, "request_usage_entries") and usage.request_usage_entries:
                last_call_input_tokens = _int(getattr(usage.request_usage_entries[-1], "input_tokens", 0))
                last_call_output_tokens = _int(getattr(usage.request_usage_entries[-1], "output_tokens", 0))
        except (IndexError, TypeError):
            pass

        cache_hit_rate = round(cached_tokens / input_tokens, 3) if input_tokens > 0 else 0

        context_usage_ratio = 0
        max_context = self.context_length()
        if max_context:
            context_usage_ratio = round(last_call_input_tokens / max_context, 3)

        return {
            "requests": _int(getattr(usage, "requests", 0)),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": reasoning_tokens,
            "cache_hit_rate": cache_hit_rate,
            "context_usage_ratio": context_usage_ratio,
            "last_call_input_tokens": last_call_input_tokens,
            "last_call_output_tokens": last_call_output_tokens,
        }

    def _lookup_spec(self, field: str) -> Optional[int]:
        """Look up ``field`` in providers.yml ``model_specs``.

        Codex-gateway models are real OpenAI models (gpt-5.x, o3, etc.) so
        their specs come from the same catalog — no codex-only filter.

        Lookup order:
        1. Exact match on model_name
        2. OpenRouter-style slug match (``*/model_name``) — catches entries
           from the OpenRouter cache that carry a provider prefix
        3. Longest prefix match from providers.yml
        """
        from datus.cli.provider_model_catalog import model_spec_prefix_matches
        from datus.models.openai_compatible import _load_model_specs

        specs = _load_model_specs()

        exact = specs.get(self.model_name)
        if isinstance(exact, dict) and isinstance(exact.get(field), int):
            return exact[field]

        suffix = f"/{self.model_name}"
        for spec_model, spec in specs.items():
            if not isinstance(spec, dict) or not isinstance(spec.get(field), int):
                continue
            if spec_model.endswith(suffix):
                return spec[field]

        best_key: Optional[str] = None
        for spec_model, spec in specs.items():
            if not isinstance(spec, dict) or not isinstance(spec.get(field), int):
                continue
            if model_spec_prefix_matches(self.model_name, spec_model) and (
                best_key is None or len(spec_model) > len(best_key)
            ):
                best_key = spec_model
        if best_key is None:
            return None
        return specs[best_key][field]

    def max_tokens(self) -> Optional[int]:
        """Return the max output tokens for the current model."""
        value = self.model_config.max_tokens or self._lookup_spec("max_tokens")
        return value if value is not None else _CODEX_DEFAULT_MAX_TOKENS

    def context_length(self) -> Optional[int]:
        """Return the context length for the current model."""
        value = self.model_config.context_length or self._lookup_spec("context_length")
        return value if value is not None else _CODEX_DEFAULT_CONTEXT_LENGTH
