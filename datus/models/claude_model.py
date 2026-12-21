# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Claude Model - Anthropic Claude model implementation.

Inherits from OpenAICompatibleModel and adds Claude-specific features:
- Prompt caching via Anthropic's native API
- Optional native Anthropic API support (use_native_api config)
- Claude-specific model specifications
"""

import copy
import json
import os
import time
import uuid
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Union

import anthropic
import httpx
from agents import Agent, RunContextWrapper, Usage
from agents.mcp import MCPServerStdio
from agents.tool_context import ToolContext
from agents.usage import InputTokensDetails, OutputTokensDetails, RequestUsage, model_usage_to_span_usage

from datus.configuration.agent_config import ModelConfig
from datus.models.litellm_adapter import is_official_anthropic_endpoint
from datus.models.mcp_utils import multiple_mcp_servers
from datus.models.openai_compatible import OpenAICompatibleModel
from datus.models.sqlite_session import DatusSQLiteSession
from datus.models.tool_preflight import tool_rejection
from datus.observability.model_call import native_model_call, observe_model_phase
from datus.observability.native_agents import (
    capture_native_trace_content,
    finish_native_span,
    start_native_generation_span,
    start_native_tool_span,
    trace_native_agent_stream,
)
from datus.observability.tool_calls import observe_tool_hooks
from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.node_models import SQLContext
from datus.schemas.tool_summary import detect_tool_failure
from datus.utils.constants import SQLType
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.image_content import anthropic_image_tool_content, image_result_for_display
from datus.utils.loggings import get_logger
from datus.utils.sql_utils import parse_sql_type
from datus.utils.ssl_utils import is_ssl_cert_verification_error

logger = get_logger(__name__)


@dataclass
class _ToolResultPart:
    """A single part of a tool result (matches MCP tool result format)."""

    text: str


@dataclass
class _ToolResult:
    """Lightweight stand-in for MCP CallToolResult (`.content[0].text`)."""

    content: List[_ToolResultPart] = field(default_factory=list)
    model_content: Optional[List[Dict[str, Any]]] = None


def _anthropic_trace_input(request_kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize an Anthropic request into the chat-message shape used by Agents tracing."""
    trace_messages: List[Dict[str, Any]] = []
    system = request_kwargs.get("system")
    if system is not None and system is not anthropic.NOT_GIVEN:
        trace_messages.append({"role": "system", "content": copy.deepcopy(system)})
    messages = request_kwargs.get("messages") or []
    if isinstance(messages, list):
        trace_messages.extend(copy.deepcopy(message) for message in messages if isinstance(message, dict))
    return trace_messages


def _anthropic_trace_output(response: Any) -> List[Dict[str, Any]]:
    """Normalize Anthropic content blocks for ``GenerationSpanData.output``."""
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for block in getattr(response, "content", None) or []:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            text = getattr(block, "text", "") or ""
            if text:
                text_parts.append(text)
        elif block_type in ("tool_use", "server_tool_use"):
            tool_input = getattr(block, "input", None) or {}
            tool_calls.append(
                {
                    "id": str(getattr(block, "id", None) or ""),
                    "type": "function",
                    "function": {
                        "name": str(getattr(block, "name", None) or block_type),
                        "arguments": json.dumps(tool_input, ensure_ascii=False, default=str),
                    },
                }
            )
    output: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
    if tool_calls:
        output["tool_calls"] = tool_calls
    return [output]


def _anthropic_trace_usage(response: Any, *, cache_write_supported: bool = True) -> Dict[str, Any]:
    """Return per-call token usage in the Agents SDK's standard shape."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    fresh_input = int(getattr(usage, "input_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
    raw_cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    cache_write = raw_cache_write if cache_write_supported else 0
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    input_tokens = fresh_input + cache_read + raw_cache_write
    return model_usage_to_span_usage(
        Usage(
            requests=1,
            input_tokens=input_tokens,
            input_tokens_details=InputTokensDetails.model_validate(
                {
                    "cached_tokens": cache_read,
                    "cache_write_tokens": cache_write,
                }
            ),
            output_tokens=output_tokens,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=input_tokens + output_tokens,
        )
    )


def _anthropic_trace_model_config(request_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only non-content invocation parameters on the generation span."""
    config: Dict[str, Any] = {"provider": "anthropic", "system": "anthropic"}
    for key in ("max_tokens", "temperature", "top_p", "top_k"):
        value = request_kwargs.get(key)
        if value is not None and value is not anthropic.NOT_GIVEN:
            config[key] = value
    return config


def wrap_prompt_cache(messages):
    """Wrap messages with Anthropic prompt cache control.

    Adds cache_control to the last content block for efficient prompt caching.
    """
    messages_copy = copy.deepcopy(messages)
    msg_size = len(messages_copy)
    content = messages_copy[msg_size - 1]["content"]
    cnt_size = len(content)
    if isinstance(content, list):
        content[cnt_size - 1]["cache_control"] = {"type": "ephemeral"}

    return messages_copy


def _extract_document_text(node, depth: int = 0) -> str:
    """Best-effort recursive pull of readable text from a web_fetch document block.

    Anthropic's ``web_fetch_result`` wraps the fetched page as a document block
    whose text can sit at ``.source.data`` (text media type) or in a nested
    ``.content[].text`` list, depending on the page. We probe both, bounded by
    depth so a pathological structure can't recurse without end.
    """
    if node is None or depth > 6:
        return ""

    def _get(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    # Direct text payloads.
    text = _get(node, "text")
    if isinstance(text, str) and text:
        return text
    source = _get(node, "source")
    if source is not None:
        data = _get(source, "data")
        if isinstance(data, str) and data and (_get(source, "type") in (None, "text")):
            return data
    # Recurse into a nested content list / single child.
    child = _get(node, "content")
    if isinstance(child, list):
        return "\n".join(filter(None, (_extract_document_text(c, depth + 1) for c in child)))
    if child is not None:
        return _extract_document_text(child, depth + 1)
    return ""


def summarize_web_tool_result(res_block, query: str = ""):
    """Normalize an Anthropic ``web_search_tool_result`` / ``web_fetch_tool_result``.

    Returns ``(summary, canonical_result)`` where ``summary`` is the compact
    one-liner (SSE ``shortDesc`` / TUI compact line) and ``canonical_result`` is
    the provider-agnostic schema from :mod:`datus.schemas.web_result` — so a
    Claude server-tool call renders identically to the local Tavily / httpx
    backends and the OpenAI hosted path.
    """
    from datus.schemas.web_result import (
        normalize_fetch_result,
        normalize_search_results,
        web_fetch_short_summary,
        web_search_short_summary,
    )

    content = getattr(res_block, "content", None) if res_block is not None else None

    # web_search: ``content`` is a list of result blocks (title/url/page_age).
    if isinstance(content, list):
        items = []
        for item in content:
            items.append(
                {
                    "title": getattr(item, "title", None) or "",
                    "url": getattr(item, "url", None) or "",
                    "snippet": "",  # Anthropic returns encrypted_content; no readable snippet.
                    "age": getattr(item, "page_age", None),
                }
            )
        canonical = normalize_search_results(query, items)
        return web_search_short_summary(canonical), canonical

    # web_fetch: ``content`` is a single document-bearing result block.
    if content is not None:
        url = getattr(content, "url", None) or getattr(res_block, "url", None) or ""
        doc = getattr(content, "content", None)
        title = getattr(doc, "title", None) or getattr(content, "title", None) or ""
        text = _extract_document_text(doc)
        canonical = normalize_fetch_result(url=url, title=title, content=text, truncated=False)
        return web_fetch_short_summary(canonical), canonical

    return "completed", {}


def _hosted_web_tool_outcome(res_block: Any, query: str) -> tuple[ActionStatus, dict[str, Any]]:
    content = getattr(res_block, "content", None)
    content_type = content.get("type") if isinstance(content, dict) else getattr(content, "type", None)
    if content_type in ("web_search_tool_result_error", "web_fetch_tool_result_error"):
        error = content.get("error_code") if isinstance(content, dict) else getattr(content, "error_code", None)
        error = error or content_type
        summary = f"Web tool failed: {error}"
        return ActionStatus.FAILED, {
            "success": False,
            "raw_output": {"success": False, "error": error},
            "summary": summary,
            "status_message": summary,
        }

    summary, canonical = summarize_web_tool_result(res_block, query=query)
    return ActionStatus.SUCCESS, {
        "success": True,
        "raw_output": {"success": True, "result": canonical},
        "summary": summary,
        "status_message": summary,
    }


# Anthropic's message *input* schema for replayed server-side blocks is stricter
# than the *output* schema: it accepts only the keys below per block type. The
# streamed response (rehydrated via ``stream.get_final_message()``) attaches
# output-only fields such as ``citations`` to these blocks — and because the SDK
# block models use ``extra="allow"``, ``model_dump`` carries them through. Replaying
# them verbatim trips a 400 (e.g. ``server_tool_use.citations: Extra inputs are not
# permitted``), which aborts the turn before it can be persisted — so the next turn
# also "forgets" the conversation. Whitelist the input-permitted keys to avoid this.
_SERVER_BLOCK_INPUT_KEYS: Dict[str, tuple[str, ...]] = {
    "server_tool_use": ("type", "id", "name", "input"),
    "web_search_tool_result": ("type", "tool_use_id", "content"),
    "web_fetch_tool_result": ("type", "tool_use_id", "content"),
}


def _native_final_text(blocks: List[Any]) -> str:
    """Keep only the reply after hosted tools. Replay retains the full transcript."""
    parts = []
    waiting_for_result = False
    for block in blocks:
        if block.type == "server_tool_use":
            parts.clear()
            waiting_for_result = True
        elif block.type in ("web_search_tool_result", "web_fetch_tool_result"):
            parts.clear()
            waiting_for_result = False
        elif block.type == "text" and block.text and not waiting_for_result:
            parts.append(block.text)
    return "\n".join(parts)


def sanitize_server_block_for_replay(block: Any) -> Optional[Dict[str, Any]]:
    """Dump a server-side content block to the Anthropic message *input* schema.

    Returns a dict containing only the keys Anthropic accepts when the block is
    replayed inside an assistant message, or ``None`` if the block cannot be
    serialized. Drops output-only fields (notably ``citations``) that would
    otherwise raise ``Extra inputs are not permitted``.
    """
    try:
        dumped = block.model_dump(mode="json")
    except Exception:
        logger.debug("Skipping non-serializable content block: %s", getattr(block, "type", "?"))
        return None
    allowed = _SERVER_BLOCK_INPUT_KEYS.get(dumped.get("type"))
    if allowed is None:
        # Unknown server block type — fall back to verbatim dump (best effort).
        return dumped
    return {k: dumped[k] for k in allowed if k in dumped}


def convert_tools_for_anthropic(mcp_tools):
    """Convert MCP tools to Anthropic tool format.

    Args:
        mcp_tools: List of MCP tools

    Returns:
        List of tools in Anthropic format with cache control
    """
    anthropic_tools = []

    for tool in mcp_tools:
        anthropic_tool = {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.inputSchema,
        }

        # Rename inputSchema's 'properties' to match Anthropic's convention if needed
        if "properties" in anthropic_tool["input_schema"]:
            for _, prop_value in anthropic_tool["input_schema"]["properties"].items():
                if "description" not in prop_value and "desc" in prop_value:
                    prop_value["description"] = prop_value.pop("desc")

        if hasattr(tool, "annotations") and tool.annotations:
            anthropic_tool["annotations"] = tool.annotations

        anthropic_tools.append(anthropic_tool)

    # Add tool cache to last tool (if any tools exist)
    if anthropic_tools:
        anthropic_tools[-1]["cache_control"] = {"type": "ephemeral"}
    return anthropic_tools


class ClaudeModel(OpenAICompatibleModel):
    """
    Claude model implementation inheriting from OpenAICompatibleModel.

    Supports both:
    - LiteLLM-based API (default, via parent class)
    - Native Anthropic API (when use_native_api=True, enables prompt caching)
    """

    # Beta headers aligned with OpenClaw's current Anthropic OAuth path.
    # Keep this in sync with the OpenClaw PI_AI_OAUTH_ANTHROPIC_BETAS set when
    # using Claude Code setup-tokens (sk-ant-oat01-...).
    OAUTH_BETA_HEADERS = [
        "claude-code-20250219",
        "oauth-2025-04-20",
        "interleaved-thinking-2025-05-14",
        "prompt-caching-scope-2026-01-05",
        # Enables the server-side ``web_fetch_20250910`` tool on the native path.
        # Harmless when web_fetch isn't requested — Anthropic ignores betas for
        # tools absent from the request. (web_search_20250305 is GA, no beta.)
        "web-fetch-2025-09-10",
    ]

    # Claude Code client headers — required for subscription tokens to be accepted.
    # These mimic the official Claude CLI client identity. The version string is
    # cosmetic (Anthropic validates via anthropic-beta + x-app, not user-agent version).
    # Update the version periodically to stay current if desired.
    OAUTH_CLIENT_HEADERS = {
        "user-agent": "claude-cli/2.1.75 (external, cli)",
        "x-app": "cli",
        "anthropic-dangerous-direct-browser-access": "true",
    }

    OAUTH_SYSTEM_IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."

    def __init__(self, model_config: ModelConfig, **kwargs):
        # Initialize parent class (handles LiteLLM adapter, OpenAI client, etc.)
        super().__init__(model_config, **kwargs)

        # Claude-specific: check if we should use native Anthropic API
        self.use_native_api = getattr(model_config, "use_native_api", False)

        # Detect OAuth subscription token via auth_type config (canonical source)
        self._is_oauth_token = getattr(model_config, "auth_type", "api_key") == "subscription"

        # OAuth tokens must use native API to avoid LiteLLM's x-api-key interference
        if self._is_oauth_token:
            self.use_native_api = True

        # Initialize native Anthropic client (always available for prompt caching)
        self._init_anthropic_client()

    def supports_builtin_web_search(self) -> bool:
        # Anthropic web_search_20250305 (GA) runs server-side via the native path,
        # which is available for both OAuth and API-key auth. Gate on the official
        # ``api.anthropic.com`` host: third-party Claude-compatible proxies (e.g.
        # ``kimi_coding`` at ``api.kimi.com/coding``) share ``type: claude`` but do
        # not really support the hosted tool — they return malformed
        # ``server_tool_use`` blocks (missing ``id``) or an empty stub, so those
        # endpoints fall back to the local Tavily backend instead.
        return is_official_anthropic_endpoint(self._get_base_url())

    def supports_builtin_web_fetch(self) -> bool:
        # web_fetch is served by the LOCAL httpx backend (``web_tool.web_fetch``)
        # rather than Anthropic's server-side ``web_fetch_20250910``. The hosted
        # tool emits ``server_tool_use`` / ``web_fetch_tool_result`` blocks that
        # must be replayed verbatim next turn; the rehydrated blocks carry an
        # output-only ``citations`` field the message *input* schema rejects
        # (400 ``server_tool_use.citations: Extra inputs are not permitted``),
        # which aborts the turn before it can be persisted. The local backend
        # returns a plain ``tool_result`` instead, sidestepping that entirely.
        # (web_search stays server-side — see ``sanitize_server_block_for_replay``.)
        return False

    def _get_api_key(self) -> str:
        """Get Anthropic API key from config or environment."""
        if self.model_config.auth_type == "subscription":
            from datus.auth.claude_credential import get_claude_subscription_token

            token, _source = get_claude_subscription_token(self.model_config.api_key)
            return token
        api_key = self.model_config.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise DatusException(ErrorCode.MODEL_AUTHENTICATION_ERROR)
        return api_key

    def _get_base_url(self) -> Optional[str]:
        """Get Anthropic base URL from config."""
        return self.model_config.base_url or "https://api.anthropic.com"

    def _init_anthropic_client(self):
        """Initialize native Anthropic client for prompt caching and native API support."""
        # Optional proxy configuration
        proxy_url = os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY")
        self.proxy_client = None
        self.async_proxy_client = None

        # SSL verification (e.g. a private gateway CA) resolved by the parent
        # __init__. The native client takes no `verify` argument, so we must pass a
        # custom http_client. Only do so when a proxy is set or ssl_verify is
        # configured; otherwise leave http_client=None to preserve default behavior
        # (the Anthropic SDK's httpx client honors the standard SSL_CERT_FILE env var).
        verify = getattr(self, "ssl_verify", None)
        if proxy_url or verify is not None:
            verify_kwargs = {} if verify is None else {"verify": verify}
            proxy_kwargs = {"proxy": httpx.Proxy(url=proxy_url)} if proxy_url else {}
            self.proxy_client = httpx.Client(
                transport=httpx.HTTPTransport(**verify_kwargs, **proxy_kwargs),
                timeout=60.0,
            )
            self.async_proxy_client = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(**verify_kwargs, **proxy_kwargs),
                timeout=60.0,
            )

        # Build headers: merge config default_headers with OAuth headers if needed
        extra_headers = dict(self.default_headers) if self.default_headers else {}
        if self._is_oauth_token:
            extra_headers["anthropic-beta"] = ",".join(self.OAUTH_BETA_HEADERS)
            extra_headers.update(self.OAUTH_CLIENT_HEADERS)
            logger.debug("Using OAuth subscription token — injecting beta + client headers")

        if self._is_oauth_token:
            # Use auth_token (Bearer auth) instead of api_key (x-api-key) for OAuth tokens
            self.anthropic_client = anthropic.Anthropic(
                auth_token=self.api_key,
                api_key=None,
                base_url=self.base_url if self.base_url else None,
                http_client=self.proxy_client,
                default_headers=extra_headers or None,
            )
            self.async_anthropic_client = anthropic.AsyncAnthropic(
                auth_token=self.api_key,
                api_key=None,
                base_url=self.base_url if self.base_url else None,
                http_client=self.async_proxy_client,
                default_headers=extra_headers or None,
            )
            # The SDK falls back to the ANTHROPIC_API_KEY env var when api_key=None,
            # and auth_headers merges both credentials — a stale env key would make
            # requests carry X-Api-Key alongside the Bearer token and get rejected.
            self.anthropic_client.api_key = None
            self.async_anthropic_client.api_key = None
        else:
            self.anthropic_client = anthropic.Anthropic(
                api_key=self.api_key,
                base_url=self.base_url if self.base_url else None,
                http_client=self.proxy_client,
                default_headers=extra_headers or None,
            )
            self.async_anthropic_client = anthropic.AsyncAnthropic(
                api_key=self.api_key,
                base_url=self.base_url if self.base_url else None,
                http_client=self.async_proxy_client,
                default_headers=extra_headers or None,
            )
            # Symmetric guard: the SDK falls back to the ANTHROPIC_AUTH_TOKEN env
            # var when auth_token is not given, which would add a spurious
            # Authorization: Bearer header next to X-Api-Key.
            self.anthropic_client.auth_token = None
            self.async_anthropic_client.auth_token = None

        # Wrap with LangSmith if available. Wrap sync and async clients
        # independently so a failure on the async wrap (e.g. older langsmith
        # without AsyncAnthropic support) does not also drop sync tracing.
        try:
            from langsmith.wrappers import wrap_anthropic
        except ImportError:
            logger.debug("No langsmith wrapper available")
        else:
            try:
                self.anthropic_client = wrap_anthropic(self.anthropic_client)
            except Exception as e:
                logger.warning(f"Failed to wrap sync anthropic client with langsmith: {e}")
            try:
                self.async_anthropic_client = wrap_anthropic(self.async_anthropic_client)
            except Exception as e:
                logger.warning(f"Failed to wrap async anthropic client with langsmith: {e}")

        logger.debug(f"Initialized Claude model: {self.model_name}, use_native_api={self.use_native_api}")

    def _inject_oauth_headers(self, kwargs: dict) -> dict:
        """Inject OAuth beta + client headers into kwargs for LiteLLM calls if using subscription token."""
        if self._is_oauth_token:
            existing = kwargs.get("extra_headers", {})
            kwargs["extra_headers"] = {
                **existing,
                "anthropic-beta": ",".join(self.OAUTH_BETA_HEADERS),
                "Authorization": f"Bearer {self.api_key}",
                **self.OAUTH_CLIENT_HEADERS,
            }
        return kwargs

    def _build_system_param(self, system_message: str = "") -> Any:
        """Build Anthropic system param, injecting Claude Code identity for OAuth tokens."""
        if self._is_oauth_token:
            system_blocks: list[dict[str, str]] = [
                {
                    "type": "text",
                    "text": self.OAUTH_SYSTEM_IDENTITY,
                }
            ]
            if system_message:
                system_blocks.append(
                    {
                        "type": "text",
                        "text": system_message,
                    }
                )
            return system_blocks

        return system_message if system_message else anthropic.NOT_GIVEN

    def _anthropic_messages_create(self, **kwargs):
        kwargs = self.check_request(kwargs)
        with native_model_call(
            model=self.model_name,
            model_impl="anthropic_native",
            protocol="messages",
            endpoint=getattr(self.anthropic_client, "base_url", None),
            params=kwargs,
        ) as call:
            response = self._raw_anthropic_messages_create(**kwargs)
            call.response(response)
            call.output(response)
            return response

    def _anthropic_messages_stream(self, **kwargs):
        kwargs = self.check_request(kwargs)
        manager = self._raw_anthropic_messages_stream(**kwargs)
        return self._observe_anthropic_stream(manager, kwargs)

    @asynccontextmanager
    async def _observe_anthropic_stream(self, manager, kwargs):
        with native_model_call(
            model=self.model_name,
            model_impl="anthropic_native",
            protocol="messages",
            endpoint=getattr(self.async_anthropic_client, "base_url", None),
            params=kwargs,
        ) as call:
            async with manager as stream:
                call.response(stream, streaming=True)
                yield stream
                # Inspect only the accumulated snapshot. get_final_message()
                # drains unread SSE and would change early-exit behavior.
                try:
                    call.output(stream.current_message_snapshot)
                except Exception:
                    logger.debug("llm.final_message_not_observable", model_call_id=call.model_call_id)

    def _raw_anthropic_messages_create(self, **kwargs):
        """Call the correct Anthropic Messages endpoint for the current auth mode."""
        if self._is_oauth_token:
            return self.anthropic_client.beta.messages.create(**kwargs)
        return self.anthropic_client.messages.create(**kwargs)

    def _raw_anthropic_messages_stream(self, **kwargs):
        """Return an async context manager that streams Anthropic Messages events.

        Routes to ``beta.messages.stream`` for OAuth subscription tokens (which
        require the OAuth beta headers and Bearer auth) and to
        ``messages.stream`` for standard API-key auth. Caller enters via
        ``async with self._anthropic_messages_stream(...) as stream:``.

        The surrounding native-agent loop owns the generation span so tracing
        covers the full stream iteration instead of only this context-manager
        factory call.
        """
        if self.async_anthropic_client is None:
            raise DatusException(
                ErrorCode.MODEL_AUTHENTICATION_ERROR,
                "Async Anthropic client is not initialized; streaming unavailable",
            )
        if self._is_oauth_token:
            # OAuth client already carries the OAuth + web-fetch betas in its
            # default headers; beta.messages is required for that path.
            return self.async_anthropic_client.beta.messages.stream(**kwargs)
        # API-key path: web_search_20250305 is GA, but web_fetch_20250910 is beta
        # and must go through beta.messages with the web-fetch beta header (the
        # API-key client carries no default betas).
        tools = kwargs.get("tools") or []
        if any(isinstance(t, dict) and t.get("type") == "web_fetch_20250910" for t in tools):
            extra = dict(kwargs.pop("extra_headers", {}) or {})
            existing_beta = extra.get("anthropic-beta")
            extra["anthropic-beta"] = ",".join(filter(None, [existing_beta, "web-fetch-2025-09-10"]))
            return self.async_anthropic_client.beta.messages.stream(extra_headers=extra, **kwargs)
        return self.async_anthropic_client.messages.stream(**kwargs)

    def _diagnose_oauth_401(self, original_error: Exception) -> None:
        """Diagnose a 401 error for OAuth subscription tokens and raise a specific exception.

        Checks whether the token is expired (actionable: re-run setup-token) or
        rejected for other reasons (revoked, subscription inactive, corrupted).
        Only acts when ``_is_oauth_token`` is True; otherwise returns silently so
        the caller can re-raise the original error unchanged.
        """
        if not self._is_oauth_token:
            return

        expires_at = None

        # Check credentials file first
        credentials_path = Path.home() / ".claude" / ".credentials.json"
        if credentials_path.exists():
            try:
                data = json.loads(credentials_path.read_text(encoding="utf-8"))
                expires_at = data.get("claudeAiOauth", {}).get("expiresAt")
            except (json.JSONDecodeError, OSError, ValueError):
                pass

        # Fall back to Keychain if no expiry found from file
        if expires_at is None:
            try:
                from datus.auth.claude_credential import _read_keychain_credentials

                keychain_data = _read_keychain_credentials()
                if keychain_data:
                    expires_at = keychain_data.get("claudeAiOauth", {}).get("expiresAt")
            except Exception:
                pass

        if expires_at and int(expires_at) / 1000 < time.time():
            logger.warning("Claude subscription token has expired (expiresAt check)")
            raise DatusException(ErrorCode.CLAUDE_SUBSCRIPTION_TOKEN_EXPIRED) from original_error

        # Token is not expired (or no expiry info) — something else is wrong
        logger.warning("Claude subscription token rejected (401) but token is not expired")
        raise DatusException(ErrorCode.CLAUDE_SUBSCRIPTION_AUTH_FAILED) from original_error

    def generate(self, prompt: Any, enable_thinking: bool = False, **kwargs) -> str:
        """Generate response using LiteLLM (default) or native Anthropic API.

        Default uses LiteLLM path for consistent api_key/base_url handling across
        all code paths (generate, generate_with_json_output, generate_with_tools_stream).
        Set use_native_api=True in model config to use native Anthropic client instead.

        Args:
            prompt: The input prompt (str or list of messages)
            enable_thinking: Enable thinking mode (not supported by Claude, ignored)
            **kwargs: Additional parameters

        Returns:
            Generated text response
        """
        if not self.use_native_api:
            # ``top_p`` suppression for Anthropic now lives in the parent
            # ``OpenAICompatibleModel._generate_operation`` and is gated on
            # ``litellm_adapter.provider == LLMProvider.CLAUDE`` — that gate
            # fires for every ClaudeModel instance regardless of how the
            # config's ``type`` field is wired, so the previous
            # ``kwargs["top_p"] = None`` ceremony here is now redundant.
            # OAuth header injection stays Claude-specific.
            self._inject_oauth_headers(kwargs)
            try:
                return super().generate(prompt, enable_thinking=enable_thinking, **kwargs)
            except DatusException as e:
                if self._is_oauth_token and e.code == ErrorCode.MODEL_AUTHENTICATION_ERROR:
                    self._diagnose_oauth_401(e)
                raise

        # Native Anthropic client path (only when use_native_api=True)
        # Build messages
        if isinstance(prompt, list):
            messages = prompt
        else:
            messages = [{"role": "user", "content": str(prompt)}]

        # Extract system message if present
        system_message = ""
        filtered_messages = []
        for msg in messages:
            if msg.get("role") == "system":
                system_message = msg.get("content", "")
            else:
                filtered_messages.append(msg)

        try:
            response = self._anthropic_messages_create(
                model=self.model_name,
                messages=filtered_messages,
                system=self._build_system_param(system_message),
                max_tokens=kwargs.get("max_tokens") or self.max_tokens() or 20480,
                # ``temperature`` is never forwarded to Anthropic — the
                # claude-*-5 family rejects it outright ("`temperature` is
                # deprecated for this model."), so honouring a caller's value
                # would fail the request rather than tune it. Matches the
                # provider gate in ``OpenAICompatibleModel``; Anthropic applies
                # its own default.
            )

            # A thinking-capable model answers with ``[ThinkingBlock,
            # TextBlock, ...]`` — thinking first. On this path that is the
            # normal shape, not an edge case: OAuth subscription tokens force
            # ``use_native_api`` and the client carries
            # ``interleaved-thinking-2025-05-14`` (see ``OAUTH_BETA_HEADERS``),
            # so the server may emit thinking whether or not the caller asked
            # for it — ``enable_thinking`` is not forwarded here at all.
            # ``content[0].text`` therefore raised ``'BetaThinkingBlock' object
            # has no attribute 'text'`` and threw away a complete answer, which
            # is how a working AI permission review surfaced as "unavailable".
            # Join the text blocks and skip the rest (thinking,
            # redacted_thinking, tool_use), matching the streaming path.
            return "\n".join(
                block.text
                for block in response.content or []
                if getattr(block, "type", None) == "text" and getattr(block, "text", None)
            )

        except anthropic.AuthenticationError as e:
            self._diagnose_oauth_401(e)  # raises specific DatusException for OAuth tokens
            raise
        except Exception as e:
            if is_ssl_cert_verification_error(e):
                raise DatusException(ErrorCode.MODEL_SSL_CERT_ERROR) from e
            logger.error(f"Error generating with Anthropic: {str(e)}")
            raise

    @trace_native_agent_stream
    async def _generate_with_mcp_stream(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        mcp_servers: Dict[str, MCPServerStdio],
        instruction: str,
        output_type: dict,
        max_turns: int = 10,
        func_tools: Optional[List[Any]] = None,
        action_history_manager: Optional[ActionHistoryManager] = None,
        interrupt_controller=None,
        session: Optional[Any] = None,
        hooks=None,
        pending_input_queue=None,
        interaction_broker=None,
        context_rewriter=None,
        **kwargs,
    ) -> AsyncGenerator[ActionHistory, None]:
        """Async generator: native Anthropic API with real-time tool call ActionHistory.

        Yields ActionHistory objects for each tool call (PROCESSING then SUCCESS/FAILURE),
        and a final ASSISTANT action containing the result dict.

        ``hooks`` carries the node's composed run hooks. The native loop is not
        driven by the openai-agents Runner, so the SDK never fires
        ``on_llm_end`` — we drive :class:`TokenUsageHook` manually after every
        Anthropic API response so the CLI status bar / API ``usage`` events
        update per LLM call instead of only at turn end.
        """
        # Custom JSON encoder for special types
        self._setup_custom_json_encoder()

        logger.debug(f"Using native Anthropic API with prompt caching, model: {self.model_name}")
        hooks = observe_tool_hooks(hooks)
        active_generation_span = None
        active_tool_span = None
        trace_failure: BaseException | None = None
        try:
            all_tools = []

            # Use context manager to manage multiple MCP servers
            async with multiple_mcp_servers(mcp_servers) as connected_servers:
                # Get all tools and build tool-name-to-server mapping once
                tool_server_map = {}  # tool_name -> connected_server
                mcp_tool_objs = {}  # tool_name -> (SDK tool object, server name)
                for server_name, connected_server in connected_servers.items():
                    try:
                        agent = Agent(name="mcp-tools-agent")
                        run_context = RunContextWrapper(context=None, usage=Usage())
                        mcp_tools = await connected_server.list_tools(run_context, agent)
                        for tool in mcp_tools:
                            if tool.name in tool_server_map:
                                logger.warning(
                                    f"Duplicate MCP tool name '{tool.name}' from server '{server_name}', "
                                    f"overwriting previous mapping"
                                )
                            tool_server_map[tool.name] = connected_server
                            mcp_tool_objs[tool.name] = (tool, server_name)
                        all_tools.extend(mcp_tools)
                        logger.info(f"Retrieved {len(mcp_tools)} tools from {server_name}")

                    except Exception as e:
                        logger.error(f"Error getting tools from {server_name}: {str(e)}")
                        continue

                # Shared placeholder agent for hook lifecycle calls. The native
                # loop is not driven by the openai-agents Runner, so we fire the
                # composed ``hooks`` (permission / compact / KB-sync / token-usage)
                # ourselves; the hooks barely read ``agent`` so one placeholder is
                # sufficient for every callback.
                hook_agent = Agent(name="claude-native-agent")

                logger.info(f"Retrieved {len(all_tools)} total tools from MCP servers")

                tools = convert_tools_for_anthropic(all_tools)

                # Convert and merge function tools (Agent SDK FunctionTool objects)
                func_tool_map = {}
                if func_tools:
                    for ft in func_tools:
                        tools.append(
                            {
                                "name": ft.name,
                                "description": ft.description or "",
                                "input_schema": ft.params_json_schema,
                            }
                        )
                        func_tool_map[ft.name] = ft

                # Append Anthropic server-side web tools when the node opts in.
                # These run server-side (the results come back as
                # web_search_tool_result / web_fetch_tool_result content blocks),
                # so they are NOT registered in func_tool_map.
                builtin_web = kwargs.get("builtin_web_tools") or {}
                if builtin_web.get("web_search") and self.supports_builtin_web_search():
                    tools.append({"type": "web_search_20250305", "name": "web_search", "max_uses": 5})
                if builtin_web.get("web_fetch") and self.supports_builtin_web_fetch():
                    tools.append({"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 5})

                # Re-apply cache control so the ephemeral marker lands on the final
                # tool, whatever its source (MCP / func / server-side web).
                if tools:
                    for t in tools:
                        t.pop("cache_control", None)
                    tools[-1]["cache_control"] = {"type": "ephemeral"}
                # Load prior turns from the session so multi-turn chat works.
                # Native Anthropic loop is not driven by openai-agents Runner, so
                # we replay session history into ``messages`` ourselves.
                # ``instruction`` is already carried by ``_build_system_param``;
                # do NOT re-embed it in the user message here, otherwise persisted
                # turns would carry duplicated system text.
                messages: List[Dict[str, Any]] = []
                if session is not None:
                    try:
                        prior_items = await session.get_items()
                    except Exception as e:
                        logger.warning(f"Failed to load session history; starting fresh: {e}")
                        prior_items = []
                    if prior_items:
                        messages.extend(prior_items)
                        # Do not swallow a seal write failure. Continuing would
                        # append the new user prompt after the durable
                        # tool_result tail and corrupt replay role ordering.
                        await self._seal_interrupted_native_history(session, messages)
                # Anthropic ``text`` blocks must be a single string. The signature
                # inherits ``prompt: Union[str, List[Dict[str, str]]]`` from the
                # base class for legacy callers; defensively normalise list-shaped
                # inputs so a future caller can't slip an invalid block past us.
                prompt_text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
                user_turn_message = {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt_text}],
                }
                # Index of this turn's first NEW message in ``messages`` (prior
                # session history was just replayed above, so anything before
                # this index is already persisted). ``persisted_message_index``
                # advances after every complete model/tool round so a long native
                # Claude run survives max-turn exhaustion, process interruption,
                # or a later model failure without replaying duplicate rows.
                turn_start_index = len(messages)
                persisted_message_index = turn_start_index
                messages.append(user_turn_message)
                tool_call_cache = {}
                sql_contexts = []
                final_content = ""
                last_assistant_text = ""
                conversation_completed = False
                truncated = False
                # Guards the failure-path persistence below: the success path
                # sets this once it has committed the turn, so the ``except``
                # handler never double-writes a turn it already saved.
                turn_persisted = False
                # Accumulate token usage across all turns
                cumulative_input_tokens = 0
                cumulative_output_tokens = 0
                cache_write_tokens = 0
                cache_read_tokens = 0
                last_call_input_tokens = 0

                # Drive the composed run hooks through their standard lifecycle
                # so the native loop behaves exactly like the SDK Runner path.
                # ``run_ctx`` carries a real SDK ``Usage`` accumulator that
                # ``TokenUsageHook.on_llm_end`` reads via ``_extract_usage_info``
                # (inherited from OpenAICompatibleModel) — no bespoke per-hook
                # plumbing. ``on_start`` resets each hook's per-turn baseline so
                # the first response reports its full usage as a delta.
                run_ctx = RunContextWrapper(context=None, usage=Usage())
                await self._invoke_hook(hooks, "on_start", run_ctx, hook_agent)

                # Execute conversation loop
                turn = -1
                for turn in range(max_turns):
                    if interrupt_controller and interrupt_controller.is_interrupted:
                        from datus.cli.execution_state import ExecutionInterrupted

                        raise ExecutionInterrupted("Interrupted by user")

                    logger.debug(f"Turn {turn + 1}/{max_turns}")

                    if context_rewriter is not None:
                        context_rewriter.anchor_turn(messages)

                    # Mid-run message insertion. The native loop is not driven by
                    # the SDK Runner, so ``call_model_input_filter`` never fires
                    # here; this is its equivalent and sits at the same point in
                    # the cycle — after the previous round's tool_results were
                    # appended, before the next model call. Without it a message
                    # typed mid-run stays queued for the whole run and only lands
                    # via the chat layer's auto-continuation, i.e. a full round
                    # trip too late to steer anything.
                    #
                    # Appending to ``messages`` is the only persistence needed:
                    # ``persisted_message_index`` was advanced to ``len(messages)``
                    # at the end of the previous round, so this round's checkpoint
                    # writes the inserted message along with the rest of the turn.
                    for inserted_text in self.drain_pending_user_inserts(
                        pending_input_queue,
                        interrupt_controller=interrupt_controller,
                        interaction_broker=interaction_broker,
                    ):
                        messages.append(
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": inserted_text}],
                            }
                        )

                    request_messages = messages
                    if context_rewriter is not None:
                        from datus.agent.node.context_rewriter import extract_user_text

                        context_rewriter.history_pending = messages[persisted_message_index:]
                        context_rewriter.pending_user_turns = sum(
                            extract_user_text(item) is not None for item in context_rewriter.history_pending
                        )
                        context_rewriter.set_request_context(
                            instruction, tools, kwargs.get("max_tokens") or self.max_tokens() or 20480
                        )
                        compactions_before = context_rewriter.compactions
                        rewritten_messages = await context_rewriter.rewrite_native_messages(messages)
                        if rewritten_messages is not None:
                            request_messages = rewritten_messages
                            if context_rewriter.compactions > compactions_before:
                                # Only compaction replaces durable history. Tool
                                # projections belong to this model request; keep
                                # raw messages and unsaved user turns for storage.
                                messages = rewritten_messages
                                turn_start_index = 0
                                persisted_message_index = len(messages)
                        instruction = context_rewriter.system_instruction

                    request_kwargs = dict(
                        model=self.model_name,
                        system=self._build_system_param(instruction),
                        messages=wrap_prompt_cache(request_messages),
                        tools=tools,
                        max_tokens=kwargs.get("max_tokens") or self.max_tokens() or 20480,
                        # No ``temperature`` — see ``generate`` above.
                    )
                    generation_input = capture_native_trace_content("prompts", _anthropic_trace_input(request_kwargs))
                    active_generation_span = start_native_generation_span(
                        input_messages=generation_input,
                        model=self.model_name,
                        model_config=_anthropic_trace_model_config(request_kwargs),
                    )

                    # Track server-side web tool calls emitted in real time during
                    # streaming so the post-stream scan (and the non-streaming
                    # fallback) doesn't double-emit them.
                    emitted_server_ids: set = set()
                    server_tool_names: dict = {}
                    server_tool_queries: dict = {}
                    # Track the most recent server-tool start id so a result block
                    # whose ``tool_use_id`` is ``None`` (malformed proxies) pairs back
                    # to the generated ``srv_*`` id instead of collapsing onto
                    # ``complete_None`` (which ActionHistoryManager would dedupe away).
                    last_server_tool_id: Optional[str] = None
                    if self.async_anthropic_client is not None:
                        # Streaming path: yield text deltas as ``thinking_delta``
                        # ActionHistory in real time (parity with
                        # OpenAICompatibleModel.generate_with_tools_stream), then
                        # rehydrate the final ``Message`` to reuse the existing
                        # tool-use / usage / session logic below unchanged.
                        thinking_stream_id: Optional[str] = None
                        thinking_accumulated = ""
                        async with self._anthropic_messages_stream(**request_kwargs) as stream:
                            async for event in stream:
                                if interrupt_controller and interrupt_controller.is_interrupted:
                                    from datus.cli.execution_state import ExecutionInterrupted

                                    raise ExecutionInterrupted("Interrupted by user")

                                event_type = getattr(event, "type", None)
                                if event_type == "content_block_start":
                                    block_start = getattr(event, "content_block", None)
                                    bs_type = getattr(block_start, "type", None) if block_start is not None else None
                                    if bs_type == "text":
                                        thinking_stream_id = f"thinking_stream_{uuid.uuid4().hex[:8]}"
                                        thinking_accumulated = ""
                                    elif bs_type == "server_tool_use":
                                        # Server-side web tool call — surface it in real
                                        # time (interleaved where it happens) instead of
                                        # only after the stream completes.
                                        sid = getattr(block_start, "id", None) or f"srv_{uuid.uuid4().hex[:8]}"
                                        sname = getattr(block_start, "name", None) or "web_search"
                                        server_tool_names[sid] = sname
                                        emitted_server_ids.add(sid)
                                        last_server_tool_id = sid
                                        s_input = getattr(block_start, "input", {}) or {}
                                        if isinstance(s_input, dict):
                                            server_tool_queries[sid] = str(
                                                s_input.get("query") or s_input.get("url") or ""
                                            )
                                        yield ActionHistory(
                                            action_id=sid,
                                            role=ActionRole.TOOL,
                                            messages=f"Tool call: {sname}",
                                            action_type=sname,
                                            input={"function_name": sname, "arguments": s_input},
                                            output={},
                                            status=ActionStatus.PROCESSING,
                                        )
                                    elif bs_type in ("web_search_tool_result", "web_fetch_tool_result"):
                                        # Malformed proxies (e.g. kimi) echo a result
                                        # block with a null ``tool_use_id``; fall back
                                        # to the matching start's generated id so the
                                        # completion pairs with it and never collapses
                                        # onto ``complete_None``.
                                        tid = (
                                            getattr(block_start, "tool_use_id", None)
                                            or last_server_tool_id
                                            or f"srv_{uuid.uuid4().hex[:8]}"
                                        )
                                        sname = server_tool_names.get(tid, "web_search")
                                        status, output = _hosted_web_tool_outcome(
                                            block_start, query=server_tool_queries.get(tid, "")
                                        )
                                        complete = ActionHistory(
                                            action_id=f"complete_{tid}",
                                            role=ActionRole.TOOL,
                                            messages=f"Tool call: {sname}",
                                            action_type=sname,
                                            input={"function_name": sname, "arguments": {}},
                                            output=output,
                                            status=status,
                                        )
                                        complete.end_time = datetime.now()
                                        yield complete
                                elif event_type == "content_block_delta":
                                    delta = getattr(event, "delta", None)
                                    if delta is None or getattr(delta, "type", None) != "text_delta":
                                        continue
                                    delta_text = getattr(delta, "text", "") or ""
                                    if not delta_text:
                                        continue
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
                                elif event_type == "content_block_stop":
                                    # Mirror OpenAICompatibleModel / codex_model: when
                                    # a text block ends, emit a paired terminal
                                    # ``response`` SUCCESS action sharing the delta
                                    # stream id. Without it the CLI's
                                    # ``_print_completed_action`` dedup path never
                                    # runs, so ``_finalize_markdown_stream`` never
                                    # clears the pinned live region — the last
                                    # paragraph stays visible while ``__exit__``
                                    # also flushes it to scrollback, producing a
                                    # visible duplicate of the closing paragraph.
                                    if thinking_accumulated.strip():
                                        full_text = thinking_accumulated.strip()
                                        text_preview = full_text if len(full_text) <= 200 else f"{full_text[:200]}..."
                                        yield ActionHistory(
                                            action_id=thinking_stream_id or f"assistant_{uuid.uuid4().hex[:8]}",
                                            role=ActionRole.ASSISTANT,
                                            messages=f"Thinking: {text_preview}",
                                            action_type="response",
                                            input={},
                                            output={"raw_output": full_text, "is_thinking": False},
                                            status=ActionStatus.SUCCESS,
                                        )
                                    thinking_stream_id = None
                                    thinking_accumulated = ""
                            response = await stream.get_final_message()
                    else:
                        # Fallback non-streaming path (kept so existing tests that
                        # mock ``anthropic_client.messages.create`` still work, and
                        # for environments where the async client failed to init).
                        response = self._anthropic_messages_create(**request_kwargs)

                    # Track token usage from this turn.
                    #
                    # Anthropic reports cached input SEPARATELY from ``input_tokens``:
                    # the latter is only the fresh, non-cached input, while
                    # ``cache_read_input_tokens`` / ``cache_creation_input_tokens`` are
                    # distinct fields. The real input processed on a call is
                    # ``input_tokens + cache_read + cache_creation``. OpenAI's
                    # ``input_tokens`` already folds cached tokens in, so we add the
                    # cache components back here to keep reporting parity — otherwise
                    # heavy prompt caching (Claude Code subscription) collapses the
                    # reported input to a handful of tokens and inflates the
                    # cache-hit-rate / context-usage ratios into nonsense.
                    if hasattr(response, "usage") and response.usage:
                        call_input = getattr(response.usage, "input_tokens", 0)
                        call_cache_read = getattr(response.usage, "cache_read_input_tokens", 0)
                        raw_call_cache_write = getattr(response.usage, "cache_creation_input_tokens", 0)
                        call_total_input = call_input + call_cache_read + raw_call_cache_write
                        call_cache_write = raw_call_cache_write if self._supports_cache_write_usage() else 0
                        cumulative_input_tokens += call_total_input
                        cumulative_output_tokens += getattr(response.usage, "output_tokens", 0)
                        cache_write_tokens += call_cache_write
                        cache_read_tokens += call_cache_read
                        last_call_input_tokens = call_total_input

                        # Drive the per-LLM-call usage update through the standard
                        # ``on_llm_end`` hook so the CLI status bar / API ``usage``
                        # events refresh mid-turn. The native loop bypasses the SDK
                        # Runner, so we mutate the shared ``run_ctx.usage`` with an
                        # SDK ``Usage`` snapshot and fire the hook exactly as the
                        # Runner would after each model response.
                        run_ctx.usage = self._build_sdk_usage(
                            requests=turn + 1,
                            cumulative_input_tokens=cumulative_input_tokens,
                            cumulative_output_tokens=cumulative_output_tokens,
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                            last_call_input_tokens=last_call_input_tokens,
                            last_call_cache_read_tokens=call_cache_read,
                            last_call_cache_write_tokens=call_cache_write,
                        )
                        await self._invoke_hook(hooks, "on_llm_end", run_ctx, hook_agent, response)

                    active_generation_span.span_data.usage = _anthropic_trace_usage(
                        response,
                        cache_write_supported=self._supports_cache_write_usage(),
                    )
                    generation_output = capture_native_trace_content("responses", _anthropic_trace_output(response))
                    finish_native_span(active_generation_span, output=generation_output)
                    active_generation_span = None

                    message = response.content
                    # Keep the fully rehydrated text from this model response.
                    # Streaming ``thinking_delta.output.delta`` intentionally
                    # remains one incremental fragment per event; this separate
                    # snapshot is the source of truth when the last allowed turn
                    # also contains tool_use blocks and the loop exhausts before
                    # a normal text-only completion.
                    last_assistant_text = "\n".join(
                        block.text for block in message if block.type == "text" and block.text
                    )

                    # Surface server-side tool calls (Anthropic web_search /
                    # web_fetch) as TOOL ActionHistory. The streaming path already
                    # emits these in real time (tracked in ``emitted_server_ids``),
                    # so this post-stream pass only covers the non-streaming
                    # fallback. When streaming ran we skip it entirely: dedup-by-id
                    # is unreliable for providers (e.g. kimi) that return
                    # ``server_tool_use`` blocks with a null ``id`` — the streaming
                    # path substitutes a generated ``srv_*`` id, leaving the
                    # final-message block's ``id`` as ``None``, which would miss the
                    # ``emitted_server_ids`` check and re-emit here with
                    # ``action_id=None`` (crashing ActionHistory validation).
                    used_streaming = self.async_anthropic_client is not None
                    server_results = {
                        getattr(b, "tool_use_id", None): b
                        for b in message
                        if getattr(b, "type", None) in ("web_search_tool_result", "web_fetch_tool_result")
                    }
                    for block in message:
                        if used_streaming:
                            break
                        if getattr(block, "type", None) != "server_tool_use":
                            continue
                        if block.id in emitted_server_ids:
                            continue
                        # Fall back to a generated id when the provider omits one,
                        # mirroring the streaming path, so ActionHistory never sees
                        # a ``None`` action_id.
                        sid = block.id or f"srv_{uuid.uuid4().hex[:8]}"
                        block_input = getattr(block, "input", {}) or {}
                        s_args = json.dumps(block_input, ensure_ascii=False)[:80]
                        q = (
                            block_input.get("query") or block_input.get("url") or ""
                            if isinstance(block_input, dict)
                            else ""
                        )
                        status, output = _hosted_web_tool_outcome(server_results.get(block.id), query=q)
                        start_action = ActionHistory(
                            action_id=sid,
                            role=ActionRole.TOOL,
                            messages=f"Tool call: {block.name}('{s_args}...')",
                            action_type=block.name,
                            input={"function_name": block.name, "arguments": block_input},
                            output={},
                            status=ActionStatus.PROCESSING,
                        )
                        if action_history_manager is not None:
                            action_history_manager.add_action(start_action)
                        yield start_action
                        complete_action = ActionHistory(
                            action_id=f"complete_{sid}",
                            role=ActionRole.TOOL,
                            messages=f"Tool call: {block.name}('{s_args}...')",
                            action_type=block.name,
                            input={"function_name": block.name, "arguments": block_input},
                            output=output,
                            status=status,
                        )
                        complete_action.end_time = datetime.now()
                        if action_history_manager is not None:
                            action_history_manager.add_action(complete_action)
                        yield complete_action

                    # If no tool calls, conversation is complete
                    if not any(block.type == "tool_use" for block in message):
                        final_content = _native_final_text(message)
                        conversation_completed = True
                        truncated = getattr(response, "stop_reason", None) == "max_tokens"
                        # Persist the final assistant message — including any
                        # sanitized ``server_tool_use`` / ``web_search_tool_result``
                        # blocks from a ``web_search``-only turn — before breaking.
                        # The completion branch exits before the assistant-content
                        # append below, so without this the native web-tool replay
                        # history would be reduced to plain ``final_content``.
                        final_replay_content: List[Dict[str, Any]] = []
                        for block in message:
                            if block.type == "text":
                                final_replay_content.append({"type": "text", "text": block.text})
                            else:
                                sanitized = sanitize_server_block_for_replay(block)
                                if sanitized is not None:
                                    final_replay_content.append(sanitized)
                        if final_replay_content:
                            messages.append({"role": "assistant", "content": final_replay_content})
                        logger.debug("No tool calls, conversation completed")
                        break

                    for block in message:
                        if block.type == "tool_use":
                            if interrupt_controller and interrupt_controller.is_interrupted:
                                from datus.cli.execution_state import ExecutionInterrupted

                                raise ExecutionInterrupted("Interrupted by user")

                            logger.debug(f"Executing tool: {block.name}")
                            args_str = json.dumps(block.input, ensure_ascii=False)[:80]

                            # Yield PROCESSING action for real-time tool call display
                            start_action = ActionHistory(
                                action_id=block.id,
                                role=ActionRole.TOOL,
                                messages=f"Tool call: {block.name}('{args_str}...')",
                                action_type=block.name,
                                input={"function_name": block.name, "arguments": block.input},
                                output={},
                                status=ActionStatus.PROCESSING,
                            )
                            if action_history_manager is not None:
                                action_history_manager.add_action(start_action)
                            yield start_action

                            # Build the same per-call context used by the permission and scope hooks.
                            tool_args = json.dumps(block.input, ensure_ascii=False)
                            tool_ctx = ToolContext(
                                context=None,
                                usage=Usage(),
                                tool_name=block.name,
                                tool_call_id=block.id,
                                tool_arguments=tool_args,
                            )
                            tool_obj = func_tool_map.get(block.name)
                            if tool_obj is None:
                                tool_obj, server_name = mcp_tool_objs.get(block.name, (None, None))
                                if server_name is not None:
                                    tool_ctx._datus_mcp_server_name = server_name
                            if tool_obj is None:
                                tool_obj = SimpleNamespace(name=block.name)
                            active_tool_span = start_native_tool_span(
                                name=block.name,
                                tool_call_id=block.id,
                                input_value=block.input,
                            )
                            rejection = await tool_rejection(hooks, tool_ctx, hook_agent, tool_obj)

                            tool_executed = False
                            # Result handed to ``on_tool_end``: function tools pass their
                            # FuncToolResult (or raw return value) unchanged; MCP tools pass
                            # the first content block's text.
                            hook_result: Any = None
                            image_content = None

                            if rejection is not None:
                                hook_result = rejection
                                tool_call_cache[block.id] = _ToolResult(
                                    content=[_ToolResultPart(text=json.dumps(rejection))]
                                )
                            elif block.name in func_tool_map:
                                try:
                                    ft = func_tool_map[block.name]
                                    # Reuse ``tool_ctx`` (a ToolContext, not a bare
                                    # RunContextWrapper) so the tool's ``tool_call_id``
                                    # matches this block's ``action_id`` (``block.id``).
                                    # The ``task`` tool reads ``tool_call_id`` to link
                                    # every sub-agent action's ``parent_action_id`` to the
                                    # wrapping task action; without it the CLI renderer
                                    # cannot anchor the sub-agent group and mis-renders it
                                    # as separate ``<node>_request`` / ``<node>_response``
                                    # blocks.
                                    result_val = await ft.on_invoke_tool(tool_ctx, tool_args)
                                    image_content = anthropic_image_tool_content(result_val)
                                    hook_result = result_val
                                    # Keep ordinary results intact for model input and
                                    # hooks. Image metadata is the text companion to
                                    # the separate native image content below.
                                    model_result = (
                                        image_result_for_display(result_val)
                                        if image_content is not None
                                        else result_val
                                    )
                                    result_str = (
                                        model_result if isinstance(model_result, str) else json.dumps(model_result)
                                    )
                                    # Wrap in object matching MCP tool result format
                                    func_result = _ToolResult(
                                        content=[_ToolResultPart(text=result_str)], model_content=image_content
                                    )
                                    tool_call_cache[block.id] = func_result
                                    tool_executed = True
                                except Exception as e:
                                    logger.error(f"Error executing function tool {block.name}: {str(e)}")

                            else:
                                target_server = tool_server_map.get(block.name)
                                if target_server:
                                    try:
                                        tool_result = await target_server.call_tool(
                                            tool_name=block.name,
                                            arguments=dict(block.input)
                                            if isinstance(block.input, dict)
                                            else block.input,
                                        )
                                        tool_call_cache[block.id] = tool_result
                                        hook_result = tool_result.content[0].text if tool_result.content else ""
                                        tool_executed = True
                                    except Exception as e:
                                        logger.error(f"Error executing tool {block.name}: {str(e)}")

                            if not tool_executed and rejection is None:
                                logger.error(f"Tool {block.name} could not be executed")

                            # Yield SUCCESS/FAILURE action for real-time tool call display.
                            # A tool that returns FuncToolResult(success=0) executed without
                            # raising (tool_executed=True), so keying status off tool_executed
                            # alone would render a green ✓ on a soft failure. Fold the payload's
                            # success/error signal in via detect_tool_failure.
                            result_text = ""
                            if block.id in tool_call_cache:
                                result_text = image_result_for_display(tool_call_cache[block.id].content[0].text)
                            tool_failed = (not tool_executed) or detect_tool_failure(hook_result)
                            result_summary = (
                                self._format_tool_result(result_text, block.name) if not tool_failed else "Failed"
                            )
                            tool_output = {
                                "success": not tool_failed,
                                "raw_output": result_text,
                                "summary": result_summary,
                                "status_message": result_summary,
                            }
                            # Keep the Anthropic-facing tool_result string in
                            # ``tool_call_cache`` while recording ordinary structured
                            # function-tool results in ActionHistory using the same
                            # envelope shape as the OpenAI-compatible path. Native image
                            # results and MCP/plain-text tools retain their existing text
                            # representation.
                            structured_result = None
                            display_result = image_result_for_display(hook_result)
                            if isinstance(display_result, dict):
                                if image_content is None:
                                    tool_output["raw_output"] = display_result
                                structured_result = display_result.get("result", display_result)
                            elif isinstance(display_result, list):
                                structured_result = display_result
                            if isinstance(structured_result, (dict, list)):
                                tool_output["result"] = structured_result
                            complete_action = ActionHistory(
                                action_id=f"complete_{block.id}",
                                role=ActionRole.TOOL,
                                messages=f"Tool call: {block.name}('{args_str}...')",
                                action_type=block.name,
                                input={"function_name": block.name, "arguments": block.input},
                                output=tool_output,
                                status=ActionStatus.SUCCESS if not tool_failed else ActionStatus.FAILED,
                            )
                            complete_action.end_time = datetime.now()
                            if action_history_manager is not None:
                                action_history_manager.add_action(complete_action)
                            yield complete_action

                            # Fire ``on_tool_end`` so the compact / KB-sync hooks run
                            # per tool completion, mirroring the SDK Runner loop. On
                            # failure pass a ``{"success": 0}`` marker so consumers that
                            # inspect the result treat it as a failed call.
                            if rejection is None:
                                await self._invoke_hook(
                                    hooks,
                                    "on_tool_end",
                                    tool_ctx,
                                    hook_agent,
                                    tool_obj,
                                    hook_result if tool_executed else {"success": 0, "error": result_summary},
                                )
                            traced_tool_output = capture_native_trace_content("tool_results", tool_output)
                            traced_tool_error = None
                            if tool_failed:
                                traced_tool_error = result_text or f"Tool {block.name} execution failed"
                            finish_native_span(
                                active_tool_span,
                                output=traced_tool_output,
                                error=traced_tool_error,
                            )
                            active_tool_span = None

                    # Build assistant message content from all blocks
                    content = []
                    tool_use_blocks = []
                    for block in message:
                        if block.type == "text":
                            content.append({"type": "text", "text": block.text})
                        elif block.type == "tool_use":
                            content.append(
                                {
                                    "type": "tool_use",
                                    "id": block.id,
                                    "name": block.name,
                                    "input": block.input,
                                }
                            )
                            tool_use_blocks.append(block)
                        else:
                            # Preserve server-side blocks (server_tool_use /
                            # web_search_tool_result / web_fetch_tool_result) so a mixed
                            # turn (server web tool + local tool_use) keeps a valid
                            # assistant message when replayed to Anthropic next turn.
                            # Sanitize to the input schema to drop output-only fields
                            # (e.g. ``citations``) the API rejects on replay.
                            sanitized = sanitize_server_block_for_replay(block)
                            if sanitized is not None:
                                content.append(sanitized)

                    if content:
                        messages.append({"role": "assistant", "content": content})

                    for block in tool_use_blocks:
                        if block.id in tool_call_cache:
                            sql_result = tool_call_cache[block.id].content[0].text
                            # Only seed SQL context from successful read-only
                            # execute_sql calls. Parse the tool payload to detect
                            # failure instead of a brittle ``"Error" in text``
                            # substring check, which both misses structured
                            # ``{"success": 0, "error": ...}`` failures and can
                            # reject valid result text that merely contains "Error".
                            sql_query = block.input.get("query") or block.input.get("sql", "")
                            tool_failed = False
                            try:
                                parsed_result = json.loads(sql_result) if isinstance(sql_result, str) else sql_result
                            except (TypeError, json.JSONDecodeError):
                                parsed_result = None
                            if isinstance(parsed_result, dict):
                                tool_failed = parsed_result.get("success") == 0 or bool(parsed_result.get("error"))
                            elif isinstance(sql_result, str):
                                tool_failed = sql_result.lstrip().lower().startswith("error")
                            if (
                                not tool_failed
                                and block.name == "execute_sql"
                                and parse_sql_type(sql_query, "")
                                in (SQLType.SELECT, SQLType.METADATA_SHOW, SQLType.EXPLAIN)
                            ):
                                sql_context = SQLContext(
                                    sql_query=sql_query,
                                    sql_return=sql_result,
                                    row_count=None,
                                )
                                sql_contexts.append(sql_context)
                            messages.append(
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "tool_result",
                                            "tool_use_id": block.id,
                                            "content": (
                                                tool_call_cache[block.id].model_content or sql_result
                                                if isinstance(tool_call_cache[block.id], _ToolResult)
                                                else sql_result
                                            ),
                                        }
                                    ],
                                }
                            )
                        else:
                            error_message = f"Tool {block.name} execution failed"
                            messages.append(
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "tool_result",
                                            "tool_use_id": block.id,
                                            "content": error_message,
                                        }
                                    ],
                                }
                            )

                    # A native Claude "turn" is durable once every tool_use in
                    # the assistant response has a corresponding tool_result.
                    # Persist only the new suffix; persisting the whole in-memory
                    # transcript here would duplicate prior checkpoints.  The
                    # database may temporarily end in a tool_result while the run
                    # is active. Graceful termination seals that tail below, and
                    # the next invocation repairs it if the process dies between
                    # these two points.
                    persisted_message_index = await self._persist_native_message_delta(
                        session,
                        messages,
                        persisted_message_index,
                    )

                logger.debug("Agent execution completed")
                max_turns_exhausted = not conversation_completed
                max_turns_notice = f"[Agent stopped after reaching max_turns={max_turns}; work may remain incomplete.]"
                empty_completion_notice = "[Assistant completed without returning text.]"
                if max_turns_exhausted:
                    # Text accompanying the final tool_use was already emitted
                    # through thinking_delta + its paired response action and is
                    # checkpointed in ``messages``. Do not publish it again as a
                    # final_response: the run is incomplete, and upper layers use
                    # that wrapper as a de-dup/finalization boundary which can
                    # otherwise suppress the live delta stream.
                    # A tool-only response has no text/delta to preserve, so make
                    # the stop explicit instead of returning a completely blank
                    # assistant result. This notice is a final response, never a
                    # fabricated model delta.
                    final_content = "" if last_assistant_text else max_turns_notice
                usage_info = self._extract_usage_info(run_ctx.usage)
                logger.debug(f"Native API cumulative token usage: {usage_info}")

                final_action = ActionHistory(
                    action_id=f"final_{uuid.uuid4().hex[:8]}",
                    role=ActionRole.ASSISTANT,
                    messages=str(final_content)[:200],
                    action_type="final_response",
                    input={},
                    output={
                        "raw_output": final_content,
                        **({"incomplete": True} if max_turns_exhausted or truncated else {}),
                        "sql_contexts": sql_contexts,
                        "usage": usage_info,
                    },
                    status=ActionStatus.SUCCESS,
                )
                if action_history_manager is not None:
                    action_history_manager.add_action(final_action)

                # A max-turn exit has no text-only completion, but the completed
                # tool rounds (and any prose accompanying the final tool_use) are
                # valuable history. Seal the persisted tool_result tail with a
                # non-empty assistant message so the next user turn remains valid
                # Anthropic replay input.
                if max_turns_exhausted or not last_assistant_text:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "text",
                                    "text": max_turns_notice if max_turns_exhausted else empty_completion_notice,
                                }
                            ],
                        }
                    )

                persisted_message_index = await self._persist_native_message_delta(
                    session,
                    messages,
                    persisted_message_index,
                )
                turn_persisted = session is not None and persisted_message_index == len(messages)

                if turn_persisted:
                    # The native loop never calls Runner.run (which normally
                    # drives ``store_run_usage``), so commit the durable usage
                    # only after every message in this turn is safely stored.
                    try:
                        await self._store_native_turn_usage(session, run_ctx.usage)
                    except Exception as e:
                        logger.warning(f"Failed to persist usage for native Claude turn: {e}")

                # Close out the composed hooks' lifecycle, completing parity with
                # the SDK Runner path (current ``on_end`` implementations are
                # no-ops, but the native loop now drives the full interface).
                await self._invoke_hook(hooks, "on_end", run_ctx, hook_agent, final_content)

                yield final_action

        except anthropic.AuthenticationError as e:
            trace_failure = e
            await self._persist_failed_turn(locals(), e)
            self._diagnose_oauth_401(e)
            raise
        except Exception as e:
            trace_failure = e
            await self._persist_failed_turn(locals(), e)
            if is_ssl_cert_verification_error(e):
                raise DatusException(ErrorCode.MODEL_SSL_CERT_ERROR) from e
            logger.error(f"Error in _generate_with_mcp_stream: {str(e)}")
            raise
        except GeneratorExit as e:
            trace_failure = e
            if await self._persist_failed_turn(locals(), e) and run_ctx.usage.requests:
                await self._store_native_turn_usage(session, run_ctx.usage, stopped=True)
            raise
        except BaseException as e:
            trace_failure = e
            raise
        finally:
            finish_native_span(active_tool_span, error=trace_failure)
            finish_native_span(active_generation_span, error=trace_failure)

    @staticmethod
    async def _persist_native_message_delta(
        session: Any,
        messages: List[Dict[str, Any]],
        persisted_message_index: int,
    ) -> int:
        """Append the not-yet-persisted suffix of a native Claude run.

        Returns the new durable boundary. A failed write leaves the boundary
        unchanged so a later checkpoint retries the complete missing suffix.
        """
        if session is None or persisted_message_index >= len(messages):
            return persisted_message_index
        pending = messages[persisted_message_index:]
        try:
            await session.add_items(pending)
        except Exception as exc:
            logger.warning("Failed to checkpoint native Claude session history: %s", exc)
            return persisted_message_index
        return len(messages)

    @staticmethod
    async def _seal_interrupted_native_history(session: Any, messages: List[Dict[str, Any]]) -> None:
        """Repair a prior hard-stop checkpoint that ends in tool_result.

        A process can die after a complete tool round is checkpointed but before
        the following model call or graceful max-turn seal. Appending a normal
        user prompt to that tail would create consecutive user messages, so add
        one replay-safe assistant marker before accepting the next turn.
        """
        if not messages:
            return
        last = messages[-1]
        if not isinstance(last, dict):
            return
        content = last.get("content")
        if last.get("role") != "user" or not isinstance(content, list) or not content:
            return
        if not all(isinstance(block, dict) and block.get("type") == "tool_result" for block in content):
            return
        marker = {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "[Previous agent run stopped after completing a tool round; continuing from checkpoint.]",
                }
            ],
        }
        await session.add_items([marker])
        messages.append(marker)

    async def _persist_failed_turn(self, frame_locals: Dict[str, Any], error: BaseException) -> bool:
        """Best-effort save of an interrupted turn so the next turn isn't amnesiac.

        When the native loop raises mid-turn (e.g. a 400 on replay, a network
        drop, or an interrupt), the normal end-of-loop persistence never runs, so
        neither the user message nor any partial reply reaches the session — and
        the user's *next* turn "forgets" what was just asked. This commits the
        user message plus a placeholder/partial assistant message (kept non-empty
        and role-alternating so Anthropic accepts the replay) before the original
        error propagates. It must never mask that error: all failures here are
        swallowed.
        """
        session = frame_locals.get("session")
        if session is None or frame_locals.get("turn_persisted"):
            return False
        user_turn_message = frame_locals.get("user_turn_message")
        if not user_turn_message:
            return False
        try:
            partial = (frame_locals.get("final_content") or "").strip()
            if not partial:
                # On a mid-stream failure ``final_content`` is still empty, but
                # the partial text the user already saw lives in
                # ``thinking_accumulated`` — prefer it over the placeholder.
                partial = (frame_locals.get("thinking_accumulated") or "").strip()
            assistant_text = partial or f"[Turn interrupted before completion: {type(error).__name__}]"
            # Preserve any completed tool_use/tool_result rounds from this turn
            # too, not just a placeholder — ``_replay_safe_turn_items`` drops a
            # trailing dangling ``tool_use`` (interrupted before its result) and
            # appends ``assistant_text`` so the history ends on an assistant
            # message Anthropic will accept on replay.
            messages = frame_locals.get("messages")
            turn_start_index = frame_locals.get("turn_start_index")
            persisted_message_index = frame_locals.get("persisted_message_index")
            if isinstance(messages, list) and isinstance(turn_start_index, int):
                durable_boundary = (
                    persisted_message_index if isinstance(persisted_message_index, int) else turn_start_index
                )
                if durable_boundary > turn_start_index:
                    # Complete tool rounds before this boundary are already in
                    # SQLite. Replay-sanitize only the missing suffix: a failure
                    # can occur after the next model response appended a tool_use
                    # but before its tool_result was recorded. The helper uses
                    # ``user_turn_message`` as an empty-suffix fallback, so strip
                    # that already-durable message back out before appending.
                    turn_items = self._replay_safe_turn_items(
                        messages[durable_boundary:], user_turn_message, assistant_text
                    )
                    if turn_items and turn_items[0] == user_turn_message:
                        turn_items = turn_items[1:]
                else:
                    turn_items = self._replay_safe_turn_items(
                        messages[turn_start_index:], user_turn_message, assistant_text
                    )
            else:
                turn_items = [
                    user_turn_message,
                    {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
                ]
            await session.add_items(turn_items)
            logger.info("Persisted interrupted native Claude turn so history survives the failure.")
            return True
        except Exception as persist_err:
            logger.warning(f"Failed to persist interrupted native Claude turn: {persist_err}")
            return False

    @staticmethod
    def _replay_safe_turn_items(
        turn_items: List[Dict[str, Any]],
        user_turn_message: Dict[str, Any],
        fallback_text: str,
    ) -> List[Dict[str, Any]]:
        """Trim one native-loop turn to a replay-safe item list for the session.

        ``turn_items`` is the slice of the native loop's ``messages`` added
        during a single user turn: the user message, then alternating assistant
        (``text`` + ``tool_use``) and user (``tool_result``) messages, ending —
        on the success path — with a clean assistant text message.

        Anthropic rejects replay of (a) an assistant ``tool_use`` block with no
        matching ``tool_result`` and (b) a history that ends on a
        user/``tool_result`` message (it would collide with the next turn's
        user message). This drops any trailing *dangling* ``tool_use`` (only the
        tail can dangle — the loop appends each ``tool_result`` immediately after
        its ``tool_use``) and guarantees the sequence ends on an assistant
        message, appending a non-empty ``fallback_text`` placeholder when needed
        so the turn is never lost. Completed tool rounds are preserved verbatim.
        """
        items = [m for m in turn_items if isinstance(m, dict)]

        def _tool_use_ids(msg: Dict[str, Any]) -> List[Any]:
            content = msg.get("content")
            if not isinstance(content, list):
                return []
            return [b.get("id") for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]

        answered = set()
        for m in items:
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        answered.add(b.get("tool_use_id"))

        # Drop a trailing assistant turn whose tool calls were never answered
        # (interrupted between emitting the tool_use and recording its result).
        while items:
            last = items[-1]
            if last.get("role") == "assistant" and any(tid not in answered for tid in _tool_use_ids(last)):
                items.pop()
                continue
            break

        if not items:
            items = [user_turn_message]
        if items[-1].get("role") != "assistant":
            items.append({"role": "assistant", "content": [{"type": "text", "text": fallback_text or "[empty turn]"}]})
        return items

    def _build_sdk_usage(
        self,
        *,
        requests: int,
        cumulative_input_tokens: int,
        cumulative_output_tokens: int,
        cache_read_tokens: int,
        cache_write_tokens: int,
        last_call_input_tokens: int,
        last_call_cache_read_tokens: int,
        last_call_cache_write_tokens: int,
    ) -> Usage:
        """Build an SDK ``Usage`` snapshot from the native loop's counters.

        The native Anthropic loop bypasses the openai-agents Runner, so it must
        feed :class:`TokenUsageHook` (via ``on_llm_end``) the same shape the
        Runner would. ``TokenUsageHook._emit`` reads ``context.usage`` and calls
        :meth:`OpenAICompatibleModel._extract_usage_info` (inherited here), which
        consumes the standard SDK token-detail fields and
        ``request_usage_entries[-1]`` for the last-call input.
        ``cumulative_input_tokens`` already folds in the cache-read/cache-write
        components (done by the caller) so the OpenAI "input includes cached"
        semantics carry through cache-hit-rate and context-usage-ratio derivation.
        """
        total_tokens = cumulative_input_tokens + cumulative_output_tokens
        if not self._supports_cache_write_usage():
            cache_write_tokens = 0
            last_call_cache_write_tokens = 0
        return Usage(
            requests=requests,
            input_tokens=cumulative_input_tokens,
            input_tokens_details=InputTokensDetails.model_validate(
                {
                    "cached_tokens": cache_read_tokens,
                    "cache_write_tokens": cache_write_tokens,
                }
            ),
            output_tokens=cumulative_output_tokens,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=total_tokens,
            # ``_extract_usage_info`` derives ``last_call_input_tokens`` from the
            # final request entry's ``input_tokens`` — the real context-window
            # occupancy of the most recent LLM call.
            request_usage_entries=[
                RequestUsage(
                    input_tokens=last_call_input_tokens,
                    output_tokens=0,
                    total_tokens=last_call_input_tokens,
                    input_tokens_details=InputTokensDetails.model_validate(
                        {
                            "cached_tokens": last_call_cache_read_tokens,
                            "cache_write_tokens": last_call_cache_write_tokens,
                        }
                    ),
                    output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
                )
            ],
        )

    async def _invoke_hook(self, hooks, method_name: str, *args) -> None:
        """Drive one composed-hook lifecycle method from the native loop.

        ``hooks`` may be a bare ``AgentHooks`` or a ``CompositeHooks`` wrapping
        several; either way we call ``getattr(hooks, method_name)`` once and let
        ``CompositeHooks`` fan out to its children. Tool preflight is driven
        separately. Errors from best-effort hooks (compact, KB sync, token
        usage) are logged and swallowed.
        """
        if hooks is None:
            return
        method = getattr(hooks, method_name, None)
        if method is None:
            return
        # Local import keeps the module import graph light and matches the
        # file's convention of importing permission types lazily.
        from datus.tools.permission.permission_hooks import PermissionDeniedException

        try:
            await method(*args)
        except PermissionDeniedException:
            raise
        except Exception:  # noqa: BLE001 — best-effort hooks never break the loop
            logger.debug("Hook '%s' raised; ignoring", method_name, exc_info=True)

    async def _store_native_turn_usage(self, session, usage: Usage, *, stopped: bool = False) -> None:
        """Persist the native turn's cumulative usage into ``turn_usage``.

        Feeds the same SDK :class:`Usage` snapshot used by ``TokenUsageHook``
        through the session's ``store_run_usage`` so the durable schema and
        turn-numbering match the Runner-driven models exactly.
        """
        if session is None or not hasattr(session, "store_run_usage"):
            return
        try:
            if stopped and isinstance(session, DatusSQLiteSession):
                await session.store_stopped_turn_usage(usage)
                return

            class _NativeUsageResult:
                """Minimal ``RunResult`` stand-in exposing ``context_wrapper.usage``."""

                def __init__(self, _usage):
                    self.context_wrapper = RunContextWrapper(context=None, usage=_usage)

            await session.store_run_usage(_NativeUsageResult(usage))
        except Exception as e:
            logger.warning(f"Failed to store native Claude turn usage: {e}")

    async def generate_with_mcp(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        mcp_servers: Dict[str, MCPServerStdio],
        instruction: str,
        output_type: dict,
        max_turns: int = 10,
        func_tools: Optional[List[Any]] = None,
        action_history_manager: Optional[ActionHistoryManager] = None,
        session: Optional[Any] = None,
        hooks=None,
        **kwargs,
    ) -> Dict:
        """Non-streaming wrapper: consumes _generate_with_mcp_stream and returns result dict."""
        result: Dict = {"content": "", "sql_contexts": []}
        async for action in self._generate_with_mcp_stream(
            prompt=prompt,
            mcp_servers=mcp_servers,
            instruction=instruction,
            output_type=output_type,
            max_turns=max_turns,
            func_tools=func_tools,
            action_history_manager=action_history_manager,
            session=session,
            hooks=hooks,
            **kwargs,
        ):
            if action.role == ActionRole.ASSISTANT and action.action_type == "final_response":
                result = {
                    "content": action.output.get("raw_output", ""),
                    "sql_contexts": action.output.get("sql_contexts", []),
                }
        return result

    async def generate_with_tools(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        tools: Optional[List[Any]] = None,
        mcp_servers: Optional[Dict[str, MCPServerStdio]] = None,
        instruction: str = "",
        output_type: type = str,
        strict_json_schema: bool = True,
        max_turns: int = 10,
        session=None,
        action_history_manager: Optional[ActionHistoryManager] = None,
        hooks=None,
        **kwargs,
    ) -> Dict:
        """Generate response with tool support.

        Routes to native Anthropic API when use_native_api=True and mcp_servers provided,
        otherwise uses parent class LiteLLM implementation.
        """
        # Use native Anthropic API when configured (required for OAuth subscription tokens
        # since LiteLLM sends x-api-key which is incompatible with Bearer auth)
        if self.use_native_api and (mcp_servers or self._is_oauth_token):
            return await self.generate_with_mcp(
                prompt=prompt,
                mcp_servers=mcp_servers or {},
                instruction=instruction,
                output_type=output_type,
                max_turns=max_turns,
                func_tools=tools,
                action_history_manager=action_history_manager,
                session=session,
                hooks=hooks,
                **kwargs,
            )

        # Use parent class LiteLLM implementation
        self._inject_oauth_headers(kwargs)
        try:
            return await super().generate_with_tools(
                prompt=prompt,
                tools=tools,
                mcp_servers=mcp_servers,
                instruction=instruction,
                output_type=output_type,
                strict_json_schema=strict_json_schema,
                max_turns=max_turns,
                session=session,
                action_history_manager=action_history_manager,
                hooks=hooks,
                **kwargs,
            )
        except DatusException as e:
            if self._is_oauth_token and e.code == ErrorCode.MODEL_AUTHENTICATION_ERROR:
                self._diagnose_oauth_401(e)
            raise

    def summary_capacity_checker(
        self, instruction: str, prompt: str, item_format: str, output_tokens: int
    ) -> Callable[[List[Any]], int]:
        """Size native summary chunks using the same request as the transport."""
        if item_format != "anthropic":
            return super().summary_capacity_checker(instruction, prompt, item_format, output_tokens)
        from datus.models.request_capacity import guard_request

        capacity = self.request_capacity()
        return lambda items: guard_request(
            capacity, self._native_summary_request(items, instruction, prompt, output_tokens)
        )

    def _native_summary_request(
        self, items: List[Dict[str, Any]], instruction: str, prompt: str, max_tokens: int
    ) -> Dict[str, Any]:
        """Share OAuth identity, cache framing and transcript stubs with preflight."""
        messages: List[Dict[str, Any]] = [dict(m) for m in items if isinstance(m, dict)]
        prompt_block = {"type": "text", "text": prompt}
        if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), list):
            # Keep strict user/assistant alternation: fold the prompt into the
            # trailing user message instead of adding a second user turn.
            messages[-1] = {**messages[-1], "content": [*messages[-1]["content"], prompt_block]}
        else:
            messages.append({"role": "user", "content": [prompt_block]})

        request_kwargs: Dict[str, Any] = dict(
            model=self.model_name,
            system=self._build_system_param(instruction),
            messages=wrap_prompt_cache(messages),
            max_tokens=max_tokens,
        )
        tool_stubs = self._tool_stubs_for_transcript(messages)
        if tool_stubs:
            request_kwargs["tools"] = tool_stubs
            request_kwargs["tool_choice"] = {"type": "none"}

        return request_kwargs

    @observe_model_phase("compact_summary")
    async def summarize_items(
        self,
        items: List[Dict[str, Any]],
        *,
        instruction: str,
        prompt: str,
        item_format: str = "responses",
        max_tokens: int = 4000,
        temperature: float = 0.3,
        agent_name: str = "",
        **kwargs,
    ) -> Dict[str, Any]:
        """Summarize a transcript for compaction.

        Anthropic-format transcripts (the native loop's ``messages``) are
        summarized with one direct Messages API call: the summarization prompt
        is appended as the closing user text, no session is touched and no
        hooks fire. The history still contains ``tool_use`` / ``tool_result``
        blocks, and Anthropic rejects such requests unless tools are defined,
        so minimal stub definitions for the tools seen in the transcript are
        sent with ``tool_choice: none`` — the model can only answer in text.

        Responses-format transcripts go through the LiteLLM path unless this
        model is OAuth-only, in which case there is no valid route.
        """
        if item_format != "anthropic":
            if self.use_native_api and self._is_oauth_token:
                raise DatusException(
                    ErrorCode.COMMON_UNSUPPORTED,
                    message_args={"field_name": "item_format", "your_value": item_format},
                )
            self._inject_oauth_headers(kwargs)
            return await super().summarize_items(
                items,
                instruction=instruction,
                prompt=prompt,
                item_format=item_format,
                max_tokens=max_tokens,
                temperature=temperature,
                agent_name=agent_name,
                **kwargs,
            )

        request_kwargs = self._native_summary_request(items, instruction, prompt, max_tokens)

        if self.async_anthropic_client is not None:
            async with self._anthropic_messages_stream(**request_kwargs) as stream:
                response = await stream.get_final_message()
        else:
            response = self._anthropic_messages_create(**request_kwargs)

        text = "\n".join(
            block.text
            for block in (getattr(response, "content", None) or [])
            if getattr(block, "type", None) == "text" and getattr(block, "text", "")
        )
        usage = getattr(response, "usage", None)
        input_tokens = (
            int(getattr(usage, "input_tokens", 0) or 0)
            + int(getattr(usage, "cache_read_input_tokens", 0) or 0)
            + int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        )
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        return {
            "content": text,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "model": self.model_name,
        }

    @staticmethod
    def _tool_stubs_for_transcript(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Minimal tool definitions covering every ``tool_use`` in ``messages``.

        Returns an empty list when the transcript carries no tool blocks, so a
        plain text-only history is sent without any ``tools`` parameter.
        """
        names: List[str] = []
        has_tool_blocks = False
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type in ("tool_use", "tool_result"):
                    has_tool_blocks = True
                if block_type == "tool_use":
                    name = block.get("name")
                    if isinstance(name, str) and name and name not in names:
                        names.append(name)
        if not has_tool_blocks:
            return []
        if not names:
            names.append("tool")
        return [
            {
                "name": name,
                "description": "Tool referenced by the transcript being summarized; not callable here.",
                "input_schema": {"type": "object"},
            }
            for name in names
        ]

    async def generate_with_tools_stream(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        mcp_servers: Optional[Dict[str, MCPServerStdio]] = None,
        tools: Optional[List[Any]] = None,
        instruction: str = "",
        output_type: type = str,
        strict_json_schema: bool = True,
        max_turns: int = 10,
        session=None,
        action_history_manager: Optional[ActionHistoryManager] = None,
        hooks=None,
        interrupt_controller=None,
        pending_input_queue=None,
        interaction_broker=None,
        context_rewriter=None,
        **kwargs,
    ) -> AsyncGenerator[ActionHistory, None]:
        """Generate response with streaming and tool support.

        Routes to native Anthropic API for OAuth subscription tokens,
        otherwise uses parent class LiteLLM implementation.

        The mid-run insertion plumbing (``pending_input_queue`` /
        ``interaction_broker``) is named explicitly rather than left to
        ``**kwargs``: both branches need it, and the base signature ends in
        ``**kwargs``, so forwarding it implicitly hides a dropped argument as
        "insertion silently doesn't work" instead of a TypeError.
        """
        # Route to the native Anthropic path for (a) OAuth subscription tokens
        # (LiteLLM sends x-api-key which is incompatible with Bearer auth), or
        # (b) whenever vendor-native web tools are requested — server tools can
        # only be expressed as raw tool dicts on the native Messages API, not via
        # the agents-SDK LiteLLM tool list. Non-web calls (e.g. compaction
        # summarization, which passes no builtin_web_tools) stay on LiteLLM.
        _builtin_web_tools = kwargs.get("builtin_web_tools") or {}
        _want_builtin_web = bool(
            (_builtin_web_tools.get("web_search") and self.supports_builtin_web_search())
            or (_builtin_web_tools.get("web_fetch") and self.supports_builtin_web_fetch())
        )
        if (self.use_native_api and self._is_oauth_token) or _want_builtin_web:
            if action_history_manager is None:
                action_history_manager = ActionHistoryManager()
            stream = self._generate_with_mcp_stream(
                prompt=prompt,
                mcp_servers=mcp_servers or {},
                instruction=instruction,
                output_type=output_type,
                max_turns=max_turns,
                func_tools=tools,
                action_history_manager=action_history_manager,
                interrupt_controller=interrupt_controller,
                session=session,
                hooks=hooks,
                pending_input_queue=pending_input_queue,
                interaction_broker=interaction_broker,
                context_rewriter=context_rewriter,
                **kwargs,
            )
            async with aclosing(stream):
                async for action in stream:
                    yield action
            return

        self._inject_oauth_headers(kwargs)
        try:
            stream = super().generate_with_tools_stream(
                prompt=prompt,
                mcp_servers=mcp_servers,
                tools=tools,
                instruction=instruction,
                output_type=output_type,
                strict_json_schema=strict_json_schema,
                max_turns=max_turns,
                session=session,
                action_history_manager=action_history_manager,
                hooks=hooks,
                interrupt_controller=interrupt_controller,
                pending_input_queue=pending_input_queue,
                interaction_broker=interaction_broker,
                context_rewriter=context_rewriter,
                **kwargs,
            )
            async with aclosing(stream):
                async for action in stream:
                    yield action
        except DatusException as e:
            if self._is_oauth_token and e.code == ErrorCode.MODEL_AUTHENTICATION_ERROR:
                self._diagnose_oauth_401(e)
            raise

    async def aclose(self):
        """Async cleanup of resources."""
        # Close parent class resources
        # Note: Parent class doesn't have aclose, but we keep this for future compatibility

        if hasattr(self, "proxy_client") and self.proxy_client:
            try:
                self.proxy_client.close()
                logger.debug("Proxy client closed successfully")
            except Exception as e:
                logger.warning(f"Error closing proxy client: {e}")

        if hasattr(self, "async_proxy_client") and self.async_proxy_client:
            try:
                await self.async_proxy_client.aclose()
                logger.debug("Async proxy client closed successfully")
            except Exception as e:
                logger.warning(f"Error closing async proxy client: {e}")

        if hasattr(self, "anthropic_client") and hasattr(self.anthropic_client, "close"):
            try:
                self.anthropic_client.close()
                logger.debug("Anthropic client closed successfully")
            except Exception as e:
                logger.warning(f"Error closing anthropic client: {e}")

        if hasattr(self, "async_anthropic_client") and self.async_anthropic_client is not None:
            try:
                await self.async_anthropic_client.close()
                logger.debug("Async anthropic client closed successfully")
            except Exception as e:
                logger.warning(f"Error closing async anthropic client: {e}")

    def close(self):
        """Synchronous close for backward compatibility."""
        if hasattr(self, "proxy_client") and self.proxy_client:
            try:
                self.proxy_client.close()
            except Exception as e:
                logger.warning(f"Error closing proxy client: {e}")

        if hasattr(self, "anthropic_client") and hasattr(self.anthropic_client, "close"):
            try:
                self.anthropic_client.close()
            except Exception as e:
                logger.warning(f"Error closing anthropic client: {e}")

        # Async resources can't be awaited from sync ``close()``; warn so callers
        # know to invoke ``aclose()`` instead of leaking connections/threads.
        if getattr(self, "async_anthropic_client", None) is not None or getattr(self, "async_proxy_client", None):
            logger.debug("Async anthropic/proxy clients require aclose(); sync close() cannot release them")

    def __del__(self):
        """Destructor to ensure cleanup on garbage collection."""
        try:
            self.close()
        except Exception as e:
            logger.warning(f"Error in ClaudeModel destructor: {e}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close()
