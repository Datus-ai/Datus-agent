# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""OpenAI-compatible base model for models that use OpenAI-compatible APIs."""

import asyncio
import hashlib
import inspect
import json
import os
import threading
import time
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, nullcontext
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Union

import httpx
import litellm
import openai
import yaml
from agents import ModelSettings, Runner, Tool, WebSearchTool
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError, RunErrorDetails
from agents.extensions.memory import AdvancedSQLiteSession
from agents.mcp import MCPServerStdio
from agents.result import RunResultStreaming
from litellm.exceptions import MidStreamFallbackError
from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError
from openai.types.shared.reasoning import Reasoning
from pydantic import AnyUrl

from datus.configuration.agent_config import ModelConfig
from datus.models.base import LLMBaseModel
from datus.models.chat_completions_model import ChatCompletionsDialect, DatusChatCompletionsModel, isolate_chat_headers
from datus.models.litellm_adapter import (
    LiteLLMAdapter,
    is_official_anthropic_endpoint,
    is_official_openai_endpoint,
)
from datus.models.litellm_model import DatusLitellmModel
from datus.models.mcp_result_extractors import extract_sql_contexts
from datus.models.mcp_utils import multiple_mcp_servers
from datus.models.output_truncation import ModelOutputTruncatedError
from datus.models.request_capacity import DEFAULT_CONTEXT_LENGTH, DEFAULT_MAX_TOKENS
from datus.models.tool_preflight import ToolPreflightAgent as Agent
from datus.models.tool_result_stream import ToolResultStream
from datus.observability.manager import get_observability_manager
from datus.observability.model_call import ModelCall
from datus.observability.tool_calls import observe_tool_hooks
from datus.schemas.action_history import ActionHistory, ActionHistoryManager
from datus.schemas.tool_summary import TOOL_SUMMARY_REGISTRY, detect_tool_failure
from datus.utils.constants import LLMProvider
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.image_content import image_result_for_display, redact_image_payloads
from datus.utils.json_utils import to_str
from datus.utils.loggings import configure_litellm_logging, get_logger
from datus.utils.resource_utils import read_data_file_text
from datus.utils.ssl_utils import effective_ssl_verify_for_httpx
from datus.utils.text_utils import LitellmPlaceholderStreamFilter, strip_litellm_placeholder
from datus.utils.trace_context import build_trace_span_attributes

logger = get_logger(__name__)


def describe_hosted_tool_item(raw_item: Any) -> Optional[tuple[str, Optional[str], str]]:
    """Resolve display fields for an OpenAI Responses hosted ``web_search`` run-item.

    The hosted ``web_search`` tool runs server-side, so its run-item is NOT a
    ``function_call`` and carries no ``name``/``call_id``/``arguments`` — leaving
    the stream converter to label it ``unknown``. Map it to ``web_search`` and
    surface the query/url so the CLI/web event stream shows ``web_search(...)``.

    Restricted to ``web_search_call``: the downstream deferred path normalizes
    every hosted completion through :func:`normalize_search_results`, so other
    hosted ``*_call`` items (``file_search_call`` / ``image_generation_call`` /
    ``code_interpreter_call`` …) must NOT be routed here until they get their own
    completion handling.

    Returns ``(name, call_id, arguments_json)`` for a hosted ``web_search`` item,
    or ``None`` for anything else (handled by the normal function-call path).
    """
    itype = raw_item.get("type") if isinstance(raw_item, dict) else getattr(raw_item, "type", None)
    if itype != "web_search_call":
        return None
    name = itype[: -len("_call")]  # "web_search_call" -> "web_search"

    def _get(obj: Any, key: str) -> Any:
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    call_id = _get(raw_item, "id") or _get(raw_item, "call_id")
    action = _get(raw_item, "action")
    args: dict = {}
    if action is not None:
        query = _get(action, "query") or _get(action, "queries") or _get(action, "url")
        if query:
            args["query"] = query
    return name, call_id, json.dumps(args, ensure_ascii=False)


# LiteLLM configuration
# Enable dropping unsupported parameters for providers that don't support them
# This allows us to set reasoning=Reasoning(effort=...) for preserve_thinking_blocks
# while LiteLLM automatically drops reasoning_effort for providers like Moonshot
litellm.drop_params = True
# Enable modify_params to handle Anthropic tool calling requirements
# When tool_choice is set but tools is empty, LiteLLM will add a dummy tool
litellm.modify_params = True
litellm.set_verbose = False
# Suppress "Provider List: ..." debug prints to stdout when LiteLLM encounters
# model names not in its built-in list (e.g. Coding Plan models like kimi-for-coding)
litellm.suppress_debug_info = True
configure_litellm_logging()

# Module-level cache for model specs loaded from conf/providers.yml
_MODEL_SPECS_CACHE: Optional[Dict[str, Dict[str, int]]] = None
_MODEL_SPECS_DETAILS: Optional[dict] = None
_MODEL_SPECS_LOCK = threading.Lock()


def _load_model_specs() -> Dict[str, Dict[str, int]]:
    """Overlay automatically resolved metadata on the bundled fallback specs.

    Rebuild when the shared catalog resolver refreshes or switches Agent homes.
    Explicit ModelConfig overrides are applied separately by the model methods.
    """
    global _MODEL_SPECS_CACHE, _MODEL_SPECS_DETAILS
    try:
        from datus.cli.provider_model_catalog import resolve_model_details

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            details = resolve_model_details()
        else:
            details = resolve_model_details(refresh=False)
    except Exception as e:
        logger.debug(f"Failed to resolve model catalog, using local specs: {e}")
        details = None
    with _MODEL_SPECS_LOCK:
        if _MODEL_SPECS_CACHE is None or _MODEL_SPECS_DETAILS is not details:
            specs: Dict[str, Dict[str, int]] = {}
            try:
                text = read_data_file_text("conf/providers.yml")
                catalog = yaml.safe_load(text)
                raw_specs = catalog.get("model_specs") or {}
                if isinstance(raw_specs, dict):
                    specs = {
                        k: dict(v) for k, v in raw_specs.items() if isinstance(k, str) and k and isinstance(v, dict)
                    }
            except Exception as e:
                logger.warning(f"Failed to load model_specs from providers.yml, using empty specs: {e}")

            # Exact catalog metadata supersedes offline defaults, field by field.
            offline_output_defaults = {name: spec.get("max_tokens") for name, spec in specs.items()}
            if details:
                for entries in details.values():
                    for entry in entries:
                        slug = entry.get("id") if isinstance(entry, dict) else None
                        if not isinstance(slug, str) or not slug:
                            continue
                        for field in ("context_length", "max_tokens"):
                            value = entry.get(field)
                            if type(value) is int and value > 0:
                                if field == "max_tokens":
                                    # Catalog ceilings describe a serving provider;
                                    # a larger ceiling must not inflate the existing
                                    # default budget used for ordinary requests.
                                    known = offline_output_defaults.get(slug)
                                    lite = litellm.model_cost.get(
                                        slug, litellm.model_cost.get(f"openrouter/{slug}", {})
                                    ).get("max_output_tokens")
                                    baseline = known or lite or DEFAULT_MAX_TOKENS
                                    model_spec = specs.setdefault(slug, {})
                                    model_spec["default_max_tokens"] = min(
                                        model_spec.get("default_max_tokens", baseline), value, baseline
                                    )
                                specs.setdefault(slug, {})[field] = value

            _MODEL_SPECS_CACHE = specs
            _MODEL_SPECS_DETAILS = details
        return _MODEL_SPECS_CACHE


def _set_observability_span_attribute(span: Any, key: str, value: Any) -> None:
    if span is None or value is None:
        return
    try:
        if not isinstance(value, (str, bool, int, float)):
            value = to_str(value)
        span.set_attribute(key, value)
    except Exception:
        return


def _agents_trace_baggage(agent_name: Optional[str]):
    attrs = build_trace_span_attributes(operation=agent_name or "agent", run_type="llm")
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


def classify_openai_compatible_error(error: Exception) -> tuple[ErrorCode, bool]:
    """Classify OpenAI-compatible API errors and return error code and whether it's retryable."""
    error_msg = str(error).lower()

    # TLS certificate failures must be detected first: the litellm SSL error
    # string contains "internal" (from InternalServerError) and would otherwise
    # be misclassified as a retryable MODEL_API_ERROR. Not retryable — retrying a
    # cert mismatch never helps. The dedicated code carries the ssl_verify hint.
    from datus.utils.ssl_utils import is_ssl_cert_verification_error

    if is_ssl_cert_verification_error(error):
        return ErrorCode.MODEL_SSL_CERT_ERROR, False

    if isinstance(error, APIError):
        if getattr(error, "status_code", None) in (408, 504):
            return ErrorCode.MODEL_TIMEOUT_ERROR, True
        # Handle specific HTTP status codes and error types
        if any(indicator in error_msg for indicator in ["401", "unauthorized", "authentication"]):
            return ErrorCode.MODEL_AUTHENTICATION_ERROR, False
        elif any(indicator in error_msg for indicator in ["403", "forbidden", "permission"]):
            return ErrorCode.MODEL_PERMISSION_ERROR, False
        elif any(indicator in error_msg for indicator in ["404", "not found"]):
            return ErrorCode.MODEL_NOT_FOUND, False
        elif any(indicator in error_msg for indicator in ["413", "too large", "request size"]):
            return ErrorCode.MODEL_REQUEST_TOO_LARGE, False
        elif any(indicator in error_msg for indicator in ["429", "rate limit", "quota", "billing"]):
            if any(indicator in error_msg for indicator in ["quota", "billing"]):
                return ErrorCode.MODEL_QUOTA_EXCEEDED, False
            else:
                return ErrorCode.MODEL_RATE_LIMIT, True
        elif any(indicator in error_msg for indicator in ["500", "internal", "server error"]):
            return ErrorCode.MODEL_API_ERROR, True
        elif any(indicator in error_msg for indicator in ["502", "503", "overloaded"]):
            return ErrorCode.MODEL_OVERLOADED, True
        elif any(indicator in error_msg for indicator in ["400", "bad request", "invalid"]):
            return ErrorCode.MODEL_INVALID_RESPONSE, False

    if isinstance(error, RateLimitError):
        return ErrorCode.MODEL_RATE_LIMIT, True

    if isinstance(error, APITimeoutError):
        return ErrorCode.MODEL_TIMEOUT_ERROR, True

    if isinstance(error, APIConnectionError):
        return ErrorCode.MODEL_CONNECTION_ERROR, True

    # Default to general request failure
    return ErrorCode.MODEL_REQUEST_FAILED, False


# ----------------------------------------------------------------------
# Tool result summary helpers
# ----------------------------------------------------------------------
#
# ``short_desc`` (= ``ActionHistory.output["summary"]``) is rendered in the
# CLI and surfaced as ``shortDesc`` in the streaming SSE payload. The
# per-tool formatter logic now lives in ``datus.schemas.tool_summary`` so
# CLI compact rendering and SSE share a single source of truth.


# Failure detection is shared across all model backends so OpenAI-compatible,
# Claude-native and Codex render ✗ identically for FuncToolResult(success=0).
# Kept as a module-level alias for backward-compatible imports.
_detect_tool_failure = detect_tool_failure


class OpenAICompatibleModel(LLMBaseModel):
    """
    Base class for models that use OpenAI-compatible APIs.

    Provides common functionality for:
    - Session management for multi-turn conversations
    - OpenAI client setup and configuration
    - Unified tool execution (replacing generate_with_mcp)
    - Streaming support
    - Error handling and retry logic
    """

    def __init__(self, model_config: ModelConfig, **kwargs):
        """Initialize provider settings, request capacity and optional process-level TLS configuration."""
        super().__init__(model_config, **kwargs)

        self.model_config = model_config
        self.model_name = model_config.model
        self.api_key = self._get_api_key()
        self.base_url = self._get_base_url()
        self.default_headers = dict(self.model_config.default_headers) if self.model_config.default_headers else None

        # Keep chat's existing process-level TLS setup. Isolated background
        # callers that opt out of it need a request-local client instead.
        from datus.utils.ssl_utils import (
            is_pem_cert_content,
            materialize_ca_bundle,
            resolve_ssl_verify_for_httpx,
            ssl_verify_to_env,
        )

        ssl_verify_cfg = getattr(self.model_config, "ssl_verify", None)
        # Only act on real bool/str config values; a non-(bool|str) (e.g. unset, or a
        # test double) leaves behavior untouched.
        if isinstance(ssl_verify_cfg, (bool, str)):
            # Native httpx path (ClaudeModel reads self.ssl_verify): inline PEM
            # content -> in-memory SSLContext (no file); else normalized bool/path.
            self.ssl_verify = resolve_ssl_verify_for_httpx(ssl_verify_cfg)
            # litellm path only accepts a CA bundle via a file path, so spill inline
            # PEM content to a temp file; bool/path reuse the already-normalized
            # self.ssl_verify (avoids a second normalize + duplicate warning).
            if not kwargs.get("configure_ssl_env", True):
                pass
            elif is_pem_cert_content(ssl_verify_cfg):
                os.environ["SSL_VERIFY"] = materialize_ca_bundle(ssl_verify_cfg)
            else:
                os.environ["SSL_VERIFY"] = ssl_verify_to_env(self.ssl_verify)
        else:
            self.ssl_verify = None

        self._request_ssl_verify = self.ssl_verify if not kwargs.get("configure_ssl_env", True) else None

        self.litellm_adapter = LiteLLMAdapter(
            provider=model_config.type,
            model=model_config.model,
            api_key=self.api_key,
            base_url=self.base_url,
            enable_thinking=model_config.enable_thinking,
            reasoning_effort=model_config.reasoning_effort,
            default_headers=self.default_headers,
            ssl_verify=self._request_ssl_verify,
            max_retries=0 if model_config.max_retry == 1 else None,
        )
        # Native Chat Completions clients never read LiteLLM's SSL_VERIFY.
        if self.litellm_adapter.uses_native_chat_completions():
            self.litellm_adapter.ssl_verify = self.ssl_verify
        if model_config.type.lower() == "openai":
            self.base_url = self.litellm_adapter.base_url

        # Context for tracing ToDo: replace it with Context object
        self.current_node = None

        # Cache for model info
        self._model_info = None

    def _get_api_key(self) -> str:
        """Get API key from config or environment. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement _get_api_key")

    def _get_base_url(self) -> Optional[str]:
        """Get base URL from config. Override in subclasses if needed."""
        return self.model_config.base_url

    def _is_official_openai_api(self) -> bool:
        """Return True only for official OpenAI API endpoints."""
        return self.litellm_adapter._is_official_openai()

    def _supports_cache_write_usage(self) -> bool:
        """Return whether provider-reported cache writes are billable here."""
        routed_provider = getattr(self.litellm_adapter, "provider", self.model_config.type)
        if is_official_openai_endpoint(routed_provider, self.base_url):
            return True
        return routed_provider in (LLMProvider.CLAUDE, LLMProvider.ANTHROPIC) and is_official_anthropic_endpoint(
            self.base_url
        )

    def _default_prompt_cache_retention(self) -> Optional[str]:
        """Set known OpenAI retention policies; otherwise defer to the API default."""
        if not self._is_official_openai_api():
            return None
        # GPT-6 Astra rejects in_memory and requires extended prompt caching.
        if self.model_name.startswith(("gpt-5", "gpt-6-astra")):
            return "24h"
        return None

    def _model_supports_reasoning(self) -> bool:
        """Use LiteLLM's model metadata to decide whether to send reasoning effort."""
        adapter = self.litellm_adapter
        if adapter.uses_native_chat_completions():
            dialect = ChatCompletionsDialect.from_adapter(adapter)
            if dialect.provider in {"deepseek", "kimi"}:
                from datus.models.litellm_adapter import is_known_non_thinking_model

                return not is_known_non_thinking_model(dialect.provider, dialect.model)
            if dialect.uses_completion_tokens:
                return True
            if dialect.provider == "openrouter":
                return dialect.router_reasoning
        try:
            return bool(litellm.supports_reasoning(model=self.litellm_adapter.litellm_model_name))
        except Exception as e:
            logger.debug(f"litellm.supports_reasoning raised for {self.model_name}: {e}")
        # The transport still filters unsupported parameters for unknown deployments.
        return True

    def _default_prompt_cache_key(self, agent_name: str) -> Optional[str]:
        """Build a stable prompt cache key for requests with shared prefixes."""
        if not self._is_official_openai_api():
            return None

        node_name = ""
        datasource = ""
        if getattr(self, "current_node", None):
            try:
                node_name = self.current_node.get_node_name()
            except Exception:
                node_name = getattr(self.current_node, "node_type", "") or ""
            agent_config = getattr(self.current_node, "agent_config", None)
            if agent_config:
                datasource = getattr(agent_config, "current_datasource", "") or ""

        raw_key = "|".join(
            [
                "openai-prompt-cache",
                self.model_name,
                agent_name,
                node_name,
                datasource,
            ]
        )
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _setup_custom_json_encoder():
        """Setup custom JSON encoder for special types (AnyUrl, date, datetime).

        Note: For snowflake mcp server compatibility, can be removed after using native db tools.
        """

        class CustomJSONEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, AnyUrl):
                    return str(obj)
                if isinstance(obj, (date, datetime)):
                    return obj.isoformat()
                return super().default(obj)

        json._default_encoder = CustomJSONEncoder()

    def _with_retry(
        self, operation_func, operation_name: str = "operation", max_retries: int = 3, base_delay: float = 1.0
    ):
        """
        Generic retry wrapper for synchronous operations.

        Args:
            operation_func: Function to execute (should raise API exceptions on failure)
            operation_name: Name of the operation for logging
            max_retries: Maximum number of retries
            base_delay: Base delay for exponential backoff

        Returns:
            Result from operation_func
        """
        for attempt in range(max_retries + 1):
            try:
                return operation_func()
            except (APIError, RateLimitError, APIConnectionError, APITimeoutError) as e:
                error_code, is_retryable = classify_openai_compatible_error(e)

                if is_retryable and attempt < max_retries:
                    delay = base_delay * (2**attempt)  # Exponential backoff
                    logger.warning(
                        f"API error in {operation_name} (attempt {attempt + 1}/{max_retries + 1}): "
                        f"{error_code.code} - {error_code.desc}. Retrying in {delay:.1f}s... upstream={e!s}"
                    )
                    time.sleep(delay)
                    continue
                else:
                    # Max retries reached or non-retryable error. Surface the
                    # upstream message verbatim — the wrapper code/desc is
                    # often too generic (300002 covers both a rejected request
                    # and an unusable response) and operators end up grepping
                    # litellm tracebacks to figure out what really broke. Keep
                    # ``str(e)`` on the same line so a single CloudWatch entry
                    # has everything, and carry it on the exception too: the
                    # log is not visible to whoever catches this (the CLI
                    # prints the exception message, and the permission
                    # reviewer's fail-closed warning quotes it).
                    logger.error(
                        f"API error in {operation_name} after {attempt + 1} attempts: "
                        f"{error_code.code} - {error_code.desc}. upstream={e!s}"
                    )
                    raise DatusException(error_code, message_args={"error_detail": str(e)})
            except Exception as e:
                logger.error(f"Unexpected error in {operation_name}: {str(e)}")
                raise

    async def _with_retry_async(
        self, operation_func, operation_name: str = "operation", max_retries: int = 3, base_delay: float = 1.0
    ):
        """
        Generic retry wrapper for asynchronous operations.

        Args:
            operation_func: Async function to execute (should raise API exceptions on failure)
            operation_name: Name of the operation for logging
            max_retries: Maximum number of retries
            base_delay: Base delay for exponential backoff

        Returns:
            Result from operation_func
        """
        for attempt in range(max_retries + 1):
            try:
                return await operation_func()
            except ModelBehaviorError as e:
                # LLM hallucinated a non-existent tool or produced malformed output.
                # Retry since the LLM may behave correctly on the next attempt.
                if attempt < max_retries:
                    delay = base_delay * (2**attempt)
                    logger.warning(
                        f"Model behavior error in {operation_name} (attempt {attempt + 1}/{max_retries + 1}): "
                        f"{str(e)}. Retrying in {delay:.1f}s..."
                    )
                    await asyncio.sleep(delay)
                    continue
                else:
                    logger.error(f"Model behavior error in {operation_name} after {attempt + 1} attempts: {str(e)}")
                    raise
            except (APIError, RateLimitError, APIConnectionError, APITimeoutError) as e:
                error_code, is_retryable = classify_openai_compatible_error(e)

                if is_retryable and attempt < max_retries:
                    delay = base_delay * (2**attempt)  # Exponential backoff
                    logger.warning(
                        f"API error in {operation_name} (attempt {attempt + 1}/{max_retries + 1}): "
                        f"{error_code.code} - {error_code.desc}. Retrying in {delay:.1f}s... upstream={e!s}"
                    )
                    await asyncio.sleep(delay)
                    continue
                else:
                    # Max retries reached or non-retryable error — same
                    # reasoning as the sync ``_with_retry`` path: carry the
                    # upstream message on both the log line and the exception.
                    logger.error(
                        f"API error in {operation_name} after {attempt + 1} attempts: "
                        f"{error_code.code} - {error_code.desc}. upstream={e!s}"
                    )
                    raise DatusException(error_code, message_args={"error_detail": str(e)})
            except Exception as e:
                logger.error(f"Unexpected error in {operation_name}: {str(e)}")
                raise

    def _suppresses_sampling_params(self) -> bool:
        """True when the routed provider rejects ``temperature`` / ``top_p``.

        Neither sampling knob is ever sent to Anthropic:
          * ``top_p`` — rejected alongside ``temperature`` with HTTP 400 /
            ``invalid_request_error`` (the claude-sonnet-4.x family enforces
            this strictly).
          * ``temperature`` — the claude-*-5 family rejects it outright
            ("`temperature` is deprecated for this model."), which made those
            models fail EVERY call.

        Gating on the family rather than a per-model spec means a newly
        released Claude model works on day one instead of 400ing until the
        catalog catches up. The gate reads the **routed** provider
        (``litellm_adapter.provider``), not the model class — operators may
        configure ``type=openai`` with a Claude model name, in which case
        ``LiteLLMAdapter`` auto-routes to Anthropic and the suppression must
        still apply. ``anthropic`` is covered as the documented alias of
        ``claude`` (see :class:`~datus.utils.constants.LLMProvider`) so a
        routed provider under either spelling is treated the same.

        Every request path must consult this: ``generate`` for completions and
        ``_build_agent`` for the Agents-SDK tool / streaming path. Anthropic
        applies its own defaults for both parameters.
        """
        return getattr(self.litellm_adapter, "provider", "") in (LLMProvider.CLAUDE, LLMProvider.ANTHROPIC)

    def generate(self, prompt: Any, enable_thinking: bool | None = None, **kwargs) -> str:
        """
        Generate a response from the model with error handling and retry logic.

        Uses the routed Chat Completions transport with shared tracing.

        Args:
            prompt: The input prompt (string or list of messages)
            enable_thinking: Enable thinking mode for hybrid models (default: uses model_config)
            **kwargs: Additional generation parameters

        Returns:
            Generated text response
        """
        # Fall back to model_config.enable_thinking if not explicitly provided
        if enable_thinking is None:
            enable_thinking = self.model_config.enable_thinking

        if self.litellm_adapter.uses_native_chat_completions() is True:
            return self._generate_native_chat(prompt, enable_thinking, **kwargs)

        def _generate_operation():
            # Keep the qualified name on LiteLLM routes.
            params = {
                "model": self.litellm_adapter.litellm_model_name,
                "api_key": self.api_key,
            }

            # Add base_url if specified
            if self.base_url:
                params["api_base"] = self.base_url

            # Add custom headers for Coding Plan endpoints
            if self.default_headers:
                params["extra_headers"] = self.default_headers

            # Neither sampling knob is ever sent to Anthropic — see
            # ``_suppresses_sampling_params`` for which providers and why.
            # Suppression is unconditional, ahead of kwargs and model_config
            # alike: no caller-supplied value can make such a request valid.
            suppress_sampling_params = self._suppresses_sampling_params()
            suppress_top_p = suppress_sampling_params

            # Add temperature: priority is kwargs > model_config > default (0.7).
            # An explicit ``None`` in kwargs is the caller's "drop this param"
            # signal, kept symmetric with the top_p path.
            if suppress_sampling_params:
                pass
            elif "temperature" in kwargs:
                if kwargs["temperature"] is not None:
                    params["temperature"] = kwargs["temperature"]
            elif self.model_config.temperature is not None:
                # Use temperature from model config (e.g., kimi-k2.6 requires temperature=1)
                params["temperature"] = self.model_config.temperature
            elif not hasattr(self, "_uses_completion_tokens_parameter") or not self._uses_completion_tokens_parameter():
                # Add default temperature only for non-reasoning models
                params["temperature"] = 0.7

            # Add top_p: same priority + same explicit-None contract as
            # temperature above, EXCEPT for Anthropic where we never send it.
            if suppress_top_p:
                pass
            elif "top_p" in kwargs:
                if kwargs["top_p"] is not None:
                    params["top_p"] = kwargs["top_p"]
            elif self.model_config.top_p is not None:
                # Use top_p from model config (e.g., kimi-k2.6 requires top_p=0.95)
                params["top_p"] = self.model_config.top_p
            elif not hasattr(self, "_uses_completion_tokens_parameter") or not self._uses_completion_tokens_parameter():
                # Add default top_p only for non-reasoning models
                params["top_p"] = 1.0

            # Resolve max_tokens / max_completion_tokens.
            # Priority: kwargs > the shared configured/resolved capacity default.
            explicit_max_tokens = kwargs.get("max_tokens")
            explicit_max_completion = kwargs.get("max_completion_tokens")
            if explicit_max_tokens is not None:
                params["max_tokens"] = explicit_max_tokens
            if explicit_max_completion is not None:
                params["max_completion_tokens"] = explicit_max_completion
            if explicit_max_tokens is None and explicit_max_completion is None:
                default_max_tokens = self.request_capacity().request_output_limit()
                if isinstance(default_max_tokens, int) and default_max_tokens > 0:
                    uses_completion = (
                        hasattr(self, "_uses_completion_tokens_parameter") and self._uses_completion_tokens_parameter()
                    )
                    if uses_completion:
                        params["max_completion_tokens"] = default_max_tokens
                    else:
                        params["max_tokens"] = default_max_tokens

            # Filter out handled parameters from remaining kwargs
            excluded_params = ["temperature", "top_p", "max_tokens", "max_completion_tokens"]
            params.update({k: v for k, v in kwargs.items() if k not in excluded_params})

            # Convert prompt to messages format
            if isinstance(prompt, list):
                messages = prompt
            else:
                messages = [{"role": "user", "content": str(prompt)}]

            uses_completion = "max_completion_tokens" in params or (
                hasattr(self, "_uses_completion_tokens_parameter") and self._uses_completion_tokens_parameter()
            )
            return self._chat_generation(params, messages, enable_thinking, uses_completion)

        result = self._with_retry(_generate_operation, "text generation")

        # Return just the content for backward compatibility, but LangSmith will capture the full result
        if isinstance(result, dict):
            return result.get("content", "")
        return result

    def _generate_native_chat(self, prompt: Any, enable_thinking: bool, **kwargs: Any) -> str:
        dialect = ChatCompletionsDialect.from_adapter(self.litellm_adapter)
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        for key, default in (("temperature", 0.7), ("top_p", 1.0)):
            value = getattr(self.model_config, key)
            kwargs.setdefault(key, value if value is not None else default)
        kwargs.setdefault("reasoning_effort", self.litellm_adapter.reasoning_effort_level)
        params = dialect.prepare_request({**kwargs, "messages": messages})
        messages = params.pop("messages")
        uses_completion = dialect.uses_completion_tokens or "max_completion_tokens" in params
        # Keyless endpoints require an explicit per-request opt-out in the SDK.
        if not self.api_key and "authorization" not in httpx.Headers(self.default_headers):
            params["extra_headers"] = {"Authorization": openai.omit, **(params.get("extra_headers") or {})}
        verify = effective_ssl_verify_for_httpx(self.ssl_verify)
        with openai.OpenAI(
            api_key=self.api_key or "",
            _enforce_credentials=bool(self.api_key),
            base_url=dialect.base_url,
            default_headers=self.default_headers,
            http_client=httpx.Client(verify=verify) if verify is not None else None,
            max_retries=0,
        ) as client:
            isolate_chat_headers(client, self.default_headers)
            result = self._with_retry(
                lambda: self._chat_generation(params, messages, enable_thinking, uses_completion, client),
                "text generation",
            )
            return result["content"]

    def _chat_generation(
        self,
        params: dict,
        messages: list,
        enable_thinking: bool,
        uses_completion: bool,
        client: openai.OpenAI | None = None,
    ) -> dict:
        """Run one checked attempt with the same tracing and output contract on both transports."""
        routed_provider = self.litellm_adapter.provider
        observability = get_observability_manager()
        span_attributes = {
            "datus.operation": "llm.generate",
            "langfuse.observation.type": "generation",
            "datus.model.litellm_name": self.litellm_adapter.litellm_model_name,
            "openinference.span.kind": "LLM",
            "llm.model_name": self.model_name,
        }
        if routed_provider:
            span_attributes["llm.provider"] = str(routed_provider)
            span_attributes["llm.system"] = str(routed_provider)
        if observability.content_enabled("prompts"):
            span_attributes["input.value"] = json.dumps(observability.redact(messages), default=str)
            span_attributes["input.mime_type"] = "application/json"

        with (
            observability.span("llm.generate", span_attributes) as span,
            ModelCall(
                model=self.model_name,
                model_impl="openai_chat_completions" if client else "litellm",
                protocol="chat_completions",
                endpoint=client.base_url if client else params.get("api_base", params.get("base_url")),
            ) as call,
        ):
            call.bind_span(span)
            effective = self.check_request(
                {**params, "messages": messages}, "max_completion_tokens" if uses_completion else "max_tokens"
            )
            call.request(effective)
            if client:
                raw = client.chat.completions.with_raw_response.create(**effective)
                call.response(raw)
                response = raw.parse()
            else:
                response = litellm.completion(**effective)
            call.response(response)
            message = response.choices[0].message
            content = strip_litellm_placeholder(message.content)

            # Handle reasoning content for reasoning models (DeepSeek R1, OpenAI O-series)
            reasoning_content = None
            if enable_thinking:
                if hasattr(message, "reasoning_content") and message.reasoning_content:
                    reasoning_content = message.reasoning_content
                    # If main content is empty but reasoning_content exists, use reasoning_content
                    if not content or content.strip() == "":
                        content = reasoning_content
                    logger.debug(f"Found reasoning_content: {reasoning_content[:100]}...")

            final_content = content or ""

            if hasattr(self, "_save_llm_trace"):
                self._save_llm_trace(messages, final_content, reasoning_content)

            # Extract usage information for LangSmith tracking
            usage_info = {}
            if hasattr(response, "usage") and response.usage:
                usage_info = {
                    "input_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "output_tokens": getattr(response.usage, "completion_tokens", 0),
                    "total_tokens": getattr(response.usage, "total_tokens", 0),
                }
                logger.debug(f"Token usage: {usage_info}")

            finish_reason = response.choices[0].finish_reason if response.choices else None
            response_model = response.model if hasattr(response, "model") else self.model_name
            _set_observability_span_attribute(span, "llm.finish_reason", finish_reason)
            _set_observability_span_attribute(span, "llm.model_name", response_model)
            _set_observability_span_attribute(span, "llm.token_count.prompt", usage_info.get("input_tokens"))
            _set_observability_span_attribute(span, "llm.token_count.completion", usage_info.get("output_tokens"))
            _set_observability_span_attribute(span, "llm.token_count.total", usage_info.get("total_tokens"))
            if observability.content_enabled("responses"):
                _set_observability_span_attribute(span, "output.value", to_str(observability.redact(final_content)))
                _set_observability_span_attribute(span, "output.mime_type", "text/plain")
            if reasoning_content and observability.content_enabled("reasoning"):
                _set_observability_span_attribute(
                    span, "datus.llm.reasoning", to_str(observability.redact(reasoning_content))
                )

            # Return structured data for LangSmith to capture
            return {
                "content": final_content or "",
                "usage": usage_info,
                "model": self.model_name,
                "response_metadata": {
                    "finish_reason": finish_reason,
                    "model": response_model,
                },
            }

    def generate_with_json_output(self, prompt: Any, **kwargs) -> Dict:
        """
        Generate a JSON response with error handling.

        Args:
            prompt: Input prompt
            **kwargs: Additional parameters

        Returns:
            Parsed JSON dictionary
        """
        # Set JSON mode
        json_kwargs = kwargs.copy()
        # ``output_schema`` is understood by schema-capable adapters such as
        # CodexModel, but it is not a LiteLLM completion parameter. Callers
        # that need portable structured output include the schema in-band and
        # validate the returned object; never leak this internal kwarg to the
        # provider request.
        json_kwargs.pop("output_schema", None)
        json_kwargs["response_format"] = {"type": "json_object"}

        # Pass through enable_thinking if provided
        enable_thinking_param = json_kwargs.pop("enable_thinking", None)
        response_text = self.generate(prompt, enable_thinking=enable_thinking_param, **json_kwargs)

        try:
            parsed_json = json.loads(response_text)
            # For LangSmith tracing, we want to capture metadata but return the actual JSON for backward compatibility
            return parsed_json
        except json.JSONDecodeError:
            # Try to extract JSON from response
            import re

            json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if json_match:
                try:
                    parsed_json = json.loads(json_match.group(0))
                    return parsed_json
                except json.JSONDecodeError:
                    pass

            return {"error": "Failed to parse JSON response", "raw_response": response_text}

    @staticmethod
    def _maybe_add_builtin_web_search(tools: Optional[List[Tool]], kwargs: dict) -> Optional[List[Tool]]:
        """Append the OpenAI hosted ``WebSearchTool`` when the node opts in.

        Only OpenAIModel sets ``supports_builtin_web_search`` (the node then passes
        ``builtin_web_tools={"web_search": True}``), so this is a no-op for every
        other OpenAI-compatible provider. The hosted tool is served by the OpenAI
        Responses API; the local ``web_search`` function tool is suppressed by the
        node when this is active. Idempotent.
        """
        if not (kwargs.get("builtin_web_tools") or {}).get("web_search"):
            return tools
        tools = list(tools or [])
        if not any(isinstance(t, WebSearchTool) for t in tools):
            tools.append(WebSearchTool())
        return tools

    @staticmethod
    def _build_hosted_search_completion(
        call_id: str,
        tool_name: str,
        arguments: str,
        args_str: str,
        query: str,
        sources: List[Dict[str, Any]],
        start_time: Optional[datetime] = None,
    ) -> ActionHistory:
        """Build the completion for a single hosted ``web_search`` call.

        OpenAI's hosted search returns no results on the call item; the only
        per-call metadata available in-stream is ``action.sources`` (URLs, no
        titles). We use those as the canonical result and emit the completion
        immediately so the CLI stops the in-progress spinner as soon as the
        server-side search returns, rather than pinning it until stream end. The
        richer ``url_citation`` titles still surface inline in the assistant
        answer text.
        """
        from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
        from datus.schemas.web_result import normalize_search_results, web_search_short_summary

        canonical = normalize_search_results(query, sources or [])
        summary = web_search_short_summary(canonical)
        kwargs: Dict[str, Any] = dict(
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
        if start_time is not None:
            kwargs["start_time"] = start_time
        done_action = ActionHistory(**kwargs)
        done_action.end_time = datetime.now()
        return done_action

    def summary_capacity_checker(
        self, instruction: str, prompt: str, item_format: str, output_tokens: int
    ) -> Callable[[List[Any]], int]:
        """Include SDK conversion and system-message framing when sizing summaries."""
        if item_format != "responses":
            return super().summary_capacity_checker(instruction, prompt, item_format, output_tokens)
        from datus.models.request_capacity import guard_request
        from datus.models.summary_chunks import summary_input

        if self.litellm_adapter.uses_native_chat_completions():
            transport = ChatCompletionsDialect.from_adapter(self.litellm_adapter)
            settings = self._model_settings("default_agent", output_tokens, [])
        else:
            agent = self._build_agent(instruction, str, True, {}, [], max_tokens=output_tokens)
            transport, settings = agent.model, agent.model_settings
        capacity = self.request_capacity()

        def check(items: List[Any]) -> int:
            payload = transport.capacity_payload(instruction, summary_input(items, prompt), settings, [], None, [])
            return guard_request(capacity, payload)

        return check

    async def generate_with_tools(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        tools: Optional[List[Tool]] = None,
        mcp_servers: Optional[Dict[str, MCPServerStdio]] = None,
        instruction: str = "",
        output_type: type = str,
        strict_json_schema: bool = True,
        max_turns: int = 10,
        session: Optional[AdvancedSQLiteSession] = None,
        action_history_manager: Optional[ActionHistoryManager] = None,
        hooks=None,
        **kwargs,
    ) -> Dict:
        """
        Generate response with unified tool support (replaces generate_with_mcp).

        Args:
            prompt: Input prompt
            mcp_servers: Optional MCP servers to use
            tools: Optional regular tools to use
            instruction: System instruction
            output_type: Expected output type (use Pydantic models for structured output)
            strict_json_schema: Enable strict JSON schema mode for structured output (default: True)
            max_turns: Maximum conversation turns
            session: Optional session for context
            action_history_manager: Action history manager for tracking
            **kwargs: Additional parameters

        Returns:
            Dict with content and sql_contexts
        """
        # Resolve remote metadata off the event loop before building the agent.
        from datus.cli.provider_model_catalog import resolve_model_details

        await asyncio.to_thread(resolve_model_details)
        tools = self._maybe_add_builtin_web_search(tools, kwargs)
        # Use the internal method that returns a Dict
        result = await self._generate_with_tools_internal(
            prompt,
            mcp_servers,
            tools,
            instruction,
            output_type,
            strict_json_schema,
            max_turns,
            session,
            hooks,
            **kwargs,
        )

        # Enhance result with tracing metadata
        enhanced_result = {
            **result,
            "model": self.model_name,
            "max_turns": max_turns,
            "tool_count": len(tools) if tools else 0,
            "mcp_server_count": len(mcp_servers) if mcp_servers else 0,
            "instruction_length": len(instruction),
            "prompt_length": len(prompt),
        }

        return enhanced_result

    async def generate_with_tools_stream(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        mcp_servers: Optional[Dict[str, MCPServerStdio]] = None,
        tools: Optional[List[Any]] = None,
        instruction: str = "",
        output_type: type = str,
        strict_json_schema: bool = True,
        max_turns: int = 10,
        session: Optional[AdvancedSQLiteSession] = None,
        action_history_manager: Optional[ActionHistoryManager] = None,
        hooks=None,
        interrupt_controller=None,
        pending_input_queue=None,
        interaction_broker=None,
        context_rewriter=None,
        **kwargs,
    ) -> AsyncGenerator[ActionHistory, None]:
        """
        Generate response with streaming and tool support (replaces generate_with_mcp_stream).

        Args:
            prompt: Input prompt
            mcp_servers: Optional MCP servers
            tools: Optional regular tools
            instruction: System instruction
            output_type: Expected output type (use Pydantic models for structured output)
            strict_json_schema: Enable strict JSON schema mode for structured output (default: True)
            max_turns: Maximum turns
            session: Optional session
            action_history_manager: Action history manager
            **kwargs: Additional parameters

        Yields:
            ActionHistory objects for streaming updates
        """
        from datus.cli.provider_model_catalog import resolve_model_details

        await asyncio.to_thread(resolve_model_details)
        if action_history_manager is None:
            action_history_manager = ActionHistoryManager()

        tools = self._maybe_add_builtin_web_search(tools, kwargs)
        stream = self._generate_with_tools_stream_internal(
            prompt,
            mcp_servers,
            tools,
            instruction,
            output_type,
            strict_json_schema,
            max_turns,
            session,
            action_history_manager,
            hooks,
            interrupt_controller=interrupt_controller,
            pending_input_queue=pending_input_queue,
            interaction_broker=interaction_broker,
            context_rewriter=context_rewriter,
            **kwargs,
        )
        async with aclosing(stream):
            async for action in stream:
                yield action

    def _build_agent(
        self,
        instruction: str,
        output_type: type,
        strict_json_schema: bool,
        connected_servers: dict,
        tools: Optional[List[Tool]],
        hooks=None,
        agent_name: str = "default_agent",
        max_tokens: Optional[int] = None,
    ) -> Agent:
        """Build Agent with consistent configuration for both streaming and non-streaming paths."""
        actual_output_type = output_type
        enable_structured_output = False
        if output_type is not str:
            from agents import AgentOutputSchema

            actual_output_type = AgentOutputSchema(output_type, strict_json_schema=strict_json_schema)
            enable_structured_output = True
            logger.debug(
                f"Wrapped output_type with AgentOutputSchema: type={output_type.__name__}, strict={strict_json_schema}"
            )

        settings = self._model_settings(agent_name, max_tokens, tools)
        sdk_model = self.litellm_adapter.get_agents_sdk_model()
        sdk_model._datus_capacity = self.request_capacity()
        max_retry = getattr(self.model_config, "max_retry", 3)
        if isinstance(sdk_model, DatusLitellmModel):
            sdk_model.request_ssl_verify = self._request_ssl_verify
            sdk_model.request_max_retries = 0 if max_retry == 1 else None
        sdk_model.empty_stream_attempts = max_retry
        sdk_model.empty_stream_retry_interval = getattr(self.model_config, "retry_interval", 2.0)

        # DeepSeek requires "json" keyword in prompt for JSON mode
        final_instruction = instruction
        if enable_structured_output and self.litellm_adapter.provider == "deepseek":
            if "json" not in instruction.lower():
                final_instruction = f"{instruction}\n\nIMPORTANT: Return output in valid JSON format."
                logger.debug("Added JSON keyword to instructions for DeepSeek")

        agent_kwargs = {
            "name": agent_name,
            "instructions": final_instruction,
            "output_type": actual_output_type,
            "model": sdk_model,
            "model_settings": settings,
        }

        if connected_servers:
            agent_kwargs["mcp_servers"] = list(connected_servers.values())

        if tools:
            agent_kwargs["tools"] = tools

        agent_kwargs["hooks"] = observe_tool_hooks(hooks)

        return Agent(**agent_kwargs)

    def _model_settings(self, agent_name: str, max_tokens: int | None, tools: list | None) -> ModelSettings:
        # Build ModelSettings with provider-specific configurations
        model_settings_kwargs = {"include_usage": True}

        # Same gate the completion path applies (see
        # ``_suppresses_sampling_params``): a configured value must not reach
        # Anthropic through the Agents-SDK tool / streaming path either, or a
        # claude-*-5 tool call 400s on a knob the completion path already drops.
        suppress_sampling_params = self._suppresses_sampling_params()

        if not suppress_sampling_params and self.model_config.temperature is not None:
            model_settings_kwargs["temperature"] = self.model_config.temperature

        if not suppress_sampling_params and self.model_config.top_p is not None:
            model_settings_kwargs["top_p"] = self.model_config.top_p

        # Unknown custom endpoints choose their wire default; planning retains the reservation.
        model_settings_kwargs["max_tokens"] = self.request_capacity().request_output_limit(max_tokens)

        if self.default_headers:
            model_settings_kwargs["extra_headers"] = self.default_headers

        if self._suppresses_sampling_params():
            # LiteLLM 1.100+ supports per-request Anthropic prompt caching and
            # injects provider-valid breakpoints after message conversion.
            existing_extra_args = dict(model_settings_kwargs.get("extra_args") or {})
            existing_extra_args["enable_prompt_caching"] = True
            model_settings_kwargs["extra_args"] = existing_extra_args

        effort = self.litellm_adapter.reasoning_effort_level
        if effort:
            if self._model_supports_reasoning():
                model_settings_kwargs["reasoning"] = Reasoning(effort=effort)
                logger.debug(f"Enabled reasoning (effort={effort}) for model: {self.model_name}")
            else:
                logger.warning(
                    "Skipping reasoning (effort=%s) for %s: LiteLLM marks this model "
                    "as not supporting reasoning. Use `/effort off` or switch to a "
                    "thinking-capable model (gpt-5*, o-series, claude-4*, gemini-2.5*+, "
                    "deepseek-v4*, deepseek-reasoner, kimi-k2.6+) to silence this warning.",
                    effort,
                    self.model_name,
                )

        if self.litellm_adapter.provider == "deepseek" and effort == "none":
            # Preserve explicit off when the dialect maps it to thinking.disabled,
            # so gateways cannot inject a contradictory default effort.
            model_settings_kwargs["extra_body"] = {"reasoning_effort": "none"}

        prompt_cache_retention = self._default_prompt_cache_retention()
        if prompt_cache_retention:
            model_settings_kwargs["prompt_cache_retention"] = prompt_cache_retention
        prompt_cache_key = self._default_prompt_cache_key(agent_name)
        if prompt_cache_key:
            existing_extra_args = model_settings_kwargs.get("extra_args", {})
            existing_extra_args["prompt_cache_key"] = prompt_cache_key
            model_settings_kwargs["extra_args"] = existing_extra_args

        # When the hosted web_search tool is in play, ask the Responses API to
        # echo the per-call source URLs (``action.sources``). They are a fallback
        # for the richer url_citation results we read off the assistant message.
        if tools and any(isinstance(t, WebSearchTool) for t in tools):
            existing_include = list(model_settings_kwargs.get("response_include") or [])
            if "web_search_call.action.sources" not in existing_include:
                existing_include.append("web_search_call.action.sources")
            model_settings_kwargs["response_include"] = existing_include

        return ModelSettings(**model_settings_kwargs)

    async def _generate_with_tools_internal(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        mcp_servers: Optional[Dict[str, MCPServerStdio]],
        tools: Optional[List[Tool]],
        instruction: str,
        output_type: type,
        strict_json_schema: bool,
        max_turns: int,
        session: Optional[AdvancedSQLiteSession] = None,
        hooks=None,
        **kwargs,
    ) -> Dict:
        """Internal method for tool execution with error handling."""

        # Custom JSON encoder for special types
        # (for snowflake mcp server, we can remove it after using native db tools)
        self._setup_custom_json_encoder()

        async def _tools_operation():
            # Use multiple_mcp_servers context manager with empty dict if no MCP servers
            async with (
                multiple_mcp_servers(mcp_servers or {}) as connected_servers,
                AsyncExitStack() as model_clients,
                self._preserve_truncated_run_result(None, session),
            ):
                agent_name = kwargs.get("agent_name", "default_agent")
                agent = self._build_agent(
                    instruction=instruction,
                    output_type=output_type,
                    strict_json_schema=strict_json_schema,
                    connected_servers=connected_servers,
                    tools=tools,
                    hooks=hooks,
                    agent_name=agent_name,
                    max_tokens=kwargs.get("max_completion_tokens", kwargs.get("max_tokens")),
                )
                if inspect.iscoroutinefunction(close := getattr(getattr(agent, "model", None), "aclose", None)):
                    model_clients.push_async_callback(close)
                run_config = self._build_run_config(agent_name=agent_name)

                # OpenAI Agents SDK tracing is configured by observability adapters.
                compact_callback = kwargs.get("compact_callback")
                overflow_retried = False
                try:
                    with _agents_trace_baggage(agent_name):
                        result = await Runner.run(
                            agent,
                            input=prompt,
                            max_turns=max_turns,
                            session=session,
                            run_config=run_config,
                        )
                except MaxTurnsExceeded as e:
                    # Overflow fallback: when a compact_callback is wired in,
                    # ask the caller to run a major compact (so the session
                    # is short enough to retry) and try the run exactly once
                    # more. The single-retry guard prevents a degenerate loop
                    # if the compact itself fails to shrink the session
                    # below max_turns.
                    if compact_callback is not None and not overflow_retried:
                        overflow_retried = True
                        logger.warning("MaxTurnsExceeded — invoking compact_callback and retrying once.")
                        try:
                            await compact_callback(mode="major", reason="overflow")
                        except Exception as compact_exc:  # noqa: BLE001
                            logger.error("Overflow compact_callback failed: %s", compact_exc)
                            raise DatusException(
                                ErrorCode.MODEL_MAX_TURNS_EXCEEDED, message_args={"max_turns": max_turns}
                            ) from compact_exc
                        try:
                            result = await Runner.run(
                                agent,
                                input=prompt,
                                max_turns=max_turns,
                                session=session,
                                run_config=run_config,
                            )
                        except MaxTurnsExceeded as retry_e:
                            logger.error(f"Max turns exceeded after overflow compact: {retry_e}")
                            raise DatusException(
                                ErrorCode.MODEL_MAX_TURNS_EXCEEDED, message_args={"max_turns": max_turns}
                            ) from retry_e
                    else:
                        logger.error(f"Max turns exceeded: {str(e)}")
                        raise DatusException(
                            ErrorCode.MODEL_MAX_TURNS_EXCEEDED, message_args={"max_turns": max_turns}
                        ) from e

                # Save LLM trace if method exists (for models that support it like DeepSeekModel)
                if hasattr(self, "_save_llm_trace"):
                    # For tools calls, we need to extract messages from the result
                    messages = [{"role": "user", "content": prompt}]
                    if instruction:
                        messages.insert(0, {"role": "system", "content": instruction})

                    # Get complete conversation history including tool calls
                    conversation_history = None
                    if hasattr(result, "to_input_list"):
                        try:
                            conversation_history = result.to_input_list()
                        except Exception as e:
                            logger.debug(f"Failed to get conversation history: {e}")

                    self._save_llm_trace(messages, result.final_output, conversation_history)

                # Store per-turn usage in turn_usage table
                if session and hasattr(session, "store_run_usage"):
                    try:
                        await session.store_run_usage(result)
                    except Exception as e:
                        logger.warning(f"Failed to store run usage: {e}")

                # Extract usage information from the correct location: result.context_wrapper.usage
                usage_info = {}
                if hasattr(result, "context_wrapper") and hasattr(result.context_wrapper, "usage"):
                    usage_info = self._extract_usage_info(result.context_wrapper.usage)
                    logger.debug(f"Agent execution usage: {usage_info}")
                else:
                    logger.warning("No usage information found in result.context_wrapper")

                return {
                    "content": result.final_output,
                    "sql_contexts": extract_sql_contexts(result),
                    "usage": usage_info,
                    "model": self.model_name,
                    "turns_used": getattr(result, "turn_count", 0),
                    "final_output_length": len(result.final_output) if result.final_output else 0,
                }

        return await self._with_retry_async(_tools_operation, "tool execution")

    async def _generate_with_tools_stream_internal(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        mcp_servers: Optional[Dict[str, MCPServerStdio]],
        tools: Optional[List[Tool]],
        instruction: str,
        output_type: type,
        strict_json_schema: bool,
        max_turns: int,
        session: Optional[AdvancedSQLiteSession],
        action_history_manager: ActionHistoryManager,
        hooks=None,
        interrupt_controller=None,
        pending_input_queue=None,
        interaction_broker=None,
        context_rewriter=None,
        **kwargs,
    ) -> AsyncGenerator[ActionHistory, None]:
        """Internal method for tool streaming execution with error handling.

        Strategy: Use streaming events only for progress display, then rebuild
        the complete action history from result.to_input_list() after streaming completes.
        This avoids issues with duplicate call_ids and out-of-order events.
        """

        # Custom JSON encoder
        self._setup_custom_json_encoder()

        async def _stream_operation():
            nonlocal safe_errors
            # Use multiple_mcp_servers context manager with empty dict if no MCP servers
            async with (
                multiple_mcp_servers(mcp_servers or {}) as connected_servers,
                AsyncExitStack() as tool_streams,
            ):
                agent_name = kwargs.get("agent_name", "Tools_Agent")
                agent = self._build_agent(
                    instruction=instruction,
                    output_type=output_type,
                    strict_json_schema=strict_json_schema,
                    connected_servers=connected_servers,
                    tools=tools,
                    hooks=hooks,
                    agent_name=agent_name,
                    max_tokens=kwargs.get("max_completion_tokens", kwargs.get("max_tokens")),
                )

                tool_stream = ToolResultStream(agent.hooks)
                agent.hooks = tool_stream
                if inspect.iscoroutinefunction(close := getattr(getattr(agent, "model", None), "aclose", None)):
                    tool_streams.push_async_callback(close)

                run_config = self._build_run_config(
                    pending_input_queue=pending_input_queue,
                    session=session,
                    interrupt_controller=interrupt_controller,
                    interaction_broker=interaction_broker,
                    agent_name=agent_name,
                    context_rewriter=context_rewriter,
                )
                if requested_config := kwargs.get("run_config"):
                    # Transport/tracing overrides must retain the callbacks
                    # responsible for queued input and session compaction.
                    run_config = replace(
                        requested_config,
                        call_model_input_filter=(
                            getattr(run_config, "call_model_input_filter", None)
                            or requested_config.call_model_input_filter
                        ),
                        session_input_callback=(
                            getattr(run_config, "session_input_callback", None)
                            or requested_config.session_input_callback
                        ),
                    )
                safe_errors = not getattr(run_config, "trace_include_sensitive_data", True)
                try:
                    with _agents_trace_baggage(agent_name):
                        result = Runner.run_streamed(
                            agent,
                            input=prompt,
                            max_turns=max_turns,
                            session=session,
                            run_config=run_config,
                        )
                except MaxTurnsExceeded as e:
                    logger.error(f"Max turns exceeded in streaming: {str(e)}")
                    raise DatusException(
                        ErrorCode.MODEL_MAX_TURNS_EXCEEDED, message_args={"max_turns": max_turns}
                    ) from e

                # _build_agent creates a fresh transport for each streaming run.
                if isinstance(getattr(agent, "model", None), (DatusLitellmModel, DatusChatCompletionsModel)):
                    agent.model.run_usage = result.context_wrapper.usage

                await tool_streams.enter_async_context(
                    self._preserve_truncated_run_result(result, session, action_history_manager)
                )

                # Streaming phase: yield progress actions in real-time
                # After streaming completes, generate final summary report
                import uuid

                from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

                # Phase 1: Stream events with detailed progress
                # Track tool calls and results for immediate feedback
                temp_tool_calls = {}  # {call_id: ActionHistory}
                early_assistant_yielded = False  # Flag to skip duplicate message_output_item
                tool_call_seen = False
                tool_output_seen = False
                final_assistant_yielded = False
                last_assistant_text = ""

                # Streaming thinking state: accumulate text deltas for real-time output
                thinking_stream_id: Optional[str] = None
                thinking_accumulated = ""
                placeholder_filter = LitellmPlaceholderStreamFilter()

                def mark_assistant_response(text: str, is_thinking: bool) -> None:
                    nonlocal final_assistant_yielded, last_assistant_text
                    last_assistant_text = text
                    if not is_thinking and (not tool_call_seen or tool_output_seen):
                        final_assistant_yielded = True

                while not result.is_complete:
                    if interrupt_controller and interrupt_controller.is_interrupted:
                        from datus.cli.execution_state import ExecutionInterrupted

                        raise ExecutionInterrupted("Interrupted by user")
                    events = await tool_streams.enter_async_context(
                        aclosing(
                            tool_stream.stream_events(_stream_events_with_trace_baggage(result, agent_name), result)
                        )
                    )
                    async for event in events:
                        if interrupt_controller and interrupt_controller.is_interrupted:
                            from datus.cli.execution_state import ExecutionInterrupted

                            raise ExecutionInterrupted("Interrupted by user")

                        # Capture assistant text from raw response events for streaming output.
                        # We process three raw event types:
                        # 1. response.output_text.delta - stream text chunks as thinking_delta
                        # 2. response.content_part.done - emit final thinking action
                        # 3. response.output_item.done type="message" - fallback (skipped if early captured)
                        if hasattr(event, "type") and event.type == "raw_response_event":
                            raw_data = getattr(event, "data", None)
                            raw_type = getattr(raw_data, "type", None) if raw_data else None

                            # Stream text delta: yield thinking_delta for real-time display
                            if raw_type == "response.output_text.delta":
                                raw_delta = getattr(raw_data, "delta", None) or ""
                                delta_text = placeholder_filter.feed(raw_delta)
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
                                    # Do NOT add to action_history_manager (transient, prevents dedup)
                                    yield delta_action
                                continue

                            # Content part done: emit completed thinking action
                            if raw_type == "response.content_part.done":
                                tail = placeholder_filter.finalize()
                                if tail:
                                    thinking_accumulated += tail
                                full_text = strip_litellm_placeholder(thinking_accumulated.strip())
                                if full_text:
                                    text_content_split = full_text if len(full_text) <= 200 else f"{full_text[:200]}..."
                                    is_thinking = len(temp_tool_calls) > 0
                                    thinking_action = ActionHistory(
                                        action_id=thinking_stream_id or f"assistant_{uuid.uuid4().hex[:8]}",
                                        role=ActionRole.ASSISTANT,
                                        messages=f"Thinking: {text_content_split}",
                                        action_type="response",
                                        input={},
                                        output={"raw_output": full_text, "is_thinking": is_thinking},
                                        status=ActionStatus.SUCCESS,
                                    )
                                    action_history_manager.add_action(thinking_action)
                                    yield thinking_action
                                    mark_assistant_response(full_text, is_thinking)
                                    early_assistant_yielded = True
                                # Reset stream state for next content part
                                thinking_stream_id = None
                                thinking_accumulated = ""
                                continue

                            # Fallback: response.output_item.done type="message"
                            if raw_type == "response.output_item.done":
                                raw_item = getattr(raw_data, "item", None)
                                if raw_item and getattr(raw_item, "type", None) == "message":
                                    if not early_assistant_yielded:
                                        content_list = getattr(raw_item, "content", [])
                                        text_parts = []
                                        for content_part in content_list or []:
                                            part_text = getattr(content_part, "text", None)
                                            if part_text:
                                                text_parts.append(part_text)
                                        full_text = strip_litellm_placeholder("\n".join(text_parts).strip())
                                        if full_text:
                                            text_content_split = (
                                                full_text if len(full_text) <= 200 else f"{full_text[:200]}..."
                                            )
                                            is_thinking = len(temp_tool_calls) > 0
                                            thinking_action = ActionHistory(
                                                action_id=f"assistant_{uuid.uuid4().hex[:8]}",
                                                role=ActionRole.ASSISTANT,
                                                messages=f"Thinking: {text_content_split}",
                                                action_type="response",
                                                input={},
                                                output={"raw_output": full_text, "is_thinking": is_thinking},
                                                status=ActionStatus.SUCCESS,
                                            )
                                            action_history_manager.add_action(thinking_action)
                                            yield thinking_action
                                            mark_assistant_response(full_text, is_thinking)
                                            early_assistant_yielded = True
                            continue

                        if not hasattr(event, "type") or event.type != "run_item_stream_event":
                            continue

                        if not (hasattr(event, "item") and hasattr(event.item, "type")):
                            continue

                        item_type = event.item.type

                        # Handle tool call start
                        if item_type == "tool_call_item":
                            tool_call_seen = True
                            final_assistant_yielded = False
                            raw_item = getattr(event.item, "raw_item", None)
                            if raw_item:
                                # ``raw_item`` may be a dict (e.g. function_call
                                # replayed from an input list) or an SDK object;
                                # mirror the tool_call_output_item handling below.
                                if isinstance(raw_item, dict):
                                    tool_name = raw_item.get("name")
                                    arguments = raw_item.get("arguments", "{}")
                                    call_id = raw_item.get("call_id")
                                else:
                                    tool_name = getattr(raw_item, "name", None)
                                    arguments = getattr(raw_item, "arguments", "{}")
                                    call_id = getattr(raw_item, "call_id", None)
                                is_hosted = False
                                if not tool_name:
                                    hosted = describe_hosted_tool_item(raw_item)
                                    if hosted:
                                        tool_name, call_id, arguments = hosted
                                        is_hosted = True
                                    else:
                                        logger.warning(
                                            f"Tool call has no name field: {type(raw_item)}, {dir(raw_item)}"
                                        )
                                        tool_name = "unknown"

                                # Generate call_id if missing
                                if not call_id:
                                    call_id = f"tool_{uuid.uuid4().hex[:8]}"
                                    logger.warning(f"Tool call missing call_id, generated: {call_id}")

                                # Try to format arguments
                                args_dict: dict = {}
                                try:
                                    args_dict = json.loads(arguments) if arguments else {}
                                    args_str = to_str(args_dict)[:80]
                                except Exception:
                                    args_str = str(arguments)[:80]

                                # Store tool call info for matching with result
                                temp_tool_calls[call_id] = {
                                    "tool_name": tool_name,
                                    "arguments": arguments,
                                    "args_display": args_str,
                                    "start_time": datetime.now(),
                                }
                                start_action = ActionHistory(
                                    action_id=call_id,
                                    role=ActionRole.TOOL,
                                    messages=f"Tool call: {tool_name}('{args_str}...')",
                                    action_type=tool_name,
                                    input={"function_name": tool_name, "arguments": arguments},
                                    output={},
                                    status=ActionStatus.PROCESSING,
                                )
                                logger.debug(
                                    f"Stored tool call: {tool_name} (call_id={call_id[:20] if call_id else 'None'}...)"
                                )
                                action_history_manager.add_action(start_action)
                                yield start_action

                                # Hosted tools (web_search, …) run server-side and
                                # emit no ``tool_call_output_item``. The results
                                # are not on the call item — the richer title+url
                                # pairs arrive as url_citation annotations on the
                                # assistant message. Emit the completion right away
                                # from the call's own ``action.sources`` so the CLI
                                # stops the in-progress spinner as soon as the
                                # server-side search returns, rather than pinning it
                                # until stream end. The citation titles still
                                # surface inline in the assistant answer text.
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
                                        query=str(hosted_action_query(raw_action) or args_dict.get("query") or ""),
                                        sources=extract_action_sources(raw_action),
                                        start_time=start_action.start_time,
                                    )
                                    if action_history_manager is not None:
                                        action_history_manager.add_action(hosted_done)
                                    yield hosted_done

                        # Handle tool call completion
                        elif item_type == "tool_call_output_item":
                            tool_output_seen = True
                            raw_item = getattr(event.item, "raw_item", None)
                            output_content = image_result_for_display(getattr(event.item, "output", ""))

                            # Extract call_id from raw_item
                            # raw_item can be either a dict or an object
                            call_id = None
                            if raw_item:
                                if isinstance(raw_item, dict):
                                    call_id = raw_item.get("call_id")
                                else:
                                    call_id = getattr(raw_item, "call_id", None)

                            logger.debug(
                                f"🔍 Tool output call_id={call_id}, type={type(output_content)}, "
                                f"stored={list(temp_tool_calls.keys())}"
                            )

                            # Try to match with stored tool call
                            if call_id and call_id in temp_tool_calls:
                                # Found matching tool call
                                tool_info = temp_tool_calls[call_id]
                                tool_name = tool_info["tool_name"]
                                args_display = tool_info["args_display"]

                                # Format result summary (only count info)
                                # output_content might already be a dict or string
                                if isinstance(output_content, dict):
                                    result_summary = self._format_tool_result_from_dict(output_content, tool_name)
                                elif isinstance(output_content, str):
                                    result_summary = self._format_tool_result(output_content, tool_name)
                                else:
                                    # Log unexpected type and try to convert
                                    logger.warning(f"Unexpected output_content type: {type(output_content)}")
                                    result_summary = self._format_tool_result(str(output_content), tool_name)

                                # Detect failure from FuncToolResult-shaped payload so the
                                # CLI renders ✗ (and SSE reports FAILED) when the tool
                                # returned success=0 / non-empty error, even though the
                                # Agents SDK call itself did not raise.
                                tool_failed = _detect_tool_failure(output_content)

                                # Create complete action with both input and output
                                # Put result_summary as the status message to replace default "Success"
                                complete_action = ActionHistory(
                                    action_id="complete_" + call_id,
                                    role=ActionRole.TOOL,
                                    messages=f"Tool call: {tool_name}('{args_display}...')",
                                    action_type=tool_name,
                                    input={"function_name": tool_name, "arguments": tool_info["arguments"]},
                                    output={
                                        "success": not tool_failed,
                                        "raw_output": output_content,
                                        "summary": result_summary,
                                        "status_message": result_summary,
                                    },
                                    status=ActionStatus.FAILED if tool_failed else ActionStatus.SUCCESS,
                                    start_time=tool_info["start_time"],
                                )
                                complete_action.end_time = datetime.now()

                                logger.debug(f"Matched tool: {tool_name}({args_display[:30]}...) -> {result_summary}")

                                # Add to action_history_manager before yielding (consistent with thinking messages)
                                action_history_manager.add_action(complete_action)
                                yield complete_action

                                # Remove from temp storage to avoid duplicates
                                del temp_tool_calls[call_id]

                            else:
                                # No matching tool call found
                                logger.warning(
                                    f"Orphan tool result: call_id={call_id}, stored={list(temp_tool_calls.keys())[:3]}"
                                )

                                # Keep the completion format so consumers can count the result
                                # even though the original tool name and start order are unknown.
                                orphan_id = call_id or f"orphan_{uuid.uuid4().hex[:8]}"
                                tool_failed = _detect_tool_failure(output_content)
                                orphan_action = ActionHistory(
                                    action_id=f"complete_{orphan_id}",
                                    role=ActionRole.TOOL,
                                    messages="Tool call (orphan)",
                                    action_type="tool_result",
                                    input={"function_name": "unknown"},
                                    output={"success": not tool_failed, "raw_output": output_content},
                                    status=ActionStatus.FAILED if tool_failed else ActionStatus.SUCCESS,
                                )
                                orphan_action.end_time = datetime.now()

                                # Add to action_history_manager before yielding (consistent with other actions)
                                action_history_manager.add_action(orphan_action)
                                yield orphan_action

                        # Handle thinking messages
                        elif item_type == "message_output_item":
                            # Skip if already captured from raw response event
                            if early_assistant_yielded:
                                early_assistant_yielded = False
                                continue
                            raw_item = getattr(event.item, "raw_item", None)
                            if raw_item and hasattr(raw_item, "content"):
                                content = raw_item.content
                                if isinstance(content, list) and content:
                                    text_content = content[0].text if hasattr(content[0], "text") else str(content[0])
                                else:
                                    text_content = str(content)

                                text_content = strip_litellm_placeholder(text_content)
                                if text_content and len(text_content.strip()) > 0:
                                    text_content = text_content.strip()
                                    text_content_split = (
                                        text_content if len(text_content) <= 200 else f"{text_content[:200]}..."
                                    )
                                    is_thinking = len(temp_tool_calls) > 0
                                    thinking_action = ActionHistory(
                                        action_id=f"assistant_{uuid.uuid4().hex[:8]}",
                                        role=ActionRole.ASSISTANT,
                                        messages=f"Thinking: {text_content_split}",
                                        action_type="response",
                                        input={},
                                        output={"raw_output": text_content, "is_thinking": is_thinking},
                                        status=ActionStatus.SUCCESS,
                                    )
                                    action_history_manager.add_action(thinking_action)
                                    yield thinking_action
                                    mark_assistant_response(text_content, is_thinking)

                final_output = getattr(result, "final_output", "") or ""
                if not isinstance(final_output, str):
                    final_output = str(final_output)
                final_output = strip_litellm_placeholder(final_output.strip())
                if final_output and not final_assistant_yielded and final_output != last_assistant_text:
                    final_output_preview = final_output if len(final_output) <= 200 else f"{final_output[:200]}..."
                    final_action = ActionHistory(
                        action_id=f"assistant_{uuid.uuid4().hex[:8]}",
                        role=ActionRole.ASSISTANT,
                        messages=f"Thinking: {final_output_preview}",
                        action_type="response",
                        input={},
                        output={"raw_output": final_output, "is_thinking": False},
                        status=ActionStatus.SUCCESS,
                    )
                    action_history_manager.add_action(final_action)
                    yield final_action
                    mark_assistant_response(final_output, False)

                # Save LLM trace if method exists
                if hasattr(self, "_save_llm_trace"):
                    # For tools calls, we need to extract messages from the result
                    messages = [{"role": "user", "content": prompt}]
                    if instruction:
                        messages.insert(0, {"role": "system", "content": instruction})

                    # Get complete conversation history including tool calls
                    conversation_history = None
                    if hasattr(result, "to_input_list"):
                        try:
                            conversation_history = result.to_input_list()
                        except Exception as e:
                            logger.debug(f"Failed to get conversation history: {e}")

                    final_output = result.final_output if hasattr(result, "final_output") else ""
                    self._save_llm_trace(messages, final_output, conversation_history)

                # Store per-turn usage in turn_usage table
                if session and hasattr(session, "store_run_usage"):
                    try:
                        await session.store_run_usage(result)
                    except Exception as e:
                        logger.warning(f"Failed to store run usage: {e}")

                # After streaming completes, extract usage information from the final result
                # and add it to the final assistant action
                await self._extract_and_distribute_token_usage(result, action_history_manager)

        # Execute the streaming operation with retry logic for connection errors
        max_retries = getattr(self.model_config, "max_retry", 3)
        retry_delay = getattr(self.model_config, "retry_interval", 2.0)
        safe_errors = not getattr(kwargs.get("run_config"), "trace_include_sensitive_data", True)

        # Track already processed action IDs to prevent duplicates across retries
        processed_action_ids = set()

        from datus.cli.execution_state import ExecutionInterrupted

        for attempt in range(max_retries):
            try:
                async with aclosing(_stream_operation()) as operation:
                    async for action in operation:
                        # Skip actions that were already yielded in previous retry attempts
                        # (thinking_delta actions share a stream ID and must not be deduped)
                        if action.action_type != "thinking_delta" and action.action_id in processed_action_ids:
                            logger.debug(f"Skipping duplicate action: {action.action_id}")
                            continue

                        # Mark this action as processed (skip transient deltas)
                        if action.action_type != "thinking_delta":
                            processed_action_ids.add(action.action_id)
                        yield action
                # If we successfully complete, break out of retry loop
                break

            except ExecutionInterrupted:
                # User-initiated interrupt: propagate immediately, do not retry
                raise

            except ModelBehaviorError as e:
                # LLM hallucinated a non-existent tool or produced malformed output.
                # Retry since the LLM may behave correctly on the next attempt.
                if attempt < max_retries - 1:
                    if safe_errors:
                        logger.warning(
                            "Model behavior error in stream; retrying",
                            error_type=type(e).__name__,
                            attempt=attempt + 1,
                            max_retries=max_retries,
                        )
                    else:
                        logger.warning(
                            f"Model behavior error in stream (attempt {attempt + 1}/{max_retries}): {e}. "
                            f"Retrying in {retry_delay}s..."
                        )

                    from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

                    retry_action = ActionHistory.create_action(
                        role=ActionRole.ASSISTANT,
                        action_type="retry_notification",
                        messages=f"Model behavior error, retrying ({attempt + 2}/{max_retries})...",
                        input_data={"error": type(e).__name__ if safe_errors else str(e), "attempt": attempt + 1},
                        status=ActionStatus.PROCESSING,
                    )
                    action_history_manager.add_action(retry_action)
                    processed_action_ids.add(retry_action.action_id)
                    yield retry_action

                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    if safe_errors:
                        logger.error("Model behavior error in stream", error_type=type(e).__name__)
                    else:
                        logger.exception(f"Model behavior error after {max_retries} attempts: {type(e).__name__}: {e}")
                    raise

            except (httpx.RemoteProtocolError, APIConnectionError, APITimeoutError, MidStreamFallbackError) as e:
                if attempt < max_retries - 1:
                    if safe_errors:
                        logger.warning(
                            "Model stream connection error; retrying",
                            error_type=type(e).__name__,
                            attempt=attempt + 1,
                            max_retries=max_retries,
                        )
                    else:
                        logger.warning(
                            f"Stream connection error (attempt {attempt + 1}/{max_retries}): {type(e).__name__}: {e}. "
                            f"Retrying in {retry_delay}s..."
                        )

                    # Yield a retry notification action to inform user
                    from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

                    retry_action = ActionHistory.create_action(
                        role=ActionRole.ASSISTANT,
                        action_type="retry_notification",
                        messages=f"Connection interrupted, retrying ({attempt + 2}/{max_retries})...",
                        input_data={"error": type(e).__name__ if safe_errors else str(e), "attempt": attempt + 1},
                        status=ActionStatus.PROCESSING,
                    )
                    action_history_manager.add_action(retry_action)
                    processed_action_ids.add(retry_action.action_id)
                    yield retry_action

                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    # All retries exhausted
                    if safe_errors:
                        logger.error("Model stream failed", error_type=type(e).__name__)
                    else:
                        logger.exception(f"Stream failed after {max_retries} attempts: {type(e).__name__}: {e}")
                    raise

    @asynccontextmanager
    async def _preserve_truncated_run_result(
        self,
        result: Optional[RunResultStreaming],
        session: Optional[AdvancedSQLiteSession],
        action_history_manager: Optional[ActionHistoryManager] = None,
    ) -> AsyncGenerator[None, None]:
        """Retain received text and run usage on output exhaustion, without retrying."""
        try:
            yield
        except ModelOutputTruncatedError as exc:
            completed = result if result is not None else exc.run_data
            if completed is not None:
                await self._preserve_truncated_result(exc, completed, session, action_history_manager)
            raise

    async def _preserve_truncated_result(
        self,
        exc: ModelOutputTruncatedError,
        result: Union[RunResultStreaming, RunErrorDetails],
        session: Optional[AdvancedSQLiteSession],
        action_history_manager: Optional[ActionHistoryManager] = None,
    ) -> None:
        """Combine completed rounds and the rejected response for either SDK path."""
        exc.partial_response = strip_litellm_placeholder(exc.partial_response)
        usage = result.context_wrapper.usage
        usage.add(exc.usage)
        exc.usage = usage
        if session:
            try:
                if exc.partial_response:
                    # The SDK persists the input and completed tool rounds;
                    # the rejected response has no executable tool items.
                    await session.add_items([{"role": "assistant", "content": exc.partial_response}])
                if hasattr(session, "store_run_usage"):
                    await session.store_run_usage(result)
            except Exception:
                logger.warning("Failed to persist truncated model result", exc_info=True)
        if action_history_manager is not None:
            await self._extract_and_distribute_token_usage(result, action_history_manager)

    def _extract_usage_info(self, usage) -> dict:
        """Extract standardized usage info from SDK usage object.

        Used by both streaming and non-streaming code paths to avoid duplication.
        """
        input_tokens = getattr(usage, "input_tokens", 0)
        output_tokens = getattr(usage, "output_tokens", 0)
        total_tokens = getattr(usage, "total_tokens", 0)

        cached_tokens = 0
        cache_write_tokens = 0
        if hasattr(usage, "input_tokens_details") and usage.input_tokens_details:
            cached_tokens = getattr(usage.input_tokens_details, "cached_tokens", 0)
            if self._supports_cache_write_usage():
                cache_write_tokens = getattr(usage.input_tokens_details, "cache_write_tokens", 0)

        reasoning_tokens = 0
        if hasattr(usage, "output_tokens_details") and usage.output_tokens_details:
            reasoning_tokens = getattr(usage.output_tokens_details, "reasoning_tokens", 0)

        cache_hit_rate = round(cached_tokens / input_tokens, 3) if input_tokens > 0 else 0

        # Last model call's input_tokens = real context window usage; its
        # output joins the context of the next call.
        last_call_input_tokens = 0
        last_call_output_tokens = 0
        if hasattr(usage, "request_usage_entries") and usage.request_usage_entries:
            last_call_input_tokens = getattr(usage.request_usage_entries[-1], "input_tokens", 0)
            last_call_output_tokens = getattr(usage.request_usage_entries[-1], "output_tokens", 0)

        context_usage_ratio = 0
        max_context = self.context_length()
        if max_context:
            context_usage_ratio = round(last_call_input_tokens / max_context, 3)

        return {
            "requests": getattr(usage, "requests", 0),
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

    async def _extract_and_distribute_token_usage(self, result, action_history_manager: ActionHistoryManager) -> None:
        """Extract token usage from completed streaming result and distribute to ActionHistory objects."""
        try:
            if not (hasattr(result, "context_wrapper") and hasattr(result.context_wrapper, "usage")):
                logger.warning("No usage information found in streaming result")
                return

            usage_info = self._extract_usage_info(result.context_wrapper.usage)
            logger.debug(f"Extracted streaming token usage: {usage_info}")

            self._distribute_token_usage_to_actions(action_history_manager, usage_info)

        except Exception as e:
            logger.error(f"Error extracting and distributing token usage: {e}")

    def _distribute_token_usage_to_actions(
        self, action_history_manager: ActionHistoryManager, usage_info: dict
    ) -> None:
        """
        Distribute token usage information to ActionHistory objects.
        Only adds full usage to final assistant action to avoid double-counting.

        Args:
            action_history_manager: ActionHistoryManager containing actions
            usage_info: Usage information dictionary with token counts
        """
        try:
            actions = action_history_manager.get_actions()
            if not actions:
                return

            total_tokens = usage_info.get("total_tokens", 0)
            assistant_actions = [a for a in actions if a.role == "assistant"]

            # Add full usage to the final assistant action (represents the complete conversation cost)
            if assistant_actions:
                final_assistant = assistant_actions[-1]
                self._add_usage_to_action(final_assistant, usage_info)
                logger.debug(f"Distributed {total_tokens} tokens to final assistant action")

            # Note: Tool actions don't get token counts to avoid double-counting

        except Exception as e:
            logger.error(f"Error distributing token usage: {e}")

    def _add_usage_to_action(self, action: ActionHistory, usage_info: dict) -> None:
        """Add usage information to an action's output."""
        if action.output is None:
            action.output = {}
        elif not isinstance(action.output, dict):
            action.output = {"raw_output": action.output}

        action.output["usage"] = usage_info

    def _format_tool_result_from_dict(self, data: dict, tool_name: str = "") -> str:
        """Delegate to the shared :class:`ToolSummaryRegistry`."""
        return TOOL_SUMMARY_REGISTRY.summarize_dict(data, tool_name)

    def _format_tool_result(self, content: str, tool_name: str = "") -> str:
        """Delegate to the shared :class:`ToolSummaryRegistry`."""
        return TOOL_SUMMARY_REGISTRY.summarize_content(content, tool_name)

    @property
    def model_specs(self) -> Dict[str, Dict[str, int]]:
        """Automatically resolved model specifications, with bundled fallbacks."""
        return _load_model_specs()

    def _lookup_litellm_spec(self, field: str) -> Optional[int]:
        """Read optional registry limits independently of the provider catalog."""
        try:
            info = litellm.model_cost.get(
                self.litellm_adapter.litellm_model_name, litellm.model_cost.get(self.model_name, {})
            )
            value = info.get({"context_length": "max_input_tokens", "max_tokens": "max_output_tokens"}.get(field))
            return value if type(value) is int and value > 0 else None
        except Exception as exc:
            logger.debug("Registry metadata unavailable for %s: %s", self.model_name, type(exc).__name__)
            return None

    def _lookup_spec(self, field: str) -> Optional[int]:
        """Prefer exact catalog entries, then the longest hyphen-delimited prefix."""
        from datus.cli.provider_model_catalog import model_spec_prefix_matches

        specs = self.model_specs
        exact = specs.get(self.model_name)
        if isinstance(exact, dict) and isinstance(exact.get(field), int):
            return exact[field]
        value = self._lookup_litellm_spec(field)
        if value is not None:
            return value
        best_key: Optional[str] = None
        for spec_model, spec in specs.items():
            if not isinstance(spec, dict) or not isinstance(spec.get(field), int):
                continue
            if model_spec_prefix_matches(self.model_name, spec_model) and (
                best_key is None or len(spec_model) > len(best_key)
            ):
                best_key = spec_model
        if best_key is not None:
            return specs[best_key][field]
        return None

    def max_tokens(self) -> Optional[int]:
        """Configured output limit or a model default that leaves input headroom."""
        if self.model_config.max_tokens:
            return self.model_config.max_tokens
        try:
            default = self.model_specs.get(self.model_name, {}).get("default_max_tokens")
            limit = default or self._lookup_spec("max_tokens")
        except Exception as exc:
            logger.debug("Output metadata unavailable for %s: %s", self.model_name, type(exc).__name__)
            limit = None
        return self._default_output_limit(limit or self._lookup_litellm_spec("max_tokens") or DEFAULT_MAX_TOKENS)

    def context_length(self) -> Optional[int]:
        """Configured window, known model specification, or the default budget."""
        if self.model_config.context_length:
            return self.model_config.context_length
        try:
            limit = self._lookup_spec("context_length")
        except Exception as exc:
            logger.debug("Context metadata unavailable for %s: %s", self.model_name, type(exc).__name__)
            limit = None
        return limit or self._lookup_litellm_spec("context_length") or DEFAULT_CONTEXT_LENGTH

    def _save_llm_trace(self, prompt: Any, response_content: str, reasoning_content: Any = None):
        """Save LLM input/output trace to YAML file if tracing is enabled.

        Args:
            prompt: The input prompt (str or list of messages)
            response_content: The response content from the model
            reasoning_content: Optional reasoning content for reasoning models
        """
        if not self.model_config.save_llm_trace:
            return

        try:
            # Get workflow and node context from current execution
            if (
                not hasattr(self, "workflow")
                or not self.workflow
                or not hasattr(self, "current_node")
                or not self.current_node
            ):
                logger.debug("No workflow or node context available for trace saving")
                return

            # Create trace directory
            trajectory_dir = Path(self.workflow.global_config.trajectory_dir)
            task_id = self.workflow.task.id
            trace_dir = trajectory_dir / task_id
            trace_dir.mkdir(parents=True, exist_ok=True)

            # Parse prompt to separate system and user content
            system_prompt = ""
            user_prompt = ""

            if isinstance(prompt, list):
                # Handle message format like [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
                for message in prompt:
                    if isinstance(message, dict):
                        role = message.get("role", "")
                        content = message.get("content", "")
                        if role == "system":
                            # Concatenate multiple system messages with newlines
                            if system_prompt:
                                system_prompt += "\n" + content
                            else:
                                system_prompt = content
                        elif role == "user":
                            # Concatenate multiple user messages with newlines
                            if user_prompt:
                                user_prompt += "\n" + content
                            else:
                                user_prompt = content
                        elif role == "assistant":
                            # Skip assistant messages in prompt parsing
                            continue
            elif isinstance(prompt, str):
                # Handle string prompt - put it all in user_prompt
                user_prompt = prompt
            else:
                # Handle other types by converting to string
                user_prompt = str(prompt)

            # Ensure we have valid strings
            system_prompt = system_prompt or ""
            user_prompt = user_prompt or ""
            response_content = response_content or ""

            # Create trace data with improved structure
            trace_data = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "reason_content": reasoning_content or "",
                "output_content": response_content,
            }
            trace_data = redact_image_payloads(trace_data)

            # Save to YAML file named after node ID
            trace_file = trace_dir / f"{self.current_node.id}.yml"
            with open(trace_file, "w", encoding="utf-8") as f:
                yaml.dump(trace_data, f, default_flow_style=False, allow_unicode=True, indent=2, sort_keys=False)

            logger.debug(f"LLM trace saved to {trace_file}")

        except Exception as e:
            logger.error(f"Failed to save LLM trace: {str(e)}")
            # Don't re-raise to avoid breaking the main execution flow
