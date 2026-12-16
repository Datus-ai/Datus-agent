# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Request-scoped, metadata-only instrumentation for the Datus MCP server."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

from opentelemetry import trace
from opentelemetry.trace import Span, StatusCode

from datus.observability.manager import get_observability_manager

_active = ContextVar("datus_mcp_tracing", default=False)


def mark_failure(span: Span | None, reason: str) -> None:
    if span is not None and span.is_recording():
        # Only static reasons or exception class names: driver messages may contain SQL or credentials.
        span.set_status(StatusCode.ERROR, reason)
        span.set_attribute("langfuse.observation.level", "ERROR")
        span.set_attribute("error.type", reason)


def record_result(span: Span | None, result: Any) -> None:
    if span is None:
        return
    success = result.get("success") if isinstance(result, dict) else getattr(result, "success", None)
    if isinstance(success, int) and success == 0:
        mark_failure(span, "operation_failed")


@contextmanager
def mcp_step(
    name: str, kind: Literal["span", "tool", "chain"] = "span", attributes: dict | None = None
) -> Iterator[Span | None]:
    """No spans on non-MCP paths, even when the process has another active trace."""
    if not _active.get():
        yield None
        return
    attrs = {"langfuse.observation.type": kind, **(attributes or {})}
    if kind in ("tool", "chain"):
        attrs["openinference.span.kind"] = kind.upper()
    with trace.get_tracer("datus").start_as_current_span(
        name, attributes=attrs, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except asyncio.CancelledError:
            mark_failure(span, "cancelled")
            raise
        except Exception as exc:
            mark_failure(span, type(exc).__name__)
            raise


@contextmanager
def mcp_request(tool_name: str, context: Any) -> Iterator[Span | None]:
    manager = get_observability_manager()
    if not manager.adapters:
        yield None
        return
    name = f"mcp.tools/call {tool_name}"
    attrs = {"mcp.method.name": "tools/call", "gen_ai.tool.name": tool_name}
    for key in ("datasource", "subagent"):
        value = getattr(context, key, None)
        if isinstance(value, str) and value:
            attrs[f"datus.{key}"] = value
    token = _active.set(True)
    try:
        with manager.trace_baggage(name), mcp_step(name, "chain", attrs) as span:
            yield span
    finally:
        _active.reset(token)
