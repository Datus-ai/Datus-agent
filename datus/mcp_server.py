# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

# -*- coding: utf-8 -*-
"""
Datus MCP Server

This module implements a Model Context Protocol (MCP) server that exposes
Datus's database and context search tools as MCP-compatible tools.

Supported Transport Modes:
    - http: Streamable HTTP (bidirectional, default)
    - sse: Server-Sent Events over HTTP (for web clients)
    - stdio: Standard input/output (for Claude Desktop and CLI tools)

Usage:
    # HTTP/SSE: set DATUS_MCP_TOKEN and send Authorization: Bearer <token> on every request.
    # === Dynamic Mode (Multi-datasource Server) ===
    # Run dynamic server with HTTP streamable (default)
    python -m datus.mcp_server --dynamic
    python -m datus.mcp_server --dynamic --host 0.0.0.0 --port 8000

    # Run dynamic server with SSE transport
    python -m datus.mcp_server --dynamic --transport sse

    # Connect to specific datasource:
    # HTTP: http://localhost:8000/mcp/{datasource}
    # SSE:  http://localhost:8000/sse/{datasource}
    # With subagent: http://localhost:8000/mcp/{datasource}?subagent={subagent_name}

    # === Static Mode (Single-datasource) ===
    # Run with uv (recommended for development)
    uv run datus-mcp --datasource demo
    uv run datus-mcp --datasource demo --transport stdio

    # Run with uvx (after installing from PyPI)
    uvx --from datus-agent datus-mcp --datasource demo
    uvx --from datus-agent datus-mcp --datasource demo --transport stdio

    # Run with HTTP streamable mode (default)
    python -m datus.mcp_server --datasource demo
    python -m datus.mcp_server --datasource demo --host 0.0.0.0 --port 8000

    # Run with HTTP SSE mode
    python -m datus.mcp_server --datasource demo --transport sse --port 8000

    # Run with stdio (for Claude Desktop)
    python -m datus.mcp_server --datasource demo --transport stdio

    # For Claude Desktop config (claude_desktop_config.json):
    {
        "mcpServers": {
            "datus": {
                "command": "uvx",
                "args": ["--from", "datus-agent", "datus-mcp", "--datasource", "demo", "--transport", "stdio"]
            }
        }
    }

    # Alternative config using python directly:
    {
        "mcpServers": {
            "datus": {
                "command": "python",
                "args": ["-m", "datus.mcp_server", "--datasource", "demo", "--transport", "stdio"]
            }
        }
    }

    # For HTTP clients, connect to:
    # Static mode:  http://localhost:8000/mcp (HTTP) or http://localhost:8000/sse (SSE)
    # Dynamic mode: http://localhost:8000/mcp/{datasource} (HTTP) or http://localhost:8000/sse/{datasource} (SSE)
"""

import argparse
import asyncio
import logging
import os
import secrets
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Union
from weakref import WeakValueDictionary

from mcp.server.fastmcp import FastMCP
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from datus.configuration.agent_config import AgentConfig
from datus.configuration.agent_config_loader import configuration_manager, load_agent_config
from datus.configuration.agent_names import validate_selected_agent
from datus.configuration.logging_config import add_logging_arguments
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.context_search import ContextSearchTools
from datus.tools.func_tool.database import DBFuncTool
from datus.tools.func_tool.date_parsing_tools import DateParsingTools
from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
from datus.tools.func_tool.platform_doc_search import PlatformDocSearchTool
from datus.tools.func_tool.reference_template_tools import ReferenceTemplateTools
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.utils.image_content import mcp_image_tool_content
from datus.utils.loggings import configure_entrypoint_logging, get_logger
from datus.utils.mcp_execution import MCPToolExecutor
from datus.utils.multiprocessing_utils import configure_multiprocessing_start_method

# Re-export for external use
__all__ = [
    "DatusMCPServer",
    "ToolContext",
    "ToolContextManager",
    "LightweightDynamicMCPServer",
    "create_server",
    "create_dynamic_app",
    "run_dynamic_server",
]

logger = get_logger(__name__)


# Suppress verbose logging for MCP server
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# Import tool classes to trigger @mcp_tool_class decorator registration
# This ensures tools are registered in the global registry before server initialization
from datus.utils.mcp_decorators import get_tool_registry  # noqa: E402

# These imports trigger the @mcp_tool_class decorators, registering tools automatically
assert DBFuncTool  # Ensure imported and decorator ran
assert ContextSearchTools  # Ensure imported and decorator ran
assert ReferenceTemplateTools  # Ensure imported and decorator ran
assert SemanticTools  # Ensure imported and decorator ran
assert DateParsingTools  # Ensure imported and decorator ran
assert PlatformDocSearchTool  # Ensure imported and decorator ran
assert FilesystemFuncTool  # Ensure imported and decorator ran


_LOCAL_DEV_BIND_HOSTS = {"127.0.0.1", "::1"}
_LOCAL_DEV_BIND_ERROR = "--local-dev requires a loopback bind address (127.0.0.1 or ::1)."


class _StandaloneMCPAuth:
    """Authenticate the entire standalone HTTP/SSE app, including follow-up requests."""

    def __init__(self, app: ASGIApp, token: str):
        self.app = app
        self.token = token.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            values = Headers(scope=scope).getlist("authorization")
            scheme, _, credential = values[0].partition(" ") if len(values) == 1 else ("", "", "")
            if scheme.lower() != "bearer" or not secrets.compare_digest(credential.encode(), self.token):
                await PlainTextResponse("Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"})(
                    scope, receive, send
                )
                return
        await self.app(scope, receive, send)


def _standalone_mcp_app(app: ASGIApp, host: str, local_dev: bool) -> ASGIApp:
    if local_dev:
        if host not in _LOCAL_DEV_BIND_HOSTS:
            raise ValueError(_LOCAL_DEV_BIND_ERROR)
        from datus.api.auth.access import BrowserAccessMiddleware

        app = BrowserAccessMiddleware(app, hosts={"localhost", "127.0.0.1", "[::1]"}, origins=[])

    token = os.environ.get("DATUS_MCP_TOKEN", "").strip()
    if token:
        return _StandaloneMCPAuth(app, token)
    if not local_dev:
        raise RuntimeError("Set DATUS_MCP_TOKEN before starting datus-mcp over HTTP or SSE.")
    logger.warning("Running local development MCP without authentication. Do not proxy or expose this server.")
    return app


# ============================================================================
# Lightweight Dynamic Mode Components
# ============================================================================


@dataclass
class ToolContext:
    """
    Container for datasource-scoped tool instances.

    This class holds the AgentConfig and tool instances for a specific
    datasource/subagent combination, enabling tool reuse across requests.

    Tools are automatically discovered via @mcp_tool_class decorated classes.
    """

    datasource: str
    subagent: Optional[str]
    agent_config: AgentConfig
    tools: Dict[str, Any]  # Unified tool storage: {tool_name: tool_instance}
    _lifetime_lock: Any = field(default_factory=RLock, init=False, repr=False, compare=False)
    _users: int = field(default=0, init=False, repr=False, compare=False)
    _retired: bool = field(default=False, init=False, repr=False, compare=False)
    _closing: bool = field(default=False, init=False, repr=False, compare=False)
    _cleanup: Optional[Callable] = field(default=None, init=False, repr=False, compare=False)
    _deferred_close: Optional[Callable] = field(default=None, init=False, repr=False, compare=False)

    def acquire(self) -> None:
        """Pin this context before a request or submitted worker can use it."""
        with self._lifetime_lock:
            if self._closing:
                raise RuntimeError("Tool context is closed")
            self._users += 1

    def release(self) -> None:
        """Release a pin; retired contexts close only after their last user."""
        with self._lifetime_lock:
            self._users -= 1
            cleanup = self._ready_for_cleanup()
        if cleanup:
            cleanup(self)

    def retire(self, cleanup: Callable) -> None:
        """Remove cache ownership while preserving requests and worker jobs."""
        with self._lifetime_lock:
            self._retired = True
            self._cleanup = cleanup
            ready = self._ready_for_cleanup()
        if ready:
            ready(self)

    def _ready_for_cleanup(self) -> Optional[Callable]:
        if self._retired and self._users == 0 and not self._closing:
            self._closing = True
            return self._cleanup
        return None

    # Backward compatibility properties
    @property
    def db_tool(self) -> Optional[DBFuncTool]:
        return self.tools.get("db_tool")

    @property
    def context_tool(self) -> Optional[ContextSearchTools]:
        return self.tools.get("context_tool")

    @property
    def has_db_tools(self) -> bool:
        return self.db_tool is not None

    @property
    def has_context_tools(self) -> bool:
        return self.context_tool is not None

    @property
    def reference_template_tool(self) -> Optional[ReferenceTemplateTools]:
        return self.tools.get("reference_template_tool")

    @property
    def has_reference_template_tools(self) -> bool:
        return self.reference_template_tool is not None

    # The dynamic wrapper reads each tool class by its registry ``name`` and
    # ``availability_property`` off this object, so every @mcp_tool_class needs
    # its pair here — a missing one reads as "not available" on every call.
    @property
    def semantic_tool(self) -> Optional[SemanticTools]:
        return self.tools.get("semantic_tool")

    @property
    def has_semantic_tools(self) -> bool:
        return self.semantic_tool is not None

    @property
    def date_parsing_tool(self) -> Optional[DateParsingTools]:
        return self.tools.get("date_parsing_tool")

    @property
    def has_date_parsing_tools(self) -> bool:
        return self.date_parsing_tool is not None

    @property
    def platform_doc_tool(self) -> Optional[PlatformDocSearchTool]:
        return self.tools.get("platform_doc_tool")

    @property
    def has_platform_doc_tools(self) -> bool:
        return self.platform_doc_tool is not None

    @property
    def filesystem_tool(self) -> Optional[FilesystemFuncTool]:
        return self.tools.get("filesystem_tool")

    @property
    def has_filesystem_tools(self) -> bool:
        return self.filesystem_tool is not None

    def close(self):
        """Release resources held by this context."""
        if self._deferred_close is not None:
            self.retire(self._deferred_close)
            return
        self._close_tools()

    def _close_tools(self):
        """Close connectors after the lifetime owner has released all users."""
        for tool_name, tool_instance in list(self.tools.items()):
            if tool_instance:
                try:
                    # Close database connectors if available
                    if hasattr(tool_instance, "connector") and tool_instance.connector:
                        tool_instance.connector.close()
                        logger.debug(f"Closed connector for {tool_name}")
                except Exception as e:
                    logger.warning(f"Error closing {tool_name} connector: {e}")
        self.tools.clear()


class _ContextLifetimes:
    """Own deferred cleanup for static tools and legacy injected managers.

    Pending asynchronous lookups keep cleanup alive through shutdown, just as
    context pins keep it alive until submitted workers actually finish.
    """

    def __init__(self, finalizer: Optional[Callable] = None):
        self._lock = RLock()
        self._contexts: Dict[int, ToolContext] = {}
        self._pending = 0
        self._closed = False
        self._finalizer = finalizer
        self._finalizer_started = False
        self._finalizer_done = finalizer is None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="datus-mcp-cleanup")

    def begin_lookup(self) -> None:
        with self._lock:
            self.check_open()
            self._pending += 1

    def check_open(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("Tool context manager is closed")

    def end_lookup(self) -> None:
        with self._lock:
            self._pending -= 1
            self._finish_if_closed()

    def track(self, context: ToolContext, *, pin: bool = False) -> None:
        with self._lock:
            self._contexts[id(context)] = context
            # Legacy managers call close() on eviction; make that call retire
            # the context without invalidating a request or detached worker.
            context._deferred_close = self._schedule_close
            if self._closed:
                context.close()
                raise RuntimeError("Tool context manager is closed")
            if pin:
                context.acquire()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._finish_if_closed()

    def _schedule_close(self, context: ToolContext) -> None:
        self._pool.submit(self._close_context, context)

    def _close_context(self, context: ToolContext) -> None:
        try:
            context._close_tools()
        finally:
            with self._lock:
                self._contexts.pop(id(context), None)
                self._finish_if_closed()

    def _run_finalizer(self) -> None:
        try:
            self._finalizer()
        except Exception as exc:
            logger.warning(f"Error closing injected MCP context manager: {exc}")
        finally:
            with self._lock:
                self._finalizer_done = True
                self._finish_if_closed()

    def _finish_if_closed(self) -> None:
        if not self._closed or self._pending:
            return
        # A legacy lookup may be refreshing a cached context before returning
        # it to us for pinning. Keep all known contexts alive until it exits.
        for context in list(self._contexts.values()):
            context.close()
        if not self._finalizer_done and not self._finalizer_started:
            self._finalizer_started = True
            # No lookup can still mutate the legacy cache when this runs.
            self._pool.submit(self._run_finalizer)
        if not self._contexts and self._finalizer_done:
            self._pool.shutdown(wait=False)


@dataclass
class _LegacyLookupLock:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


class _LegacyContextManagerAdapter:
    """Support publication managers whose cache is owned by this server.

    Managers start empty and publish new entries after asynchronous setup,
    without yielding between cache insertion and return. Cache hits can await
    policy refresh: their last returned context is pinned before that await.
    """

    def __init__(self, manager):
        self._manager = manager
        self.tool_executor = MCPToolExecutor()
        self._lifetimes = _ContextLifetimes(manager.close_all)
        # Keep a non-owning index of returned contexts so a cache hit can be
        # pinned before the legacy manager awaits policy refresh. Different
        # keys must not wait for each other's initialization or policy I/O.
        self._contexts: WeakValueDictionary[tuple[str, Optional[str]], ToolContext] = WeakValueDictionary()
        self._lookup_locks: Dict[tuple[str, Optional[str]], _LegacyLookupLock] = {}
        self._lookups: Set[asyncio.Task] = set()

    async def _acquire_context(self, datasource: str, subagent: Optional[str]) -> ToolContext:
        key = (datasource, subagent or None)
        lookup = self._lookup_locks.setdefault(key, _LegacyLookupLock())
        lookup.users += 1
        try:
            async with lookup.lock:
                self._lifetimes.check_open()
                cached = self._contexts.get(key)
                if cached is not None:
                    try:
                        cached.acquire()
                    except RuntimeError:
                        # A completed eviction may still have other references;
                        # the owning manager will create its replacement.
                        cached = None
                try:
                    context = await self._manager.get_or_create_context(datasource, subagent)
                    self._lifetimes.track(context, pin=True)
                    self._contexts[key] = context
                    return context
                finally:
                    if cached is not None:
                        cached.release()
        finally:
            lookup.users -= 1
            if not lookup.users:
                del self._lookup_locks[key]
            self._lifetimes.end_lookup()

    @asynccontextmanager
    async def use_context(self, datasource: str, subagent: Optional[str] = None):
        self._lifetimes.begin_lookup()
        task = asyncio.create_task(self._acquire_context(datasource, subagent))
        self._lookups.add(task)
        task.add_done_callback(self._lookups.discard)
        try:
            context = await asyncio.shield(task)
        except asyncio.CancelledError:
            # Let an in-flight publication lookup complete, then release its
            # abandoned pin (or retrieve its exception) even after shutdown.
            def release_abandoned(done):
                if not done.cancelled() and done.exception() is None:
                    done.result().release()

            task.add_done_callback(release_abandoned)
            raise
        try:
            yield context
        finally:
            context.release()

    def close_all(self) -> None:
        self._lifetimes.close()


class ToolContextManager:
    """
    Manages ToolContext instances for multiple datasources with LRU caching.

    This manager:
    1. Creates AgentConfig copies with specific datasource settings
    2. Initializes DBFuncTool and ContextSearchTools lazily
    3. Caches contexts with LRU eviction policy
    4. Provides validation of datasources and subagents
    5. Properly closes evicted contexts to release resources
    """

    DEFAULT_MAX_SIZE = 64

    def __init__(self, config_path: Optional[str] = None, max_size: Optional[int] = None):
        """
        Initialize the ToolContextManager.

        Args:
            config_path: Optional path to agent configuration file
            max_size: Maximum number of contexts to cache. When exceeded,
                     the least recently used context is evicted. Default is 64.
                     Set to 0 for unlimited cache.
        """
        self.config_path = config_path
        self._max_size = max_size if max_size is not None else self.DEFAULT_MAX_SIZE
        self._contexts: OrderedDict[str, ToolContext] = OrderedDict()
        self._lock = RLock()
        # Initialization stays serialized, but never owns the cache/state lock
        # while connecting to a potentially stalled datasource.
        self._initialization_lock = RLock()
        self._closed = False
        self._creating = 0
        self._live_contexts: Dict[int, ToolContext] = {}
        self._cleanup_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="datus-mcp-cleanup")

        # Load base configuration and read available datasources.
        self._config_manager = configuration_manager(config_path=config_path or "")
        execution_config = self._config_manager.get("mcp_tool_execution", {})
        self.tool_executor = MCPToolExecutor.from_config(execution_config)
        services = self._config_manager.get("services", {}) or {}
        datasources = services.get("datasources", {}) or {}
        self._available_datasources: Set[str] = set(datasources.keys())
        self._available_subagents: Set[str] = set(self._config_manager.get("agentic_nodes", {}).keys())

        logger.info(
            f"ToolContextManager initialized with datasources: {list(self._available_datasources)}, "
            f"max_size: {self._max_size or 'unlimited'}"
        )

    @property
    def available_datasources(self) -> List[str]:
        return list(self._available_datasources)

    @property
    def available_subagents(self) -> List[str]:
        return list(self._available_subagents)

    def validate_datasource(self, datasource: str) -> bool:
        return datasource in self._available_datasources

    def validate_subagent(self, subagent: str) -> bool:
        return subagent in self._available_subagents

    def _get_cache_key(
        self,
        datasource: str,
        subagent: Optional[str] = None,
    ) -> str:
        return f"{datasource}:{subagent or ''}"

    async def get_or_create_context(
        self,
        datasource: str,
        subagent: Optional[str] = None,
    ) -> ToolContext:
        """
        Get or create a ToolContext for the given datasource/subagent.

        Uses LRU caching: recently accessed contexts are kept, oldest are evicted
        when cache exceeds max_size.

        Args:
            datasource: The database datasource (required)
            subagent: Optional sub-agent name

        Returns:
            ToolContext with initialized tools
        """
        cached = self._lookup_cached_context(self._get_cache_key(datasource, subagent), blocking=False)
        if cached is not None:
            return cached
        # Initialization loads configuration, opens connectors and initializes
        # stores. Keep it (and LRU connector cleanup) off the request loop too.
        # The worker owns the cache transaction even if the request is cancelled.
        return await self.tool_executor.run(self._get_or_create_context, datasource, subagent)

    @asynccontextmanager
    async def use_context(self, datasource: str, subagent: Optional[str] = None):
        """Atomically acquire a request pin, including cancellation during lookup."""
        context = self._lookup_cached_context(self._get_cache_key(datasource, subagent), pin=True, blocking=False)
        if context is None:
            future = self.tool_executor.submit(self._get_or_create_context, datasource, subagent, pin=True)
            try:
                context = await self.tool_executor.wait(future)
            except asyncio.CancelledError:
                # The worker may finish after its caller has disappeared. Return
                # the acquired pin then, rather than leaking an abandoned context.
                def release_abandoned(done):
                    if not done.cancelled() and done.exception() is None:
                        done.result().release()

                future.add_done_callback(release_abandoned)
                raise
        try:
            yield context
        finally:
            context.release()

    def _lookup_cached_context(
        self, cache_key: str, pin: bool = False, *, blocking: bool = True
    ) -> Optional[ToolContext]:
        # Event-loop callers must not wait for a worker holding the state lock.
        if not self._lock.acquire(blocking=blocking):
            return None
        try:
            if self._closed:
                raise RuntimeError("Tool context manager is closed")
            context = self._contexts.get(cache_key)
            if context is not None:
                self._contexts.move_to_end(cache_key)
                if pin:
                    context.acquire()
            return context
        finally:
            self._lock.release()

    def _get_or_create_context(self, datasource: str, subagent: Optional[str], pin: bool = False) -> ToolContext:
        cache_key = self._get_cache_key(datasource, subagent)
        cached = self._lookup_cached_context(cache_key, pin)
        if cached is not None:
            return cached
        with self._initialization_lock:
            with self._lock:
                cached = self._lookup_cached_context(cache_key, pin)
                if cached is not None:
                    return cached
                self._creating += 1

            logger.info(f"Creating ToolContext for {cache_key}")
            try:
                context = self._create_context(datasource, subagent)
            except BaseException:
                with self._lock:
                    self._creating -= 1
                    self._finish_cleanup_if_closed()
                raise

            evicted_context = None
            with self._lock:
                self._creating -= 1
                self._live_contexts[id(context)] = context
                closed = self._closed
                if not closed:
                    if pin:
                        context.acquire()
                    if self._max_size > 0 and len(self._contexts) >= self._max_size:
                        evicted_key, evicted_context = self._contexts.popitem(last=False)
                        logger.info(f"LRU evicting ToolContext: {evicted_key}")
                    self._contexts[cache_key] = context
            if evicted_context is not None:
                evicted_context.retire(self._schedule_close)
            if closed:
                # Shutdown does not wait for initialization. A late result is
                # retired immediately and cannot repopulate the closed cache.
                context.retire(self._schedule_close)
                raise RuntimeError("Tool context manager is closed")
            return context

    def _create_context(
        self,
        datasource: str,
        subagent: Optional[str] = None,
    ) -> ToolContext:
        """Create a new ToolContext with initialized tools from global registry."""
        # Load agent config with datasource
        config_kwargs = {"datasource": datasource}
        if self.config_path:
            config_kwargs["config"] = self.config_path

        agent_config = load_agent_config(**config_kwargs)
        validate_selected_agent(agent_config, subagent)
        agent_config.harden_sql_read_only()

        # Initialize all tools from global registry
        tools = {}
        for tool_config in get_tool_registry():
            try:
                tool_instance = tool_config.tool_class.create_dynamic(agent_config, subagent)
                tools[tool_config.name] = tool_instance
                logger.info(
                    f"{tool_config.tool_class.__name__} initialized for datasource: {datasource} (multi-connector mode)"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize {tool_config.name} for {datasource}: {e}")
                tools[tool_config.name] = None

        # Wire db_func_tool into reference_template_tool so execute_reference_template
        # can run the rendered SQL directly, matching the behaviour of Chat API agents.
        ref_tool = tools.get("reference_template_tool")
        db_tool = tools.get("db_tool")
        if ref_tool is not None and db_tool is not None:
            ref_tool.db_func_tool = db_tool

        return ToolContext(
            datasource=datasource,
            subagent=subagent,
            agent_config=agent_config,
            tools=tools,
        )

    def close_all(self):
        """Retire contexts without waiting for initialization or driver cleanup."""
        with self._lock:
            self._closed = True
            contexts = list(self._contexts.values())
            for context in contexts:
                self._live_contexts[id(context)] = context
            self._contexts.clear()
            self._finish_cleanup_if_closed()
        for context in contexts:
            context.retire(self._schedule_close)

    def _schedule_close(self, context: ToolContext) -> None:
        # A separate cleanup worker lets shutdown return even when a connector
        # close blocks, and remains alive until all retired pins are released.
        self._cleanup_pool.submit(self._close_context, context)

    def _close_context(self, context: ToolContext) -> None:
        try:
            context.close()
        except Exception as exc:
            logger.warning(f"Error closing context {context.datasource}: {exc}")
        finally:
            with self._lock:
                self._live_contexts.pop(id(context), None)
                self._finish_cleanup_if_closed()

    def _finish_cleanup_if_closed(self) -> None:
        if self._closed and not self._creating and not self._live_contexts:
            self._cleanup_pool.shutdown(wait=False)


# Context variable for current request's tool context
_current_tool_context: ContextVar[Optional[ToolContext]] = ContextVar("current_tool_context", default=None)


class LightweightDynamicMCPServer:
    """
    Lightweight MCP server with single FastMCP instance and dynamic tool contexts.

    This server uses a single FastMCP instance shared across all datasources,
    with tool execution dynamically routed to the appropriate ToolContext
    based on the current request.

    Key benefits:
    - Single FastMCP overhead regardless of datasource count
    - Shared session manager for all requests
    - Per-datasource tool caching (AgentConfig, DBFuncTool, ContextSearchTools)

    Usage:
        server = LightweightDynamicMCPServer(config_path="conf/agent.yml")
        app = server.create_asgi_app()
        # Run with uvicorn
    """

    def __init__(self, config_path: Optional[str] = None, max_cache_size: Optional[int] = 64):
        """
        Initialize the lightweight dynamic MCP server.

        Args:
            config_path: Optional path to agent configuration file
            max_cache_size: Maximum number of ToolContexts to cache (LRU eviction).
                           Default is 64. Set to 0 for unlimited.
        """
        self.config_path = config_path
        self._context_manager = ToolContextManager(config_path, max_size=max_cache_size)
        # Preserve the injected manager's identity: publication backends check
        # it after construction and own their in-memory configuration/cache.
        self._request_context_manager = self._context_manager
        if not callable(getattr(self._context_manager, "use_context", None)):
            self._request_context_manager = _LegacyContextManagerAdapter(self._context_manager)

        # Single shared FastMCP instance
        self.mcp = FastMCP(
            name="datus",
            instructions=(
                "Datus is a data engineering agent that provides tools for querying databases, "
                "searching metrics, reference SQL, semantic models, and business knowledge. "
                "Use search_table or list_tables to discover tables, describe_table for schema details, "
                "and execute_sql for read-only SQL inspection."
            ),
            stateless_http=True,
        )

        # Register tools once (they use _current_tool_context to get the right instance)
        self._register_tools()

        # Session manager lifecycle (for HTTP streamable)
        self._session_manager = None
        self._task_group = None
        self._started = False

        # SSE app reference (for SSE transport)
        self._sse_app = None

        # SSE session to context mapping (session_id -> ToolContext)
        # This is used to route /messages/ requests to the correct context
        self._sse_sessions: Dict[str, ToolContext] = {}

    @property
    def _execution_manager(self):
        return getattr(self, "_request_context_manager", self._context_manager)

    @property
    def available_datasources(self) -> List[str]:
        return self._context_manager.available_datasources

    @property
    def available_subagents(self) -> List[str]:
        return self._context_manager.available_subagents

    def validate_datasource(self, datasource: str) -> bool:
        return self._context_manager.validate_datasource(datasource)

    def validate_subagent(self, subagent: str) -> bool:
        return self._context_manager.validate_subagent(subagent)

    @staticmethod
    def _get_context() -> ToolContext:
        """Get current request's tool context."""
        ctx = _current_tool_context.get()
        if ctx is None:
            raise RuntimeError("No tool context set for current request")
        return ctx

    @staticmethod
    def _format_result(result: Union[FuncToolResult, Any]) -> Union[Dict[str, Any], List[Any]]:
        """Convert a tool result for the MCP response.

        ``FuncToolResult`` becomes a dict. Image outputs (``read_image``) become
        MCP content blocks, so the client gets an image rather than base64 text.
        """
        if isinstance(result, FuncToolResult):
            return result.model_dump()
        content = mcp_image_tool_content(result)
        if content is not None:
            return content
        return {"success": 1, "error": None, "result": result}

    def _register_tools(self):
        """Register both decorated methods and declared tools with their native input schemas."""
        from datus.utils.mcp_decorators import register_dynamic_tools

        # Automatically register all tools from global registry
        for tool_config in get_tool_registry():
            register_dynamic_tools(
                mcp=self.mcp,
                tool_class=tool_config.tool_class,
                context_getter=self._get_context,
                instance_attr=tool_config.name,
                availability_attr=tool_config.availability_property,
                format_result=self._format_result,
                executor=self._execution_manager.tool_executor,
            )

    @asynccontextmanager
    async def lifespan_context(self, transport: Literal["http", "sse"] = "http"):
        """
        Context manager for server lifespan.
        Starts session manager in background task group (for HTTP transport).

        Args:
            transport: Transport type - "http" for streamable HTTP, "sse" for Server-Sent Events
        """
        import anyio

        if transport == "sse":
            # SSE transport: use sse_app directly (no session manager needed)
            self._sse_app = self.mcp.sse_app()
            self._started = True

            logger.info(f"LightweightDynamicMCPServer started (transport={transport})")
            try:
                yield
            finally:
                logger.info("LightweightDynamicMCPServer shutting down")
                self._started = False
                self._sse_app = None
                self._execution_manager.close_all()
                self._execution_manager.tool_executor.shutdown()
        else:
            # HTTP streamable transport: use session manager
            _ = self.mcp.streamable_http_app()
            self._session_manager = self.mcp.session_manager

            async with anyio.create_task_group() as tg:
                self._task_group = tg

                # Start session manager
                started_event = anyio.Event()

                async def run_session_manager():
                    async with self._session_manager.run():
                        started_event.set()
                        try:
                            await anyio.sleep_forever()
                        except anyio.get_cancelled_exc_class():
                            pass

                tg.start_soon(run_session_manager)
                await started_event.wait()
                self._started = True

                logger.info(f"LightweightDynamicMCPServer started (transport={transport})")
                try:
                    yield
                finally:
                    logger.info("LightweightDynamicMCPServer shutting down")
                    tg.cancel_scope.cancel()
                    self._started = False
                    self._execution_manager.close_all()
                    self._execution_manager.tool_executor.shutdown()

    async def handle_request(
        self,
        scope: Dict,
        receive,
        send,
        datasource: str,
        subagent: Optional[str] = None,
        transport: Literal["http", "sse"] = "http",
        subpath: str = "/",
    ):
        """
        Handle an MCP request with the specified context.

        Args:
            scope: ASGI scope
            receive: ASGI receive callable
            send: ASGI send callable
            datasource: Target datasource
            subagent: Optional subagent name
            transport: Transport type - "http" or "sse"
            subpath: Subpath after datasource (for SSE: "/" or "/messages")
        """
        if not self._started:
            raise RuntimeError("Server not started. Use lifespan_context first.")

        async with self._execution_manager.use_context(datasource, subagent) as context:
            await self._handle_context_request(context, scope, receive, send, transport, subpath)

    async def _handle_context_request(self, context: ToolContext, scope, receive, send, transport, subpath):
        datasource = context.datasource
        session_ids: Set[str] = set()
        # Set context for this request
        token = _current_tool_context.set(context)
        try:
            if transport == "sse":
                # SSE: delegate to the SSE app with correct path rewriting
                # /sse/{datasource} -> /sse (for SSE connection)
                # /sse/{datasource}/messages -> /messages (for posting messages)
                if self._sse_app is None:
                    raise RuntimeError("SSE app not initialized. Use lifespan_context with transport='sse' first.")

                new_scope = dict(scope)
                new_scope["root_path"] = ""
                if subpath == "/" or subpath == "":
                    # SSE connection endpoint
                    new_scope["path"] = "/sse"

                    # Wrap send to capture session_id from SSE events
                    async def capturing_send(message):
                        if message.get("type") == "http.response.body":
                            body = message.get("body", b"")
                            if body:
                                # Try to extract session_id from SSE event
                                # Format: "event: endpoint\ndata: /messages/?session_id=xxx\n\n"
                                body_str = body.decode("utf-8", errors="ignore")
                                if "session_id=" in body_str:
                                    import re

                                    match = re.search(r"session_id=([a-f0-9]+)", body_str)
                                    if match:
                                        session_id = match.group(1)
                                        self._sse_sessions[session_id] = context
                                        session_ids.add(session_id)
                                        logger.debug(f"Captured SSE session: {session_id} -> {datasource}")
                        await send(message)

                    await self._sse_app(new_scope, receive, capturing_send)
                else:
                    # Other endpoints like /messages
                    new_scope["path"] = subpath
                    await self._sse_app(new_scope, receive, send)
            else:
                # HTTP streamable: use session manager
                new_scope = dict(scope)
                new_scope["path"] = "/mcp"
                await self._session_manager.handle_request(new_scope, receive, send)
        finally:
            _current_tool_context.reset(token)
            for session_id in session_ids:
                self._sse_sessions.pop(session_id, None)

    def create_asgi_app(self, transport: Literal["http", "sse"] = "http"):
        """
        Create a Starlette ASGI application with dynamic routing.

        Args:
            transport: Transport type - "http" for streamable HTTP, "sse" for Server-Sent Events

        Returns:
            Starlette application instance
        """
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse
        from starlette.routing import Mount, Route

        server = self
        current_transport = transport

        class DynamicRouter:
            """ASGI router that parses datasource from path and routes to server."""

            # Mount prefixes that need to be stripped
            MOUNT_PREFIXES = ("/sse/", "/mcp/")

            def __init__(self, transport_type: Literal["http", "sse"] = "http"):
                self.transport_type = transport_type

            @classmethod
            def _parse_request(cls, scope: Dict) -> tuple:
                """
                Parse datasource, subagent, and subpath from request.

                Handles both cases:
                1. Mount stripped the prefix: /bird_sqlite, /bird_sqlite/messages
                2. Mount didn't strip the prefix: /sse/bird_sqlite, /mcp/bird_sqlite/messages

                Returns:
                - /bird_sqlite           -> datasource="bird_sqlite", subpath="/"
                - /bird_sqlite/messages  -> datasource="bird_sqlite", subpath="/messages"
                """
                path = scope.get("path", "")
                query_string = scope.get("query_string", b"").decode("utf-8")

                # Strip mount prefix if present (Starlette Mount may not strip it in some cases)
                for prefix in cls.MOUNT_PREFIXES:
                    if path.startswith(prefix):
                        path = path[len(prefix) - 1 :]  # Keep the leading /
                        break

                parts = path.strip("/").split("/")
                if not parts or not parts[0]:
                    return None, None, "/"

                # First part is always the datasource
                datasource = parts[0]

                # Remaining parts form the subpath (for SSE: /messages, etc.)
                subpath = "/" + "/".join(parts[1:]) if len(parts) > 1 else "/"

                subagent = None
                if query_string:
                    from urllib.parse import parse_qs

                    params = parse_qs(query_string)
                    subagent = params.get("subagent", [None])[0]

                return datasource, subagent, subpath

            async def __call__(self, scope, receive, send):
                if scope["type"] != "http":
                    return

                datasource, subagent, subpath = self._parse_request(scope)

                if not datasource:
                    await self._send_error(send, 400, "Bad Request: Missing datasource in path")
                    return

                if not server.validate_datasource(datasource):
                    await self._send_error(
                        send,
                        404,
                        f"Not Found: Datasource '{datasource}' not available. "
                        f"Available: {server.available_datasources}",
                    )
                    return

                if subagent and not server.validate_subagent(subagent):
                    await self._send_error(
                        send,
                        404,
                        f"Not Found: Subagent '{subagent}' not available. Available: {server.available_subagents}",
                    )
                    return

                try:
                    await server.handle_request(
                        scope, receive, send, datasource, subagent, transport=self.transport_type, subpath=subpath
                    )
                except Exception as e:
                    logger.error(f"Error handling request for datasource={datasource}: {e}")
                    await self._send_error(send, 500, f"Internal Server Error: {str(e)}")

            @staticmethod
            async def _send_error(send, status_code: int, message: str):
                import json

                body = json.dumps({"error": message}).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": status_code,
                        "headers": [[b"content-type", b"application/json"]],
                    }
                )
                await send({"type": "http.response.body", "body": body})

        @asynccontextmanager
        async def lifespan(_app):
            logger.info(f"Starting Datus MCP Server (Lightweight Dynamic Mode, transport={current_transport})")
            logger.info(f"Available datasources: {server.available_datasources}")
            if server.available_subagents:
                logger.info(f"Available subagents: {server.available_subagents}")

            async with server.lifespan_context(transport=current_transport):
                yield

            logger.info("Datus MCP Server stopped")

        async def root(_request):
            # Determine endpoint based on transport
            if current_transport == "sse":
                endpoints = {
                    "sse": "/sse/{datasource}",
                    "sse_with_subagent": "/sse/{datasource}?subagent={subagent_name}",
                    "health": "/health",
                }
            else:
                endpoints = {
                    "mcp": "/mcp/{datasource}",
                    "mcp_with_subagent": "/mcp/{datasource}?subagent={subagent_name}",
                    "health": "/health",
                }

            return JSONResponse(
                {
                    "service": "Datus MCP Server",
                    "mode": "lightweight-dynamic",
                    "transport": current_transport,
                    "available_datasources": server.available_datasources,
                    "available_subagents": server.available_subagents,
                    "endpoints": endpoints,
                }
            )

        async def health(_request):
            return JSONResponse(
                {
                    "status": "healthy",
                    "transport": current_transport,
                    "cached_contexts": len(server._context_manager._contexts),
                }
            )

        async def handle_messages(request):
            """
            Handler for /messages/ endpoint in SSE mode.
            Routes messages to the correct context based on session_id.
            """
            from starlette.responses import JSONResponse

            # Extract session_id from query string
            session_id = request.query_params.get("session_id")

            if not session_id:
                return JSONResponse({"error": "Bad Request: Missing session_id"}, status_code=400)

            # Look up context from session_id
            context = server._sse_sessions.get(session_id)
            if not context:
                logger.warning(f"Unknown session_id: {session_id}, available: {list(server._sse_sessions.keys())}")
                return JSONResponse({"error": "Not Found: Unknown session_id"}, status_code=404)

            # Set context and delegate to SSE app
            try:
                context.acquire()
            except RuntimeError:
                return JSONResponse({"error": "Not Found: Expired session_id"}, status_code=404)
            token = _current_tool_context.set(context)
            try:
                # Build scope for SSE app
                # Use /messages/ with trailing slash to match SSE app's route and avoid 307 redirect
                scope = dict(request.scope)
                scope["root_path"] = ""
                scope["path"] = "/messages/"

                logger.debug(f"Messages request: session_id={session_id}, datasource={context.datasource}")

                # Create a response by calling the SSE app directly
                # We need to capture the response from the ASGI app
                response_status = 200
                response_headers = []
                response_body = []

                async def receive():
                    body = await request.body()
                    return {"type": "http.request", "body": body, "more_body": False}

                async def send(message):
                    nonlocal response_status, response_headers
                    if message["type"] == "http.response.start":
                        response_status = message["status"]
                        response_headers = message.get("headers", [])
                    elif message["type"] == "http.response.body":
                        body = message.get("body", b"")
                        if body:
                            response_body.append(body)

                await server._sse_app(scope, receive, send)

                # Build response
                from starlette.responses import Response

                return Response(
                    content=b"".join(response_body),
                    status_code=response_status,
                    headers={k.decode(): v.decode() for k, v in response_headers},
                )
            finally:
                _current_tool_context.reset(token)
                context.release()

        # Define routes based on transport
        if current_transport == "sse":
            routes = [
                Route("/", root, methods=["GET"]),
                Route("/health", health, methods=["GET"]),
                Mount("/sse", app=DynamicRouter(transport_type="sse")),
                Route("/messages/", handle_messages, methods=["POST"]),  # Handle /messages/ for SSE
                Route("/messages", handle_messages, methods=["POST"]),  # Handle /messages for SSE (no trailing slash)
            ]
        else:
            routes = [
                Route("/", root, methods=["GET"]),
                Route("/health", health, methods=["GET"]),
                Mount("/mcp", app=DynamicRouter(transport_type="http")),
            ]

        return Starlette(
            debug=False,
            routes=routes,
            lifespan=lifespan,
        )


# ============================================================================
# Static Mode Server (Original Implementation)
# ============================================================================


class DatusMCPServer:
    """
    MCP Server that wraps Datus's database and context search tools.

    This server exposes the following tool categories:
    1. Database Tools (DBFuncTool):
       - list_databases, list_schemas, list_tables
       - search_table, describe_table
       - execute_sql

    2. Context Search Tools (ContextSearchTools):
       - list_subject_tree
       - search_metrics
       - search_reference_sql, get_reference_sql
       - search_semantic_objects

    3. Reference template, semantic, date parsing, platform doc and filesystem
       tools — every class in the ``@mcp_tool_class`` registry; the filesystem
       group exposes its read methods only.
    """

    def __init__(
        self,
        datasource: str,
        sub_agent: Optional[str] = None,
        database_name: Optional[str] = None,
        config_path: Optional[str] = None,
        stateless_http: bool = False,
    ):
        """
        Initialize the Datus MCP Server.

        Args:
            datasource: The database datasource to use (required)
            sub_agent: Optional sub-agent name for scoped context
            database_name: Optional database name override
            config_path: Optional path to agent configuration file
            stateless_http: If True, creates a new transport per request (for dynamic routing)
        """
        self.datasource = datasource
        self.sub_agent = sub_agent
        self.database_name = database_name or ""
        self._stateless_http = stateless_http

        # Initialize FastMCP server
        self.mcp = FastMCP(
            name="datus",
            instructions=(
                "Datus is a data engineering agent that provides tools for querying databases, "
                "searching metrics, reference SQL, semantic models, and business knowledge. "
                "Use search_table or list_tables to discover tables, describe_table for schema details, "
                "and execute_sql for read-only SQL inspection."
            ),
            stateless_http=stateless_http,  # Enable stateless mode for dynamic routing
        )

        # Load agent configuration
        config_kwargs = {"datasource": datasource}
        if config_path:
            config_kwargs["config"] = config_path
        if database_name:
            config_kwargs["database"] = database_name

        self.agent_config = load_agent_config(**config_kwargs)
        validate_selected_agent(self.agent_config, self.sub_agent)
        execution_config = self.agent_config.mcp_tool_execution
        self._tool_executor = MCPToolExecutor.from_config(execution_config)

        # Initialize all tools from global registry
        self.tools = {}
        self._init_tools()
        self._tool_context = ToolContext(self.datasource, self.sub_agent, self.agent_config, self.tools)
        self._context_lifetimes = _ContextLifetimes()
        self._context_lifetimes.track(self._tool_context)

        # Register all MCP tools
        self._register_tools()

    def _init_tools(self):
        """Initialize all tools from global registry."""
        for tool_config in get_tool_registry():
            try:
                tool_instance = tool_config.tool_class.create_static(
                    self.agent_config,
                    self.sub_agent,
                    self.database_name,
                )
                self.tools[tool_config.name] = tool_instance
                logger.info(f"{tool_config.tool_class.__name__} initialized for datasource: {self.datasource}")
            except Exception as e:
                logger.warning(f"Failed to initialize {tool_config.name}: {e}")
                self.tools[tool_config.name] = None

        # Wire db_func_tool into reference_template_tool so execute_reference_template
        # can run the rendered SQL directly, matching the behaviour of Chat API agents.
        ref_tool = self.tools.get("reference_template_tool")
        db_tool = self.tools.get("db_tool")
        if ref_tool is not None and db_tool is not None:
            ref_tool.db_func_tool = db_tool

    # Backward compatibility properties
    @property
    def db_tool(self) -> Optional[DBFuncTool]:
        return self.tools.get("db_tool")

    @property
    def context_tool(self) -> Optional[ContextSearchTools]:
        return self.tools.get("context_tool")

    @property
    def reference_template_tool(self) -> Optional[ReferenceTemplateTools]:
        return self.tools.get("reference_template_tool")

    def close(self):
        """
        Release all resources held by the MCP server.

        This method should be called when the server is no longer needed,
        especially for HTTP transport modes where the server lifecycle
        is managed manually.
        """
        self._context_lifetimes.close()
        self._tool_executor.shutdown()
        logger.info("MCP server retired; connector cleanup waits for active tool calls")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures resources are released."""
        self.close()
        return False

    def _register_tools(self):
        """Register instance methods and declared tools, including explicitly scoped Dosi tools."""
        from datus.utils.mcp_decorators import register_static_tools

        # Automatically register all tools from global registry
        for tool_config in get_tool_registry():
            tool_instance = self.tools.get(tool_config.name)
            if tool_instance:
                register_static_tools(
                    self.mcp,
                    tool_instance,
                    self._format_result,
                    executor=self._tool_executor,
                    resource=self._tool_context,
                )

    @staticmethod
    def _format_result(result: Union[FuncToolResult, Any]) -> Union[Dict[str, Any], List[Any]]:
        """Convert a tool result for the MCP response.

        ``FuncToolResult`` becomes a dict. Image outputs (``read_image``) become
        MCP content blocks, so the client gets an image rather than base64 text.
        """
        if isinstance(result, FuncToolResult):
            return result.model_dump()
        content = mcp_image_tool_content(result)
        if content is not None:
            return content
        return {"success": 1, "error": None, "result": result}

    def run(
        self,
        transport: Literal["stdio", "sse", "http"] = "http",
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        local_dev: bool = False,
    ):
        """
        Start the MCP server.

        Args:
            transport: Transport type:
                - "http": Streamable HTTP (bidirectional, default)
                - "sse": Server-Sent Events over HTTP
                - "stdio": Standard input/output (for Claude Desktop)
            host: Host to bind for HTTP transports (default: 127.0.0.1)
            port: Port to bind for HTTP transports (default: 8000)
            local_dev: Allow tokenless HTTP/SSE development on loopback only.
        """
        logger.info(f"Starting Datus MCP Server (datasource={self.datasource}, transport={transport})")

        if transport == "http":
            self._run_http_server(self.get_streamable_http_app(), host, port, "/mcp", local_dev=local_dev)
        elif transport == "sse":
            self._run_http_server(self.get_sse_app(), host, port, "/sse", local_dev=local_dev)
        elif transport == "stdio":
            self.mcp.run(transport="stdio")

    def _run_http_server(self, app: ASGIApp, host: str, port: int, path: str, *, local_dev: bool = False):
        """Run the ASGI app with uvicorn."""
        import uvicorn

        logger.info(f"HTTP server starting on http://{host}:{port}{path}")
        print(f"\n{'=' * 60}")
        print("  Datus MCP Server (HTTP Mode)")
        print(f"  Datasource: {self.datasource}")
        print(f"  Endpoint:  http://{host}:{port}{path}")
        print(f"{'=' * 60}\n")

        config = uvicorn.Config(
            _standalone_mcp_app(app, host, local_dev),
            host=host,
            port=port,
            proxy_headers=not local_dev,
            log_level=logging.getLevelName(logging.getLogger().level).lower(),
            log_config=None,
        )
        server = uvicorn.Server(config)
        asyncio.run(server.serve())

    def get_sse_app(self):
        """
        Get the SSE ASGI application for integration with other frameworks.

        This factory does not authenticate requests. The host must protect both
        the SSE stream and its message endpoint before exposing the app.

        Example mounting in FastAPI/Starlette:

            from fastapi import FastAPI
            from datus.mcp_server import create_server

            app = FastAPI()
            mcp_server = create_server(datasource="demo")
            # Install host authentication for all routes on this mount before serving.
            app.mount("/sse", mcp_server.get_sse_app())

        Returns:
            ASGI application instance for SSE transport
        """
        self.agent_config.harden_sql_read_only()
        return self.mcp.sse_app()

    def get_streamable_http_app(self):
        """
        Get the Streamable HTTP ASGI application for integration with other frameworks.

        This factory does not authenticate requests. Protect the mount with
        the host application's authentication before exposing it:

        Example mounting in FastAPI/Starlette:

            from fastapi import FastAPI
            from datus.mcp_server import create_server

            app = FastAPI()
            mcp_server = create_server(datasource="demo")
            # Install host authentication for all routes on this mount before serving.
            app.mount("/mcp", mcp_server.get_streamable_http_app())

        Returns:
            ASGI application instance for streamable HTTP transport
        """
        self.agent_config.harden_sql_read_only()
        return self.mcp.streamable_http_app()


def create_server(
    datasource: str,
    sub_agent: Optional[str] = None,
    database_name: Optional[str] = None,
    config_path: Optional[str] = None,
) -> DatusMCPServer:
    """
    Factory function to create a DatusMCPServer instance.

    Args:
        datasource: The database datasource to use (required)
        sub_agent: Optional sub-agent name for scoped context
        database_name: Optional database name override
        config_path: Optional path to agent configuration file

    Returns:
        Configured DatusMCPServer instance
    """
    return DatusMCPServer(
        datasource=datasource,
        sub_agent=sub_agent,
        database_name=database_name,
        config_path=config_path,
    )


def create_dynamic_app(
    config_path: Optional[str] = None,
    max_cache_size: Optional[int] = None,
    transport: Literal["http", "sse"] = "http",
):
    """
    Create a Starlette application with dynamic datasource/subagent routing.

    This factory does not authenticate requests. The embedding host must do
    so before exposing the app, including the SSE message endpoint.

    This function creates an ASGI app that:
    1. Loads all available datasources from configuration at startup
    2. Routes requests to /mcp/{datasource} (HTTP) or /sse/{datasource} (SSE)
    3. Supports optional subagent parameter via query string
    4. Properly handles MCP's streaming protocol

    Args:
        config_path: Optional path to agent configuration file
        max_cache_size: Maximum number of ToolContexts to cache (LRU eviction).
                       Default is 64. Set to 0 for unlimited.
        transport: Transport type - "http" for streamable HTTP (default), "sse" for SSE

    Returns:
        Starlette application instance

    Example:
        # HTTP streamable (default)
        app = create_dynamic_app()
        # Client connects to: http://localhost:8000/mcp/demo

        # SSE transport
        app = create_dynamic_app(transport="sse")
        # Client connects to: http://localhost:8000/sse/demo
    """
    server = LightweightDynamicMCPServer(config_path=config_path, max_cache_size=max_cache_size)
    return server.create_asgi_app(transport=transport)


def run_dynamic_server(
    config_path: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    debug: bool = False,
    max_cache_size: Optional[int] = 64,
    transport: Literal["http", "sse"] = "http",
    *,
    local_dev: bool = False,
):
    """
    Run the dynamic MCP server with uvicorn.

    Args:
        config_path: Optional path to agent configuration file
        host: Host to bind (default: 127.0.0.1)
        port: Port to bind (default: 8000)
        debug: Enable debug mode
        max_cache_size: Maximum ToolContext cache size (LRU). Default 64, 0 for unlimited.
        transport: Transport type - "http" for streamable HTTP (default), "sse" for SSE
        local_dev: Allow tokenless HTTP/SSE development on loopback only.
    """
    import uvicorn

    app = create_dynamic_app(
        config_path=config_path,
        max_cache_size=max_cache_size,
        transport=transport,
    )

    # Determine endpoint path based on transport
    endpoint_path = "/sse" if transport == "sse" else "/mcp"

    print(f"\n{'=' * 60}")
    print(f"  Datus MCP Server (Dynamic Mode, transport={transport})")
    print(f"  Cache size: {max_cache_size or 64}")
    print(f"  Endpoint: http://{host}:{port}{endpoint_path}/{{datasource}}")
    print(f"  With subagent: http://{host}:{port}{endpoint_path}/{{datasource}}?subagent={{name}}")
    print(f"  Info: http://{host}:{port}/")
    print(f"{'=' * 60}\n")

    config = uvicorn.Config(
        _standalone_mcp_app(app, host, local_dev),
        host=host,
        port=port,
        proxy_headers=not local_dev,
        log_level=logging.getLevelName(logging.getLogger().level).lower(),
        log_config=None,
    )
    server = uvicorn.Server(config)
    asyncio.run(server.serve())


def main():
    """Main entry point for the MCP server CLI."""
    configure_multiprocessing_start_method()
    parser = argparse.ArgumentParser(
        description="Datus MCP Server - Expose Datus tools via Model Context Protocol",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # HTTP/SSE: set DATUS_MCP_TOKEN and send Authorization: Bearer <token> on every request.
    # === Dynamic Mode (Multi-datasource Server) ===
    # Run dynamic server with HTTP streamable (default)
    python -m datus.mcp_server --dynamic
    python -m datus.mcp_server --dynamic --host 0.0.0.0 --port 8000

    # Run dynamic server with SSE transport
    python -m datus.mcp_server --dynamic --transport sse

    # Connect to specific datasource:
    # HTTP: http://localhost:8000/mcp/{datasource}
    # SSE:  http://localhost:8000/sse/{datasource}
    # With subagent: ?subagent={subagent_name}

    # === Static Mode (Single-datasource) ===
    # Run with uv (recommended for development)
    uv run datus-mcp --datasource demo
    uv run datus-mcp --datasource demo --transport stdio

    # Run with uvx (after installing from PyPI)
    uvx --from datus-agent datus-mcp --datasource demo
    uvx --from datus-agent datus-mcp --datasource demo --transport stdio

    # Run with HTTP streamable mode (default)
    python -m datus.mcp_server --datasource demo
    python -m datus.mcp_server --datasource demo --host 0.0.0.0 --port 8000

    # Run with HTTP SSE mode
    python -m datus.mcp_server --datasource demo --transport sse --port 8000

    # Run with stdio (for Claude Desktop)
    python -m datus.mcp_server --datasource demo --transport stdio

    # Use custom config file
    python -m datus.mcp_server --datasource demo --config /path/to/agent.yml

Claude Desktop Configuration (claude_desktop_config.json):

    {
        "mcpServers": {
            "datus": {
                "command": "uvx",
                "args": ["--from", "datus-agent", "datus-mcp", "--datasource", "demo", "--transport", "stdio"]
            }
        }
    }

HTTP Client Usage:
    # Static mode: http://localhost:8000/mcp
    # Dynamic mode: http://localhost:8000/mcp/{datasource}
    # SSE transport: http://localhost:8000/sse (static mode only)
        """,
    )

    # Mode selection: dynamic vs static
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dynamic",
        action="store_true",
        help="Run in dynamic mode: support all datasources via /mcp/{datasource} URL",
    )
    mode_group.add_argument(
        "--datasource",
        "-n",
        dest="datasource",
        help="Run in static mode with specified datasource",
    )

    parser.add_argument(
        "--sub-agent",
        "-s",
        default=None,
        help="Sub-agent name for scoped context (static mode only)",
    )

    parser.add_argument(
        "--config",
        "-c",
        default=None,
        help="Path to agent configuration file",
    )
    parser.add_argument(
        "--transport",
        "-t",
        choices=["http", "sse", "stdio"],
        default="http",
        help="Transport type: http (default), sse, stdio (stdio is static mode only)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind for HTTP transports (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8000,
        help="Port to bind for HTTP transports (default: 8000)",
    )
    add_logging_arguments(parser)
    parser.add_argument(
        "--local-dev",
        action="store_true",
        help="Allow HTTP/SSE without a token on loopback only. Never expose or proxy this mode.",
    )
    parser.add_argument(
        "--max-cache-size",
        type=int,
        default=64,
        help="Max ToolContext cache size with LRU eviction (dynamic mode only, default: 64, 0=unlimited)",
    )

    args = parser.parse_args()
    if args.local_dev:
        if args.transport == "stdio":
            parser.error("--local-dev applies only to HTTP and SSE transports.")
        if args.host not in _LOCAL_DEV_BIND_HOSTS:
            parser.error(_LOCAL_DEV_BIND_ERROR)

    # For stdio transport, disable console logging to avoid polluting the
    # JSONRPC channel (stdout must contain only JSONRPC messages).
    configure_entrypoint_logging(args, console_output=(args.transport != "stdio"))

    if args.dynamic:
        # Dynamic mode: run multi-datasource server
        # Note: stdio is not supported in dynamic mode
        if args.transport == "stdio":
            parser.error("stdio transport is not supported in dynamic mode. Use http or sse.")

        run_dynamic_server(
            config_path=args.config,
            host=args.host,
            port=args.port,
            debug=args.debug,
            max_cache_size=args.max_cache_size,
            transport=args.transport,
            local_dev=args.local_dev,
        )
    else:
        # Static mode: run single-datasource server
        server = create_server(
            datasource=args.datasource,
            sub_agent=args.sub_agent,
            config_path=args.config,
        )
        server.run(transport=args.transport, host=args.host, port=args.port, local_dev=args.local_dev)


if __name__ == "__main__":
    main()
