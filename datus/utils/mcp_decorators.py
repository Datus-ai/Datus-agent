# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

# -*- coding: utf-8 -*-
"""
MCP Tool Decorators and Registration Utilities

This module provides decorators and utilities for automatically registering
tool methods and classes as MCP (Model Context Protocol) tools.

Method-level decorator usage:
    from datus.utils.mcp_decorators import mcp_tool

    class MyToolClass:
        @mcp_tool()
        def my_tool(self, param: str) -> FuncToolResult:
            '''Tool description from docstring.'''
            ...

        @mcp_tool(availability_check="has_feature")
        def feature_tool(self, query: str) -> FuncToolResult:
            '''Only available when has_feature is True.'''
            ...

Class-level decorator usage:
    from datus.utils.mcp_decorators import mcp_tool_class

    @mcp_tool_class(
        name="db_tool",
        availability_property="has_db_tools",
    )
    class DBFuncTool:
        @classmethod
        def create_dynamic(cls, agent_config, sub_agent_name=None):
            '''Factory for dynamic mode (multi-connector)'''
            return db_function_tool_instance_multi(agent_config, sub_agent_name=sub_agent_name)

        @classmethod
        def create_static(cls, agent_config, sub_agent_name=None, database_name=None):
            '''Factory for static mode (single connector)'''
            return db_function_tool_instance(agent_config, database_name=database_name, sub_agent_name=sub_agent_name)

        @mcp_tool()
        def list_databases(self, catalog: str = "", include_sys: bool = False):
            ...
"""

import asyncio
import inspect
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from datus.observability.mcp import mcp_request, mcp_step, record_result
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.registry.contracts import ToolDefinitionError, definition_from_callable
from datus.utils.mcp_execution import MCPToolExecutor, default_mcp_executor

# ============================================================================
# Global Tool Registry
# ============================================================================

# Global registry for tool classes decorated with @mcp_tool_class
_GLOBAL_TOOL_REGISTRY: List["ToolClassConfig"] = []


@dataclass
class MCPToolConfig:
    """MCP tool configuration metadata (for method-level decorator)."""

    availability_check: Optional[str] = None  # Attribute name like "has_schema"
    # The parameters of a tool that declares them itself. It is listed with them as they are,
    # and gets the arguments as the client sent them.
    input_schema: Optional[Dict[str, Any]] = None
    cancellation_factory: Optional[Callable[[], Any]] = None


@dataclass
class ToolClassConfig:
    """Configuration for a tool class registered with @mcp_tool_class."""

    name: str  # Attribute name (e.g., "db_tool", "context_tool")
    tool_class: type  # Tool class (e.g., DBFuncTool, ContextSearchTools)
    availability_property: str  # Property name for availability check (e.g., "has_db_tools")


def mcp_tool(availability_check: Optional[str] = None):
    """
    Decorator to mark a method as an MCP-exportable tool.

    The decorated method will be automatically registered as an MCP tool when
    using register_dynamic_tools or register_static_tools.

    Args:
        availability_check: Optional attribute name to check before tool is available.
                           e.g., "has_schema" means tool is only available if
                           self.has_schema is True

    Returns:
        Decorated function with _mcp_config attribute

    Example:
        @mcp_tool()
        def list_databases(self, catalog: str = "", include_sys: bool = False):
            '''List all databases.'''
            ...

        @mcp_tool(availability_check="has_schema")
        def search_table(self, query_text: str, top_n: int = 5):
            '''Search tables using semantic similarity.'''
            ...
    """

    def decorator(func: Callable) -> Callable:
        func._mcp_config = MCPToolConfig(availability_check=availability_check)
        return func

    return decorator


def get_mcp_tools(cls: type) -> List[Tuple[str, Callable, MCPToolConfig]]:
    """
    Get all methods with @mcp_tool decorator from a class, and the tools the class lists
    in ``declared_mcp_tools`` because they are no methods of its own.

    Args:
        cls: The class to inspect

    Returns:
        List of tuples: (method_name, method, config)
    """
    tools = []
    for name, method in inspect.getmembers(cls, predicate=inspect.isfunction):
        if hasattr(method, "_mcp_config"):
            definition = definition_from_callable(method, owner=cls)
            if name not in (definition.name, *definition.aliases):
                raise ToolDefinitionError(f"MCP alias {name!r} is not declared by {definition.tool_id}")
            tools.append((name, method, method._mcp_config))
    declared = getattr(cls, "declared_mcp_tools", None)
    if declared is not None:
        tools.extend(declared())
    return tools


def _bound(instance: Any, name: str, method: Callable, config: MCPToolConfig) -> Callable:
    return getattr(instance, name) if config.input_schema is None else MethodType(method, instance)


def _add_tool(mcp: Any, wrapper: Callable, config: MCPToolConfig) -> None:
    """Register ``wrapper``, with the parameters the tool declares or those of its signature."""
    if config.input_schema is None:
        mcp.tool()(wrapper)
        return
    # Agents without an MCP server import this module too.
    from mcp.server.fastmcp.tools import Tool
    from mcp.server.fastmcp.utilities.func_metadata import ArgModelBase, FuncMetadata

    class AnyArguments(ArgModelBase, extra="allow"):
        def model_dump_one_level(self) -> Dict[str, Any]:
            return dict(self.model_extra or {})

    mcp._tool_manager._tools[wrapper.__name__] = Tool(
        fn=wrapper,
        name=wrapper.__name__,
        description=wrapper.__doc__,
        parameters=config.input_schema,
        fn_metadata=FuncMetadata(arg_model=AnyArguments),
        is_async=True,
    )


def _apply_plugin_transformers(
    instance: Any, method_name: str, kwargs: Dict[str, Any], input_schema: Optional[dict]
) -> Dict[str, Any]:
    """Run the active plugins' tool transformers over one MCP call's arguments.

    The agent's tool loop wraps every node tool with these
    (``apply_tool_transformers``), and some policies are enforced nowhere else:
    a metric row policy narrows ``query_metrics`` in that wrapper, not inside
    ``SemanticTools``. An MCP call has no node, so without this it would reach
    the method with the policy never run. ``transform_tool_args`` is the same
    chain for a caller with no node, and it fails closed.

    Raises:
        ToolTransformDenied: a transformer refused the call.
    """
    from datus.tools.middleware import transform_tool_args
    from datus.tools.middleware.tool_middleware import metric_datasets_for_call

    agent_config = getattr(instance, "agent_config", None)

    def context() -> Dict[str, Any]:
        # Built only once a transformer matches: reading the metric catalogue
        # costs an adapter round trip.
        policy_context = getattr(agent_config, "policy_context", None)
        return {
            "node_name": getattr(instance, "sub_agent_name", None) or "",
            "policy_context": dict(policy_context) if isinstance(policy_context, dict) else {},
            "project_root": getattr(agent_config, "project_root", None),
            "agent_config": agent_config,
            "metric_datasets": metric_datasets_for_call(instance, kwargs.get("datasource")),
        }

    return transform_tool_args(
        method_name,
        kwargs,
        context=context,
        input_schema=input_schema,
        category=getattr(instance, "permission_category", None),
        active_plugin_names=(
            agent_config.active_plugin_names() if hasattr(agent_config, "active_plugin_names") else None
        ),
    )


@dataclass
class _AsyncToolCall:
    method: Callable
    kwargs: Dict[str, Any]


def _call_with_plugin_transformers(
    instance: Any,
    method: Callable,
    method_name: str,
    kwargs: Dict[str, Any],
    format_result: Callable,
    input_schema: Optional[dict],
) -> Any:
    """Call ``method`` with the arguments the active plugins' transformers leave."""
    from datus.tools.middleware import ToolTransformDenied

    try:
        with mcp_step("mcp.transform_arguments"):
            kwargs = _apply_plugin_transformers(instance, method_name, kwargs, input_schema)
    except ToolTransformDenied as exc:
        return format_result(FuncToolResult(success=0, error=f"Denied by policy: {exc}"))
    if inspect.iscoroutinefunction(method):
        # Do not create a coroutine in the worker: a cancelled caller would
        # leave it unawaited. Creation and execution belong to the caller loop.
        return _AsyncToolCall(method, kwargs)
    with mcp_step(method_name, "tool") as span:
        result = method(**kwargs)
        record_result(span, result)
    return result if inspect.isawaitable(result) else format_result(result)


async def _run_mcp_call(
    executor: MCPToolExecutor,
    invoke: Callable,
    format_result: Callable,
    kwargs: Dict,
    method_name: str,
    context: Any = None,
    resource: Any = None,
    cancellation_factory: Optional[Callable[[], Any]] = None,
) -> Any:
    run = executor.run if resource is None else partial(executor.run_with_resource, resource)
    with mcp_request(method_name, context) as request_span:
        # The bounded executor retains a disconnected caller's worker. Signal that
        # specific operation without freeing its connection before it returns.
        cancellation = cancellation_factory() if cancellation_factory else None
        invoke = partial(invoke, cancellation)
        dispatched = invoke
        if request_span is not None and request_span.is_recording():
            submitted = perf_counter()

            def dispatched(**args):
                # This is the first instruction on the admitted worker, not the end of the DB call.
                if request_span.is_recording():
                    request_span.set_attribute("datus.mcp.queue_wait_ms", (perf_counter() - submitted) * 1000)
                return invoke(**args)

        if resource is not None:
            resource.acquire()
        try:
            result = await run(dispatched, **kwargs)
            if isinstance(result, _AsyncToolCall):
                with mcp_step(method_name, "tool") as span:
                    result = await result.method(**result.kwargs)
                    record_result(span, result)
                result = await run(format_result, result)
            elif inspect.isawaitable(result):
                # A synchronous factory may also return an awaitable.
                with mcp_step("mcp.await_result") as span:
                    result = await result
                    record_result(span, result)
                result = await run(format_result, result)
            record_result(request_span, result)
            return result
        except asyncio.CancelledError:
            if cancellation is not None:
                cancellation.cancel()
            raise
        finally:
            if resource is not None:
                resource.release()


def create_dynamic_tool_wrapper(
    method_name: str,
    method: Callable,
    config: MCPToolConfig,
    context_getter: Callable,
    instance_attr: str,
    availability_attr: str,
    format_result: Callable[[Union[FuncToolResult, Any]], Dict[str, Any]],
    executor: MCPToolExecutor = default_mcp_executor,
) -> Callable:
    """
    Create a wrapper function for dynamic mode (context-based tool lookup).

    The wrapper preserves the original method signature (minus 'self') for
    proper MCP schema generation.

    Args:
        method_name: Name of the original method
        method: The original method function
        config: MCP tool configuration
        context_getter: Function to get current request context
        instance_attr: Attribute name for tool instance in context (e.g., "db_tool")
        availability_attr: Attribute name for availability check (e.g., "has_db_tools")
        format_result: Function to format the result for MCP response

    Returns:
        Wrapper function with preserved signature
    """
    sig = inspect.signature(method)
    params = [p for name, p in sig.parameters.items() if name != "self"]
    new_sig = sig.replace(parameters=params)

    def invoke(cancellation, /, **kwargs) -> Any:
        ctx = context_getter()

        # Check tool availability
        if not getattr(ctx, availability_attr, False):
            return {"success": 0, "error": f"{instance_attr} not available", "result": None}

        instance = getattr(ctx, instance_attr)

        # Check feature availability
        if config.availability_check and not getattr(instance, config.availability_check, False):
            return {"success": 0, "error": "Feature not available", "result": None}

        # Call the actual method
        bound = _bound(instance, method_name, method, config)
        return _call_with_plugin_transformers(
            instance,
            partial(bound, cancellation) if cancellation is not None else bound,
            method_name,
            kwargs,
            format_result,
            config.input_schema,
        )

    async def wrapper(**kwargs) -> Dict[str, Any]:
        context = context_getter()
        resource = context if callable(getattr(context, "acquire", None)) else None
        return await _run_mcp_call(
            executor, invoke, format_result, kwargs, method_name, context, resource, config.cancellation_factory
        )

    # Preserve original function metadata for MCP schema generation
    wrapper.__name__ = method_name
    wrapper.__doc__ = method.__doc__
    wrapper.__signature__ = new_sig

    return wrapper


def create_static_tool_wrapper(
    method_name: str,
    bound_method: Callable,
    config: MCPToolConfig,
    format_result: Callable[[Union[FuncToolResult, Any]], Dict[str, Any]],
    executor: MCPToolExecutor = default_mcp_executor,
    resource: Any = None,
) -> Callable:
    """
    Create a wrapper function for static mode (fixed tool instance).

    Args:
        method_name: Name of the original method
        bound_method: The bound method from tool instance
        config: MCP tool configuration
        format_result: Function to format the result for MCP response

    Returns:
        Wrapper function with preserved signature
    """
    sig = inspect.signature(bound_method)

    def invoke(cancellation, /, **kwargs) -> Any:
        instance = bound_method.__self__

        # Check feature availability
        if config.availability_check and not getattr(instance, config.availability_check, False):
            return {"success": 0, "error": "Feature not available", "result": None}

        # Call the actual method
        return _call_with_plugin_transformers(
            instance,
            partial(bound_method, cancellation) if cancellation is not None else bound_method,
            method_name,
            kwargs,
            format_result,
            config.input_schema,
        )

    async def wrapper(**kwargs) -> Dict[str, Any]:
        return await _run_mcp_call(
            executor, invoke, format_result, kwargs, method_name, resource, resource, config.cancellation_factory
        )

    # Preserve original function metadata
    wrapper.__name__ = method_name
    wrapper.__doc__ = bound_method.__doc__
    wrapper.__signature__ = sig

    return wrapper


def register_dynamic_tools(
    mcp,
    tool_class: type,
    context_getter: Callable,
    instance_attr: str,
    availability_attr: str,
    format_result: Callable[[Union[FuncToolResult, Any]], Dict[str, Any]],
    executor: MCPToolExecutor = default_mcp_executor,
) -> None:
    """
    Register all @mcp_tool decorated methods from a class for dynamic mode.

    In dynamic mode, the tool instance is retrieved from context at runtime,
    allowing the same MCP server to serve multiple datasources.

    Args:
        mcp: FastMCP server instance
        tool_class: The tool class (e.g., DBFuncTool, ContextSearchTools)
        context_getter: Function to get current request context
        instance_attr: Attribute name for tool instance in context
        availability_attr: Attribute name for availability check in context
        format_result: Function to format results for MCP response

    Example:
        register_dynamic_tools(
            mcp=self.mcp,
            tool_class=DBFuncTool,
            context_getter=self._get_context,
            instance_attr="db_tool",
            availability_attr="has_db_tools",
            format_result=self._format_result,
        )
    """
    for name, method, config in get_mcp_tools(tool_class):
        wrapper = create_dynamic_tool_wrapper(
            method_name=name,
            method=method,
            config=config,
            context_getter=context_getter,
            instance_attr=instance_attr,
            availability_attr=availability_attr,
            format_result=format_result,
            executor=executor,
        )
        _add_tool(mcp, wrapper, config)


def register_static_tools(
    mcp,
    tool_instance: Any,
    format_result: Callable[[Union[FuncToolResult, Any]], Dict[str, Any]],
    skip_unavailable: bool = True,
    executor: MCPToolExecutor = default_mcp_executor,
    resource: Any = None,
) -> None:
    """
    Register all @mcp_tool decorated methods from an instance for static mode.

    In static mode, the tool instance is fixed at registration time.

    Args:
        mcp: FastMCP server instance
        tool_instance: The tool instance (e.g., DBFuncTool instance)
        format_result: Function to format results for MCP response
        skip_unavailable: If True (default), skip registering tools whose
                         availability_check returns False. If False, register
                         all tools (unavailable ones will return errors at call time).

    Example:
        register_static_tools(
            mcp=self.mcp,
            tool_instance=self.db_tool,
            format_result=self._format_result,
        )
    """
    configured = getattr(tool_instance, "configured_mcp_tools", None)
    tools = get_mcp_tools(type(tool_instance)) + (configured() if configured is not None else [])
    for name, method, config in tools:
        # Check availability at registration time if requested
        if skip_unavailable and config.availability_check:
            if not getattr(tool_instance, config.availability_check, False):
                continue

        wrapper = create_static_tool_wrapper(
            method_name=name,
            bound_method=_bound(tool_instance, name, method, config),
            config=config,
            format_result=format_result,
            executor=executor,
            resource=resource,
        )
        _add_tool(mcp, wrapper, config)


# ============================================================================
# Class-level Decorator and Registry Access
# ============================================================================


def mcp_tool_class(
    name: str,
    availability_property: str,
):
    """
    Class decorator to register a tool class in the global MCP tool registry.

    The decorated class should implement:
    - create_dynamic(cls, agent_config, sub_agent_name=None): Factory for dynamic mode
    - create_static(cls, agent_config, sub_agent_name=None, database_name=None): Factory for static mode

    Args:
        name: Attribute name for this tool (e.g., "db_tool", "context_tool")
        availability_property: Property name for availability check (e.g., "has_db_tools")

    Returns:
        Decorated class (unchanged)

    Example:
        @mcp_tool_class(
            name="db_tool",
            availability_property="has_db_tools",
        )
        class DBFuncTool:
            @classmethod
            def create_dynamic(cls, agent_config, sub_agent_name=None):
                return db_function_tool_instance_multi(agent_config, sub_agent_name=sub_agent_name)

            @classmethod
            def create_static(cls, agent_config, sub_agent_name=None, database_name=None):
                return db_function_tool_instance(agent_config, database_name=database_name,
                    sub_agent_name=sub_agent_name)

            @mcp_tool()
            def list_databases(self, ...):
                ...
    """

    def decorator(cls: type) -> type:
        # Validate that the class has required factory methods
        if not hasattr(cls, "create_dynamic"):
            raise TypeError(f"{cls.__name__} must implement 'create_dynamic' classmethod")
        if not hasattr(cls, "create_static"):
            raise TypeError(f"{cls.__name__} must implement 'create_static' classmethod")

        # Register in global registry
        config = ToolClassConfig(
            name=name,
            tool_class=cls,
            availability_property=availability_property,
        )
        _GLOBAL_TOOL_REGISTRY.append(config)

        return cls

    return decorator


def get_tool_registry() -> List[ToolClassConfig]:
    """
    Get the global tool registry containing all @mcp_tool_class decorated classes.

    Returns:
        List of ToolClassConfig objects
    """
    return list(_GLOBAL_TOOL_REGISTRY)


def clear_tool_registry():
    """Clear the global tool registry (mainly for testing)."""
    _GLOBAL_TOOL_REGISTRY.clear()
