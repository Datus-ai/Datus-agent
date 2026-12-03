# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Proxy tool wrapper for print mode.

Replaces real tool invocations with a channel-based proxy that waits for
results from stdin, enabling external callers to provide tool results.
"""

from __future__ import annotations

import asyncio
import time
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from agents import FunctionTool
from agents.tool_context import ToolContext

from datus.storage.semantic_model.turn_changes import record_proxied_semantic_model_write
from datus.tools.proxy.tool_result_channel import DEFAULT_RESULT_TIMEOUT, ToolResultChannel
from datus.tools.registry.contracts import clone_registered_tool
from datus.utils.loggings import get_logger

if TYPE_CHECKING:
    from datus.agent.node.agentic_node import AgenticNode

logger = get_logger(__name__)

# Node types whose success-path finalizers depend on local filesystem tools (write_file, etc.)
# Their filesystem_tools must NOT be proxied; other tools are still proxied.
# gen_visual_report / gen_visual_dashboard author their render/*.jsx tree
# server-side and surface it via ``/api/v1/(report|dashboard)/detail``; proxying
# write_file / edit_file to the browser would round-trip every chunk for no
# benefit, so the same exclusion applies to them.
_FS_DEPENDENT_NODES: Set[str] = {
    "semantic_modeling",
    "gen_sql_summary",
    "gen_visual_report",
    "gen_visual_dashboard",
}


def create_proxy_tool(original: FunctionTool, channel: ToolResultChannel) -> FunctionTool:
    """Wrap a FunctionTool so it awaits results from the channel instead of executing."""

    async def proxy_invoke(tool_ctx: ToolContext, args_str: str) -> dict:
        call_id = tool_ctx.tool_call_id
        started = time.monotonic()
        logger.info(
            f"Proxy tool '{original.name}' awaiting client result, call_id={call_id}, timeout={DEFAULT_RESULT_TIMEOUT}s"
        )
        try:
            result = await channel.wait_for(call_id, timeout=DEFAULT_RESULT_TIMEOUT)
            if isinstance(result, dict) and "semantic_model_change" in result:
                result = result.copy()
                receipt = result.pop("semantic_model_change")
                if result.get("success") == 1 and isinstance(receipt, dict):
                    await asyncio.to_thread(record_proxied_semantic_model_write, original.name, args_str, receipt)
            waited_ms = int((time.monotonic() - started) * 1000)
            logger.info(
                f"Proxy tool '{original.name}' received client result, call_id={call_id}, waited_ms={waited_ms}"
            )
            return result
        except asyncio.TimeoutError:
            tool_ctx._datus_tool_status = "proxy_timeout"
            waited_ms = int((time.monotonic() - started) * 1000)
            logger.warning(
                f"Proxy tool '{original.name}' timed out after {DEFAULT_RESULT_TIMEOUT}s "
                f"waiting for client result, call_id={call_id}, waited_ms={waited_ms}"
            )
            return {
                "success": 0,
                "error": (
                    f"'{original.name}' expired: no result came back from the client within "
                    f"{int(DEFAULT_RESULT_TIMEOUT)}s, and this call can no longer be completed — "
                    "a confirmation pressed on that card now is dropped. Whether the client "
                    "actually performed it is UNKNOWN: it may have run and reported too late, or "
                    "the user may accept the card after this and it runs without reaching us. "
                    "Check the real state (read the file, list the directory) before concluding "
                    "anything or repeating the work. If it is still needed, issue a fresh call, "
                    "and tell the user what they have to confirm."
                ),
                "result": None,
            }
        except RuntimeError as e:
            logger.warning(f"Proxy tool '{original.name}' error: {e}, call_id={call_id}")
            return {"success": 0, "error": str(e), "result": None}

    return clone_registered_tool(
        original,
        on_invoke_tool=proxy_invoke,
    )


def apply_proxy_tools(
    node: AgenticNode,
    proxy_patterns: List[str],
    channel: Optional[ToolResultChannel] = None,
    *,
    only_tool_names: Optional[Set[str]] = None,
) -> None:
    """Replace matching tools on the node with proxy wrappers.

    Args:
        node: AgenticNode instance (must have .tools and .tool_channel)
        proxy_patterns: List of patterns like ``"filesystem_tools.*"`` or ``"read_file"``
        channel: Explicit ToolResultChannel to use. When *None* (default),
                 falls back to ``node.tool_channel``.  Sub-agents pass the
                 parent's channel so that stdin dispatch can resolve their
                 proxy futures.
        only_tool_names: When supplied, wrap only these newly mounted tools.
                 Preserve all other tool objects and their proxy membership.
    """
    node.proxy_tool_patterns = proxy_patterns
    target_channel = channel or node.tool_channel
    node._proxy_tool_channel = target_channel
    if getattr(getattr(node, "agent_config", None), "_client_source", None) == "web":
        # Descendants inherit the root session's result channel, including through native authoring nodes.
        node.tool_channel = target_channel
    # ``_FS_DEPENDENT_NODES`` exclusion below relies on ``tool_registry`` being
    # populated. In production that population is normally driven by
    # ``_ensure_permission_hooks``, which runs lazily on the first LLM turn —
    # but ``apply_proxy_tools`` is called during node setup, well before any
    # LLM call. Trigger registry population eagerly so the exclusion can fire.
    # Guarded with ``hasattr`` so the SimpleNamespace-style mocks in tests
    # still work without growing a no-op stub.
    if hasattr(node, "_populate_tool_registry"):
        node._populate_tool_registry()
    parsed = _parse_patterns(proxy_patterns)
    registry = node.tool_registry.to_dict()

    # Auto-detect nodes whose finalizers depend on filesystem tools
    exclude_categories: Optional[Set[str]] = None
    semantic_file_tools: Set[str] = set()
    node_name = getattr(node, "get_node_name", lambda: "")()
    if node_name in _FS_DEPENDENT_NODES:
        exclude_categories = {"filesystem_tools"}
        from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools

        semantic_file_tools = set(SemanticModelEditingTools.all_tools_name())

    new_tools = []
    proxied_names: Set[str] = set()
    previous_proxied = set(getattr(node, "proxied_tool_names", None) or ())
    for tool in node.tools:
        if getattr(tool, "__datus_tool_local_only__", False) is True:
            # Runtime callbacks share local business state with prepare/finalize.
            new_tools.append(tool)
            continue
        if only_tool_names is not None and getattr(tool, "name", None) not in only_tool_names:
            new_tools.append(tool)
            if getattr(tool, "name", None) in previous_proxied:
                proxied_names.add(tool.name)
            continue
        if isinstance(tool, FunctionTool) and _matches(tool.name, registry, parsed):
            if exclude_categories and (
                registry.get(tool.name) in exclude_categories
                or (registry.get(tool.name) == "semantic_tools" and tool.name in semantic_file_tools)
            ):
                logger.info(f"Skipping proxy for tool '{tool.name}' (excluded category on node '{node_name}')")
                new_tools.append(tool)
            else:
                logger.info(f"Proxying tool: {tool.name}")
                new_tools.append(create_proxy_tool(tool, target_channel))
                proxied_names.add(tool.name)
        else:
            new_tools.append(tool)
    node.tools = new_tools
    # ``PermissionHooks`` consults this set in ``on_tool_start`` to skip the
    # ALLOW/ASK/DENY check for proxied tools — the external caller (e.g.
    # ``print_mode`` stdin protocol) owns secondary confirmation. Mutate in
    # place so existing PermissionHooks instances built earlier still see the
    # latest snapshot via the shared reference held on the node.
    existing = getattr(node, "proxied_tool_names", None)
    if isinstance(existing, set):
        existing.clear()
        existing.update(proxied_names)
    else:
        node.proxied_tool_names = proxied_names


# ── Internal helpers ─────────────────────────────────────────────────


def parse_tool_patterns(patterns: List[str]) -> List[Tuple[Optional[str], str]]:
    """Parse ``"category.method_glob"`` patterns into ``(category, method_glob)`` tuples.

    - ``"filesystem_tools.*"``  → ``("filesystem_tools", "*")``
    - ``"read_file"``           → ``(None, "read_file")``
    - ``"*"``                   → ``(None, "*")``

    Public API shared with the tool middleware so both the proxy and the
    transformer layers speak one pattern syntax.
    """
    result: List[Tuple[Optional[str], str]] = []
    for p in patterns:
        if "." in p:
            cat, method = p.split(".", 1)
            result.append((cat, method))
        else:
            result.append((None, p))
    return result


def tool_name_matches(tool_name: str, registry: Dict[str, str], patterns: List[Tuple[Optional[str], str]]) -> bool:
    """Check if a tool name matches any of the parsed patterns.

    Public API shared with the tool middleware (see :func:`parse_tool_patterns`).
    """
    category = registry.get(tool_name)

    for pat_cat, pat_method in patterns:
        if pat_cat is not None:
            # Category-qualified pattern: both category and method must match
            if category and fnmatch(category, pat_cat) and fnmatch(tool_name, pat_method):
                return True
        else:
            # Bare pattern: match against tool name directly
            if fnmatch(tool_name, pat_method):
                return True

    return False


# Backward-compatible private aliases: existing in-module call sites and the
# proxy unit tests reference these names. New callers should use the public
# ``parse_tool_patterns`` / ``tool_name_matches`` above.
_parse_patterns = parse_tool_patterns
_matches = tool_name_matches
