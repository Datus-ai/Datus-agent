# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Dedicated persistent-memory tool.

Reads a node's single ``MEMORY.md`` file
(``{workspace_root}/.datus/memory/{node}/MEMORY.md``) and serializes its mutations.
Successful writes report the file size. The read operation returns bounded excerpts.
"""

from __future__ import annotations

from typing import List

from agents import Tool

from datus.tools import BaseTool
from datus.tools.func_tool import FuncToolResult
from datus.tools.registry.contracts import tool_contract
from datus.utils.loggings import get_logger
from datus.utils.memory_loader import (
    MEMORY_BYTE_LIMIT,
    MEMORY_CONTEXT_BYTE_LIMIT,
    apply_single_replacement,
    memory_limit_error,
    memory_mutation_lock,
    memory_size_warning,
    read_memory_raw,
    write_memory_raw,
)

logger = get_logger(__name__)

_READ_PAGE_LINES = 10
_READ_PAGE_BYTES = 4_000
_EDIT_RETRY_HINT = (
    "If available, call read_memory with a short keyword from the entry to check current memory, "
    "then copy exact text from the matching entry and retry once."
)


class MemoryFuncTool(BaseTool):
    """Read or edit a single node's persistent ``MEMORY.md``.

    The tool is bound to exactly one ``memory_node`` (the memory owner): ``chat``
    for the chat node, the subagent's own name for custom subagents, or the
    caller node for the feedback node. There is no read-only inheritance here —
    a parent's memory reaches a child purely by being inlined into the child's
    system prompt; children that may not write simply do not mount this tool.
    """

    permission_category: str = "memory_tools"

    tool_name = "memory"
    tool_description = "Read or edit the agent's persistent MEMORY.md (20 KB soft limit, 25 KB hard limit)."

    def __init__(self, *, root_path: str, memory_node: str, **kwargs):
        """
        Args:
            root_path: Workspace root the memory subtree is anchored under.
            memory_node: The memory owner node name. Resolves to
                ``{root_path}/.datus/memory/{memory_node}/MEMORY.md``.
        """
        super().__init__(**kwargs)
        self._root_path = root_path
        self._memory_node = memory_node

    @property
    def root_path(self) -> str:
        return self._root_path

    @property
    def memory_node(self) -> str:
        return self._memory_node

    def available_tools(self) -> List[Tool]:
        from datus.tools.func_tool import trans_to_function_tool

        return [
            trans_to_function_tool(self.add_memory),
            trans_to_function_tool(
                self.edit_memory,
                argument_example={"old_string": "- Report cadence: monthly", "new_string": "- Report cadence: weekly"},
            ),
            trans_to_function_tool(self.read_memory),
        ]

    @staticmethod
    def all_tools_name() -> List[str]:
        return ["add_memory", "edit_memory", "read_memory"]

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _result_payload(used: int, message: str) -> dict:
        result = {
            "message": message,
            "used_bytes": used,
            "remaining_budget": max(0, MEMORY_BYTE_LIMIT - used),
        }
        warning = memory_size_warning(used)
        if warning:
            result["warning"] = warning
        return result

    # ------------------------------------------------------------------- tools

    @tool_contract(access="restricted", direct_call=False)
    def read_memory(self, query: str = "", start_line: int = 1) -> FuncToolResult:
        """Get the authoritative live read of this agent's persistent memory.

        Use this tool for recall and edits when the system prompt snapshot may
        be stale. It reads MEMORY.md, which is hidden from filesystem tools.
        The successful result message "No memory entries are stored yet." ends the lookup
        because nothing is saved in memory. An empty lines page with a
        case-sensitive query or start_line > 1 only means that scan found no
        match. If needed, restart at start_line=1 with a shorter phrase or an
        empty query and follow next_start_line. A read error leaves the saved
        state unverified.

        For recall-only questions, once memory is confirmed empty or the
        requested entry is confirmed absent, stop and report that it is not
        saved in memory. Do not search filesystem, git, databases, or shell tools
        unless the user asks you to find or verify it elsewhere.

        For edits, search for a short, stable phrase from the entry. Results
        preserve the text and line endings used by edit_memory. For a truncated
        line, choose a unique substring from the returned excerpt. Pass the
        returned next_start_line to continue with the same query.

        Args:
            query: Case-sensitive substring to find within a line. Leave empty to list lines in order.
            start_line: First line to check, numbered from 1.
        """
        if start_line < 1:
            return FuncToolResult(success=0, error="start_line must be at least 1")
        try:
            memory = read_memory_raw(self._root_path, self._memory_node, strict=True)
            if not memory.strip():
                return FuncToolResult(
                    result={"message": "No memory entries are stored yet.", "lines": [], "next_start_line": None}
                )
            lines = []
            remaining_bytes = _READ_PAGE_BYTES
            next_start_line = None
            for number, line in enumerate(memory.splitlines(keepends=True)[start_line - 1 :], start=start_line):
                offset = line.find(query)
                if offset < 0:
                    continue
                size = len(line.encode("utf-8"))
                if len(lines) == _READ_PAGE_LINES or (lines and size > remaining_bytes):
                    next_start_line = number
                    break
                truncated = size > remaining_bytes
                if truncated:
                    line = line[offset:].encode("utf-8")[:remaining_bytes].decode("utf-8", errors="ignore")
                lines.append({"line_number": number, "text": line, "truncated": truncated})
                remaining_bytes -= len(line.encode("utf-8"))
            return FuncToolResult(result={"lines": lines, "next_start_line": next_start_line})
        except (OSError, UnicodeError) as exc:
            logger.error(f"MemoryFuncTool.read_memory failed for node '{self._memory_node}': {exc}")
            return FuncToolResult(success=0, error=str(exc))

    @tool_contract(access="restricted", direct_call=False)
    def add_memory(self, content: str) -> FuncToolResult:
        """
        Append a new entry to persistent memory.

        Args:
            content: The memory text to append. Keep it to one concise fact per
                call; it is appended on its own line(s) after existing memory.

        Returns:
            FuncToolResult. On success, ``result`` carries ``used_bytes`` and
            ``remaining_budget`` (bytes left under the 20 KB soft limit). Above
            the soft limit the write succeeds with a ``warning`` asking you to
            consolidate. A write that would make the file larger than 25 KB is
            rejected and nothing is written.
        """
        try:
            if not content or not content.strip():
                return FuncToolResult(success=0, error="content must not be empty")

            addition = content.rstrip("\n")
            with memory_mutation_lock(self._root_path, self._memory_node):
                existing = read_memory_raw(self._root_path, self._memory_node, strict=True)
                new_raw = f"{existing}\n{addition}" if existing else addition
                projected = len(new_raw.encode("utf-8"))
                if projected > MEMORY_CONTEXT_BYTE_LIMIT:
                    current = len(existing.encode("utf-8"))
                    return FuncToolResult(success=0, error=memory_limit_error(projected, current))
                write_memory_raw(self._root_path, self._memory_node, new_raw)
            return FuncToolResult(result=self._result_payload(projected, "Memory saved."))
        except Exception as exc:
            logger.error(f"MemoryFuncTool.add_memory failed for node '{self._memory_node}': {exc}")
            return FuncToolResult(success=0, error=str(exc))

    @tool_contract(access="restricted", direct_call=False)
    def edit_memory(self, old_string: str, new_string: str) -> FuncToolResult:
        """
        Replace a unique occurrence of ``old_string`` in memory with ``new_string``.

        Use this to update or prune existing memory. ``old_string`` must match
        exactly once in the current file; pass an empty ``new_string`` to delete
        the matched text. When deleting complete lines, the final line can be
        copied with its displayed newline even if the file ends without one.
        If an exact match fails, check current memory with read_memory when available.

        Args:
            old_string: Exact existing text to find. Must match exactly once.
            new_string: Replacement text. Empty string deletes the match.

        Returns:
            FuncToolResult. On success, ``result`` carries ``used_bytes`` and
            ``remaining_budget`` (bytes left under the 20 KB soft limit). Above
            the soft limit the edit succeeds with a ``warning``. An edit that
            would grow the file past 25 KB is rejected; edits that shrink it are
            always allowed. An absent or ambiguous match leaves the file unchanged.
        """
        try:
            if not old_string:
                return FuncToolResult(success=0, error="old_string must not be empty")

            with memory_mutation_lock(self._root_path, self._memory_node):
                existing = read_memory_raw(self._root_path, self._memory_node, strict=True)
                if not existing.strip():
                    return FuncToolResult(success=0, error="Memory is empty; nothing to edit.")
                match_content = existing
                if not new_string and old_string.endswith("\n") and not existing.endswith("\n"):
                    # The prompt displays the final line with a newline; add_memory stores it without one.
                    entry = old_string[:-1]
                    if existing == entry or existing.endswith("\n" + entry):
                        # The displayed EOF adds one match. Any on-disk match, even an
                        # overlapping multiline one, makes the requested deletion ambiguous.
                        if old_string in existing:
                            return FuncToolResult(
                                success=0,
                                error="old_string must match exactly once. Provide more surrounding context. "
                                f"{_EDIT_RETRY_HINT}",
                            )
                        match_content += "\n"
                new_content, error = apply_single_replacement(match_content, old_string, new_string)
                if error is not None:
                    return FuncToolResult(success=0, error=f"{error}\n{_EDIT_RETRY_HINT}")
                current = len(existing.encode("utf-8"))
                projected = len(new_content.encode("utf-8"))
                # A hand-edited file may already be over the limit; let edits shrink it.
                if projected > MEMORY_CONTEXT_BYTE_LIMIT and projected > current:
                    return FuncToolResult(success=0, error=memory_limit_error(projected, current))
                write_memory_raw(self._root_path, self._memory_node, new_content)
            return FuncToolResult(result=self._result_payload(projected, "Memory updated."))
        except Exception as exc:
            logger.error(f"MemoryFuncTool.edit_memory failed for node '{self._memory_node}': {exc}")
            return FuncToolResult(success=0, error=str(exc))
