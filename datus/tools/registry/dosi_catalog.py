# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""The agent tools of the installed Dosi engine, as the engine declares them.

The engine owns the names, descriptions, parameters and effects of these tools.
This module turns its list into the contracts the registry works with, so a tool
the engine adds needs no declaration here. The module knows groups, never tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable

from datus.tools.registry.contracts import ToolCapability, ToolDefinition

DOSI_TOOL_FAMILY = "semantic_tools"

#: Groups an agent can be given. Runs of a decision are recorded for the whole
#: project, whoever they ran as, so ``decision`` is not among them.
DOSI_TOOL_GROUPS = ("browse", "ontology", "query", "compile", "attribution", "modeling", "materialization")

#: Groups of the MCP servers.
DOSI_MCP_GROUPS = ("browse", "query", "attribution", "modeling")

#: What a tool reads besides the model: the SQL or the rows of a warehouse, or
#: what earlier runs recorded.
_DATA_READS = frozenset({"compile", "warehouse", "history"})


@dataclass(frozen=True)
class DosiTool:
    """One tool of the engine."""

    name: str
    description: str
    input_schema: dict[str, Any]
    group: str
    reads: str
    read_only: bool
    #: Whether the engine can hold the SQL it runs or writes to a user's policy.
    user_policy: bool
    #: Whether what it reads can be bounded to the metrics a caller is granted.
    metric_scope: bool

    @classmethod
    def from_engine(cls, tool: dict[str, Any]) -> "DosiTool":
        meta = tool["_meta"]
        return cls(
            name=tool["name"],
            description=tool["description"],
            input_schema=tool["inputSchema"],
            group=meta["group"],
            reads=meta["reads"],
            read_only=tool["annotations"].get("readOnlyHint") is True,
            user_policy=meta.get("user_policy") is True,
            metric_scope=meta.get("metric_scope") is True,
        )

    @property
    def tool_id(self) -> str:
        return f"{DOSI_TOOL_FAMILY}.{self.name}"

    @property
    def writes_sql(self) -> bool:
        """Whether the SQL it runs or writes has to be held to the user's policy."""
        return self.reads in {"compile", "warehouse"}

    @property
    def exceeds_metrics(self) -> bool:
        """Whether it returns data that a grant of metrics does not cover."""
        return self.reads in _DATA_READS and not self.metric_scope

    @property
    def capability(self) -> ToolCapability:
        return ToolCapability("read" if self.read_only else "write", direct_call=self.read_only)

    @property
    def definition(self) -> ToolDefinition:
        capability = self.capability
        return ToolDefinition(self.tool_id, capability.access, capability.direct_call)


@lru_cache(maxsize=1)
def dosi_tools() -> dict[str, DosiTool]:
    """Every tool of the installed engine by name, whatever models a project has."""
    from dosi_engine import Workspace

    # The list depends on no file: the folder need not exist.
    tools = Workspace("semantic_models").tools(all=True)
    return {tool["name"]: DosiTool.from_engine(tool) for tool in tools}


def dosi_tool_names(groups: Iterable[str] = DOSI_TOOL_GROUPS) -> list[str]:
    """The names of the tools of ``groups``, without those that write."""
    wanted = set(groups)
    return [name for name, tool in dosi_tools().items() if tool.group in wanted and tool.read_only]


def dosi_tool_ids(groups: Iterable[str] = DOSI_TOOL_GROUPS) -> list[str]:
    return [dosi_tools()[name].tool_id for name in dosi_tool_names(groups)]


def dosi_capabilities() -> dict[str, ToolCapability]:
    """The contracts of all of the engine's tools, also those no agent is given."""
    return {tool.tool_id: tool.capability for tool in dosi_tools().values()}
