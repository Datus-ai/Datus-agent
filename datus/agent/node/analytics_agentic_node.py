# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Conversational analytics nodes with shared builtin capability policies.

Hosts supply independent context, artifact output and session roots.
"""

from typing import ClassVar, Optional

from datus.agent.node.chat_agentic_node import ChatAgenticNode
from datus.agent.node.stream_run_context import StreamRunContext
from datus.tools.func_tool.base import trans_to_function_tool
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.registry.contracts import tool_definition
from datus.tools.registry.subagent_policy import SUBAGENT_POLICIES, builtin_tools, resolve_tools
from datus.tools.semantic_tools.dosi.engine import datasource_has_ontology
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


class AnalyticsExplorerAgenticNode(ChatAgenticNode):
    ALLOW_BASH_TOOL: ClassVar[bool] = False
    ALLOW_WEB_TOOLS: ClassVar[bool] = False
    ALLOW_MEMORY_TOOLS: ClassVar[bool] = False
    ALLOW_ASK_USER_TOOL: ClassVar[bool] = True
    ALLOW_PLAN_MODE: ClassVar[bool] = False
    ALLOW_TODO_TOOLS: ClassVar[bool] = True

    DB_READ_ONLY: ClassVar[bool] = True
    FILESYSTEM_READ_ONLY: ClassVar[bool] = True

    NODE_NAME = "analytics_explorer"
    DEFAULT_SUBAGENTS = ",".join(SUBAGENT_POLICIES[NODE_NAME].subagents)

    def __init__(self, *args, node_name: Optional[str] = None, **kwargs):
        self._analytics_node_name = node_name or self.NODE_NAME
        super().__init__(*args, **kwargs)
        self.configured_node_name = self._analytics_node_name
        self.max_turns = self.node_config.get("max_turns", 200)

    def get_node_name(self) -> str:
        return self._analytics_node_name

    def setup_tools(self):
        # Custom instance names use the type's builtin template by default.
        if not self.node_config.get("system_prompt"):
            self.node_config["system_prompt"] = self.NODE_NAME
        # Hosts may narrow the builtin policy (for example on publications).
        # Missing configuration gets defaults; explicit empty scope stays empty.
        self.node_config.setdefault("tools", ",".join(builtin_tools(self.NODE_NAME)))
        super().setup_tools()

    def _selected_tool_families(self) -> set:
        supported = {pattern.split(".", 1)[0] for pattern in SUBAGENT_POLICIES[self.NODE_NAME].tools}
        return ((super()._selected_tool_families() or set()) & supported) | {"skills"}

    def _setup_semantic_tools(self) -> None:
        super()._setup_semantic_tools()
        if self.semantic_tools is not None:
            # Metric queries can target a different datasource with its own ontology.
            self.semantic_tools.ontology_enabled = True

    def _active_datasource_has_ontology(self) -> bool:
        datasource = self._semantic_runtime_db_context().get("datasource") or self.agent_config.current_datasource
        if not datasource:
            return False
        try:
            paths = self.agent_config.path_manager
            return datasource_has_ontology(
                str(paths.semantic_models_dir / datasource),
                str(paths.ontology_dir),
                path_allowed=self._allows_semantic_inventory_path,
            )
        except (OSError, SemanticCoreException) as exc:
            logger.debug("Ontology discovery failed for %r: %s", datasource, exc)
            return False

    def _available_ontology_tool_names(self) -> list[str]:
        if self.semantic_tools is None:
            return []
        allowed = resolve_tools(
            self.NODE_NAME,
            (f"semantic_tools.{name}" for name in SemanticTools.ONTOLOGY_TOOL_NAMES),
            configured=self.node_config.get("tools") or "",
        )
        if not allowed or not self._active_datasource_has_ontology():
            return []
        return [tool_id.split(".", 1)[1] for tool_id in allowed]

    def _available_semantic_tools(self) -> list:
        allowed = self._available_ontology_tool_names()
        return [
            tool
            for tool in super()._available_semantic_tools()
            if tool.name not in SemanticTools.ONTOLOGY_TOOL_NAMES or tool.name in allowed
        ]

    def _refresh_turn_tools(self, ctx: Optional[StreamRunContext]) -> None:
        super()._refresh_turn_tools(ctx)
        available = self._available_ontology_tool_names()
        mounted = self._visible_tool_names().intersection(SemanticTools.ONTOLOGY_TOOL_NAMES)
        added = [
            trans_to_function_tool(getattr(self.semantic_tools, name)) for name in available if name not in mounted
        ]
        self._apply_turn_tool_changes(mounted.difference(available), added)

    def _available_context_search_tools(self) -> list:
        # Availability can change between turns. Filter at discovery as well
        # as rebuild so lazy prompt refresh cannot widen the host's selection.
        tools = super()._available_context_search_tools()
        definitions = [tool_definition(tool) for tool in tools]
        allowed = set(
            resolve_tools(
                self.NODE_NAME,
                (definition.tool_id for definition in definitions),
                configured=self.node_config.get("tools") or "",
            )
        )
        return [tool for tool, definition in zip(tools, definitions) if definition.tool_id in allowed]

    def _rebuild_tools(self):
        super()._rebuild_tools()
        definitions = [tool_definition(tool) for tool in self.tools]
        allowed = set(
            resolve_tools(
                self.NODE_NAME,
                (definition.tool_id for definition in definitions),
                configured=self.node_config.get("tools") or "",
            )
        )
        self.tools = [
            tool
            for tool, definition in zip(self.tools, definitions)
            if definition.tool_id in allowed
            or definition.access == "session"
            or definition.category == "skills"
            or (definition.tool_id == "sub_agent_tools.task" and self.NODE_NAME == "analytics_builder")
        ]


class AnalyticsBuilderAgenticNode(AnalyticsExplorerAgenticNode):
    ALLOW_PLAN_MODE: ClassVar[bool] = True

    DB_READ_ONLY: ClassVar[bool] = True
    FILESYSTEM_READ_ONLY: ClassVar[bool] = False

    NODE_NAME = "analytics_builder"
    DEFAULT_SUBAGENTS = ",".join(SUBAGENT_POLICIES[NODE_NAME].subagents)

    def _selected_tool_families(self) -> set:
        return super()._selected_tool_families() | {"sub_agent_tools"}

    def _setup_sub_agent_task_tool(self):
        allowed = {"gen_visual_report", "gen_visual_dashboard"}
        configured = self.node_config.get("subagents")
        from datus.schemas.agent_models import SubAgentConfig

        normalized = SubAgentConfig(subagents=configured).subagent_list
        selected = allowed if configured is None or normalized == ["*"] else allowed & set(normalized)
        self.node_config["subagents"] = ",".join(sorted(selected))
        super()._setup_sub_agent_task_tool()

    def _resolve_workspace_root(self) -> str:
        output = getattr(self.agent_config, "artifact_output_root", None)
        return str(output) if output else super()._resolve_workspace_root()

    def _make_filesystem_tool(self, **kwargs):
        if getattr(self.agent_config, "artifact_output_root", None):
            from functools import partial

            from datus.utils.artifact_output import artifact_mutation_guard

            kwargs["mutation_guard"] = partial(artifact_mutation_guard, self.agent_config)
        return super()._make_filesystem_tool(**kwargs)
