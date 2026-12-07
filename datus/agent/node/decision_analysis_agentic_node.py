# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Decision analysis for a task's frozen selection of semantic assets."""

from typing import Any

from datus.agent.agent_registry import ResolvedAgentDefinition
from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
from datus.agent.node.configurable_scope import ScopedAgentFilesystem
from datus.agent.node.configurable_tools import ConfigurableToolSet
from datus.configuration.agent_config import AgentConfig
from datus.configuration.node_type import NodeType
from datus.plugins.agents import RuntimePreparation
from datus.schemas.agent_spec import AgentSpec
from datus.tools.func_tool.decision_metric_tools import DecisionMetricTools


class DecisionToolSet(ConfigurableToolSet):
    def _create(self, cls: type) -> Any:
        if cls.permission_category == "semantic_tools":
            return DecisionMetricTools(self.node.execution_scope)
        return super()._create(cls)


class DecisionAnalysisAgenticNode(ConfigurableAgenticNode):
    tool_set_class = DecisionToolSet

    def __init__(
        self, node_id: str, description: str, *, agent_config: AgentConfig, node_name: str | None = None, **kwargs: Any
    ) -> None:
        name = node_name or NodeType.TYPE_DECISION_ANALYSIS
        context = agent_config.sub_agent_config(name).get("decision_context", {})
        models = context.get("semantic_asset", {}).get("models", [])
        sources = dict.fromkeys((model["datasourceId"] for model in models), "*")
        tools = ["filesystem_tools." + method for method in ("glob", "read_file", "grep", "write_file", "edit_file")]
        if sources:
            tools.extend(
                [
                    "semantic_tools.list_metrics",
                    "semantic_tools.get_metric",
                    "semantic_tools.query_metrics",
                    "db_tools.execute_sql",
                ]
            )
        spec = AgentSpec(
            name=name,
            description=description,
            tools=tools,
            scoped_context={
                "project_files": ["subject/semantic_models/*/*.yml", "analysis/**"],
                "datasource": agent_config.current_datasource
                if agent_config.current_datasource in sources
                else next(iter(sources), ""),
                "tables_by_datasource": sources,
            },
        )
        super().__init__(
            node_id,
            description,
            node_type=NodeType.TYPE_DECISION_ANALYSIS,
            agent_config=agent_config,
            node_name=name,
            definition=ResolvedAgentDefinition(spec),
            **kwargs,
        )

        self.agent_config.harden_sql_read_only()

    def get_node_class_name(self) -> str:
        return NodeType.TYPE_DECISION_ANALYSIS

    async def _prepare_runtime_turn(self) -> RuntimePreparation:
        config = self.agent_config.sub_agent_config(self.get_node_name())
        return RuntimePreparation(context=config.get("decision_context", {}))

    def _make_filesystem_tool(self, **kwargs: Any) -> ScopedAgentFilesystem:
        return super()._make_filesystem_tool(frozen_model_files=True, **kwargs)
