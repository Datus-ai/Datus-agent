# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Decision analysis for a task's frozen selection of semantic assets."""

from typing import Any

from datus.agent.agent_registry import ResolvedAgentDefinition
from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
from datus.agent.node.configurable_scope import ScopedAgentFilesystem
from datus.configuration.agent_config import AgentConfig
from datus.configuration.node_type import NodeType
from datus.plugins.agents import RuntimePreparation
from datus.schemas.agent_spec import AgentSpec


class DecisionAnalysisAgenticNode(ConfigurableAgenticNode):
    def __init__(
        self, node_id: str, description: str, *, agent_config: AgentConfig, node_name: str | None = None, **kwargs: Any
    ) -> None:
        name = node_name or NodeType.TYPE_DECISION_ANALYSIS
        spec = AgentSpec(
            name=name,
            description=description,
            tools=["filesystem_tools.glob", "filesystem_tools.read_file", "filesystem_tools.grep"],
            scoped_context={"project_files": ["subject/semantic_models/*/*.yml"]},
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

    def get_node_class_name(self) -> str:
        return NodeType.TYPE_DECISION_ANALYSIS

    async def _prepare_runtime_turn(self) -> RuntimePreparation:
        config = self.agent_config.sub_agent_config(self.get_node_name())
        return RuntimePreparation(context=config.get("decision_context", {}))

    def _make_filesystem_tool(self, **kwargs: Any) -> ScopedAgentFilesystem:
        return super()._make_filesystem_tool(frozen_model_files=True, **kwargs)
