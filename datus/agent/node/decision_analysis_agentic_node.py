# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Author static decisions in the current project's file workspace."""

from pathlib import Path
from typing import Any

import dosi_engine.skills
from agents import FunctionTool

from datus.agent.agent_registry import ResolvedAgentDefinition
from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
from datus.agent.node.configurable_scope import DelegatedDecisionConfig
from datus.agent.node.configurable_tools import ConfigurableToolSet
from datus.configuration.agent_config import AgentConfig
from datus.configuration.node_type import NodeType
from datus.configuration.scoped_context_overrides import get_override
from datus.schemas.agent_models import ScopedContext
from datus.schemas.agent_spec import AgentSpec
from datus.tools.func_tool.base import trans_to_function_tool
from datus.tools.func_tool.decision_authoring_tools import DecisionAuthoringTools
from datus.tools.registry.dosi_catalog import dosi_tool_ids
from datus.tools.skill_tools.skill_config import DECISION_SKILL, SkillConfig
from datus.tools.skill_tools.skill_manager import SkillManager
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.resource_utils import package_data_path


class DecisionToolSet(ConfigurableToolSet):
    def _build(self, owners: dict[str, type], engine_tools: dict[str, FunctionTool]) -> list[FunctionTool]:
        tools = super()._build(owners, engine_tools)
        config = self.node.agent_config
        # A project path alone does not confer editor access. The host may deny this scope.
        factory = getattr(config, "decision_file_host", None)
        if factory and (files := factory(self.node.execution_scope)) is not None:
            language = getattr(config, "_request_language", None) or config.language
            authoring = DecisionAuthoringTools(files, language)
            methods = [
                authoring.start_new_decision,
                authoring.read_decision,
                authoring.save_decision,
                authoring.preview_decision,
            ]
            for method in methods:
                tool = trans_to_function_tool(method)
                if method == authoring.save_decision:
                    tool.description += f" Write label values in the locale {authoring.locale!r}."
                tool.__datus_tool_local_only__ = True
                tools.append(tool)
        return tools


class DecisionAnalysisAgenticNode(ConfigurableAgenticNode):
    tool_set_class = DecisionToolSet

    def __init__(
        self, node_id: str, description: str, *, agent_config: AgentConfig, node_name: str | None = None, **kwargs: Any
    ) -> None:
        name = node_name or NodeType.TYPE_DECISION_ANALYSIS
        caller = ScopedContext.model_validate((agent_config.sub_agent_config(name) or {}).get("scoped_context") or {})
        override = get_override(name)
        declared = override.declaration if isinstance(override, DelegatedDecisionConfig) else ScopedContext()
        sources = caller.tables_by_datasource
        if sources is None:
            sources = {
                key: "*" for key in ([caller.datasource] if caller.datasource else agent_config.services.datasources)
            }
        if declared.tables_by_datasource is not None:
            sources = {key: value for key, value in declared.tables_by_datasource.items() if key in sources}
        elif declared.datasource or declared.tables:
            sources = {
                key: declared.tables or value
                for key, value in sources.items()
                if not declared.datasource or key == declared.datasource
            }
        current = declared.datasource or caller.datasource or agent_config.current_datasource
        if isinstance(override, DelegatedDecisionConfig) and override.target_datasource:
            target = override.target_datasource
            if target not in sources or target not in agent_config.services.datasources:
                raise DatusException(
                    ErrorCode.COMMON_CONFIG_ERROR, message="Decision datasource is outside the allowed scope."
                )
            sources = {target: sources[target]}
            current = target
        # A subject-only source must keep its empty table selection and its subject bound together.
        grouped = declared if declared.subjects_by_datasource is not None else caller
        subjects = grouped.subjects_by_datasource
        tools = ["filesystem_tools.glob", "filesystem_tools.read_file"]
        if sources:
            tools.extend(dosi_tool_ids(("browse", "query")))
        spec = AgentSpec(
            name=name,
            description=description,
            tools=tools,
            skills=["decision-authoring"],
            scoped_context={
                **declared.model_dump(exclude_none=True),
                "subjects_by_datasource": (
                    {key: value for key, value in subjects.items() if key in sources} if subjects is not None else None
                ),
                "legacy_subjects_by_datasource": grouped.legacy_subjects_by_datasource,
                "project_files": ["decisions/**", "subject/semantic_models/**"],
                "datasource": current if current in sources else next(iter(sources), ""),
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

        if declared.project_files is not None:
            self.execution_scope.restrict_files(declared.project_files)

    def _get_required_skills(self) -> list[str]:
        return [DECISION_SKILL]

    def _setup_skill_manager(self) -> None:
        # Loading a skill grants read access to its directory. Take both skills from
        # their packages, so that no project or user copy of the name replaces them.
        labels = package_data_path("resources/skills/decision-authoring")
        if labels is None:
            raise DatusException(
                ErrorCode.COMMON_CONFIG_ERROR, message="Packaged decision-authoring skill is unavailable."
            )
        language = Path(dosi_engine.skills.directory()) / DECISION_SKILL
        self.skill_manager = SkillManager(
            config=SkillConfig(directories=[str(labels), str(language)]),
            permission_manager=self.permission_manager,
            agent_config=self.agent_config,
            config_mutable=self._resolve_config_mutable(),
        )

    def get_node_class_name(self) -> str:
        return NodeType.TYPE_DECISION_ANALYSIS
