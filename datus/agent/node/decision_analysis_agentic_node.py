# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Decision analysis for a task's frozen selection of semantic assets."""

from fnmatch import fnmatchcase
from glob import escape
from pathlib import PurePosixPath
from typing import Any

from agents import FunctionTool
from wcmatch import glob

from datus.agent.agent_registry import ResolvedAgentDefinition
from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
from datus.agent.node.configurable_scope import ScopedAgentFilesystem
from datus.agent.node.configurable_tools import ConfigurableToolSet
from datus.configuration.agent_config import AgentConfig
from datus.configuration.node_type import NodeType
from datus.plugins.agents import RuntimePreparation
from datus.schemas.agent_models import ScopedContext
from datus.schemas.agent_spec import AgentSpec
from datus.tools.func_tool.base import trans_to_function_tool
from datus.tools.func_tool.decision_authoring_tools import DecisionAuthoringTools
from datus.tools.func_tool.decision_metric_tools import DecisionMetricTools
from datus.tools.func_tool.decision_run_tools import DecisionRunTools
from datus.tools.skill_tools.skill_config import SkillConfig
from datus.tools.skill_tools.skill_manager import SkillManager
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.reference_paths import split_reference_path
from datus.utils.resource_utils import package_data_path


def _effective_assets(context: dict, scope: ScopedContext) -> dict:
    """Project the task manifest onto the caller's scope before declaring tools or files."""
    asset = context.get("semantic_asset", {})
    patterns = [split_reference_path(token.replace("/", ".")) for token in scope.as_lists().metrics]
    sources = scope.tables_by_datasource
    if sources is None and scope.datasource:
        sources = {scope.datasource: "*"}
    models = {}
    for model in asset.get("models", []):
        path = PurePosixPath(model["path"])
        if (
            len(path.parts) != 4
            or path.parts[:2] != ("subject", "semantic_models")
            or path.suffix != ".yml"
            or ".." in path.parts
            or path.as_posix() != model["path"]
        ):
            raise ValueError("Invalid decision snapshot model path.")
        if sources is not None and model["datasourceId"] not in sources:
            continue
        if scope.project_files is not None and not any(
            glob.globmatch(model["path"], pattern, flags=glob.GLOBSTAR | glob.DOTGLOB)
            for pattern in scope.project_files
        ):
            continue
        models[model["uid"]] = model

    metrics = []
    for metric in asset.get("metrics", []):
        parts = metric["path"].split("/")
        if metric["nodeUid"] in models and (
            not scope.metrics
            or any(
                pattern
                and len(pattern) <= len(parts)
                and all(fnmatchcase(part, bound) for part, bound in zip(parts, pattern))
                for pattern in patterns
            )
        ):
            metrics.append(metric)
    selected = {metric["nodeUid"] for metric in metrics}
    return {"metrics": metrics, "models": [model for uid, model in models.items() if uid in selected]}


class DecisionToolSet(ConfigurableToolSet):
    def _create(self, cls: type) -> Any:
        if cls.permission_category == "semantic_tools":
            return DecisionMetricTools(self.node.execution_scope, self.node.decision_context["semantic_asset"])
        return super()._create(cls)

    def select(self, selections: list[str]) -> list[FunctionTool]:
        tools = super().select(selections)
        publish = getattr(self.node.agent_config, "decision_version_publisher", None)
        assets = _effective_assets(self.node.decision_context, self.node.execution_scope.effective)
        if callable(publish) and assets["metrics"]:
            authoring = DecisionAuthoringTools(publish, assets)
            tool = trans_to_function_tool(authoring.generate_decision)
            tool.__datus_tool_local_only__ = True
            tools.append(tool)
        host = getattr(self.node.agent_config, "decision_run_host", None)
        if host is not None and assets["metrics"]:
            runs = DecisionRunTools(
                host,
                lambda: self.node.interaction_broker,
                lambda: self.node.session_id,
                lambda: [
                    row["uid"]
                    for row in _effective_assets(self.node.decision_context, self.node.execution_scope.effective)[
                        "metrics"
                    ]
                ],
            )
            methods = [runs.list_action_records, runs.get_action_record]
            if self.node.execution_mode == "interactive":
                methods.extend([runs.prepare_decision_run, runs.execute_decision])
            for method in methods:
                tool = trans_to_function_tool(method)
                tool.__datus_tool_local_only__ = True
                tools.append(tool)
        return tools


class DecisionAnalysisAgenticNode(ConfigurableAgenticNode):
    tool_set_class = DecisionToolSet

    def __init__(
        self, node_id: str, description: str, *, agent_config: AgentConfig, node_name: str | None = None, **kwargs: Any
    ) -> None:
        name = node_name or NodeType.TYPE_DECISION_ANALYSIS
        config = agent_config.sub_agent_config(name)
        context = config.get("decision_context", {})
        caller = ScopedContext.model_validate(config.get("scoped_context") or {})
        asset = _effective_assets(context, caller)
        self.decision_context = {**context, "semantic_asset": asset}
        models = asset["models"]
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
            skills=["dosi-decision"],
            scoped_context={
                "project_files": [*(escape(model["path"]) for model in models), "analysis/**"],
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

    def _setup_skill_manager(self) -> None:
        # Loading a skill grants read access to its reference directory. Resolve
        # the bundled authoring guide independently of project or user overrides.
        root = package_data_path("resources/skills/dosi-decision")
        if root is None:
            raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message="Packaged dosi-decision skill is unavailable.")
        self.skill_manager = SkillManager(
            config=SkillConfig(directories=[str(root)]),
            permission_manager=self.permission_manager,
            agent_config=self.agent_config,
            config_mutable=self._resolve_config_mutable(),
        )

    def get_node_class_name(self) -> str:
        return NodeType.TYPE_DECISION_ANALYSIS

    async def _prepare_runtime_turn(self) -> RuntimePreparation:
        return RuntimePreparation(context=self.decision_context)

    def _make_filesystem_tool(self, **kwargs: Any) -> ScopedAgentFilesystem:
        return super()._make_filesystem_tool(frozen_model_files=True, **kwargs)
