# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Shared factory functions for creating interactive agentic nodes and their inputs.

Used by CLI print mode and interactive REPL to avoid duplicating node creation logic.
"""

from functools import cache
from typing import TYPE_CHECKING, Callable, Literal, Optional

from datus.schemas.at_context import AtContextInput, apply_at_context
from datus.utils.constants import HIDDEN_SYS_SUB_AGENTS, SYS_SUB_AGENTS
from datus.utils.exceptions import DatusException
from datus.utils.loggings import get_logger
from datus.utils.node_utils import validate_node_class

if TYPE_CHECKING:
    from datus.agent.agent_registry import ResolvedAgentDefinition
    from datus.agent.node.agentic_node import AgenticNode
    from datus.configuration.agent_config import AgentConfig


logger = get_logger(__name__)


@cache
def _interactive_node_classes() -> dict[str, type["AgenticNode"]]:
    """Resolve declared capabilities without constructing nodes or opening sessions."""
    from datus.agent.node.analytics_agentic_node import AnalyticsBuilderAgenticNode, AnalyticsExplorerAgenticNode
    from datus.agent.node.ask_dashboard_agentic_node import AskDashboardAgenticNode
    from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
    from datus.agent.node.ask_report_agentic_node import AskReportAgenticNode
    from datus.agent.node.chat_agentic_node import ChatAgenticNode
    from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
    from datus.agent.node.decision_analysis_agentic_node import DecisionAnalysisAgenticNode
    from datus.agent.node.explore_agentic_node import ExploreAgenticNode
    from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode
    from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode
    from datus.agent.node.gen_skill_agentic_node import SkillCreatorAgenticNode
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
    from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
    from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode
    from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode
    from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode

    return {
        "analytics_builder": AnalyticsBuilderAgenticNode,
        "analytics_explorer": AnalyticsExplorerAgenticNode,
        "ask_dashboard": AskDashboardAgenticNode,
        "ask_metrics": AskMetricsAgenticNode,
        "ask_report": AskReportAgenticNode,
        "chat": ChatAgenticNode,
        "configurable": ConfigurableAgenticNode,
        "decision_analysis": DecisionAnalysisAgenticNode,
        "explore": ExploreAgenticNode,
        "feedback": FeedbackAgenticNode,
        "gen_job": GenJobAgenticNode,
        "gen_skill": SkillCreatorAgenticNode,
        "gen_sql": GenSQLAgenticNode,
        "gen_sql_summary": SqlSummaryAgenticNode,
        "gen_table": GenTableAgenticNode,
        "gen_visual_dashboard": GenVisualDashboardAgenticNode,
        "gen_visual_report": GenVisualReportAgenticNode,
        "ontology_analyst": OntologyAnalystAgenticNode,
        "semantic_modeling": SemanticModelingAgenticNode,
    }


def _resolve_interactive_kind(name: str, declared: str | None) -> str:
    """Preserve dispatch order: some built-ins match only by name, others also accept aliases."""
    validate_node_class(declared, name)
    kind = declared or name
    if kind in {"decision_analysis", "analytics_explorer", "analytics_builder"}:
        return kind
    if name in {"semantic_modeling", "gen_sql_summary"}:
        return name
    if "gen_table" in (name, declared):
        return "gen_table"
    if name == "gen_job":
        return name
    for kind in (
        "ontology_analyst",
        "ask_metrics",
        "gen_visual_report",
        "gen_visual_dashboard",
        "explore",
        "gen_skill",
    ):
        if kind in (name, declared):
            return kind
    if name == "feedback":
        return name
    for kind in ("ask_report", "ask_dashboard"):
        if kind in (name, declared):
            return kind
    # Only an unnamed turn selects ChatAgenticNode. Named chat aliases use SQL.
    return "gen_sql"


def _resolve_interactive_node(
    name: str, agent_config: "AgentConfig"
) -> tuple[str, str | None, Optional["ResolvedAgentDefinition"]]:
    from datus.agent.agent_registry import resolve_configurable_agent

    definition = resolve_configurable_agent(name, agent_config)
    if definition is not None:
        return "configurable", None, definition
    declared = _resolve_node_class_type(name, agent_config)
    return _resolve_interactive_kind(name, declared), declared, None


def supports_interactive_plan_mode(name: str, agent_config: "AgentConfig") -> bool:
    """Resolve a named agent without constructing a node, session or tool instances."""
    try:
        kind, _, definition = _resolve_interactive_node(name, agent_config)
        if definition is not None:
            from datus.agent.node.configurable_scope import ConfigurableScope
            from datus.agent.node.configurable_tools import resolve_native_tool_ids
            from datus.agent.semantic_authoring_session import requests_semantic_authoring

            writer = "filesystem_tools.write_file"
            tools = resolve_native_tool_ids(definition.spec.tools)
            # Semantic authoring replaces the filesystem with one that excludes raw writes.
            if writer not in tools or requests_semantic_authoring(tools):
                return False

            scope = ConfigurableScope(definition.spec, agent_config)
            # New drafts use an eight-hex-digit filename. Check scope without creating a file.
            scope.require_tool_scope(writer, {"path": str(scope.root / ".datus/plans/0123abcd.md")})
            return True

        node = agent_config.sub_agent_config(name) or {}
        return supports_plan_mode(kind, node.get("tools"))
    except (DatusException, TypeError, ValueError):
        # One invalid definition must not prevent discovery of the other agents.
        return False


def supports_plan_mode(
    node_type: str, tools: str | list[str] | tuple[str, ...] | None = None, *, subagent_name: str | None = None
) -> bool:
    """Whether a directly selected node can start a plan. Runtime permission checks still apply."""
    from datus.tools.registry.subagent_policy import resolve_tools, tool_patterns

    # Configurable agents need a resolved definition. The built-in decision agent
    # selects only filesystem reads and cannot write a plan draft.
    if node_type == "configurable":
        return False
    if subagent_name:
        try:
            node_type = _resolve_interactive_kind(subagent_name, node_type)
        except ValueError:
            return False
    if node_type == "decision_analysis":
        return False

    cls = _interactive_node_classes().get(node_type)
    if cls is None or not cls.ALLOW_PLAN_MODE or cls.FILESYSTEM_READ_ONLY:
        return False

    # A new draft needs write_file. edit_file alone only works on an existing, nonempty draft.
    if node_type == "analytics_builder":
        return bool(resolve_tools(node_type, ["filesystem_tools.write_file"], configured=tools))

    patterns = tool_patterns(tools)
    filesystem = {p for p in patterns if p.partition(".")[0] == "filesystem_tools"}
    if node_type == "gen_sql":
        # GenSQL adds filesystem_tools.* unless a filesystem selection overrides it.
        return not filesystem or bool(
            filesystem & {"filesystem_tools", "filesystem_tools.*", "filesystem_tools.write_file"}
        )
    if node_type == "chat":
        # Chat selects whole families even for individual method patterns.
        return not patterns or bool(filesystem)
    return True


def _configured_agentic_node_names(agent_config: "AgentConfig") -> frozenset[str]:
    agentic_nodes = getattr(agent_config, "agentic_nodes", None)
    if not agentic_nodes or not hasattr(agentic_nodes, "keys"):
        return frozenset()
    return frozenset(str(name) for name in agentic_nodes.keys())


def _visible_subagent_names(agent_config: "AgentConfig") -> frozenset[str]:
    visible_names = set(SYS_SUB_AGENTS - HIDDEN_SYS_SUB_AGENTS)
    agentic_nodes = getattr(agent_config, "agentic_nodes", None)
    if not agentic_nodes or not hasattr(agentic_nodes, "items"):
        return frozenset(visible_names)

    current_db = getattr(agent_config, "current_datasource", None)
    for name, sub_config in agentic_nodes.items():
        name = str(name)
        if name in SYS_SUB_AGENTS or name == "chat":
            continue
        if hasattr(sub_config, "model_dump"):
            sub_config = sub_config.model_dump()
        if isinstance(sub_config, dict):
            scoped_context = sub_config.get("scoped_context") or {}
            if hasattr(scoped_context, "model_dump"):
                scoped_context = scoped_context.model_dump()
            if isinstance(scoped_context, dict):
                scoped_datasource = scoped_context.get("datasource")
                if scoped_datasource and scoped_datasource != current_db:
                    continue
        visible_names.add(name)
    return frozenset(visible_names)


def create_interactive_node(
    subagent_name: Optional[str],
    agent_config: "AgentConfig",
    node_id_suffix: str = "",
    scope: Optional[str] = None,
    *,
    execution_mode: Literal["interactive", "workflow"] = "interactive",
    node_id: Optional[str] = None,
    session_id: Optional[str] = None,
    on_warning: Optional[Callable[[str], None]] = None,
):
    """Create an interactive agentic node based on subagent_name.

    Args:
        subagent_name: Name of the subagent, or None for default chat node.
        agent_config: Agent configuration.
        node_id_suffix: Suffix appended to node_id (e.g. "_cli", "_print").
        scope: Optional session scope for directory isolation.
        execution_mode: Node execution mode. CLI defaults to ``interactive``;
            API workflow runs pass ``workflow``.
        node_id: Override the auto-generated ``f"{subagent_name}{node_id_suffix}"``
            id. API path passes ``session_id`` here so the node's id matches the
            HTTP session.
        session_id: Optional resume target. When provided, forwarded into the
            node constructor so :meth:`AgenticNode.restore_plan_mode_state` runs
            before the first turn, rehydrating persisted plan-mode fields. When
            omitted, the node eagerly generates a fresh ``session_id`` in its
            ``__init__``.
        on_warning: Optional callback for warnings the caller should show its
            user. The CLI logs to file only, so a logged warning alone never
            reaches the terminal or the print-mode JSON stream.
    """
    if subagent_name:
        kind, node_class_type, definition = _resolve_interactive_node(subagent_name, agent_config)
        if definition is not None:
            from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode

            return ConfigurableAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=definition.spec.description,
                definition=definition,
                agent_config=agent_config,
                node_name=subagent_name,
                execution_mode=execution_mode,
                scope=scope,
                session_id=session_id,
            )

        if kind == "decision_analysis":
            from datus.agent.node.decision_analysis_agentic_node import DecisionAnalysisAgenticNode

            return DecisionAnalysisAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description="Author a project decision file",
                agent_config=agent_config,
                node_name=subagent_name,
                execution_mode=execution_mode,
                scope=scope,
                session_id=session_id,
            )

        if kind in {"analytics_explorer", "analytics_builder"}:
            from datus.agent.node.analytics_agentic_node import (
                AnalyticsBuilderAgenticNode,
                AnalyticsExplorerAgenticNode,
            )

            cls = AnalyticsBuilderAgenticNode if kind == "analytics_builder" else AnalyticsExplorerAgenticNode
            return cls(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Analytics node for {subagent_name}",
                node_type=kind,
                agent_config=agent_config,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        if kind == "semantic_modeling":
            from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

            return SemanticModelingAgenticNode(
                agent_config=agent_config, execution_mode=execution_mode, scope=scope, session_id=session_id
            )

        elif kind == "gen_sql_summary":
            from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode

            return SqlSummaryAgenticNode(
                node_name=subagent_name,
                agent_config=agent_config,
                execution_mode=execution_mode,
                scope=scope,
                session_id=session_id,
            )

        elif kind == "gen_table":
            from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

            return GenTableAgenticNode(
                agent_config=agent_config,
                execution_mode=execution_mode,
                node_name=subagent_name if node_class_type == "gen_table" else None,
                scope=scope,
                session_id=session_id,
            )

        elif kind == "gen_job":
            from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode

            return GenJobAgenticNode(
                agent_config=agent_config, execution_mode=execution_mode, scope=scope, session_id=session_id
            )

        elif kind == "ontology_analyst":
            from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode
            from datus.configuration.node_type import NodeType

            return OntologyAnalystAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Ontology question-answering node for {subagent_name}",
                node_type=NodeType.TYPE_ONTOLOGY_ANALYST,
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        elif kind == "ask_metrics":
            from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
            from datus.configuration.node_type import NodeType

            return AskMetricsAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Metric question-answering node for {subagent_name}",
                node_type=NodeType.TYPE_ASK_METRICS,
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        elif kind == "gen_visual_report":
            from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode

            return GenVisualReportAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Visual report generation node for {subagent_name}",
                node_type="gen_visual_report",
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        elif kind == "gen_visual_dashboard":
            from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode

            return GenVisualDashboardAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Visual dashboard generation node for {subagent_name}",
                node_type="gen_visual_dashboard",
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        elif kind == "explore":
            # Wire the read-only `explore` sub-agent into the interactive
            # path. `ExploreAgenticNode` is a first-class node type (see
            # datus/configuration/node_type.py TYPE_EXPLORE) that exposes
            # db_tools / context_search / filesystem in read-only mode. It's
            # used by the DAComp runner to chain explore -> dbt_layered so
            # the second agent sees pre-flight data-reality findings in its
            # user prompt instead of having to run the discovery itself.
            from datus.agent.node.explore_agentic_node import ExploreAgenticNode

            return ExploreAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Explore node for {subagent_name}",
                node_type="explore",
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        elif kind == "gen_skill":
            from datus.agent.node.gen_skill_agentic_node import SkillCreatorAgenticNode

            return SkillCreatorAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Skill generation node for {subagent_name}",
                node_type="gen_skill",
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name if node_class_type == "gen_skill" else "gen_skill",
                execution_mode=execution_mode,
                scope=scope,
                session_id=session_id,
            )

        elif kind == "feedback":
            from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode

            return FeedbackAgenticNode(
                agent_config=agent_config,
                execution_mode=execution_mode,
                scope=scope,
                session_id=session_id,
            )

        elif kind == "ask_report":
            from datus.agent.node.ask_report_agentic_node import AskReportAgenticNode
            from datus.configuration.node_type import NodeType

            # ask_* subagents are conversational (ChatAgenticNode subclass),
            # so they reuse ``NodeType.TYPE_CHAT`` rather than minting a new
            # action type. The behavioural difference (artifact binding,
            # constrained filesystem root, prompt prefix) lives entirely on
            # the class; the node-level type just signals "chat-flavored".
            return AskReportAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Ask-report follow-up node for {subagent_name}",
                node_type=NodeType.TYPE_CHAT,
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        elif kind == "ask_dashboard":
            from datus.agent.node.ask_dashboard_agentic_node import AskDashboardAgenticNode
            from datus.configuration.node_type import NodeType

            return AskDashboardAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"Ask-dashboard follow-up node for {subagent_name}",
                node_type=NodeType.TYPE_CHAT,
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )

        else:
            # A configured agent scoped to another datasource is not available here,
            # so recognize only the names visible for the current datasource.
            visible_names = _visible_subagent_names(agent_config)
            if subagent_name not in SYS_SUB_AGENTS and subagent_name not in visible_names:
                available_names = ", ".join(sorted(visible_names))
                warning = (
                    f"Unknown subagent {subagent_name!r}; falling back to gen_sql. "
                    f"Available subagents: {available_names}"
                )
                logger.warning(warning)
                if on_warning is not None:
                    on_warning(warning)

            from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

            return GenSQLAgenticNode(
                node_id=node_id if node_id is not None else f"{subagent_name}{node_id_suffix}",
                description=f"SQL generation node for {subagent_name}",
                node_type="gen_sql",
                input_data=None,
                agent_config=agent_config,
                tools=None,
                node_name=subagent_name,
                scope=scope,
                execution_mode=execution_mode,
                session_id=session_id,
            )
    else:
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        return ChatAgenticNode(
            node_id=node_id if node_id is not None else f"chat{node_id_suffix}",
            description="Chat node for interactive mode",
            node_type="chat",
            input_data=None,
            agent_config=agent_config,
            tools=None,
            scope=scope,
            execution_mode=execution_mode,
            session_id=session_id,
        )


def create_node_input(
    user_message: str,
    node,
    catalog: Optional[str] = None,
    database: Optional[str] = None,
    db_schema: Optional[str] = None,
    scoped_tables=None,
    at_tables=None,
    at_metrics=None,
    at_sqls=None,
    external_knowledge: Optional[str] = None,
    context_hints=None,
    prompt_language: str = "en",
    plan_mode: bool = False,
    source_session_id: Optional[str] = None,
    artifact_slug: Optional[str] = None,
    datasource: Optional[str] = None,
):
    """Create node input for *node*, then attach resolved @-context uniformly.

    The type dispatch lives in :func:`_build_typed_node_input`; @-context
    (``at_tables`` / ``at_metrics`` / ``at_sqls`` / ``external_knowledge``) is
    applied here through the single :func:`apply_at_context` choke point so no
    per-node branch can forget it. Any input inheriting
    :class:`~datus.schemas.at_context.AtContextInput` picks the context up;
    others are skipped silently.

    Args:
        user_message: The user's message.
        node: The target node instance (used for isinstance dispatch).
        datasource: Named datasource requested for this turn.
        catalog: Optional catalog name.
        database: Optional database name.
        db_schema: Optional schema name.
        at_tables: @-referenced tables.
        at_metrics: @-referenced metrics.
        at_sqls: @-referenced SQL queries.
        external_knowledge: @-referenced supplementary knowledge text.
        prompt_language: Language for prompts (default "en").
        plan_mode: Whether to enable plan mode.
        source_session_id: Source session the feedback node should copy from.
            Only consumed by :class:`FeedbackAgenticNode`.
    """
    node_input = _build_typed_node_input(
        user_message=user_message,
        node=node,
        catalog=catalog,
        database=database,
        db_schema=db_schema,
        scoped_tables=scoped_tables,
        prompt_language=prompt_language,
        plan_mode=plan_mode,
        source_session_id=source_session_id,
        artifact_slug=artifact_slug,
    )
    if datasource is not None and isinstance(node_input, AtContextInput):
        node_input.datasource = datasource
    return apply_at_context(
        node_input,
        schemas=at_tables,
        metrics=at_metrics,
        reference_sql=at_sqls,
        external_knowledge=external_knowledge,
        context_hints=context_hints,
    )


def _build_typed_node_input(
    user_message: str,
    node,
    catalog: Optional[str] = None,
    database: Optional[str] = None,
    db_schema: Optional[str] = None,
    scoped_tables=None,
    prompt_language: str = "en",
    plan_mode: bool = False,
    source_session_id: Optional[str] = None,
    artifact_slug: Optional[str] = None,
):
    """Construct the node-type-specific input object (no @-context wiring)."""
    from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode

    if isinstance(node, ConfigurableAgenticNode):
        from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput

        return ConfigurableNodeInput(
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
            prompt_language=prompt_language,
            plan_mode=plan_mode,
        )
    from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
    from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
    from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
    from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode
    from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode
    from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode

    if isinstance(
        node,
        (
            SemanticModelingAgenticNode,
            GenTableAgenticNode,
            GenJobAgenticNode,
        ),
    ):
        from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

        return SemanticNodeInput(
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
            prompt_language=prompt_language,
        )

    elif isinstance(node, SqlSummaryAgenticNode):
        from datus.schemas.sql_summary_agentic_node_models import SqlSummaryNodeInput

        return SqlSummaryNodeInput(
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
            prompt_language=prompt_language,
        )

    elif isinstance(node, OntologyAnalystAgenticNode):
        from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeInput

        return OntologyAnalystNodeInput(
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
        )

    elif isinstance(node, AskMetricsAgenticNode):
        from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

        return AskMetricsNodeInput(
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
        )

    elif isinstance(node, GenVisualReportAgenticNode):
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput

        return GenVisualReportNodeInput(
            report_slug=artifact_slug,
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
        )

    elif isinstance(node, GenVisualDashboardAgenticNode):
        from datus.schemas.gen_visual_dashboard_models import GenVisualDashboardNodeInput

        return GenVisualDashboardNodeInput(
            dashboard_slug=artifact_slug,
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
        )

    elif isinstance(node, GenSQLAgenticNode):
        from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput

        return GenSQLNodeInput(
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
            prompt_language=prompt_language,
            plan_mode=plan_mode,
        )

    # ExploreAgenticNode is a read-only data exploration node. It takes
    # ExploreNodeInput (user_message + optional database). This branch is
    # required for the DAComp runner's explore -> dbt_layered chain where
    # the runner instantiates an `explore` sub-agent via
    # create_interactive_node() and then needs a matching input type.
    from datus.agent.node.explore_agentic_node import ExploreAgenticNode

    if isinstance(node, ExploreAgenticNode):
        from datus.schemas.explore_agentic_node_models import ExploreNodeInput

        return ExploreNodeInput(
            user_message=user_message,
            database=database,
            scoped_tables=list(scoped_tables) if scoped_tables else None,
        )

    from datus.agent.node.gen_skill_agentic_node import SkillCreatorAgenticNode

    if isinstance(node, SkillCreatorAgenticNode):
        from datus.schemas.gen_skill_agentic_node_models import SkillCreatorNodeInput

        return SkillCreatorNodeInput(user_message=user_message)

    from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode

    if isinstance(node, FeedbackAgenticNode):
        from datus.schemas.feedback_agentic_node_models import FeedbackNodeInput

        # CLI path leaves source_session_id=None because _copy_session_for_switch
        # seeds the feedback node's session directly. API/Gateway paths pass a
        # real source_session_id so the node copies the source session itself.
        return FeedbackNodeInput(
            user_message=user_message,
            database=database,
            source_session_id=source_session_id,
        )

    else:
        from datus.schemas.chat_agentic_node_models import ChatNodeInput

        return ChatNodeInput(
            artifact_slug=artifact_slug,
            user_message=user_message,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
            plan_mode=plan_mode,
        )


def resolve_node_name(subagent_name: Optional[str]) -> str:
    """Return the canonical ``get_node_name()`` for a factory-produced node.

    Mirrors :func:`create_interactive_node` so callers that need the node name
    *before* construction (e.g. to compute a session_id prefix via
    :meth:`SessionManager.copy_session`) don't have to instantiate the node.

    For every subagent dispatched by :func:`create_interactive_node`, the
    resulting node's ``get_node_name()`` equals ``subagent_name`` (or ``"chat"``
    when ``subagent_name`` is ``None``). Aliased custom subagents are no
    exception: the factory threads ``subagent_name`` into ``node_name``,
    which becomes ``configured_node_name``.
    """
    return subagent_name or "chat"


def _resolve_node_class_type(subagent_name: str, agent_config: "AgentConfig") -> Optional[str]:
    """Resolve runtime node class from agent config for a subagent.

    ``node_class`` wins for older/custom yaml, while API-created agents store
    the selected runtime class under ``type``.
    """
    if hasattr(agent_config, "agentic_nodes") and agent_config.agentic_nodes:
        node_config = agent_config.agentic_nodes.get(subagent_name, {})
        if hasattr(node_config, "model_dump"):
            node_config = node_config.model_dump()
        if isinstance(node_config, dict):
            return node_config.get("node_class") or node_config.get("type")
    return None
