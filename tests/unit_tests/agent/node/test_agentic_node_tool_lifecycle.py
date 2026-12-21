# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

import importlib
import inspect
import pkgutil
from functools import partial
from pathlib import Path

import pytest

import datus.agent.node as agent_node_pkg
from datus.agent.node.agentic_node import AgenticNode
from datus.agent.node.analytics_agentic_node import AnalyticsBuilderAgenticNode, AnalyticsExplorerAgenticNode
from datus.agent.node.ask_dashboard_agentic_node import AskDashboardAgenticNode
from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
from datus.agent.node.ask_report_agentic_node import AskReportAgenticNode
from datus.agent.node.base_artifact_ask_agentic_node import BaseArtifactAskAgenticNode
from datus.agent.node.base_visual_artifact_agentic_node import BaseVisualArtifactAgenticNode
from datus.agent.node.chat_agentic_node import ChatAgenticNode
from datus.agent.node.compare_agentic_node import CompareAgenticNode
from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
from datus.agent.node.decision_analysis_agentic_node import DecisionAnalysisAgenticNode
from datus.agent.node.deliverable_node import DeliverableAgenticNode
from datus.agent.node.explore_agentic_node import ExploreAgenticNode
from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode
from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode
from datus.agent.node.gen_skill_agentic_node import SkillCreatorAgenticNode
from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode
from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode
from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode
from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode
from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode
from datus.agent.node.stream_run_context import StreamRunContext
from datus.schemas.action_history import ActionHistoryManager
from datus.schemas.chat_agentic_node_models import ChatNodeInput
from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput
from datus.tools.func_tool.database import DBFuncTool
from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
from datus.tools.func_tool.web_tool import WebTool

# Order: bash, web, writable memory, ask_user, plan mode.
_FLAG_NAMES = ("ALLOW_BASH_TOOL", "ALLOW_WEB_TOOLS", "ALLOW_MEMORY_TOOLS", "ALLOW_ASK_USER_TOOL", "ALLOW_PLAN_MODE")


_ABSTRACT_AGENTIC_BASES = frozenset(
    {
        BaseArtifactAskAgenticNode,
        BaseVisualArtifactAgenticNode,
        DeliverableAgenticNode,
        SemanticAuthoringAgenticNode,
    }
)


def _named(cls, name, node_type=None):
    return partial(cls, node_id=name, description=name, node_type=node_type or name)


_NODE_POLICY_CASES = (
    pytest.param(_named(ChatAgenticNode, "chat"), (True, True, True, True, True), id="chat"),
    pytest.param(
        _named(AnalyticsExplorerAgenticNode, "analytics_explorer"),
        (False, False, False, True, False),
        id="analytics_explorer",
    ),
    pytest.param(
        _named(AnalyticsBuilderAgenticNode, "analytics_builder"),
        (False, False, False, True, True),
        id="analytics_builder",
    ),
    pytest.param(_named(ExploreAgenticNode, "explore"), (False, False, False, False, False), id="explore"),
    pytest.param(FeedbackAgenticNode, (False, False, False, True, False), id="feedback"),
    pytest.param(
        _named(ConfigurableAgenticNode, "lifecycle_configurable", "configurable"),
        (False, False, False, False, True),
        id="configurable",
    ),
    pytest.param(
        partial(DecisionAnalysisAgenticNode, node_id="decision_analysis", description="Author a decision"),
        (False, False, False, False, True),
        id="decision_analysis",
    ),
    pytest.param(_named(AskMetricsAgenticNode, "ask_metrics"), (False, False, False, True, False), id="ask_metrics"),
    pytest.param(
        _named(OntologyAnalystAgenticNode, "ontology_analyst"),
        (False, False, False, True, False),
        id="ontology_analyst",
    ),
    pytest.param(
        _named(AskDashboardAgenticNode, "ask_dashboard", "chat"),
        (True, True, False, True, False),
        id="ask_dashboard",
    ),
    pytest.param(_named(AskReportAgenticNode, "ask_report", "chat"), (True, True, False, True, False), id="ask_report"),
    pytest.param(_named(GenSQLAgenticNode, "gen_sql"), (True, True, True, True, True), id="gen_sql"),
    pytest.param(
        partial(SqlSummaryAgenticNode, node_name="gen_sql_summary"),
        (False, False, False, True, False),
        id="gen_sql_summary",
    ),
    pytest.param(CompareAgenticNode, (False, False, False, True, False), id="compare"),
    pytest.param(
        _named(GenVisualDashboardAgenticNode, "gen_visual_dashboard"),
        (False, False, False, True, False),
        id="gen_visual_dashboard",
    ),
    pytest.param(
        _named(GenVisualReportAgenticNode, "gen_visual_report"),
        (False, False, False, True, False),
        id="gen_visual_report",
    ),
    pytest.param(GenTableAgenticNode, (True, False, False, True, False), id="gen_table"),
    pytest.param(GenJobAgenticNode, (True, False, False, True, False), id="gen_job"),
    pytest.param(SemanticModelingAgenticNode, (False, False, True, True, False), id="semantic_modeling"),
    pytest.param(SkillCreatorAgenticNode, (True, False, True, True, False), id="gen_skill"),
)


def _node_class_from_constructor(constructor):
    return constructor.func if isinstance(constructor, partial) else constructor


def _discover_concrete_agentic_nodes():
    for module_info in pkgutil.iter_modules(agent_node_pkg.__path__, prefix=f"{agent_node_pkg.__name__}."):
        importlib.import_module(module_info.name)

    discovered = set()
    stack = list(AgenticNode.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if not cls.__module__.startswith(f"{agent_node_pkg.__name__}."):
            continue
        if inspect.isabstract(cls) or cls in _ABSTRACT_AGENTIC_BASES:
            continue
        discovered.add(cls)
    return discovered


def test_all_concrete_agentic_nodes_have_policy_coverage():
    """Every concrete AgenticNode subclass under datus.agent.node must be registered in _NODE_POLICY_CASES."""
    tested = {_node_class_from_constructor(param.values[0]) for param in _NODE_POLICY_CASES}
    discovered = _discover_concrete_agentic_nodes()
    assert discovered == tested


@pytest.mark.parametrize("constructor, expected", _NODE_POLICY_CASES)
@pytest.mark.parametrize(
    "mode, workflow_profile",
    [("interactive", None), ("workflow", None), ("workflow", "auto")],
    ids=["interactive", "workflow-default", "workflow-explicit"],
)
@pytest.mark.parametrize("is_subagent", [False, True], ids=["top-level", "subagent"])
@pytest.mark.asyncio
async def test_node_capability_policy(
    constructor, expected, mode, workflow_profile, is_subagent, real_agent_config, mock_llm_create, monkeypatch
):
    config = real_agent_config
    config.active_profile_name = "normal"
    config.workflow_permission_profile = workflow_profile
    config.bash_tool_enabled = True
    config.agentic_nodes.pop("chat", None)
    config.agentic_nodes["lifecycle_configurable"] = {
        "node_class": "configurable",
        "instructions": "Answer with evidence.",
    }
    for name in ("ask_dashboard", "ask_report"):
        config.agentic_nodes[name] = {
            "artifact_slug": "schools",
            "artifact_blob": {"manifest": {"title": "Schools"}, "files": [{"path": "intent.md", "content": "Schools"}]},
            "tools": "bash_tools.*,web_tool.*",
        }

    monkeypatch.setattr(mock_llm_create, "supports_builtin_web_search", lambda: True)
    monkeypatch.setattr(mock_llm_create, "supports_builtin_web_fetch", lambda: True)
    if constructor is FeedbackAgenticNode:
        # Feedback's dedicated entry point has no delegation argument. Exercise
        # both ownership paths at its shared base constructor boundary.
        init = AgenticNode.__init__

        def init_feedback(node, *args, **kwargs):
            init(node, *args, is_subagent=is_subagent, **kwargs)

        monkeypatch.setattr(AgenticNode, "__init__", init_feedback)
        node = constructor(agent_config=config, execution_mode=mode)
    else:
        node = constructor(agent_config=config, execution_mode=mode, is_subagent=is_subagent)

    bash, web, memory, ask_user, plan = expected
    plan_available = plan and not is_subagent
    read_only_plan_fixture = _node_class_from_constructor(constructor) in {
        ConfigurableAgenticNode,
        DecisionAnalysisAgenticNode,
    }
    plan_blocked = plan_available and read_only_plan_fixture
    try:
        manager = node.permission_manager
        fallback_profile = "normal" if isinstance(node, ConfigurableAgenticNode) else "dangerous"
        expected_profile = "normal" if mode == "interactive" else workflow_profile or fallback_profile
        assert manager.active_profile == expected_profile
        if not isinstance(node, ConfigurableAgenticNode):
            node.setup_tools()
        assert tuple(getattr(type(node), flag) for flag in _FLAG_NAMES) == expected
        assert (node.bash_tool is not None) == bash
        if isinstance(node, ConfigurableAgenticNode):
            user_input = ConfigurableNodeInput(user_message="Prepare a plan", plan_mode=True)
            ctx = StreamRunContext(user_input=user_input, action_history_manager=ActionHistoryManager())
            if plan_blocked:
                with pytest.raises(RuntimeError, match="Plan mode is unavailable for this turn: no local write_file"):
                    await node._before_stream(ctx)
            else:
                await node._before_stream(ctx)
        elif not web:
            # Seed a stale local backend as well as hosted capability. Both
            # must be gone before the model sees the first tool list.
            node.tools.extend(WebTool(config).available_tools())
            node._builtin_web_tools = {"web_search": True, "web_fetch": True}

        node._prepare_turn_tools()
        original = tuple(node.tools)
        node._prepare_turn_tools()
        assert tuple(node.tools) == original
        names = {tool.name for tool in original}
        assert node.permission_manager is manager
        assert len(names) == len(original)
        assert ("bash" in names) == bash
        assert node._builtin_web_tools == {"web_search": web, "web_fetch": web}
        assert names.isdisjoint({"web_search", "web_fetch"})
        assert names & {"add_memory", "edit_memory"} == (
            {"add_memory", "edit_memory"}
            if (memory or constructor is FeedbackAgenticNode) and not is_subagent
            else set()
        )
        assert ("ask_user" in names) == (ask_user and mode == "interactive")
        assert ("confirm_plan" in names) == plan_available
        plan_active = plan_available and not plan_blocked
        enhanced = ""
        if not plan_blocked:
            enhanced = AgenticNode._build_enhanced_message(
                node, ChatNodeInput(user_message="Investigate", plan_mode=True)
            )
        assert ("Plan File Info" in enhanced) == plan_active
        assert node.is_in_plan_mode() is plan_active
        assert (node.plan_file_path is not None) == plan_active
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "constructor, artifact_root",
    [
        pytest.param(_named(ExploreAgenticNode, "explore"), None, id="explore"),
        pytest.param(_named(AnalyticsExplorerAgenticNode, "analytics_explorer"), None, id="analytics-explorer"),
        pytest.param(_named(AskDashboardAgenticNode, "ask_dashboard", "chat"), "dashboards", id="ask-dashboard"),
        pytest.param(_named(AskReportAgenticNode, "ask_report", "chat"), "reports", id="ask-report"),
    ],
)
async def test_read_only_workspace_prunes_tools_at_turn_boundary(
    constructor, artifact_root, real_agent_config, mock_llm_create, tmp_path
):
    if artifact_root:
        (Path(real_agent_config.project_root) / artifact_root / "schools").mkdir(parents=True)
        real_agent_config.agentic_nodes[constructor.keywords["node_id"]] = {
            "artifact_slug": "schools",
            "tools": "filesystem_tools.*",
        }

    node = constructor(agent_config=real_agent_config)
    db = DBFuncTool(agent_config=real_agent_config)
    try:
        writable = FilesystemFuncTool(root_path=str(tmp_path))
        write_tools = {"write_file", "edit_file", "delete_file"}
        # Simulate tools added after setup by a host or a refreshed tool group.
        node.tools.extend(tool for tool in writable.available_tools() if tool.name in write_tools)
        node._mount_missing_tools([db.to_function_tool(db.export_query), db.to_function_tool(db.import_database_file)])
        node._prepare_turn_tools()

        names = {tool.name for tool in node.tools}
        assert "read_file" in names
        assert names.isdisjoint(write_tools | {"export_query", "import_database_file"})
    finally:
        db.close()
        await node.aclose()


@pytest.mark.asyncio
async def test_compare_keeps_sql_read_only_and_allows_export(real_agent_config, mock_llm_create):
    node = CompareAgenticNode(agent_config=real_agent_config)
    try:
        node._prepare_turn_tools()
        assert node.db_func_tool.read_only is True
        assert {"execute_sql", "export_query"} <= {tool.name for tool in node.tools}
    finally:
        await node.aclose()


@pytest.mark.parametrize("hosted", [False, True], ids=["local", "hosted"])
def test_artifact_ask_respects_web_and_bash_whitelist(real_agent_config, mock_llm_create, monkeypatch, hosted):
    monkeypatch.setattr(mock_llm_create, "supports_builtin_web_search", lambda: hosted)
    monkeypatch.setattr(mock_llm_create, "supports_builtin_web_fetch", lambda: hosted)
    real_agent_config.agentic_nodes["ask_dashboard"] = {
        "artifact_slug": "schools",
        "artifact_blob": {"manifest": {"title": "Schools"}, "files": [{"path": "intent.md", "content": "Schools"}]},
        "tools": "web_tool.*",
    }
    node = _named(AskDashboardAgenticNode, "ask_dashboard", "chat")(agent_config=real_agent_config)
    node._prepare_turn_tools()
    names = {tool.name for tool in node.tools}
    assert "bash" not in names
    assert ("web_fetch" in names) == (not hosted)
    assert node._builtin_web_tools == {"web_search": hosted, "web_fetch": hosted}


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "restored-plan"])
async def test_init_scope_keeps_plan_mode_inactive_without_confirmation(
    real_agent_config, mock_llm_create, tmp_path, resume
):
    from datus.agent.node.node_factory import create_interactive_node
    from datus.cli.init_context import InitContext

    node = create_interactive_node(None, real_agent_config)
    plan_path = None
    if resume:
        node._get_or_create_session()
        plan_path = node.activate_plan_mode()
        session_id = node.session_id
        await node.aclose()
        node = create_interactive_node(None, real_agent_config, session_id=session_id)
    init = InitContext(tmp_path, {}, "Inspect metadata")
    try:
        assert node.is_in_plan_mode() is resume
        assert "confirm_plan" in {tool.name for tool in node.tools}
        with init.activate(node):
            node._prepare_turn_tools()
            assert "confirm_plan" not in {tool.name for tool in node.tools}
            prompt = node._build_enhanced_message(ChatNodeInput(user_message="Inspect metadata", plan_mode=True))
            assert node.plan_mode_active is False
            assert node.plan_file_path == plan_path
            assert "Plan File Info" not in prompt
    finally:
        init.close()
        await node.aclose()
